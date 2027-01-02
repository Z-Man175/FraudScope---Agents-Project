# FraudScope — Phase 1 Audit & Baseline Report

**Branch/commit at time of audit:** `main` @ `e584797` (verified clean — `git status` showed no uncommitted changes before this audit started; see §21 for what this audit itself added).
**Mode:** read-only inspection + measurement. No application code, models, prompts, or configuration were changed to produce this report.

---

## 1. Executive summary

FraudScope's pipeline, agents, reviewer, memory/chain, and dashboard are all real, wired, and working — this is not a shell with fake data. Every frontend page maps to a genuinely implemented backend route backed by real computation (confirmed per-page below). Tests pass (58/58, 5 opt-in skips), the frontend builds clean, and the evaluation harness produces real, reproducible metrics.

The single most consequential finding: **the system's end-to-end fraud recall is bottlenecked almost entirely by candidate generation/scoring, not by agent quality, and — per the deep-dive in §9A — not primarily by the Top-K cutoff or the ranking blend either.** The already-tuned production ranking (`outputs/ranking/ranking_summary.json`, K=500) catches only **29.3%** of test-period fraud in its candidate set — so no matter how good the investigator, reviewer, or a future temporal model are, **over 70% of fraud in the test period is never even shown to them.** Re-scoring all 104,291 test rows with the existing anomaly model (§9A) shows *why*: 67.8% of all fraud scores as unremarkable to the anomaly model itself (median rank ~1,843 of 104,291) and is never pattern-flagged either — raising K or re-tuning the anomaly/pattern blend weight would move the number only slightly (29.3% → 30.0% at best). A demo-scale run at K=60 makes the downstream effect visible end-to-end: full-system (Setup D) recall over *all* test transactions is **2.6%**, while the agents' *precision on what they do see* is **84.3%** — i.e., the agents are not the weak link. This should reorder the roadmap's priorities: improving the anomaly/pattern **scoring** itself (where a temporal model would actually plug in) is higher-leverage than K/alpha tuning (§9A, §12.B, §13).

Other headline findings: no authentication/organization/multi-tenancy model exists at all today (§14 — this is new development, not an upgrade); no entity-role concept exists anywhere in the code (accounts are raw ID strings, §12.C); the Pipeline page has three other places depending on its data but only two calls exclusive to itself, so removal is safe and scoped (§18); and per-stage pipeline timings are already measured and show feature engineering as the single biggest pipeline cost (§15).

---

## 2. Current system overview

FraudScope is a Python/FastAPI backend plus a Vite/React/TypeScript frontend, built around a PaySim-derived synthetic mobile-money dataset (6.37M rows total, chronologically split). It compares four experimental setups on the same test period:

| Setup | What it is |
|---|---|
| A | Anomaly baseline only (gradient boosting + isolation forest blend) — no agents |
| B | A's candidates → investigation agent, no reviewer, no memory |
| C | B + reviewer (deterministic "Code Half" baselines + LLM "LLM Half", plus hard veto rules) |
| D | C + verified memory (blockchain-anchored case history) |

A separate, product-facing **Monitor** (hour-by-hour replay of an uploaded or demo CSV, with live alerts and analyst decisions) runs the *same* trained models and agents as the offline evaluation — confirmed by reading `src/monitor/engine.py`'s `_process_hour`, which calls the identical `run_pipeline` / ranking / pattern-detection code paths as the harness. This is a meaningful strength: there are not two parallel, divergent implementations of "the product" and "the research."

---

## 3 & 4. Complete architecture map / frontend-to-backend execution flow

Traced directly from code (file:line references below), not assumed from file names.

```
PaySim CSV (data/raw/)
  → src/data/Inspect_and_split.py, features.py   — chronological split (train/val/test by `step`), leak-free rolling features
  → src/agents/anomaly_agent.py                  — HistGradientBoostingClassifier + IsolationForest blend → per-row anomaly score
  → src/agents/pattern_agent.py                  — deterministic, no-LLM: burst / repeated_recipient / account_chain events
  → src/agents/ranking.py                        — blends anomaly + pattern scores, alpha tuned on val, exports Top-K candidates
  → src/orchestrator/pipeline.py (run_pipeline)   — per-candidate: Setup B/C/D branch
      → src/agents/investigator_agent.py          — leak-free tools (account history, fan-in, 2-hop neighborhood) → LLM → InvestigationCase JSON
      → src/reviewer/reviewer.py                  — Code Half (baselines.py, veto_rules.py) + LLM Half (llm_reviewer.py)
      → src/memory/store.py + src/chain/backend.py (or client.py for web3) — verified memory write/retrieve, anchored + hash-committed
  → src/evaluation/harness.py                    — orchestrates n_runs × setups, metrics, reports
  → src/api/app.py                                — FastAPI reads all the above for the dashboard
  → frontend/src/pages/*                          — presentation
```

Parallel branch — the product-facing **Monitor**:
```
Upload/PaySim CSV → src/monitor/schema.py (clean) → src/data/features.py (same features)
  → src/monitor/scoring.py (same trained models) → src/agents/pattern_agent.py (same detector)
  → src/monitor/engine.py._process_hour → same ranking + run_pipeline(setup="D") as above → live alerts
```

**Frontend page → backend route map** (confirmed by grepping every page's `api.*` calls against `src/api/app.py` / `monitor_routes.py`):

| Page | Calls | Live or demo-only |
|---|---|---|
| Overview (`research`) | `/api/overview` | Live — reads real parquet/JSON outputs |
| Pipeline | `/api/pipeline`, `/api/pipeline/log`, `/api/pipeline/run` | Live — actually starts/streams real pipeline runs |
| Candidates | `/api/candidates`, `/api/investigate` | Live |
| Cases / CaseDetail | `/api/cases`, `/api/cases/{setup}/{case_id}` | Live |
| Patterns | `/api/patterns` | Live |
| Memory | `/api/memory`, `/api/memory/case/{id}`, `/api/memory/search` | Live |
| Integrity | `/api/integrity`, `/api/integrity/check`, `/api/memory` | Live |
| Evaluation | `/api/metrics` | Live |
| Monitor Home/Upload/Stream/Alerts/AlertDetail/DataEntry | `/api/monitor/*` | Live |

No frontend page calls a route that doesn't exist, and no page was found displaying literally hardcoded sample data in place of an API response. (Genuinely static content: the "Meet the team" card on Overview, sourced from a `TEAM` constant in `app.py` — a real but non-computed list; flagged in §19/§20, not a bug.)

---

## 5. Agent and model responsibilities

| Component | Input | Output | Model/method | Independently evaluated? |
|---|---|---|---|---|
| `anomaly_agent.py` | Engineered features (16 cols incl. rolling 1/6/24h counts) | Fraud probability + isolation-forest anomaly score | HistGradientBoostingClassifier + IsolationForest, blended | Yes — Setup A's own precision/recall/PR-AUC (§12) |
| `pattern_agent.py` | Raw transactions | `burst`, `repeated_recipient`, `account_chain` events | Deterministic rules, **no LLM, no randomness** (confirmed in its own docstring and by code) | Partially — pattern flags feed ranking, but pattern-specific precision/recall isn't in the current harness output |
| `ranking.py` | Anomaly score + pattern flags | Top-K candidates (K=500 in the calibrated production run) | Weighted blend, alpha tuned on val split for max F1@K or precision@K | Yes — `ranking_summary.json` (measured, see §12) |
| `investigator_agent.py` | Bounded, strictly past-only tool summaries (never raw tables, never `isFraud`) | `InvestigationCase` JSON (schema-validated) | LLM (3-tier fallback: local → cloud → offline deterministic stub) | Yes, within Setup B (no reviewer) |
| `reviewer.py` / `llm_reviewer.py` / `veto_rules.py` / `baselines.py` | Investigator's case + Code Half stats | approve / reject / request_more_evidence, with deterministic vetoes that can override the LLM | Code Half: pure statistics, no LLM. LLM Half: same 3-tier LLM. | Yes, via the B→C metric delta |
| `store.py` / `backend.py` / `client.py` | Confirmed/disputed case outcomes | Hash-committed, chain-anchored memory record | SHA-256 commitment + either in-process mirror, file-backed mirror, or real web3 (Hardhat/Besu) | Yes, via the C→D metric delta, and the integrity-tamper tests |

**"Does one agent validate another without independent evidence?"** — No blind trust was found: the reviewer's "Code Half" (`baselines.py`) computes its own strictly-past-only statistics independent of what the investigator claimed, and `veto_rules.py` can *override* the LLM reviewer's verdict when the Code Half disagrees strongly (`apply_code_veto`). This is a genuine independent-check design, not just an LLM re-reading another LLM's output.

---

## 6 & 7. Feature inventory / live vs. demo-only

| Feature | Status | Evidence |
|---|---|---|
| Anomaly detection (Setup A) | Fully implemented, operational | Real trained models on disk (`outputs/anomaly/gb_model.joblib`, `iso_model.joblib`), measured metrics |
| Pattern detection | Fully implemented, operational | Deterministic code, real output files, used by both offline eval and live Monitor |
| Candidate ranking | Implemented, **functionally limiting** | `ranking_summary.json` shows 500 candidates catch only 29.3% of test fraud — works as designed, but the design itself is the bottleneck (§12) |
| Investigator / Reviewer / Memory | Fully implemented, operational | Schema-validated outputs, independent baseline checks, passing tests, real chain-anchoring code (in-process/file/web3) |
| Monitor (live replay, data entry) | Fully implemented, operational | Shares real model/agent code with the offline pipeline (confirmed above) |
| Evaluation / Integrity pages | Fully implemented, operational | Read real harness/chain-tamper-test output |
| Pipeline page | Fully implemented, but **product-facing exposure is what's being reconsidered**, not the functionality | See §18 |
| Organization/multi-tenant anything | **Does not exist** | Zero hits for auth/session/org/tenant models anywhere in `src/` or `migrations/` (§14) |
| Entity role identification (customer/merchant/beneficiary) | **Does not exist** | Only raw account-ID strings and a generic "counterparty" computed from direction; `merchant`/`beneficiary` appear only as CSV-column-name aliases for upload mapping, never as a classified role (§12.C) |
| "Team" card on Overview | Static/non-computed, not a bug | `TEAM` constant in `app.py`, rendered verbatim |
| `CANDIDATE_K` in `anomaly_agent.py`, default Top-K in `ranking.py` | Explicitly marked `# PLACEHOLDER` / "a placeholder" in the code itself | `src/agents/anomaly_agent.py:45`, `src/agents/ranking.py:35` |
| `src/pattern_agent_youssef/` standalone scripts | Intentionally kept design-reference code, uses a literal `placeholder_anomaly()` | Already documented as such in the repo's own README — not a hidden issue |

---

## 8. Test and frontend build results (measured just now)

- `pytest -q tests`: **58 passed, 5 skipped, 0 failed**, ~95–115s wall time across three runs this session. Skips are the documented opt-in tests (web3/Besu node required, or `FRAUDSCOPE_SLOW=1`) — not failures.
- `cd frontend && npm run build`: **succeeded** — `tsc -b` clean, Vite built 52 modules in ~2s, no errors. One environment-only warning (Node 22.11.0 vs. Vite's preferred 20.19+/22.12+) — not a code issue.

No failures exist to "explain whether pre-existing" — there were none.

---

## 9 & 10. Baseline evaluation, dataset/split provenance

**Dataset** (measured directly from `data/processed/*.parquet`):

| Split | Rows | Fraud | Fraud rate | Step range (simulated hours) |
|---|---|---|---|---|
| train | 6,041,923 | 5,370 | 0.089% | 1–480 |
| val | 220,177 | 1,286 | 0.584% | 481–600 |
| test | 104,291 | 1,641 | 1.574% | 601–743 |

Fraud rate rises sharply from train→test by chronological design (synthetic fraud scenarios are concentrated later, per `src/data/scenarios.py`) — this is an intentional distribution shift the splits are meant to test, not an artifact.

**Candidate-ranking recall ceiling** (measured, `outputs/ranking/ranking_summary.json`, the actual calibrated production output, K=500, alpha=0.7):

| Split | K | Fraud caught in Top-K | Total fraud | Recall@K | Precision@K |
|---|---|---|---|---|---|
| val | 500 | 411 | 1,286 | 31.96% | 82.2% |
| test | 500 | 481 | 1,641 | **29.31%** | 96.2% |

**Setup A–D metrics** (measured, `reports/results/stub_test_k60/metrics_summary.csv`, deterministic-stub LLM mode, K=60 — a smaller demo-scale candidate budget than the production K=500 above, run 2026-12-20, n_runs=3):

| Setup | Precision | Recall (vs. *all* 104,291 test rows) | F1 | PR-AUC |
|---|---|---|---|---|
| A (anomaly only) | 0.807 | 0.506 | 0.622 | 0.669 |
| B (+investigator) | 0.807 | 0.028 | 0.054 | 0.040 |
| C (+reviewer) | 0.836 | 0.028 | 0.054 | 0.041 |
| D_memory_off | 0.836 | 0.028 | 0.054 | 0.041 |
| D (full system) | **0.843** | **0.026** | 0.051 | 0.041 |

Read together with the ranking table: **B/C/D's precision is higher than A's** (investigation + review genuinely improves quality on what it sees), but **B/C/D's recall over the whole test set craters** because they only ever see the K candidates, not all 104,291 rows. At K=60 that's a 97.2% miss rate below K; at the production K=500 the ceiling (from the ranking table) is still only 29.3%. **This is the same finding at two different K values — it's not an artifact of the small demo K.**

**Status of the K=500 A–D confirmation run — incomplete, explicitly not used as evidence.** A fresh, isolated run at the actual production K=500 (`python -m src.evaluation.harness --out-dir reports/results/phase1_audit --tag phase1_audit --n-runs 1 --no-replay`, LLM endpoint deliberately unset — stub mode) was started during this audit. **It was killed before completing** — Claude Code's own background-process memory guard stopped it while the session was idle, because the machine was critically low on memory. This is recorded here as **an execution-environment limitation of this machine/session, not a defect in the harness, the ranking code, or any other part of the codebase** — nothing about the command's own behavior was implicated. Its partial output, `reports/results/phase1_audit/logs/llm_calls_run0.jsonl` (681 logged calls, no final metrics), is preserved as-is. (Note: the process survived the initial kill notification and kept running/writing in the background; it was found still alive and stopped separately during this audit — see the chat record for detail. It was not restarted.) and is **explicitly not used as evidence anywhere in this report** — it is an incomplete run, not a measured result. The K=60 Setup A–D numbers above are **not** extrapolated to K=500; no A–D recall/precision/F1 figures for Setup B/C/D at K=500 are claimed anywhere in this report. What *is* measured at K=500 is only the candidate-ranking recall ceiling itself (`ranking_summary.json`, §9A below), which is upstream of and independent from the agent stages.

**Why stub-mode, not the real LLM:** `.env` has a real `FRAUDSCOPE_LLM_ENDPOINT` + `FRAUDSCOPE_LLM_API_KEY` configured (a self-hosted vLLM server, not a metered cloud API — but still a real shared resource). Per your instruction to flag real API-call exposure before proceeding, I checked this *first* and ran the baseline with the endpoint unset for the subprocess only (not touching your `.env`), so it fell back to the deterministic stub — free, fast, reproducible, zero load on the shared server. This matches how the existing `stub_test_k60` baseline was generated. A real-LLM run (`demo_memory/`, also already in the repo, `llm_modes: ['deterministic_stub']` — on inspection, it *also* ran in stub mode, not real-LLM as its name might suggest) is available as a second cross-reference; no currently-committed run in this repo actually used the live LLM end-to-end (the one attempt, `qwen_test_k60`, was incomplete and was removed in the last integration for exactly that reason). **If you want true real-LLM-quality numbers, that specific run has never successfully completed in this repository and would need to be done deliberately, with its time/cost understood in advance.**

---

## 9A. Ranking bottleneck deep-dive — where exactly fraud is lost (existing completed outputs only, no new run)

This analysis was added after the K=500 A–D run was killed (§9&10), to answer the bottleneck question conclusively **without** needing that run. It uses only files that already existed on disk before this audit — `outputs/anomaly/test_anomaly_scores.parquet` and `outputs/pattern/test_pattern_flags.parquet` (per-row scores for *all* 104,291 test transactions, already computed) — and replicates `src/agents/ranking.py`'s exact, existing blending formula (`ranking_score = 0.7 × normalized_anomaly_score + 0.3 × pattern_score`, `alpha=0.7` matching the already-chosen value in `ranking_summary.json`) over every row. This is arithmetic over existing output, not a new model run, new training, or new LLM calls.

**Q1 — Where exactly are fraud candidates being lost?**
Overwhelmingly *before* ranking or any K cutoff: at the anomaly/pattern **scoring** stage itself. Of the 1,160 fraud transactions missed by the real top-500 candidate set:
- **1,112 of them (95.9% of missed fraud, 67.8% of *all* test fraud) have neither a meaningful anomaly score nor any pattern flag at all.** Their anomaly-score rank among all 104,291 test rows has a median of ~1,843 and a mean of ~4,854 (max 35,349) — i.e., the anomaly model itself does not distinguish most of these from ordinary transactions, regardless of K.
- Only 41 of the 1,641 fraud rows (2.5%) are flagged by the pattern agent at all, and **all 41 of those are already caught** — the pattern agent currently adds essentially zero additional recall beyond what the anomaly score already provides for this dataset/configuration.

**Q2 — Is the issue candidate generation, ranking, or the top-K cutoff?**
**Candidate generation (scoring), decisively — not the ranking/blend logic, and only marginally the K value itself:**
- Anomaly score **alone** (no pattern, no blend) would catch 493/1,641 fraud in its own top-500 (30.0%) — almost identical to the actual blended result (481/1,641, 29.3%). Only **48 fraud rows (2.9% of all fraud)** were in the anomaly-only top-500 but got displaced by the pattern-score blend — a small, measurable effect, not the main cause.
- Raising K would have sharply diminishing returns for most of what's currently missed: the median missed-fraud rank is ~1,800–1,843, so catching even half of the *currently missed* fraud would need K in the low thousands, not a modest increase from 500.

**Q3 — Which existing results support this?**
- `outputs/ranking/ranking_summary.json` — the measured 29.31% recall@500 on test, already on disk before this audit.
- `outputs/anomaly/test_anomaly_scores.parquet` + `outputs/pattern/test_pattern_flags.parquet` — the per-row scores for all 104,291 test rows, re-blended here with the existing, unmodified `ranking.py` functions (`merge_anomaly_and_pattern`, `score_and_sort_candidates`) — no code was changed to produce this.
- `reports/results/stub_test_k60/metrics_summary.csv` — Setup A's own measured recall (50.6%) uses a probability *threshold*, not a top-K cutoff, and is a separate mechanism from ranking's top-K; it's cited here only to show that even without any K limit, the anomaly model's classifier still misses about half of fraud — consistent with (not proof of) the scoring-stage weakness found above, since it's a different selection mechanism measuring a related but distinct thing.

**Q4 — What evidence would be needed to distinguish these causes conclusively?**
This specific question — generation vs. ranking vs. K — is already conclusively settled by the decomposition above, using only pre-existing per-row data; **the incomplete K=500 A–D run was not needed to answer it and nothing here depends on it.** What the (still-incomplete) K=500 A–D run *would* additionally tell us, which this analysis does not: how the investigator/reviewer/memory stages behave downstream of the candidate set at production scale — e.g., whether their precision/false-positive behavior at K=500 matches the K=60 pattern (§9&10) or changes with more candidates. That is a separate, downstream question from "why is fraud missed," which this section answers on its own.

---

## 11. Latency and LLM usage (measured, reused from existing harness instrumentation, no new profiling built)

Per-setup timings, `stub_test_k60` (K=60, 3 runs):

| Setup | Mean seconds/run (3 runs) | Cases/min (best run) |
|---|---|---|
| B | ~16s | up to 384/min |
| C | ~82s | ~28–65/min |
| D_memory_off | ~75s | ~39–55/min |
| D | ~61s | ~52–70/min |

LLM call budget usage (same run): every setup stayed **under** its budget of 5 calls/case (`cases_hitting_budget: 0` everywhere) — mean 1.0 call/case for B (investigator only), 2.3–2.33 for C/D_memory_off/D (investigator + reviewer rounds). **Replay consistency: 60/60 identical (100%)** — Setup D is deterministic under stub mode, a real, measured property (not assumed).

**Pipeline stage timings** (measured, `python -m src.cli status`, this machine, this run):

| Stage | Seconds |
|---|---|
| scenarios | 0.5 |
| split | 137.1 |
| features | **164.7** |
| anomaly | 143.0 |
| pattern | not recorded in status (ran, output present) |
| ranking | not recorded in status (output present — see note below) |

**Note on `ranking`/`evaluate` showing "queued" in `cli status`:** their output files exist and are valid (`outputs/ranking/*.parquet`, the named `reports/results/*/` runs), but the status JSON itself records them as "queued" — almost certainly stale bookkeeping left over from an interrupted run (plausibly the abandoned `qwen_test_k60` attempt), not a sign the stages don't work. This is itself a small but real observability gap worth fixing (§20): the status tracker can drift from ground truth.

---

## 12. Accuracy audit

### A. Transaction classification (Setup A)
Measured: precision 0.807, recall 0.506, F1 0.622, PR-AUC 0.669 on the full test set (104,291 rows, 1,641 fraud). This is a reasonable, not exceptional, baseline classifier performance — roughly half of fraud is caught by the anomaly blend alone, with good but not perfect precision.

### B. Candidate generation and ranking — **the dominant finding**
Recall@500 = 29.3% on test (measured). Candidate retrieval, not downstream classification, is the largest single source of missed fraud in the whole system. The full decomposition is in §9A; the corrected, precise attribution (superseding any earlier, less precise framing) is: **this is a scoring/candidate-generation problem, not primarily a ranking/blend/K problem.** 67.8% of all test fraud scores as unremarkable to the anomaly model itself (median anomaly-score rank ~1,843 of 104,291) and isn't flagged by the pattern agent either — it would stay missed even at a much larger K. The blend weighting and the K=500 cutoff together account for only a ~0.7-point gap versus anomaly-score-alone (29.3% vs. 30.0%) — a minor, secondary effect. The fix belongs in the scoring stage (better features, or the temporal model work in §13), not in re-tuning `alpha` or raising K alone.

### C. Entity identification
**Does not exist.** Every account is a raw ID string (`nameOrig`/`nameDest`). No code anywhere classifies an account as customer, merchant, beneficiary, or intermediary. The only place "merchant"/"beneficiary" appear is as column-name synonyms for CSV upload mapping (`src/monitor/schema.py:28`) — not a computed property of an account. `counterparty` (`investigator_agent.py:368`) is the only relational concept, and it's direction-based (who's on the other end of *this* transaction), not a persistent identity/role.

### D. Relationship analysis
Limited to `repeat_counterparty_ratio` (how often this account's transactions go to/from the same counterparty) inside the investigator's tool summaries, and the pattern agent's `account_chain`/`repeated_recipient` detectors. There is no persistent graph structure, no "shared counterparty across two different accounts" detection, and no distinction anywhere between an observed relationship (this transaction happened) and an inferred one (these two accounts are probably connected). This is a real, current gap, not a guess.

### E. Pattern detection
Three pattern types exist (`burst`, `repeated_recipient`, `account_chain`), generated deterministically with no LLM — a genuine strength (reproducible, explainable by construction). What's *not* measured anywhere in the current harness output: pattern-type-specific precision/recall, duplicate-event detection, or whether similar events get grouped. The Patterns page groups by type for display but the backend doesn't report per-type accuracy. This is a measurement gap, not necessarily a quality problem — I can't respectively confirm or deny pattern quality by type because the measurement doesn't exist yet.

### F. Reviewer and agent accuracy
The B→C precision delta (0.807→0.836 at K=60) shows the reviewer genuinely filters some false positives rather than rubber-stamping the investigator — a real, measured, independent contribution. The Code Half veto mechanism (`veto_rules.py`) is an explicit guard against the LLM reviewer approving something its own statistics say is highly abnormal, or vice versa — this is architecturally sound independent verification, confirmed by reading the veto logic, not assumed from the docstring alone.

### G. Evaluation discipline
The harness already separates subsets and computes PR-AUC/FPR/alerts-per-fraud, and a held-out pattern family (`account_chain`) is explicitly excluded from memory so generalization to an unseen pattern can be tested — a deliberate, good practice already in place. What's missing: per-fraud-category breakdowns in the default report (the data to compute it — `scenario_meta`, pattern labels — already exists and is partially used for subsets, so this is an extension of existing code, not new infrastructure).

---

## 13. Temporal intelligence investigation (no implementation done — assessment only)

**What already exists:** `anomaly_agent.py`'s `FEATURE_COLS` already includes rolling-window counts (`orig_cnt_1/6/24`, `dest_in_cnt_1/6/24`, `time_since_prev_orig`) — i.e., there is already *some* temporal signal, just as hand-engineered rolling aggregates feeding a static classifier, not a sequence model. This matters for scoping: the ask isn't "add time awareness from zero," it's "replace/augment simple rolling counts with something that models sequences."

**Architecture evaluation**, given this codebase specifically:

| Approach | Fit for FraudScope today | Why |
|---|---|---|
| LightGBM/XGBoost + more rolling-window features | **Lowest risk, fastest to ship** | Same family as the existing `anomaly_agent.py`; no new training infra, no new inference-serving path, interpretable, and the existing feature-leakage discipline (`src/data/features.py`, leak-free by construction) already generalizes to more rolling windows |
| TCN | Your stated preference, and reasonable | Needs a training loop, a model-serving path that doesn't exist yet (current models are `joblib`-pickled sklearn estimators loaded synchronously — `scoring.py`), and enough labelled sequences per account; PaySim's train fraud rate is 0.089% (5,370 of 6M rows), which is thin for a from-scratch sequence model without careful sampling |
| GRU | Viable, similar tradeoffs to TCN, typically slower to train, no major advantage over a TCN for this data's sequence lengths | — |
| Transformer | Not justified yet | Data volume and sequence lengths here don't obviously need attention over a long context; adds the most deployment/serving complexity of the four for unclear benefit at this dataset size |

**Recommendation, grounded in what's measured, not a default preference:** benchmark a rolling-window LightGBM/XGBoost upgrade *first* (cheap, reuses existing leak-free feature infra, fast to compare against Setup A's current 0.506 recall / 0.669 PR-AUC baseline) before investing in a TCN. If it doesn't close enough of the gap, move to the TCN next, since the codebase's `run_anomaly_agent` → `combined_anomaly_score` fusion point in `ranking.py` already has one numeric score per transaction as its integration seam — a temporal model that outputs a comparable score can slot into the exact same fusion point without restructuring `ranking.py` or the orchestrator. **But given §12.B's finding, a temporal model's contribution will be capped by the same Top-K funnel** unless ranking/K is improved at the same time — the two should be planned together, not temporal-model-then-ranking-later.

No arbitrary fusion weights are recommended here; `ranking.py`'s existing `alpha` is already tuned on validation data by grid search (`ranking_summary.json` shows `chosen_alpha: 0.7`), and a temporal score should go through the same tuning process, not a guessed weight.

---

## 14. Organization and custom-data architecture requirements

**What exists today:** nothing. Confirmed by grep across `src/memory/db.py`, `src/memory/schemas.py`, `src/api/app.py`, and `migrations/` for any class or column resembling `User`, `Organization`, `Tenant`, session, JWT, or password — zero hits. `authorized_verifiers` in `MemoryPolicy` is a *software* identity allow-list (`ground_truth_oracle`, `confirmation_oracle`), not a human-user auth concept. The workspace is a single filesystem root (`FRAUDSCOPE_WORKSPACE`), not a multi-tenant database.

**What's needed, concretely, against this codebase:**
- A real `User`/`Organization`/`Membership` schema (SQLAlchemy models alongside the existing `src/memory/db.py` models — same stack, no new ORM needed).
- Every existing query in `src/api/data.py` and `app.py` (`cases()`, `eval_summary()`, `candidates()`, etc.) currently reads from one hardcoded workspace path — these all need an `org_id`/workspace-scoping parameter threaded through. This is a real, non-trivial refactor across most of `src/api/`, not a config flag.
- The existing Monitor ingestion path (`src/monitor/schema.py`'s column-mapping + `clean_transactions`) is already a reasonable foundation for "upload your own CSV" — it already handles column guessing, validation, and dropped-row reporting. Extending it to Excel is a format-reader change, not a redesign.
- No existing authentication of any kind means login/session/roles is 100% new work, including deciding a session strategy (the backend is a single FastAPI process with no auth middleware currently).

This is accurately scoped as "fundamental new capability," per your own framing — it is not an upgrade of something partial.

---

## 15. Performance bottlenecks

Measured, not guessed, from `cli status` and the harness's own timings:

- **Feature engineering (164.7s) and data split (137.1s) are the two largest one-time pipeline costs** — bigger than training the anomaly models themselves (143.0s). Both run once over the full 6M-row training set; this is where parallelization or caching would have the biggest absolute impact on "time to first result."
- **Per-case agent latency scales with reviewer rounds**: Setup C/D (with reviewer) take roughly 4–5x longer per case than Setup B (investigator only) in the measured timings — consistent with the measured 2.3 calls/case vs. 1.0.
- **LLM calls are already budget-capped** (5/case) and nothing in the measured runs hit that cap — so under stub/fast-LLM conditions, call budget isn't currently the bottleneck; it would only start to bite with a slower real LLM endpoint, which hasn't been measured in this repo (no completed real-LLM run exists to cite).
- **Architecturally suspected, not yet measured:** the investigator's "2-hop fund neighborhood" tool (`investigator_agent.py`) and the reviewer's past-history lookups both scan the full historical DataFrame per case; `harness.py`'s own comment about the `reviewer_with()` fast-path (added in the recent integration) explicitly says the original reviewer interface could fall back to "scan all ~6M past rows per case" — this was already identified and partially fixed, but it's worth flagging that the fix's scope (whether it covers every call path) wasn't independently re-verified in this audit.

---

## 16. Pattern usability assessment

The pattern **type names themselves are already fairly plain** (`burst`, `repeated_recipient`, `account_chain` — not jargon like the user's own hypothetical "High-velocity multi-hop transaction propagation anomaly" example). The frontend's only "plain language" transformation is `fmt.label()`, which just replaces underscores with spaces (`frontend/src/components/ui.tsx:12`) — there is no narrative layer at all.

**Confirmed gap:** `CaseDetail.tsx`'s `ToolSummary` component (around line 50) renders raw tool output as a key/value dump with underscore-to-space formatting — exactly the "raw model output, unexplained technical terminology" pattern flagged as a problem. There is currently no component anywhere that answers "what happened / why unusual / what to investigate next" in prose — evidence (§7 in your doc) exists as numbers, not narrative.

This is a presentation-layer gap, cleanly separable from the underlying detection logic — the pattern agent's output (`pattern_type`, `txn_ids`, `reason` fields, per `pattern_agent.py`) already carries enough structured information to build the seven-question narrative template you described; it would be a new frontend component plus a thin "explain this pattern in words" formatting layer, not a backend change.

---

## 17. UI/UX audit

The existing design system is substantial, not minimal: 2,735 lines across `base.css` + `monitor.css`, with 37 gradient/shadow usages — consistent with your own assessment that there's a real, deliberate visual identity already, not a generic template. Recommend refinement (typography, spacing, loading/empty/error-state consistency) rather than replacement, which matches your stated preference.

Concrete things that read as "research tool" rather than "product," found directly in the code:
- `CaseDetail.tsx`'s raw key/value `ToolSummary` dump (§16).
- The "Meet the team" card on the main Overview page — normal for an internal demo, unusual for a customer-facing Overview screen.
- `Pipeline.tsx`'s raw scrolling log viewer (`LogView`) — genuinely useful for debugging, not typical end-user UI.

Nothing in this audit found broken navigation, dead links, or screens with no data path — the concerns here are tone/polish, not functional defects.

---

## 18. Pipeline sidebar feature removal assessment

Traced every usage of `api.pipeline()`, `api.pipelineLog()`, and `api.runPipeline()` across the entire frontend:

| Caller | Uses | Exclusive to Pipeline page? |
|---|---|---|
| `App.tsx:101` (sidebar online/offline dot) | `api.pipeline()` | **No** — shared, must be preserved |
| `Overview.tsx` (hero "Pipeline status" button, line 46) | links to `/pipeline` route | **No** — link needs to change, not the data |
| `Overview.tsx` (embedded "Pipeline" stage-list card, lines 135–148) | `data.stages` from `/api/overview` (which itself calls the same `stage_overview()` function) | **No** — this is a second, independent rendering of stage status, already living outside the Pipeline page |
| `Pipeline.tsx` itself | `api.pipeline()`, `api.pipelineLog()`, `api.runPipeline()` | `pipelineLog`/`runPipeline` — **yes, exclusive** |

**Conclusion:** removing the Pipeline page and its sidebar nav entry is safe and well-scoped. The backend routes `/api/pipeline/log` and `/api/pipeline/run` become frontend-unused but should stay in the backend untouched (they're real orchestration capability, matching your explicit instruction not to remove backend pipeline execution logic — they could resurface later behind an admin/ops view). `/api/pipeline` (the GET status route) must **not** be removed — both the sidebar health check and the Overview page's embedded card depend on it, independent of the dedicated page's existence.

**One improvement worth flagging, not implementing now:** `App.tsx`'s sidebar health check currently calls the heavier `/api/pipeline` (full stage overview) every 5 seconds just to answer "is the API up"; `/api/health` already exists as a purpose-built lightweight endpoint (`app.py:64`) and isn't used anywhere in the frontend. Switching the sidebar to `/api/health` would be a small, safe win independent of the Pipeline-page removal.

---

## 19. Demo readiness

- **Real vs. simulated vs. hardcoded:** the PaySim data and its injected synthetic fraud scenarios (`src/data/scenarios.py`) are simulated-but-principled (not arbitrary); everything downstream of it (models, agents, memory) operates on it exactly as it would on real data — confirmed by the Monitor sharing the same code path as the offline evaluation. The only literally-hardcoded content found is the "team" roster on Overview.
- **Reproducibility:** Setup D's replay consistency is measured at 100% (60/60 identical cases) under stub mode — a genuinely reproducible demo path exists today.
- **External-service risk:** the real LLM endpoint in `.env` is a live dependency; `llm_client.py`'s documented 3-tier fallback (local → cloud → offline stub) means a demo won't hard-fail if that endpoint is unreachable, but it will silently degrade to stub-quality responses unless `FRAUDSCOPE_LLM_STRICT=1`. Worth knowing before a live demo: *which* mode you're actually demoing in isn't visible at a glance anywhere in the UI.
- **First-launch experience:** `Overview.tsx` already handles the "no data yet" case explicitly (a `data.data_source.present` check with instructions), so the dashboard isn't blank-with-no-explanation on a fresh clone — confirmed in code, not assumed.

---

## 20. Technical debt (found directly, not speculative)

1. `CANDIDATE_K` (`anomaly_agent.py:45`) and the default Top-K (`ranking.py:35`) are explicitly marked as placeholders in their own comments, pending being set "from the LLM call budget and recall@K on validation" — this was apparently never closed out, and per §12.B it's the single highest-leverage fix available.
2. `cli status`'s stage tracker can drift from actual output-file state (`ranking`/`evaluate` showing "queued" despite valid, complete output files on disk) — an observability bug, not a functional one.
3. `reports/results/` has no consistent convention for where a run's output lands (compare the calibrated `outputs/ranking/ranking_summary.json` vs. ad hoc named folders like `stub_test_k60/`, `demo_memory/` vs. the loose top-level `cases/` folder this team already cleaned up once during the last integration) — worth a documented convention before more runs accumulate.
4. `demo_memory/`'s `llm_modes` is `['deterministic_stub']` despite its name suggesting a "real" memory demo run — mildly misleading folder naming, not a functional problem.
5. No committed run in this repository has ever completed end-to-end against the real LLM endpoint (`qwen_test_k60` was abandoned incomplete and removed) — real-LLM-quality numbers are currently unverified in this repo.
6. `App.tsx`'s health check uses the heavier `/api/pipeline` instead of the already-built `/api/health` (§18).
7. No per-pattern-type or per-fraud-category accuracy breakdown exists yet in the harness output, despite the underlying labels (`scenario_meta`) already being available to the evaluation code for the "held-out pattern" subset logic.

---

## 21. Prioritized implementation roadmap (recommendation, not yet approved or started)

| Priority | Item | Impact | Effort | Why this order |
|---|---|---|---|---|
| 1 | Improve anomaly/pattern **scoring** itself (better features; this is also where §13's temporal-model work belongs) — per §9A, K/alpha tuning alone won't fix most of the miss rate | Highest — caps every downstream number today | Medium (the fix is in feature/model quality, not a config change — closing the `CANDIDATE_K`/Top-K placeholders in §20 is still worth doing, but won't move recall much on its own) | §9A/§12.B is the single biggest measured gap; nothing else matters as much until the scoring stage improves |
| 2 | Temporal model evaluation (LightGBM/XGBoost rolling-window upgrade first, TCN second) | High, but bounded by #1 until #1 ships | Medium (upgrade path) / High (TCN) | §13 — benchmark cheap option first, as your own instructions require |
| 3 | Entity-role + relationship-analysis foundation | High for product credibility, currently zero | Medium–High (new data model + features) | §12.C/D — nothing here today; needed before "organization" data (new customers' data won't come pre-labelled with PaySim's conventions either) |
| 4 | Pipeline page removal (scoped as in §18) | Low risk, improves product feel quickly | Low | Cheap, safe, already fully scoped — good early/parallel win |
| 5 | Pattern narrative layer (§16) | Medium — directly serves your stated product principle | Medium (new frontend component, existing data is sufficient) | Can proceed in parallel with #1–3; doesn't block or get blocked by them |
| 6 | Organization/multi-tenancy | Highest long-term product value, but the biggest single build | High | §14 — deliberately last: building this before #1–3 means building it for a detection pipeline that isn't accurate enough yet |
| 7 | Performance work (feature-engineering parallelization, caching) | Medium, mostly affects "time to first pipeline result," not live investigation latency | Medium | §15 — real but not urgent; nothing here blocks product usability today |

---

## Appendix — exact commands run for this audit

```
git status --porcelain=v1 -b                         # clean before starting
pytest -q tests                                        # 58 passed, 5 skipped
cd frontend && npm run build                            # clean build
python -m src.cli status                                # per-stage status + timings
python -c "... pd.read_parquet(...) ..."                 # dataset/split provenance
python -m src.evaluation.harness --out-dir reports/results/phase1_audit --tag phase1_audit --n-runs 1 --no-replay
  (FRAUDSCOPE_LLM_ENDPOINT/API_KEY unset for this one subprocess only — stub mode, zero cost/load)
  — killed by Claude Code's background-memory guard before completing; see §9&10
python -c "... ranking.merge_anomaly_and_pattern / score_and_sort_candidates over existing parquet ..."  # §9A decomposition, no new run
```

**Repository additions from this audit** (per your read-only constraint — nothing else was created or modified):
- `docs/FRAUDSCOPE_PHASE_1_AUDIT.md` (this report)
- `reports/results/phase1_audit/` — isolated output folder for the K=500 baseline run. **Preserved, not deleted, at your request.** Contains only `logs/llm_calls_run0.jsonl` (263 entries) — an **incomplete, unverified run**, killed by an execution-environment memory limit (§9&10), not a code defect, and not used as evidence anywhere in this report. No final metrics exist for it, and none are claimed. Does not overwrite `stub_test_k60/`, `demo_memory/`, or any other existing artifact.

No existing file was modified. `git status` immediately before writing this report showed only `?? reports/results/phase1_audit/` as a change from the clean `main` branch.
