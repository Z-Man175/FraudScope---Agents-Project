# FraudScope: discussion criteria playbook

For each criterion: where it stands, what to **show** (a file to open) and what to **say** (one or two sentences).
Result folders are under `reports/results/`. Every command below runs with the Qwen endpoint from `.env`
(`Qwen/Qwen2.5-1.5B-Instruct` on vLLM; strict mode, so a failed call fails loudly instead of falling back to the stub).

| Criterion | Status | Owner(s) speaking |
|---|---|---|
| Core accuracy | Done once the Qwen run finishes | Ziad (A), Gana (B–D numbers) |
| Decision strategy | Done | Rina, Freedy |
| Dynamic adjustments | Done (payroll walkthrough) | Rina, Freedy |
| Continuous improvement | Done once the Qwen run finishes | Gana |
| User interaction | Done | Rina, Gana |
| System integration | Done | Gana, Rina |
| Scalability | Done | Youssef, Gana |
| Robustness | Done | Gana, Freedy |
| Presentation | Done | everyone |
| Documentation | Done (regenerate with `--results`) | Gana |

---

## 1. Core accuracy
**Show:** `qwen_test_k60/RESULTS.md`: main table, Precision@K, and the "Workload and review quality" table.
**Say:** "On the test period (steps 601–743, 104,291 transactions, 1,641 fraud) we report precision, recall, F1 and PR-AUC
for every setup, plus Precision@K, missed fraud below K, alerts per confirmed fraud and false alarms per 1,000 legitimate
transactions. Each number is a mean ± std over 3 runs."
**If asked why recall is low for B–D:** only the top-K (K = 60 in this run) are investigated. Everything below K counts as missed,
and the table reports that count. The ranking alone is strong: P@500 = 0.962 on test.

## 2. Decision strategy
**Show:** the architecture slide; `docs/FraudScope_Project_Documentation.pdf` → System architecture.
**Say:** "Detect wide, investigate narrow. A classifier and three pattern detectors rank; the investigator builds a case from
leak-free tools; an independent reviewer tries to disprove it; only a confirmation can make it a label. Alert = approved or
escalated; anything still unresolved after 2 evidence rounds goes to a human."

## 3. Dynamic adjustments
**Show:** `walkthrough/PAYROLL_WALKTHROUGH.md`
**Say:** "This is a real legitimate payroll payment that our burst detector flagged. With full history the reviewer sees the
weekly payroll history; when we add periodic-history evidence, the confidence changes; when we remove the account's history it
becomes a cold start and the reviewer asks for more evidence. It never takes more than 2 rounds; then it escalates to a human."
Point at: confidence before → after, the evidence requests per round, `evidence_rounds_used ≤ 2`, final status.

## 4. Continuous improvement
**Show:** `qwen_test_k60/RESULTS.md`: Memory-improvement test, False alarms at equal recall, Comparison with the dated prior run.
**Say:**
- *Isolating effects:* "C vs B isolates the reviewer; D vs D-memory-off isolates memory. Same candidates, same seeds, same
  ledger: only one thing changes per comparison."
- *Held-out pattern:* "`account_chain` is never written to memory, so its recall shows whether memory helps on unseen patterns
  (it shouldn't, and that's the honest result)."
- *Equal recall:* "We also compare false alarms at the same recall, so a setup can't look better just by alerting less."
- *Variability:* "3 runs with different seeds; the ± is the std."
- *Dismissal ceiling:* "Reviewed fraud wrongly dismissed is reported against the 5% ceiling (✓/✗ in the table)."
- *Dated comparison:* "`comparison_with_prior.csv` compares this run with the dated stub baseline
  (`stub_test_k60`, same split, K, seeds and oracle); the date of each run is in its `evaluation_summary.json` (`run_date`)."
- *How the best trials were chosen:* "Thresholds and K were fixed on the validation split (anomaly blend w = 0.95,
  Setup A threshold 0.98, α = 0.7); test was run once with those. Failed runs stay in `runs.csv`."

## 5. User interaction
**Show:** the analyst pages in the demo (case view) and a case JSON from `qwen_test_k60` (evidence for/against, confidence,
unresolved questions, reviewer outcome).
**Say:** "The analyst sees the claim, evidence for and against, confidence and the reviewer's verdict. When they correct a case,
memory appends version 2 and keeps version 1, linked and hash-verified on the chain."
Back it with `robustness/ROBUSTNESS.md` → Corrections: 70 corrections, **0 lost, 0 broken trails**.

## 6. System integration
**Show:** `qwen_test_k60/RESULTS.md` → LLM call budget per case; `reports/results/INTEGRITY.md` and `INTEGRITY_besu.md`.
**Say:**
- "Every message between agents is a validated schema; invalid LLM output gets 2 retries, then a deterministic fallback that is
  flagged in the case."
- "Every case runs under a 5-call budget (investigator + reviewer, retries included). The table shows mean and max calls used and
  how many cases hit it."
- "Only confirmed cases enter memory; integrity is verified before memory is read."
- "Replay: Setup D re-run with the same seed gives X/Y identical cases" (Replay consistency section).
- "Ledger cost is measured apart from detection: Hardhat 33 ms per write, Besu QBFT ~2.0 s per write (block time), reads 26–82 ms."

## 7. Scalability
**Show:** `extension_trace/EXTENSION_TRACE.md`, `robustness/ROBUSTNESS.md` → Throughput and Memory retrieval tables.
**Say:**
- "We added a new detector, `fan_in`, through the existing event contract and traced it: pattern agent → ranking columns →
  investigator → reviewer → memory + chain, **with no change to any other file**. The existing detectors' output is unchanged."
- "Throughput: cases per minute at 3 volumes with the same 5-call budget. Memory retrieval stays ~6–13 ms from 100 to 2,000
  verified cases."
- "The lookup tools use an account index built once per history (6.4M rows), so a case no longer rescans the history:
  ~28 s → ~6 s per case with identical outputs."

## 8. Robustness
**Show:** `robustness/ROBUSTNESS.md`
**Say:** "Cold-start senders are flagged as low-history and still decided; look-alikes (payroll, merchant bursts) are mostly
cleared; with the history removed or empty, no case crashes and every case gets a status; with the call budget at 1 or 2, the
agents fall back and never exceed it. Memory: 0 duplicates accepted out of 200, 0 corrections lost, 0 unverified cases ever
returned, 140/140 altered records detected with 0 false alarms."

## 9. Presentation
**Show:** one case from the walkthrough: "why was this flagged transaction cleared / escalated?". Then the results table with its
source line ("source: reports/results/qwen_test_k60/metrics_summary.csv").

## 10. Documentation
**Regenerate after the run:**
```
python docs/build_project_doc.py --results reports/results/qwen_test_k60
python docs/slides/build_summary_deck.py --results reports/results/qwen_test_k60
```
It contains: design, setup, limitations, contributions, PaySim split steps, K, thresholds, verified case histories, the results
table (best and failed runs from `runs.csv`) and the baseline comparison (A vs B–D, stub baseline vs Qwen).

---

## Known issue to raise with Freedy and Rina (found during this work)
The pipeline passes the reviewer only rows from **before** the candidate's step, and the investigator's case does not carry the
transaction's amount/type. So the reviewer could never find the transaction itself and scored **every case as amount 0.0, type
TRANSFER** (verified: a 2,232,257.71 CASH_OUT was reviewed as a 0.0 TRANSFER). The evaluation harness now passes the real
transaction through the reviewer's own `current_txn` input. Their code is unchanged. Suggested fix on their side: put
`current_txn` (step, type, amount, nameOrig, nameDest) into the case, or have `pipeline.py` pass it to the reviewer.

## Changes made in teammates' files (all behaviour-preserving, verified)
- `src/agents/investigator_agent.py`: account index for the history lookups (speed only). Verified identical tool outputs on
  12 candidates and identical pipeline records on 28 cases (fingerprints), full test suite passes.
- `src/orchestrator/llm_client.py`: remote endpoint config, retries, strict mode (earlier, for the Qwen endpoint).
