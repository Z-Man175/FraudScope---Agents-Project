# FraudScope: Project Status and Jana's Plan

Scanned 2026-12-08. Repo: `Z-Man175/FraudScope---Agents-Project`, cloned to `Documents\GitHub\FraudScope`, branch `discussion1` checked out.

## 1. Where the code lives

| Branch | What's on it |
|---|---|
| `main` | Only Ziad's first commit: data prep + anomaly agent (6 files). |
| `discussion1` | **Almost all of the work.** Updated data pipeline, scenarios, pattern agent, ranking, investigator, LLM client, orchestrator, reviewer, tests. Not merged into `main`. |
| `youssef-pattern-agent` | A second, separate pattern agent in `src/pattern_agent_youssef/` (detectors, scenarios, ranking, PATTERNS.md). It overlaps with `src/agents/pattern_agent.py` on `discussion1`. |

The 15 tests on `discussion1` pass. PaySim isn't committed (`/data/` and `/outputs/` are gitignored), so nothing has been run end to end here.

## 2. Status by owner

| Owner | Part | Status |
|---|---|---|
| Ziad | Cleaning, leak removal, time split (train ≤ 480, val ≤ 600, test > 600) | Done |
| Ziad | Leak-free features (rolling counts, time since last txn) | Done |
| Ziad | Isolation forest + gradient boosting + combined score | Done |
| Ziad | Setup A baseline (`setup_a_pred`, `setup_a_gb_prob`) | Done |
| Ziad + Youssef | Ranking to top-K, K tuned on val, precision@K | Done |
| Youssef | Bursts, repeated recipients, account chains | Done, but in two versions (needs merging) |
| Youssef | Synthetic fraud + look-alikes; `account_chain` held out (test-only) | Done |
| Rina | Investigator: evidence tools, case JSON, validation + retry | Done |
| Rina | Orchestrator: Setup B/C/D switches, 2 evidence rounds then escalate | Done |
| Rina | LLM wrapper: temp 0, seed, JSONL call log, cost tracking | Done |
| Rina | **Real LLM** | **Not done.** Only the offline deterministic stub runs; no local model or API is configured. |
| Freedy | Account baselines, veto rules, LLM reviewer, verdict schema | Done (LLM half also runs on the stub) |
| **Jana** | **Verified memory** | **Not started** |
| **Jana** | **Blockchain layer (Hardhat, Solidity, hashing)** | **Not started** |
| **Jana** | **Evaluation harness (4 setups, metrics, memory test)** | **Not started** |

Other open items for the team:
- Merge `discussion1` into `main`.
- Pick one pattern agent and delete the other.
- Choose the real LLM.

## 3. Hooks already waiting for you

`src/orchestrator/pipeline.py` → `run_pipeline(...)` already accepts these parameters:

| Parameter | When it's called | What it must do |
|---|---|---|
| `memory_retriever(payload) -> list[dict]` | Setup D, once per candidate. Also called by the investigator's `FETCH_SIMILAR_FALSE_ALARMS` evidence request. | `payload` has `txn_id, step, nameOrig, nameDest, amount, pattern_types`. Return similar past cases. Each one needs a `final_label` (`1`/`fraud` or `0`/`legit`), because the LLM stub reads that field. |
| `memory_writer(record)` | Setup D, only when `final_label` is not None | `record` has `case_id, txn_id, step, status, reviewer_verdict, final_label, label_source, verifier, case{...}`. |
| `integrity_checker() -> bool` | Once at the start of a Setup D run. If it returns False, memory is switched off for the whole run. | Run a whole-store check. Your **per-entry** on-read check still belongs inside `memory_retriever`. |
| `confirmation_labels` (mapping or callable) | Every candidate | Your ground-truth oracle. Return `{final_label, label_source, verifier}` built from `isFraud`. |

These are the inputs the harness reads:
- **Setup A:** `outputs/anomaly/{split}_anomaly_scores.parquet` (`txn_id`, `setup_a_pred`, `setup_a_gb_prob`, `isFraud`).
- **Candidates:** `{split}_top_k_candidates.parquet` from `src/agents/ranking.py`.
- **B/C/D:** `outputs/orchestrator/setup_{b,c,d}_cases.json` and `setup_{b,c,d}_summary.json`.
- **LLM call log:** `outputs/logs/llm_calls.jsonl`. It has input/output hashes, so you can use it for replay consistency.
- **Held-out pattern:** `account_chain`, marked by `held_out_candidate=True` in `data/raw/synthetic_scenarios.parquet`.

## 4. Plan to finish Jana's parts

Suggested layout:

```
src/memory/            store.py  similarity.py  write_rule.py  serialize.py
src/chain/             client.py (web3.py)  integrity.py
contracts/             FraudMemory.sol, hardhat.config.js, test/, scripts/deploy.js
src/evaluation/        harness.py  metrics.py  memory_test.py  tamper_test.py  plots.py
tests/                 test_memory.py  test_chain.py  test_harness.py
```

### Phase 0: Unblock (1–2 days)
1. Get the PaySim CSV into `data/raw/paysim dataset.csv`. Run the chain in this order: `Inspect_and_split.py`, then `features.py`, then `anomaly_agent.py`, then `pattern_agent.py`, then `ranking.py`. Confirm the outputs exist.
2. With the team, lock the case JSON, the verdict JSON and the held-out pattern. `account_chain` is already the de facto choice, so just confirm it.

### Phase 1: Verified memory (timeline wk 7–8)
3. **Stored case format.** Make it one dataclass, `MemoryEntry`, with these fields:
   - `case_id, txn_id, step`
   - `pattern_types`
   - a feature fingerprint (amount bucket, log-amount, txn type, pattern flags, recipient fan-in, prior txn count)
   - the case `claim`, `evidence_for` and `evidence_against`
   - `final_label`, `label_source`, `verifier`, `created_at`
   - `content_hash`
4. **Canonical serialization.** Use sorted-key JSON with fixed float rounding, UTF-8, and no timestamps inside the hashed part. Hash with keccak256 so it matches Solidity.
5. **Storage.** Use SQLite (one table, JSON column). It's simple, deterministic and file-based.
6. **Similarity.** Start with fingerprint only: cosine or Euclidean distance over standardized numeric features, plus a match on pattern type. It's deterministic and has no extra dependency. Treat embeddings as an optional extra. Retrieve top-k = 5.
7. **Write rule.** Reject an entry if `final_label` is None, if the label is not in {0, 1}, if `verifier` is not on the allow-list, or if the `case_id` is a duplicate. Uncertain or escalated cases go to an `analyst_queue` table and are never stored as memory.
8. **Held-out exclusion.** Add a flag `exclude_patterns={"account_chain"}` that the writer honors.
9. **Seeding.** Fill memory from train and val confirmed cases (run Setup D on train/val candidates with the oracle). Test it on the test split.
10. Write unit tests for every rule.

### Phase 2: Blockchain layer (timeline wk 9–10)
11. Set up Hardhat in `contracts/`: `npm init`, `npm i -D hardhat`, local node on `localhost:8545`. Node 22 is already installed.
12. Write `FraudMemory.sol` with these parts:
    - `mapping(bytes32 caseId => Entry{bytes32 hash; uint8 label; address verifier; uint64 ts})`
    - an `onlyVerifier` allow-list, plus `addVerifier` and `removeVerifier` restricted to the owner
    - `submitEntry(caseId, hash, label)`, which reverts if the label isn't 0/1, the caller isn't a verifier, or the entry already exists
    - `getEntry` and `verify(caseId, hash) view returns (bool)`
    - events `EntrySubmitted` and `VerifierChanged`
13. Write Hardhat tests (JS) covering: unauthorized submit, bad label, duplicate, and verify true/false.
14. Write the Python bridge in `src/chain/client.py` using `web3.py`. It loads the ABI and address from `contracts/deployments/localhost.json`. The verifier is Hardhat account #1, acting as the ground-truth oracle.
15. Wire it in:
    - **On write:** call `submitEntry` first, then write to SQLite only if the transaction succeeds.
    - **On read:** recompute the hash for each retrieved entry, call `verify()`, and drop mismatches.
    - Provide `integrity_checker()`, which verifies the whole store.
16. Tamper tests (for example 100 entries per type):
    - edit the label in the DB
    - edit the evidence text
    - delete a row
    - insert a row that was never on chain
    - swap the hashes of two rows

    Report the detection rate for each type.
17. Overhead and replay:
    - Overhead: time each write and read with the chain on and off.
    - Replay: rerun the same cases N times and compare the `output_hash` values in `llm_calls.jsonl`, plus the final verdicts.

### Phase 3: Evaluation harness (timeline wk 11–12)
18. `harness.py` runs on the **test** split:
    - **A:** read `setup_a_pred`
    - **B/C/D:** call `run_pipeline(setup=...)` with the same candidates, the same K, the oracle, and (for D) your memory functions
19. Turn agent output into predictions. A candidate counts as positive if it was approved (B: every investigated candidate with confidence ≥ threshold). Rejected, escalated and non-candidate transactions count as negative. Agree this rule with Rina and Freedy and write it down.
20. `metrics.py`:
    - precision, recall, F1, false-positive rate
    - precision@K for several K (for example 50, 100, 200)
    - PR-AUC (use confidence as the score)
    - alerts per confirmed fraud
    - reviewer-specific counts: false alarms removed, frauds wrongly rejected
21. `memory_test.py`: run D with memory and D with empty memory. Report overall results, then **separately** for `account_chain` (never in memory) and for the other patterns.
22. Repeat runs: seeds × N runs (N = 3–5, depending on the budget) once a real LLM is plugged in. Report mean ± std. Add a paired bootstrap or McNemar test for A vs B vs C vs D.
23. `plots.py` produces results tables (CSV and Markdown) and charts (PR curves, a metrics bar chart, a memory with/without chart, a tamper-detection table) in `reports/`.

### Dependencies on teammates
- **Rina:** the real LLM choice. Until then, everything runs on the stub, so repeated-run variance will be zero. Also confirm the B/C/D → prediction mapping.
- **Ziad:** final test-split boundaries, and Setup A outputs on the full data.
- **Youssef:** confirm `account_chain` as the held-out pattern, and per-pattern labels.
- **Team:** merge `discussion1` into `main` before you branch off for `jana-memory-chain-eval`.
