# Requests to teammates (blocking Jana's PaySim results)

Status 11 Dec 2026: `data/` and the team's output folders do not exist on Jana's machine, so the
harness cannot run on PaySim yet. The memory, chain and harness code is ready and tested; only
these inputs are missing. Please run your step and share the output files (they are gitignored).

| Who | Run | Produces (what the harness reads) |
|---|---|---|
| **Ziad** | `python src/data/Inspect_and_split.py` (needs `data/raw/paysim dataset.csv`) | `data/processed/{train,val,test}_raw_clean.parquet` |
| **Youssef** | `python src/data/scenarios.py` (synthetic fraud + look-alikes; `account_chain` test-only) | `data/processed/synthetic_scenarios_meta.parquet` (`txn_id`, `pattern_name`, `is_lookalike`, `held_out_candidate`) |
| **Ziad** | `python src/data/features.py`, then `python src/agents/anomaly_agent.py` | `outputs/anomaly/{train,val,test}_anomaly_scores.parquet` (`txn_id`, `setup_a_pred`, `setup_a_gb_prob`, `isFraud`) |
| **Youssef** | `python src/agents/pattern_agent.py --splits train val test` | `outputs/pattern/{split}_pattern_flags.parquet` |
| **Ziad + Youssef** | `python src/agents/ranking.py` | `outputs/ranking/{split}_top_k_candidates.parquet` |
| **Rina** | Connect the chosen real LLM in `src/orchestrator/llm_client.py` | Real (non-stub) agent outputs; `outputs/logs/llm_calls.jsonl` then shows a non-stub mode |

Decisions still to confirm:

- **Ziad, Youssef:** `account_chain` is the held-out pattern (excluded from memory on write and read).
- **Rina, Freedy:** the prediction rule. B: alert if confidence ≥ 0.5. C/D: alert if `APPROVED_FOR_ALERT`
  or `ESCALATED`. Outside the top-K: no alert.
- **Rina:** keep the investigator's evidence strings citing the numbers they use (for example
  "anomaly score (0.800)"). The explanation-quality rubric checks those numbers against the case data.

Once these exist, Jana runs (in this order, never tuning on test):

```powershell
python -m src.evaluation.harness --split val --n-runs 1 --chain memory   # tune on validation
python -m src.evaluation.harness --split test --n-runs 3 --chain web3    # frozen settings, once
```
