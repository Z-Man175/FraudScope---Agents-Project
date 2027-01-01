# FraudScope evaluation results
> **Note:** the LLM calls were answered by the offline deterministic stub, not a real model. Repeated-run variability is therefore zero and agent results are placeholders until the team's LLM is plugged in.
Test transactions: 104,291 (fraud: 1,641); ranked candidates investigated: 60.
## Main comparison (all test transactions)
| Setup | precision | recall | f1 | fpr | pr_auc | alerts_per_confirmed_fraud |
|---|---|---|---|---|---|---|
| A  single classifier | 0.807 | 0.506 | 0.622 | 0.002 | 0.669 | 1.239 |
| B  agents, no reviewer | 0.807 | 0.028 | 0.054 | 0.000 ± 0.000 | 0.040 | 1.239 |
| C  agents + reviewer | 0.836 | 0.028 | 0.054 | 0.000 | 0.041 | 1.196 |
| D  memory off | 0.836 | 0.028 | 0.054 | 0.000 | 0.041 | 1.196 |
| D  full system | 0.843 | 0.026 ± 0.000 | 0.051 ± 0.000 | 0.000 | 0.041 | 1.186 |

## Precision@K
| Setup | precision_at_50 | precision_at_100 | precision_at_200 | precision_at_500 |
|---|---|---|---|---|
| A  single classifier | 1.000 | 1.000 | 0.995 | 0.958 ± 0.000 |
| B  agents, no reviewer | 0.820 | 0.460 | 0.230 | 0.100 ± 0.000 |
| C  agents + reviewer | 0.860 | 0.460 | 0.230 | 0.100 ± 0.000 |
| D  memory off | 0.860 | 0.460 | 0.230 | 0.100 ± 0.000 |
| D  full system | 0.860 | 0.460 | 0.230 | 0.100 ± 0.000 |

## Memory-improvement test (recall)
Memory seeded from confirmed training-period cases and frozen for the test. The held-out pattern was never in memory.

**seen_pattern_fraud**

| Setup | recall | tp | fn |
|---|---|---|---|
| C  agents + reviewer | 1.000 | 23.000 | 0.000 |
| D  memory off | 1.000 | 23.000 | 0.000 |
| D  full system | 0.870 | 20.000 | 3.000 |

**held_out_pattern_fraud**

| Setup | recall | tp | fn |
|---|---|---|---|
| C  agents + reviewer | 1.000 | 18.000 | 0.000 |
| D  memory off | 1.000 | 18.000 | 0.000 |
| D  full system | 1.000 | 18.000 | 0.000 |

**lookalike_legit**

| Setup | fpr | alerts |
|---|---|---|
| C  agents + reviewer | 0.222 | 8.000 |
| D  memory off | 0.222 | 8.000 |
| D  full system | 0.222 | 8.000 |

## Statistical checks (run 0)

| Comparison | ΔF1 (B−A) | 95% CI | bootstrap p | McNemar p |
|---|---|---|---|---|
| A_vs_B | -0.5681 | [-0.5960, -0.5411] | 0.000 | 0.000 |
| B_vs_C | +0.0001 | [+0.0000, +0.0002] | 0.252 | 0.500 |
| C_vs_D | -0.0034 | [-0.0079, +0.0000] | 0.105 | 0.625 |
| D_memory_off_vs_D | -0.0034 | [-0.0079, +0.0000] | 0.105 | 0.625 |

## Explanation quality (rubric, mean over investigated cases)

Grounded: every cited number/memory claim matches the case's own data. Consistent: the claim points the same way as the evidence. Memory used correctly: cited memory cases were really retrieved and passed the hash check (only cases that cite memory). Traceability, not truth.

| Setup | Cases | Grounded | Consistent | Memory used correctly | Cases citing memory |
|---|---|---|---|---|---|
| B | 60 | 1.000 | 1.000 | n/a | 0 |
| C | 60 | 1.000 | 1.000 | n/a | 0 |
| D_memory_off | 60 | 1.000 | 1.000 | n/a | 0 |
| D | 60 | 1.000 | 1.000 | 1.000 | 22 |

## Replay consistency

Setup D re-run with seed 42: 60/60 cases identical (100.0%).

## Workload and review quality (units; n = 104,291 test transactions, 102,650 legitimate)

| Setup | Alerts per confirmed fraud (alerts/fraud) | False alarms per 1,000 legitimate | Missed fraud below K (count) | Reviewed fraud wrongly dismissed (share; ceiling 5%) |
|---|---|---|---|---|
| A  single classifier | 1.24 | 1.94 | 1595 | n/a |
| B  agents, no reviewer | 1.24 | 0.11 | 1595 | n/a |
| C  agents + reviewer | 1.20 | 0.09 | 1595 | 0.0% ✓ |
| D  memory off | 1.20 | 0.09 | 1595 | 0.0% ✓ |
| D  full system | 1.19 | 0.08 | 1595 | 6.5% ✗ over ceiling |

## False alarms at equal recall (at setup A recall: recall 0.506)

| Setup | False alarms (count) | Per 1,000 legitimate |
|---|---|---|
| A  single classifier | 199 | 1.94 |
| B  agents, no reviewer | not reachable | – |
| C  agents + reviewer | not reachable | – |
| D  memory off | not reachable | – |
| D  full system | not reachable | – |

## False alarms at equal recall (at common reachable recall: recall 0.028)

| Setup | False alarms (count) | Per 1,000 legitimate |
|---|---|---|
| A  single classifier | 0 | 0.00 |
| B  agents, no reviewer | 9 | 0.09 |
| C  agents + reviewer | 7 | 0.07 |
| D  memory off | 7 | 0.07 |
| D  full system | 10 | 0.10 |

## LLM call budget per case

| Scope | Cases | Mean calls | Max calls | Budget | Cases that hit it | Calls blocked |
|---|---|---|---|---|---|---|
| D | 180 | 2.30 | 4 | 5 | 0 | 0 |
| memory_seed | 270 | 4.00 | 4 | 5 | 0 | 0 |
| B | 180 | 1.00 | 1 | 5 | 0 | 0 |
| D_memory_off | 180 | 2.33 | 4 | 5 | 0 | 0 |
| C | 180 | 2.33 | 4 | 5 | 0 | 0 |

## Charts

![metrics](metrics_by_setup.png)

![memory](memory_test.png)

![pr](pr_curves.png)
