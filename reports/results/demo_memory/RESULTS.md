# FraudScope evaluation results
> **Note:** the LLM calls were answered by the offline deterministic stub, not a real model. Repeated-run variability is therefore zero and agent results are placeholders until the team's LLM is plugged in.
Test transactions: 104,291 (fraud: 1,641); ranked candidates investigated: 10.
## Main comparison (all test transactions)
| Setup | precision | recall | f1 | fpr | pr_auc | alerts_per_confirmed_fraud |
|---|---|---|---|---|---|---|
| A  single classifier | 0.807 | 0.506 | 0.622 | 0.002 | 0.669 | 1.239 |
| B  agents, no reviewer | 0.900 | 0.005 | 0.011 | 0.000 | 0.021 | 1.111 |
| C  agents + reviewer | 0.900 | 0.005 | 0.011 | 0.000 | 0.021 | 1.111 |
| D  memory off | 0.900 | 0.005 | 0.011 | 0.000 | 0.021 | 1.111 |
| D  full system | 0.900 | 0.005 | 0.011 | 0.000 | 0.021 | 1.111 |

## Precision@K
| Setup | precision_at_50 | precision_at_100 | precision_at_200 | precision_at_500 |
|---|---|---|---|---|
| A  single classifier | 1.000 | 1.000 | 0.995 | 0.958 |
| B  agents, no reviewer | 0.180 | 0.090 | 0.045 | 0.034 |
| C  agents + reviewer | 0.180 | 0.090 | 0.045 | 0.034 |
| D  memory off | 0.180 | 0.090 | 0.045 | 0.034 |
| D  full system | 0.180 | 0.090 | 0.045 | 0.034 |

## Memory-improvement test (recall)
Memory seeded from confirmed training-period cases and frozen for the test. The held-out pattern was never in memory.

**seen_pattern_fraud**

| Setup | recall | tp | fn |
|---|---|---|---|
| C  agents + reviewer | 0.000 | 0.000 | 23.000 |
| D  memory off | 0.000 | 0.000 | 23.000 |
| D  full system | 0.000 | 0.000 | 23.000 |

**held_out_pattern_fraud**

| Setup | recall | tp | fn |
|---|---|---|---|
| C  agents + reviewer | 0.500 | 9.000 | 9.000 |
| D  memory off | 0.500 | 9.000 | 9.000 |
| D  full system | 0.500 | 9.000 | 9.000 |

**lookalike_legit**

| Setup | fpr | alerts |
|---|---|---|
| C  agents + reviewer | 0.028 | 1.000 |
| D  memory off | 0.028 | 1.000 |
| D  full system | 0.028 | 1.000 |

## Statistical checks (run 0)

| Comparison | ΔF1 (B−A) | 95% CI | bootstrap p | McNemar p |
|---|---|---|---|---|
| A_vs_B | -0.6113 | [-0.6345, -0.5895] | 0.000 | 0.000 |
| B_vs_C | +0.0000 | [+0.0000, +0.0000] | 1.000 | 1.000 |
| C_vs_D | +0.0000 | [+0.0000, +0.0000] | 1.000 | 1.000 |
| D_memory_off_vs_D | +0.0000 | [+0.0000, +0.0000] | 1.000 | 1.000 |

## Explanation quality (rubric, mean over investigated cases)

Grounded: every cited number/memory claim matches the case's own data. Consistent: the claim points the same way as the evidence. Memory used correctly: cited memory cases were really retrieved and passed the hash check (only cases that cite memory). Traceability, not truth.

| Setup | Cases | Grounded | Consistent | Memory used correctly | Cases citing memory |
|---|---|---|---|---|---|
| B | 10 | 1.000 | 1.000 | n/a | 0 |
| C | 10 | 1.000 | 1.000 | n/a | 0 |
| D_memory_off | 10 | 1.000 | 1.000 | n/a | 0 |
| D | 10 | 1.000 | 1.000 | 1.000 | 1 |

## Workload and review quality (units; n = 104,291 test transactions, 102,650 legitimate)

| Setup | Alerts per confirmed fraud (alerts/fraud) | False alarms per 1,000 legitimate | Missed fraud below K (count) | Reviewed fraud wrongly dismissed (share; ceiling 5%) |
|---|---|---|---|---|
| A  single classifier | 1.24 | 1.94 | 1632 | n/a |
| B  agents, no reviewer | 1.11 | 0.01 | 1632 | n/a |
| C  agents + reviewer | 1.11 | 0.01 | 1632 | 0.0% ✓ |
| D  memory off | 1.11 | 0.01 | 1632 | 0.0% ✓ |
| D  full system | 1.11 | 0.01 | 1632 | 0.0% ✓ |

## False alarms at equal recall (at setup A recall: recall 0.506)

| Setup | False alarms (count) | Per 1,000 legitimate |
|---|---|---|
| A  single classifier | 199 | 1.94 |
| B  agents, no reviewer | not reachable | – |
| C  agents + reviewer | not reachable | – |
| D  memory off | not reachable | – |
| D  full system | not reachable | – |

## False alarms at equal recall (at common reachable recall: recall 0.005)

| Setup | False alarms (count) | Per 1,000 legitimate |
|---|---|---|
| A  single classifier | 0 | 0.00 |
| B  agents, no reviewer | 1 | 0.01 |
| C  agents + reviewer | 1 | 0.01 |
| D  memory off | 1 | 0.01 |
| D  full system | 1 | 0.01 |

## LLM call budget per case

| Scope | Cases | Mean calls | Max calls | Budget | Cases that hit it | Calls blocked |
|---|---|---|---|---|---|---|
| memory_seed | 90 | 4.00 | 4 | 5 | 0 | 0 |
| C | 10 | 2.00 | 2 | 5 | 0 | 0 |
| D_memory_off | 10 | 2.00 | 2 | 5 | 0 | 0 |
| D | 10 | 2.00 | 2 | 5 | 0 | 0 |
| B | 10 | 1.00 | 1 | 5 | 0 | 0 |

## Charts

![metrics](metrics_by_setup.png)

![memory](memory_test.png)

![pr](pr_curves.png)
