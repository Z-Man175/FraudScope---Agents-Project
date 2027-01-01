# Tracing a new pattern through FraudScope (Scalability)

New detector **`fan_in`**: fan_in (>= 3 different senders -> one recipient within 24 steps, TRANSFER). Written in `src/evaluation/extension_trace.py` to the pattern agent's existing event contract. **No other file was changed** to carry it through the system. LLM: remote_http.

| Stage | What happened | Evidence |
|---|---|---|
| 1. Pattern agent | existing detectors' events identical with the new one added: **True** | before {'burst': 5, 'repeated_recipient': 7, 'account_chain': 9}; after {'account_chain': 9, 'repeated_recipient': 7, 'burst': 5, 'fan_in': 5} |
| 2. Ranking input | fan_in appears in `pattern_types` / `pattern_score` | 5 events, 18 transactions flagged, 0 of them fraud |
| 3. Investigator | every case carries `fan_in` in its detector scores | 3/3 cases |
| 4. Reviewer | reviewed with no change | statuses: {'REJECTED_FALSE_POSITIVE': 2, 'APPROVED_FOR_ALERT': 1} |
| 5. Memory + chain | confirmed cases stored and anchored; integrity check ok: **True** | 3 eligible; a later fan_in query retrieved 1 of them |

## Traced cases

| txn | isFraud | pattern in case | claim | reviewer | status |
|---|---|---|---|---|---|
| SYN_0003658 | 0 | fan_in,repeated_recipient | The transaction SYN_0003658 is fraudulent. | reject | REJECTED_FALSE_POSITIVE |
| SYN_0003659 | 0 | fan_in,repeated_recipient | The transaction SYN_0003659 is fraudulent. | reject | REJECTED_FALSE_POSITIVE |
| SYN_0003661 | 0 | fan_in,repeated_recipient | Fraudulent activity is likely due to repeated transfers between C_SYN_ | approve | APPROVED_FOR_ALERT |

## Steps to add a pattern for real

1. Add `detect_<name>(df, config)` to `src/agents/pattern_agent.py` returning dicts with `EVENT_COLS`, and one `events.extend(...)` line in `detect_patterns`.
2. Nothing else: ranking reads `pattern_score`, the investigator and reviewer read `pattern_types`/`pattern_reasons`, memory indexes `pattern_types`.
3. Optional: a pattern-specific evidence request in `SUPPORTED_EVIDENCE_REQUESTS` (investigator) and `EvidenceRequestType` (reviewer schemas).
