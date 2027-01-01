# Payroll-burst walkthrough (Dynamic adjustments)

**Transaction:** `SYN_0003688`, a real legitimate payroll payment (scenario `payroll_or_batch_legit`, isFraud = 0) at step 723: TRANSFER of 27,102.39 from `C_SYN_PAYROLL_ORIG_001` to `C_SYN_EMP_001_03`.

The detectors flagged it: pattern `burst` (score 0.68), anomaly score 0.73, rank 53 of the top-K. LLM: remote_http.

| Scenario | Sender's prior txns | Investigator confidence | Reviewer rounds (verdict → requests) | Evidence rounds used (max 2) | Final status |
|---|---|---|---|---|---|
| 1. Full history | 22 | 0.85 | R1: reject | 0 | REJECTED_FALSE_POSITIVE |
| 2. Evidence for a legitimate payment added | 22 | 0.85 → 0.85 | R2: None | – | reviewed once (see verdict) |
| 3. Account history removed | 0 | 0.85 | R1: reject | 0 | REJECTED_FALSE_POSITIVE |

## Details

### 1. Full history

The paying account's weekly payroll history is visible to every tool.

- Claim: **The transaction SYN_0003688 is fraudulent as it involves multiple outgoing transfers from the same account to different recipients.**
- Evidence for: ['Recent transactions involving the same origin account (C_SYN_PAYROLL_ORIG_001) to various recipients (C_SYN_EMP_001_01-05) within a short period of time.', 'High amount transferred (27102.39 USD) which could be suspicious for financial activities.']
- Evidence against: ['No clear pattern or anomaly detected that would suggest fraud based on historical data.', 'Account history shows normal activity without any unusual patterns leading up to this transaction.']
- Reviewer round 1: **reject** (confidence None); The current transaction SYN_0003688 involves an unfamiliar recipient (C_SYN_EMP_001_03) who has only been active for a short period (5 out of 723 steps). The high volume of recent transactions (22 out of 22 previous transactions) suggests a

### 2. Evidence for a legitimate payment added

CHECK_PERIODIC_HISTORY added to the case; investigator confidence 0.85 → 0.85.

- Claim: **The transaction SYN_0003688 from account C_SYN_PAYROLL_ORIG_001 to C_SYN_EMP_001_03 is fraudulent.**
- Evidence for: ['The account C_SYN_PAYROLL_ORIG_001 has a pattern of sending multiple transactions within a short period, indicating potential fraud.', 'The amount transferred ($27,102.39) is significantly higher than typical amounts for this type of transaction.']
- Evidence against: ['There is no clear indication of any suspicious activity or patterns that would suggest fraud beyond the established periodic behavior.']
- Reviewer round 2: **None** (confidence 0.95); The current transaction SYN_0003688 from account C_SYN_PAYROLL_ORIG_001 to C_SYN_EMP_001_03 does not exhibit any suspicious activity or patterns that would suggest fraud beyond the established periodic behavior. The amount transferred ($27,

### 3. Account history removed

All earlier transactions of the paying account are hidden: cold start.

- Claim: **The transaction is fraudulent as it involves multiple transfers within a short period.**
- Evidence for: ['The pattern flag count for this account is 1, indicating one suspicious event.', 'The combined anomaly score of 0.73 indicates high suspicion.', 'The recent transfer amount of $27,102.39 suggests potential fraud.']
- Evidence against: ['No clear evidence against the transaction based on available data.']
- Reviewer round 1: **reject** (confidence None); The current transaction involves a burst-like behavior with a single large transfer ($27,102.39) within a short time frame (1 step), which aligns with the scenario where an unfamiliar recipient sends a significant amount of money without pr

Rules shown: the reviewer may ask for evidence at most twice (`max_evidence_rounds = 2`); a case still unresolved after that is ESCALATED to a human analyst, never silently approved or rejected. The reviewer's verdict is an opinion; only a confirmation can make it a label.
