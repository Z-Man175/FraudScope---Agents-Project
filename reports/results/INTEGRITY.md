# Blockchain integrity results (web3:localhost)

Storage: SQLite; semantic search: **sqlite-vec (vec0, cosine)**.

## Tamper detection

| Tampering | Cases tampered | Detected | Detection rate | False alarms on untouched rows |
|---|---|---|---|---|
| edit_evidence_amount | 20 | 20 | 100.0% | 0 |
| edit_evidence_text | 20 | 20 | 100.0% | 0 |
| flip_outcome | 20 | 20 | 100.0% | 0 |
| recompute_commitment | 20 | 20 | 100.0% | 0 |
| swap_records | 20 | 20 | 100.0% | 0 |
| delete_row | 20 | 20 | 100.0% | 0 |
| insert_unanchored | 20 | 20 | 100.0% | 0 |

## Write-path checks

| Check | Expected | Result |
|---|---|---|
| unauthorized verifier write | rejected | PASS (AccessControlUnauthorizedAccount) |
| unconfirmed case into memory | rejected | PASS (rejected) |
| chain attestation != CONFIRMED | rejected | PASS (UnconfirmedOutcome) |
| reviewer approval without confirmation | rejected | PASS (rejected) |
| duplicate version | rejected | PASS (rejected) |
| broken version link (v3 after v1) | rejected | PASS (rejected) |
| correction -> v2 linked to v1, v1 auditable | v1 superseded+verifiable, v2 eligible | PASS ([(1, 'superseded'), (2, 'eligible')], v1 verifies=True) |
| correction without reason | rejected | PASS (rejected) |

## Overhead (reported separately from detection quality)

| | Integrity off | Chain | Overhead |
|---|---|---|---|
| Write, ms/case | 2.41 | 33.03 | +30.62 |
| Read (retrieve top-5), ms/query | 5.63 | 81.81 | +76.17 |
| Full integrity sweep, ms | n/a | 2542.1 | |

A matching hash proves consistency with an anchored version, not that the evidence or the fraud conclusion was true. An altered record submitted before anchoring is not exposed by its hash.
