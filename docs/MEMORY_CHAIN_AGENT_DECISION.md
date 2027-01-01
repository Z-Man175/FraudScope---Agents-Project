# Decision: verified memory and the blockchain layer are tools, not agents

**Decision (20 Dec 2026):** verified memory and the blockchain integrity layer stay deterministic
code. They do not get an LLM and do not make decisions of their own. The agents (investigator,
reviewer) *use* them: the investigator calls memory through the `FETCH_SIMILAR_FALSE_ALARMS`
evidence request and in Setup D, and the reviewer reads the returned memory hints.

## Why not agents

| Reason | What would go wrong with an LLM agent |
|---|---|
| **Integrity must be exact.** A hash either matches the chain or it doesn't. | An LLM can be wrong, or can be talked into returning a case anyway. Stored evidence text is untrusted input, so an agent reading it is open to prompt injection. Code cannot be persuaded. |
| **The write rule is a security boundary.** Only oracle-confirmed outcomes enter memory; reviewer opinions never do. | If an agent decided what to remember, the system's own guesses could become "ground truth". Wrong answers would then be reinforced (memory poisoning). |
| **There is nothing to judge.** Retrieval is a fixed, explainable score (0.45 relevance + 0.20 importance + 0.15 recency + 0.20 quality), tuned on validation. | An agent would replace a reproducible formula with an opaque choice and the same query could return different cases. |
| **The memory experiment needs a controlled variable.** Setup D vs D-without-memory only measures memory if memory itself behaves the same every time. | A random memory agent would mix its own variance into the result, so the ablation would no longer isolate memory. |
| **Cost and latency.** Anchoring adds ~31 ms per write on Hardhat, an on-read check ~76 ms per query. | An LLM call per write and per read adds seconds and tokens for no gain in detection. |
| **Auditability.** The chain is a receipt: same input, same commitment, provable later. | An agent's reasoning cannot be anchored or replayed exactly. |

## What looks agent-like but is not

- **Retry of pending writes** (`retry_pending`) and the **integrity sweep** (`integrity_check`) run on
  their own, but they are scheduled procedures with fixed rules, not goal-directed reasoning.
- **Quarantine** of tampered rows is automatic and rule-based, and every quarantine raises an
  `IntegrityAlert` for a human.

## Where the LLM does touch memory

Only on the agent side: the investigator and reviewer read the memory hints (case ID, outcome,
evidence, score reasons) and weigh them in their judgment. The reviewer's code half stays
memory-blind, so the memory ablation affects only the LLM half.

## When to revisit

If the team later wants natural-language search over past cases ("find cases like this one but
with a payroll pattern"), a small *query-writing* step could use the LLM to phrase the search.
The retrieval, the eligibility gate and the hash checks would still stay in code.
