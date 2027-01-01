"""Two presenter PDFs in the deck's palette:

    docs/FraudScope_Study_Guide.pdf   what to know and say, section by section, with likely questions
    docs/FraudScope_Demo_Runbook.pdf  exactly what to run and click, in order, with fallbacks

    python docs/build_study_guides.py
"""
from __future__ import annotations

from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "slides"))
from build_project_doc import CSS, _blacken_edges  # noqa: E402
from build_jana_slides import render_pdf  # noqa: E402

EXTRA = """
.qa { background:#121212; border-left:3px solid #ff3b09; padding:8px 12px; margin:8px 0; page-break-inside:avoid; }
.qa .q { color:#fff; font-weight:bold; } .qa .a { margin-top:3px; }
.say { background:#7a2200; color:#fff; padding:9px 13px; margin:9px 0; page-break-inside:avoid; }
.say::before { content:"SAY:  "; color:#ffb199; font-weight:bold; }
.step { display:flex; gap:12px; margin:10px 0; page-break-inside:avoid; }
.step .num { color:#ff3b09; font-size:20pt; font-weight:bold; min-width:34px; line-height:1; }
.step .txt { flex:1; }
.warn { background:#121212; border:1px solid #ff3b09; color:#f1f1f1; padding:8px 12px; margin:8px 0; page-break-inside:avoid; }
.warn::before { content:"WATCH OUT:  "; color:#ff3b09; font-weight:bold; }
"""


def doc(title: str, sub: str, body: str) -> str:
    return f"""<!doctype html><html><head><meta charset="utf-8"><style>{CSS}{EXTRA}</style></head><body>
<div class="cover"><div class="brand">FRAUDSCOPE</div><h1>{title}</h1><div class="tag">{sub}</div>
<div class="meta"><b>Designing Intelligent Agents</b> · Ziad Osama · Youssef Kareem · Rina Mohammed · Freedy Joseph · Gana Sherif</div></div>
<div class="page">{body}</div></body></html>"""


def qa(q: str, a: str) -> str:
    return f'<div class="qa"><div class="q">Q: {q}</div><div class="a">{a}</div></div>'


def say(t: str) -> str:
    return f'<div class="say">{t}</div>'


def table(head, rows):
    h = "".join(f"<th>{x}</th>" for x in head)
    r = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows)
    return f"<table><tr>{h}</tr>{r}</table>"


def flow(steps):
    parts = []
    for i, (a, b) in enumerate(steps):
        if i:
            parts.append('<div class="c">›</div>')
        parts.append(f'<div class="s">{a}<small>{b}</small></div>')
    return f'<div class="flow">{"".join(parts)}</div>'


# =============================================================================================== STUDY GUIDE
STUDY = f"""
<h2><span class="n">0</span>How to use this</h2>
<p class="lead">Read sections 1–9 once, then learn the orange <b>SAY</b> boxes and the questions in section 10. Every number here is
in the repo; the file is named so you can open it if someone pushes.</p>
<div class="callout">The three-sentence pitch: FraudScope finds fraud in mobile-money transactions by ranking millions of transactions with
a classifier and pattern detectors, then sends only the top few to an investigator agent and an independent reviewer agent. Confirmed
outcomes go into a verified memory whose records are anchored on a blockchain, so the system can learn from past cases and prove that
what it learned was never altered.</div>
<p><b>Rules for the discussion.</b> Never claim more than the numbers show. When you don't know: "We didn't measure that; here is what
we did measure." When challenged on a design choice: name the alternative, then the reason you rejected it. Admitting a limitation
up front ("the 1.5B model is too small to be a reliable reviewer, so ...") earns more marks than being caught.</p>

<h2><span class="n">1</span>The problem and the data</h2>
<p><b>PaySim</b>: a simulated mobile-money dataset (6,362,620 transactions, 743 hourly <code>step</code>s ≈ 31 days). Columns: step, type
(CASH_IN, CASH_OUT, DEBIT, PAYMENT, TRANSFER), amount, nameOrig (sender), nameDest (receiver), balances, isFraud, isFlaggedFraud.
Fraud is ~0.13%: very imbalanced, so accuracy is meaningless; we use precision, recall, F1, PR-AUC and Precision@K.</p>
<p>PaySim fraud has one shape: a TRANSFER that empties an account, then a CASH_OUT of the same money. That is too easy and too
narrow, so Youssef added <b>synthetic scenarios</b> (3,771 rows): bursts, repeated small transfers to one recipient, multi-hop account
chains, and legitimate <b>look-alikes</b> (payroll, merchant batches) that resemble fraud but aren't. <code>account_chain</code> is
<b>held out</b>: test only, never in memory, to test generalisation.</p>
<h3>Data preparation (Ziad)</h3>
<ul>
<li><b>Time split, not random</b>: train steps 1–480 (6,041,923 rows, 5,370 fraud), validation 481–600 (220,177 rows, 1,286 fraud),
test 601–743 (104,291 rows, 1,641 fraud). A random split would let the model see the future of an account: leakage.</li>
<li><b>Dropped</b>: the balance columns and <code>isFlaggedFraud</code>. In PaySim the balances practically reveal the label
(fraud empties the account) and a bank would not have a clean post-transaction balance at scoring time. isFlaggedFraud is the
simulator's own rule.</li>
<li><b>Leak-free rolling features</b> (24 columns): per sender, receiver and pair, computed only from <i>earlier</i> transactions
(previous amount mean, counts, time since last, ratio to the account's own history...). Each transaction gets a <code>txn_id</code>.</li>
</ul>
{say("We split by time and only ever let a transaction see its own past, because a fraud system in production never sees the future. That is why our numbers are lower than the 99% you see in PaySim notebooks: those leak the balances.")}

<h2><span class="n">2</span>The architecture</h2>
{flow([("DATA", "PaySim + scenarios, time split"), ("DETECT", "anomaly + patterns"), ("RANK", "top-K per period"), ("INVESTIGATE", "investigator agent"), ("REVIEW", "reviewer agent"), ("TRUST", "verified memory + chain"), ("USE", "analyst dashboard")])}
<p><b>Detect wide, investigate narrow.</b> Cheap models score every transaction; the expensive LLM agents only see the top-K. That is
the decision strategy: cost goes where the risk is.</p>
{table(["Setup", "What it is", "Why it exists"], [
 ["A", "Gradient boosting classifier alone (threshold 0.98)", "Baseline: what a normal ML model does"],
 ["B", "Ranking + investigator agent, no reviewer", "Effect of the investigator"],
 ["C", "B + independent reviewer", "Isolates the reviewer (C vs B)"],
 ["D", "C + verified memory (chain-checked)", "Isolates memory (D vs D-memory-off)"],
])}

<h2><span class="n">3</span>Detection: anomaly agent (Ziad)</h2>
<ul>
<li><b>Isolation forest</b> (unsupervised, finds unusual transactions) + <b>gradient boosting</b> (supervised, trained on train labels).</li>
<li>Blended on ranks: <code>score = w·rank(GB) + (1−w)·rank(IF)</code>, <b>w = 0.95</b>, chosen on validation. Validation PR-AUC
<b>0.523</b>. Setup A alerts when GB probability ≥ <b>0.98</b> (chosen on validation).</li>
<li>Why rank-blend: the two scores are on different scales; ranks make them comparable and robust.</li>
</ul>

<h2><span class="n">4</span>Detection: pattern agent (Youssef)</h2>
<p>Deterministic detectors over windows of transactions (fraud is often a <i>sequence</i>, which a per-transaction model can't see):</p>
{table(["Pattern", "Rule (all parameters fixed on train/validation)"], [
 ["burst", "≥ 5 transactions from one sender within 6 steps"],
 ["repeated_recipient", "≥ 4 small transfers (< 75,054.47, the train median) to the same recipient within 24 steps"],
 ["account_chain", "3–5 hops A→B→C→D, each forwarding 80–105% of what it received, within 12 steps (held out)"],
])}
<p>Each event has a score; a transaction in several events gets the probabilistic OR of their scores, so more signals raise it but never
above 1.</p>

<h2><span class="n">5</span>Ranking (Ziad + Youssef)</h2>
<p><code>ranking = α·anomaly + (1−α)·pattern</code>, <b>α = 0.7</b>, <b>K = 500</b> per split (chosen on validation).
Precision@500: validation 0.822 (411/1286), <b>test 0.962 (481/1641)</b>. So 96% of what reaches the agents is fraud; the agents'
job is mostly to explain, to clear look-alikes and to catch the patterns.</p>
{say("The ranking decides who gets investigated; the agents decide what to say about it and whether to alert. Fraud below K is counted as missed, and we report that number instead of hiding it.")}

<h2><span class="n">6</span>The investigator agent (Rina)</h2>
<p>An LLM agent with <b>tools</b>. For each candidate it calls, strictly on data <i>before</i> the transaction's step:</p>
<ul>
<li><code>query_account_history</code>: sender's past (counts, amounts mean/std/max, recipients, periodicity).</li>
<li><code>query_recipient_history</code>: who pays this receiver (fan-in).</li>
<li><code>query_linked_accounts</code>: 2-hop money graph around the sender (chains, mules).</li>
<li>Setup D: <b>memory</b> retrieval of similar verified past cases.</li>
</ul>
<p>It returns a <b>validated JSON case</b>: claim, evidence for, evidence against, confidence, tool summaries. Invalid JSON → 2 retries
with the errors → deterministic fallback (flagged in the case). Follow-up <b>evidence requests</b> from the reviewer:
CHECK_PERIODIC_HISTORY, QUERY_RECIPIENT_FAN_IN, TRACE_DOWNSTREAM_HOPS, FETCH_SIMILAR_FALSE_ALARMS.</p>
<p><b>LLM:</b> Qwen2.5-1.5B-Instruct served with vLLM on Modal (OpenAI-compatible API, temperature 0, fixed seed). Cold start ~84 s,
then ~1.5 s per call. Every call is logged (prompt hash, output hash, model, latency) for replay.</p>

<h2><span class="n">7</span>The reviewer agent (Freedy)</h2>
<p>An independent second opinion whose job is to <b>try to disprove</b> the investigator. Two halves:</p>
<ul>
<li><b>Code half</b> (deterministic, memory-blind): history tier (established ≥ 10 txns, sparse 3–9, cold start 0–2), amount
percentile vs the account, robust z-score, velocity 1h/24h, known recipient, periodic recurrence (weekly/monthly), peer percentile for
cold-start accounts. Produces a normality band.</li>
<li><b>LLM half</b>: reads the case + code metrics (+ memory hints in D) and returns approve / reject / request_more_evidence.</li>
<li><b>Hard veto</b>: the code half can override the LLM when the numbers clearly contradict it.</li>
</ul>
<p>Outcomes: <b>APPROVED_FOR_ALERT</b>, <b>REJECTED_FALSE_POSITIVE</b>, or after at most <b>2 evidence rounds</b> still unsure →
<b>ESCALATED</b> to a human. The reviewer's verdict is an <i>opinion</i>; only a confirmation becomes a label.</p>
<div class="warn">In the live dashboard the reviewer runs on its deterministic rules, not on Qwen. We found the 1.5B model
mixes up the verdict labels: it answered "reject" (false alarm) while writing that the transaction looked like fraud, and cleared
14 known frauds out of 40 cases. Say this proactively (Q&A section): it shows you tested it and made a safe engineering decision.</div>

<h2 class="brk"><span class="n">8</span>Verified memory (Gana) — know this cold</h2>
<p class="lead">Memory lets the agents use past <b>confirmed</b> cases. The danger of memory is poisoning: if the system stores its own
guesses, it reinforces its own mistakes. So the design is about what may enter, and proving it wasn't changed.</p>
<h3>Write rule (what may enter)</h3>
<ul>
<li>Only cases with a <b>confirmed outcome</b> (fraud / legitimate) from an <b>authorized verifier</b> (the ground-truth oracle in
evaluation, an analyst in the dashboard). Reviewer approval alone is <b>rejected</b>; unresolved cases go to an analyst queue.</li>
<li>The suspicion (reviewer verdict) and the outcome are <b>separate fields</b>, never mixed.</li>
<li>Held-out pattern (<code>account_chain</code>) and held-out transactions are excluded on write <i>and</i> on read.</li>
<li>Duplicates rejected; a <b>correction</b> appends version N+1 linked to N with a reason; version N stays stored and verifiable
(audit trail). Analyst "Confirm fraud" then "Mark legitimate" = v1 then v2.</li>
<li>Memory is <b>frozen</b> during the test: seeded from training-period cases, so no test information leaks in.</li>
</ul>
<h3>What a record is</h3>
<p>A <code>CaseEpisode</code>: accounts, links, amount, type, patterns, claim, evidence for/against, tools used, decisions, reviewer verdict,
final outcome, verifier, versions. Stored in <b>SQLite</b> (SQLAlchemy + Alembic migrations) with <b>sqlite-vec</b> for vector search.</p>
<h3>Retrieval (read)</h3>
<p>Hybrid score, top 5, minimum relevance 0.30, only cases <b>before</b> the current step:</p>
<pre>score = 0.45·relevance + 0.20·importance + 0.15·recency + 0.20·quality      recency half-life = 168 steps (1 week)
relevance = embedding similarity + shared accounts/links (multi-hop) + same pattern + amount closeness</pre>
<p>Every hit says <b>why</b> it was returned (score reasons). Before any row is returned it is <b>verified against the chain</b>; a
tampered or unanchored row is never returned.</p>
{say("Memory only learns from confirmed outcomes, never from the agents' own opinions, so it can't poison itself. And every record is checked against its on-chain fingerprint before an agent ever sees it.")}

<h2><span class="n">9</span>Blockchain integrity layer (Gana) — know this cold</h2>
<p><b>What goes on chain:</b> not the case. Only a <b>commitment</b> (SHA-256 of the canonical serialization of the record + a
nonce), the version, the prior version's commitment, a reason commitment, the verifier and an attestation (CONFIRMED). The record ID
on chain is an <b>opaque HMAC(case_id)</b> with an organisation key. So no personal or transaction data is on the chain, but any change
to the stored record changes its hash.</p>
<p><b>Contract:</b> <code>FraudMemoryRegistry</code> (Solidity, OpenZeppelin AccessControl). Only accounts with <code>VERIFIER_ROLE</code> can
write; it rejects non-confirmed attestations, duplicate versions and broken version links (v3 after v1). Entries are append-only.</p>
<p><b>Networks:</b> Hardhat (development) and <b>Hyperledger Besu 24.10 with QBFT consensus, 4 validators</b> (a permissioned chain,
the realistic choice for a bank consortium: known participants, no gas market, immediate finality).</p>
<h3>Integrity check</h3>
<p>Recompute every stored record's commitment and compare with the chain. Mismatch → <b>quarantined</b> + IntegrityAlert; anchored on
chain but missing in storage → reported as deleted; in storage but not on chain → missing. If the chain is down, new writes are
<b>pending</b> (stored but not retrievable) and retried later: memory fails closed.</p>
{table(["Result (reports/results/INTEGRITY*.md)", "Hardhat", "Besu QBFT"], [
 ["7 tamper kinds × 20 cases (edit evidence/amount/outcome, recompute hash, swap, delete, forge insert)", "140/140 detected, 0 false alarms", "140/140, 0 false alarms"],
 ["8 write checks (unauthorized writer, unconfirmed, reviewer-only approval, duplicate, broken link, correction, no-reason correction, chain down → pending)", "all pass", "all pass"],
 ["Write latency (no chain → with chain)", "2.4 → 33 ms", "2.4 → ~2,000 ms (block time)"],
 ["Read latency (with verification)", "5.6 → 82 ms", "5.8 → 26 ms"],
])}
<p>Extra robustness (<code>python -m src.evaluation.robustness --memory-only</code>): 200 duplicates → <b>0 accepted</b>; 70 corrections →
<b>0 lost, 0 broken trails</b>; 20 pending + 10 tampered over 80 queries → <b>0 unverified returned</b>; retrieval 6–13 ms from 100
to 2,000 cases.</p>
<h3>Why memory and chain are tools, not agents</h3>
<ul><li>Integrity must be exact; an LLM can be wrong or prompt-injected by stored evidence text.</li>
<li>The write rule is a security boundary; an agent deciding what to remember = memory poisoning.</li>
<li>The memory ablation (D vs D-memory-off) needs memory to behave identically every time.</li>
<li>Cost: an LLM call per read/write adds seconds for nothing. (docs/MEMORY_CHAIN_AGENT_DECISION.md)</li></ul>
{say("The blockchain doesn't store our data, it stores fingerprints. It's a tamper-evident receipt: if anyone edits a memory record, even the hash in our own database, the chain disagrees and the record is quarantined. We tested seven kinds of tampering, 140 cases, all detected, zero false alarms, on Hardhat and on a 4-validator Besu network.")}

<h2 class="brk"><span class="n">10</span>Hard questions and answers</h2>
{qa("Why a blockchain? A signed database / append-only log would do.", "A log we control can be rewritten by us; the point is that a <i>separate</i> party (consortium validators) holds the receipts. On a permissioned QBFT chain no single organisation, including us, can silently rewrite history. Honest limit: for one organisation alone, a signed hash chain would give most of the benefit; the chain pays off when several banks share verified fraud memory.")}
{qa("Why not public Ethereum?", "Cost, latency, privacy and regulation. Besu QBFT: known validators, no gas market, finality in one block, and only hashes on chain anyway.")}
{qa("~2 seconds per write on Besu is slow.", "Writes happen only when an analyst confirms a case, not per transaction, and they are off the detection path. Detection and the ledger are measured separately. Reads are 26 ms.")}
{qa("What if the hash in the database AND the record are changed together?", "That is the 'recompute' tamper kind: the attacker recomputes the hash in storage, but the chain still holds the original commitment, so it is detected (20/20).")}
{qa("What stops the system learning its own mistakes?", "The write rule: only authorized-verifier confirmations enter. Reviewer approval alone is rejected (write check passes). Memory is frozen during the test.")}
{qa("Isn't memory leakage? You store fraud labels.", "Memory is seeded only from the training period and retrieval has a strict time cutoff (only cases before the current step). The held-out pattern is excluded on write and read.")}
{qa("Why are your recall numbers for the agents low?", "Only the top-K are investigated; everything below K is counted as missed and reported as 'missed fraud below K'. That is a budget choice; the ranking alone has Precision@500 = 0.962 on test.")}
{qa("Why use an LLM at all?", "For the explanation and the judgment on mixed evidence: why this was flagged, evidence for and against, what is still unknown. The numbers come from deterministic tools; the LLM never invents data, and every claim is checked for grounding.")}
{qa("Your reviewer doesn't use the LLM in the demo. Isn't that cheating?", "It's a finding. With Qwen2.5-1.5B the reviewer confused 'reject' with 'approve' and cleared known fraud. A safety-critical second opinion must be reliable, so we run its deterministic rules; the design takes any stronger model through the same interface (FRAUDSCOPE_REVIEWER_MODE=llm).")}
{qa("How do you know the agents don't see the future?", "Every tool filters to step &lt; the transaction's step; the pipeline strips isFraud before the agents run; tests check this.")}
{qa("How would you add a new fraud pattern?", "One detector function with the existing event format. We traced a new fan_in detector end to end with no change to any other file (reports/results/extension_trace/EXTENSION_TRACE.md).")}
{qa("What would you do with more time?", "A larger model for the reviewer, the full 3-seed A–D evaluation on Qwen, and running memory across several organisations on the Besu network.")}

<h2><span class="n">11</span>Who says what</h2>
{table(["Person", "Owns", "Be ready to explain"], [
 ["Ziad", "data split, features, anomaly, ranking", "time split, leakage, w = 0.95, α = 0.7, K, PR-AUC 0.523, P@500 0.962"],
 ["Youssef", "scenarios, pattern agent", "the 3 detectors, look-alikes, held-out chain, fan_in trace"],
 ["Rina", "investigator, LLM client, orchestrator", "tools, JSON schema + retries, evidence requests, Qwen setup, A–D setups"],
 ["Freedy", "reviewer", "code half, tiers, veto, 2-round limit, escalation, why rules in the demo"],
 ["Gana", "memory, chain, evaluation", "write rule, retrieval score, commitments, tamper results, Besu, tools-not-agents"],
])}
"""

# =============================================================================================== RUNBOOK
RUN = f"""
<h2><span class="n">0</span>Before you present (15 min before)</h2>
<div class="warn">Run nothing else that uses the LLM during the demo (no evaluation, no other replays). Four jobs sharing Qwen made
every case take 20+ seconds today.</div>
<div class="step"><div class="num">1</div><div class="txt"><b>Close any old server</b> (the terminal running <code>src.cli serve</code>: Ctrl+C).
Then in PowerShell, in the repo folder:<pre>cd C:\\Users\\Lenovo\\Documents\\GitHub\\FraudScope
python -m src.cli serve</pre>Wait for the line <code>LLM endpoint ready: Qwen/Qwen2.5-1.5B-Instruct</code> (up to ~90 s: Modal cold start).
If it says "not reachable", the demo still works on the offline stub; say so.</div></div>
<div class="step"><div class="num">2</div><div class="txt">Open <b>http://127.0.0.1:8000</b> and press <b>Ctrl+F5</b> once (loads the latest page).</div></div>
<div class="step"><div class="num">3</div><div class="txt">On <b>Monitoring</b>, stop any replay that is still running (open it → <b>Stop</b>).</div></div>
<div class="step"><div class="num">4</div><div class="txt"><b>Rehearsal run</b>: do section 1 once now, so you know the timings, and keep that run
open in a tab as your backup if the live one is slow.</div></div>
<div class="step"><div class="num">5</div><div class="txt">Optional, for the blockchain part: a second PowerShell window with
<pre>cd C:\\Users\\Lenovo\\Documents\\GitHub\\FraudScope\\contracts
npx hardhat test</pre>ready to run (10 passing tests, ~10 s).</div></div>

<h2><span class="n">1</span>The live demo (≈ 8 minutes)</h2>
<div class="step"><div class="num">1</div><div class="txt"><b>Monitoring</b> home. Say: "This is what an analyst at a bank would use. You upload transactions;
we check them hour by hour."</div></div>
<div class="step"><div class="num">2</div><div class="txt"><b>Upload data</b> → drop <code>docs\\demo\\paysim_demo_100.csv</code> (100 transactions,
12 hours, 6 known fraud rows). Show that the columns were mapped automatically. Keep <b>3 cases per hour</b>. Click start.
Say: "Balances and the bank's own flag are dropped, rows are put in time order: no leakage."</div></div>
<div class="step"><div class="num">3</div><div class="txt">The <b>live view</b> fills in hour by hour: transactions checked, sent to the agents,
alerts, cleared, known fraud caught. Say: "Each hour is one batch. The anomaly and pattern scores rank every transaction; only the
top 3 go to the investigator and the reviewer. That's how we keep LLM cost proportional to risk."</div></div>
<div class="step"><div class="num">4</div><div class="txt">Open a <b>fraud alert</b> (Latest flags). Walk through: what was flagged, confidence,
<b>evidence for / against</b>, the reviewer's round(s), memory hints. Say: "The investigator makes the case; the reviewer tries to
break it. If it's still unclear after two rounds, it goes to a human."</div></div>
<div class="step"><div class="num">5</div><div class="txt">Click <b>Confirm fraud</b>. Then <b>Mark legitimate</b> on the same case. Say: "Only an
analyst's confirmation enters memory. Changing my mind creates version 2; version 1 stays for the audit trail, both anchored."</div></div>
<div class="step"><div class="num">6</div><div class="txt">Open a <b>cleared</b> record and explain why it was cleared (history, known recipient,
periodic payment...). This is the "explain why a flagged transaction was cleared" criterion.</div></div>
<div class="step"><div class="num">7</div><div class="txt"><b>Data entry</b>: click "a known fraud" (fills a real transaction) → submit → verdict
with the score breakdown. Then "a normal transfer". Fast way to answer "what does it say about X?".</div></div>
<div class="step"><div class="num">8</div><div class="txt"><b>Trust → Verified memory</b>: the stored cases, outcome, versions. <b>Chain
integrity</b>: the tamper results (140/140, 0 false alarms, Hardhat and Besu) and the overhead table.</div></div>
<div class="step"><div class="num">9</div><div class="txt"><b>Research</b> pages if asked: Candidates (the top-K ranking; any row can be
investigated live), Patterns (the detected events), Pipeline (stages and owners).</div></div>

<h2><span class="n">2</span>Live proof commands (if someone challenges a number)</h2>
<p>Each takes about a minute or less, uses no LLM, and prints the result:</p>
{table(["Claim", "Run in PowerShell (repo folder)", "Expect"], [
 ["Tampering is detected", "<code>python -m src.evaluation.integrity_eval --n-cases 20</code>", "every kind: detected 4/4, false_alarms=0; all write checks PASS"],
 ["No duplicates / no lost corrections / no unverified reads", "<code>python -m src.evaluation.robustness --memory-only --out-dir reports\\results\\robustness</code>", "0, 0, 0; 140/140; ROBUSTNESS.md"],
 ["Contract rules", "<code>cd contracts; npx hardhat test</code>", "10 passing"],
 ["Everything else", "<code>python -m pytest -q tests</code>", "58 passed, 5 skipped (~1 min)"],
 ["Data split", "<code>python -m src.cli status</code>", "stages done, with owners"],
])}

<h2><span class="n">3</span>If something goes wrong</h2>
{table(["Symptom", "What it means", "Do this"], [
 ["\"Checking hour 1\" for a long time", "The agents are investigating the first hour (Qwen ~1.5 s per call, more if busy)", "Talk through the architecture slide; it moves within a minute. Or switch to the rehearsal tab."],
 ["Every case 'cleared', no alerts", "The server was started without the reviewer rules mode", "Restart with <code>python -m src.cli serve</code> (it sets rules mode by itself)"],
 ["\"LLM endpoint not reachable\"", "Modal is down / key missing", "Carry on: cases fall back to the deterministic stub and say so on the case"],
 ["Page looks old (says 'Not started' while running)", "Browser cache", "Ctrl+F5"],
 ["Replay of full PaySim is slow to start", "It prepares features for 6.36M rows first (~1.5 min)", "Use the 100-row file for the live demo"],
 ["Chain integrity check says the chain is not running", "Expected without Hardhat/Besu running", "Show the stored Hardhat/Besu reports on the same page"],
])}

<h2><span class="n">4</span>Order of the talk (≈ 20 min)</h2>
{table(["Min", "Who", "What"], [
 ["0–2", "Gana", "Problem, pitch, architecture (deck)"],
 ["2–5", "Ziad", "Data, time split, leakage, anomaly + ranking numbers"],
 ["5–7", "Youssef", "Patterns, look-alikes, held-out chain, new-pattern trace"],
 ["7–10", "Rina", "Investigator: tools, schema, retries, Qwen"],
 ["10–12", "Freedy", "Reviewer: code half, veto, 2 rounds, escalation, why rules in the demo"],
 ["12–15", "Gana", "Memory + blockchain + tamper results"],
 ["15–20", "Gana drives, all", "Live demo (section 1)"],
])}
<div class="callout">Close with the limitation before they ask: "Our biggest limit is the 1.5B model: good enough to write the case,
not reliable enough to be the second opinion. The architecture lets us drop in a stronger model without changing anything else."</div>
"""


def build(name: str, title: str, sub: str, body: str) -> Path:
    html_p = HERE / f"{name}.html"
    pdf_p = HERE / f"{name}.pdf"
    html_p.write_text(doc(title, sub, body), encoding="utf-8")
    render_pdf(html_p, pdf_p)
    _blacken_edges(pdf_p)
    html_p.unlink()
    return pdf_p


if __name__ == "__main__":
    print(build("FraudScope_Study_Guide", "STUDY GUIDE", "Everything to know and say: data, each agent, memory and blockchain, and the hard questions.", STUDY))
    print(build("FraudScope_Demo_Runbook", "DEMO RUNBOOK", "Exactly what to run and click, in order, with what to say and what to do if something breaks.", RUN))
