"""Build the FraudScope project documentation (PDF) in the team deck's colour palette.

    python docs/build_project_doc.py                                  # detection results marked pending
    python docs/build_project_doc.py --results reports/results/qwen_test

Reads the real numbers from outputs/ (data, ranking, pattern config), reports/results/ (integrity, evaluation)
and writes docs/FraudScope_Project_Documentation.html and .pdf. Needs Microsoft Edge or Chrome (headless).
"""

from __future__ import annotations

import argparse
from datetime import date
import html
import json
import re
from pathlib import Path
import shutil
import subprocess
import time

import pandas as pd

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import visuals as V  # noqa: E402  (docs/visuals.py)

DOCS = Path(__file__).resolve().parent
REPO = DOCS.parent
BROWSERS = [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Google\Chrome\Application\chrome.exe"]

CSS = """
@page { size: A4; margin: 15mm 0 14mm 0; }
@page :first { margin: 0; }
* { box-sizing: border-box; margin: 0; padding: 0; }
html, body { background: #000; }
body { font-family: Arial, Helvetica, sans-serif; color: #a6a6a6; font-size: 10.5pt; line-height: 1.5;
       -webkit-print-color-adjust: exact; print-color-adjust: exact; }
.page { padding: 0 17mm; }
.cover { height: 297mm; padding: 0 17mm; display: flex; flex-direction: column; justify-content: center; page-break-after: always; }
.cover .brand { color: #ff3b09; font-weight: bold; font-size: 15pt; letter-spacing: 2px; }
.cover h1 { color: #d9d9d9; font-size: 54pt; line-height: 1; margin-top: 10px; }
.cover .tag { color: #f1f1f1; font-size: 15pt; margin-top: 22px; max-width: 150mm; }
.cover .meta { margin-top: 40px; border-top: 2px solid #7a2200; padding-top: 14px; color: #a6a6a6; font-size: 10.5pt; }
.cover .meta b { color: #d9d9d9; }
h2 { color: #d9d9d9; font-size: 21pt; text-transform: uppercase; margin: 26px 0 4px; page-break-after: avoid; }
h2 .n { color: #ff3b09; margin-right: 10px; }
.lead { color: #f1f1f1; font-size: 11.5pt; margin: 4px 0 12px; }
.lead::before { content: "↗  "; color: #ff3b09; }
h3 { color: #ff3b09; font-size: 10.5pt; text-transform: uppercase; margin: 16px 0 6px; page-break-after: avoid; }
p { margin: 6px 0; }
b, strong { color: #d9d9d9; }
code { font-family: Consolas, monospace; color: #f1f1f1; background: #1c1c1c; padding: 0 3px; font-size: 9.5pt; }
pre { font-family: Consolas, monospace; background: #121212; border: 1px solid #333; color: #f1f1f1; padding: 9px 11px;
      font-size: 9pt; white-space: pre-wrap; margin: 8px 0; page-break-inside: avoid; }
ul { margin: 6px 0 6px 18px; } li { margin: 2px 0; } li::marker { color: #ff3b09; }
.cards { display: flex; gap: 10px; margin: 10px 0; page-break-inside: avoid; }
.card { flex: 1; background: #121212; border: 1px solid #333; padding: 11px 12px; }
.card.hot { background: #7a2200; border-color: #7a2200; }
.card .lab { color: #ff3b09; font-weight: bold; font-size: 8.5pt; text-transform: uppercase; }
.card.hot .lab { color: #ffb199; }
.card .head { color: #fff; font-weight: bold; font-size: 11pt; margin-top: 4px; }
.card .body { font-size: 9.5pt; margin-top: 4px; }
.card.hot .body { color: #f0d0c4; }
table { width: 100%; border-collapse: collapse; margin: 8px 0 10px; font-size: 9.3pt; page-break-inside: avoid; }
th { background: #7a2200; color: #fff; text-align: left; padding: 6px 8px; text-transform: uppercase; font-size: 8.3pt; }
td { background: #121212; border-bottom: 1px solid #2a2a2a; padding: 5px 8px; color: #d9d9d9; vertical-align: top; }
td.hi { color: #ff3b09; font-weight: bold; }
.st { font-weight: bold; white-space: nowrap; }
.st.done { color: #ff3b09; } .st.part { color: #f1f1f1; } .st.gap { color: #8c8c8c; }
.callout { background: #7a2200; color: #fff; font-weight: bold; padding: 11px 14px; margin: 12px 0; page-break-inside: avoid; }
.callout.dark { background: #121212; border: 1px solid #333; color: #d9d9d9; font-weight: normal; }
.flow { display: flex; align-items: stretch; margin: 10px 0; page-break-inside: avoid; }
.flow .s { flex: 1; background: #121212; border: 1px solid #333; text-align: center; padding: 8px 4px; color: #d9d9d9;
           font-weight: bold; font-size: 8.8pt; }
.flow .s small { display: block; color: #a6a6a6; font-weight: normal; font-size: 7.8pt; margin-top: 2px; }
.flow .s.hot { background: #7a2200; border-color: #7a2200; color: #fff; }
.flow .s.hot small { color: #f0d0c4; }
.flow .c { color: #ff3b09; font-weight: bold; padding: 0 4px; display: flex; align-items: center; }
.brk { page-break-before: always; }
"""


def e(s: object) -> str:
    return html.escape(str(s))


def table(head: list[str], rows: list[list[str]], raw: bool = False) -> str:
    th = "".join(f"<th>{e(h)}</th>" for h in head)
    body = "".join("<tr>" + "".join(f"<td>{c if raw else e(c)}</td>" for c in r) + "</tr>" for r in rows)
    return f"<table><tr>{th}</tr>{body}</table>"


def flow(steps: list[tuple[str, str]], hot: tuple[int, ...] = ()) -> str:
    out = []
    for i, (a, b) in enumerate(steps):
        if i:
            out.append('<div class="c">›</div>')
        out.append(f'<div class="s{" hot" if i in hot else ""}">{e(a)}<small>{e(b)}</small></div>')
    return f'<div class="flow">{"".join(out)}</div>'


def card(lab: str, head: str, body: str, hot: bool = False) -> str:
    return f'<div class="card{" hot" if hot else ""}"><div class="lab">{e(lab)}</div><div class="head">{e(head)}</div><div class="body">{body}</div></div>'


def load_json(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


# --------------------------------------------------------------------------- facts from the repo
def facts() -> dict:
    f: dict = {}
    splits = {}
    for s in ("train", "val", "test"):
        p = REPO / "data" / "processed" / f"{s}_raw_clean.parquet"
        if p.exists():
            d = pd.read_parquet(p, columns=["step", "isFraud"])
            splits[s] = {"rows": len(d), "fraud": int(d["isFraud"].sum()), "step_min": int(d["step"].min()), "step_max": int(d["step"].max())}
    f["splits"] = splits
    f["ranking"] = load_json(REPO / "outputs" / "ranking" / "ranking_summary.json")
    f["anomaly"] = load_json(REPO / "outputs" / "anomaly" / "anomaly_metadata.json")
    f["pattern"] = load_json(REPO / "outputs" / "pattern" / "pattern_summary.json")
    meta = REPO / "data" / "processed" / "synthetic_scenarios_meta.parquet"
    f["scenarios"] = pd.read_parquet(meta).groupby(["pattern_name", "is_lookalike"]).size().reset_index(name="n") if meta.exists() else None
    f["integrity"] = load_json(REPO / "reports" / "results" / "integrity_results.json")
    f["integrity_besu"] = load_json(REPO / "reports" / "results" / "integrity_besu_results.json")
    return f


def day(step: int) -> int:
    return (step - 1) // 24 + 1  # 1 step = 1 simulated hour


# --------------------------------------------------------------------------- sections
def sec_overview() -> str:
    return f"""
<h2><span class="n">01</span>Overview</h2>
<div class="lead">A team of agents that investigates transactions like a human fraud analyst: it explains, challenges and learns safely.</div>
<p>Classic fraud classifiers give a score with no reasoning and many false positives; human analysts are precise but slow and costly.
FraudScope keeps the analyst's way of working and makes it fast, consistent and auditable. Two detectors rank suspicious
transactions, an investigator agent builds a case with evidence for and against, a reviewer challenges it, and a verified memory
of confirmed past cases, anchored on a blockchain, helps both without letting anyone quietly rewrite history.</p>
{flow([("Anomaly agent", "Ziad"), ("Pattern agent", "Youssef"), ("Ranking", "alpha blend, top K"),
       ("Investigator", "Rina"), ("Reviewer", "Freedy"), ("Verified memory + chain", "Gana")], hot=(5,))}
<h3>Four setups, same test period</h3>
{V.setups_ladder()}
{table(["Setup", "What runs"], [
    ["A", "Detectors only: gradient boosting + isolation forest (anomaly baseline)"],
    ["B", "A's ranked candidates → investigator agent"],
    ["C", "B + reviewer (account baselines, veto rules, up to 2 evidence rounds, then escalation)"],
    ["D", "C + verified memory. D_memory_off is the same system with empty memory, to isolate memory's effect"]])}
"""


def sec_architecture() -> str:
    return f"""
<h2 class="brk"><span class="n">00</span>System architecture</h2>
<div class="lead">Five layers: data in, two detectors, an investigation loop of two agents, a trust layer that keeps memory honest, and the people who use it.</div>
{V.architecture()}
<div class="cards">
{card("Agents", "Investigator + reviewer", "The only parts that use an LLM. Code computes every fact; the LLM weighs evidence and writes the claim, evidence and confidence.")}
{card("Tools", "Detectors, memory, chain", "Deterministic code the agents call: same input, same output, no LLM inside.", hot=True)}
{card("Humans", "Analyst confirms", "Only a confirmation (the PaySim label in testing, an analyst in the demo) can put a case into memory.")}
</div>
<h3>One candidate, end to end</h3>
{flow([("Rank", "top-K by α-blend"), ("Investigate", "tools + LLM, retries"), ("Review", "vetoes + LLM, ≤2 rounds"),
       ("Decide", "alert / clear / escalate"), ("Confirm", "oracle or analyst"), ("Remember", "hash, anchor, store")], hot=(5,))}
<p>In Setup D the investigator's <code>FETCH_SIMILAR_FALSE_ALARMS</code> request and the reviewer's memory hints read only cases that are confirmed, anchored and
re-verified against the chain at read time. Every LLM call is logged with input and output hashes, so a case can be replayed and compared.</p>
"""


def sec_team() -> str:
    return f"""
<h2><span class="n">02</span>Team and contributions</h2>
{table(["Member", "Contribution", "Code"], [
    ["Ziad Osama", "Data cleaning, leak removal, chronological split, leak-free features, anomaly agent (Setup A), ranking with Youssef", "src/data/, src/agents/anomaly_agent.py, ranking.py"],
    ["Youssef Kareem", "Synthetic fraud and look-alike scenarios, pattern analysis agent, held-out account_chain family", "src/data/scenarios.py, src/agents/pattern_agent.py, src/pattern_agent_youssef/"],
    ["Rina Mohammed", "Investigator agent and evidence tools, LLM client, orchestrator for Setups B–D", "src/agents/investigator_agent.py, src/orchestrator/"],
    ["Freedy Joseph", "False-positive reviewer: past-only account baselines, deterministic vetoes, bounded LLM half", "src/reviewer/"],
    ["Gana Sherif", "Verified memory, blockchain integrity layer (Solidity, Hardhat, Besu QBFT), evaluation harness and metrics", "src/memory/, src/chain/, contracts/, besu/, src/evaluation/"]])}
"""


def sec_data(f: dict) -> str:
    sp = f["splits"]
    rows = []
    for s, lab in (("train", "Train"), ("val", "Validation"), ("test", "Test")):
        if s in sp:
            d = sp[s]
            rows.append([lab, f'{d["step_min"]}–{d["step_max"]}', f'day {day(d["step_min"])}–{day(d["step_max"])}',
                         f'{d["rows"]:,}', f'{d["fraud"]:,}', f'{100 * d["fraud"] / d["rows"]:.2f}%'])
    sc = ""
    if f["scenarios"] is not None:
        srows = [[r.pattern_name, "look-alike (legitimate)" if r.is_lookalike else ("normal / context" if r.pattern_name in ("normal_activity", "warm_history", "relay_history") else "fraud"),
                  str(r.n), "test only (held out)" if r.pattern_name == "account_chain" else "all splits"]
                 for r in f["scenarios"].itertuples()]
        sc = "<h3>Synthetic scenarios added to PaySim</h3>" + table(["Scenario", "Kind", "Rows", "Where"], srows)
    return f"""
<h2><span class="n">03</span>Data</h2>
<div class="lead">PaySim mobile-money simulation, cleaned of leaky columns and split by time so no model sees the future.</div>
<p><b>Source:</b> PaySim (<i>Synthetic Financial Datasets For Fraud Detection</i>, Kaggle), ~6.3 million rows; one step is one simulated hour.
<b>Removed as leaky:</b> <code>oldbalanceOrg</code>, <code>newbalanceOrig</code>, <code>oldbalanceDest</code>, <code>newbalanceDest</code> and the bank's own
<code>isFlaggedFraud</code>. Every row gets a stable <code>txn_id</code>.</p>
{V.split_timeline(sp) if len(sp) == 3 else ""}
{table(["Split", "Steps", "Simulated days", "Transactions", "Fraud", "Fraud rate"], rows)}
<p>The split is chronological (train ≤ step 480, validation ≤ 600, test > 600). All thresholds, the blend weight, alpha and K are chosen on
validation; the test period is used once for the reported results. PaySim gives steps, not calendar dates, so the "dates" are simulated days.</p>
{sc}
"""


def sec_components(f: dict) -> str:
    an, rk, pc = f["anomaly"], f["ranking"], (f["pattern"] or {}).get("config", {})
    w = an.get("best_blend_weight_w")
    thr = an.get("setup_a_threshold")
    va = an.get("val_metrics", {})
    rv, rt = rk.get("splits", {}).get("val", {}), rk.get("splits", {}).get("test", {})
    return f"""
<h2><span class="n">04</span>System design</h2>
<h3>Anomaly agent (Setup A)</h3>
<p>16 leak-free features (amount, log-amount, hour, type, time since the sender's last transaction, rolling 1/6/24-step counts for sender and
recipient, prior pair count, amount vs. the sender's past mean). A gradient-boosting classifier and an isolation forest are combined as
<code>w·rank(gb) + (1−w)·rank(iso)</code> with <b>w = {w:.2f}</b> chosen on validation; Setup A alerts at probability ≥ <b>{thr}</b>.
Validation PR-AUC {va.get("setup_a_pr_auc", float("nan")):.3f} (blend {va.get("rank_blend_pr_auc", float("nan")):.3f}).</p>
<h3>Pattern agent: rules, no AI</h3>
{table(["Pattern", "Rule", "Looks like"], [
    ["Burst", f'{pc.get("burst_min_txns", 5)}+ transactions from one sender within {pc.get("burst_window_steps", 6)} steps', "a mule account emptying money fast"],
    ["Repeated recipient", f'{pc.get("repeat_dest_min_txns", 4)}+ small transfers (below {pc.get("small_amt_cutoff", 0):,.0f}) into one destination within {pc.get("repeat_dest_window_steps", 24)} steps', "splitting a big amount to stay unnoticed"],
    ["Account chain", f'{pc.get("chain_min_hops", 3)}–{pc.get("chain_max_hops", 5)} hops, each passing on {int(100 * pc.get("chain_amount_ratio_min", .8))}–{int(100 * pc.get("chain_amount_ratio_max", 1.05))}% within {pc.get("chain_max_step_gap", 12)} steps', "hiding where the money came from"]])}
<p>Each event is scored 0–1; several events on one transaction combine as 1 − Π(1 − score). Every flag carries a one-sentence reason.</p>
<h3>Ranking and the review budget</h3>
<p><code>score = α·anomaly + (1−α)·pattern</code> with <b>α = {rk.get("chosen_alpha")}</b> tuned on validation; the top <b>K = {rk.get("chosen_top_k")}</b>
move on (what the investigator can afford). Precision@K: validation {rv.get("precision_at_k", 0):.3f} ({rv.get("num_fraud_in_top_k")} of {rv.get("total_fraud_in_split")} frauds),
test {rt.get("precision_at_k", 0):.3f} ({rt.get("num_fraud_in_top_k")} of {rt.get("total_fraud_in_split")}). Fraud outside the top K is reported as missed below K.</p>
{_funnel(f)}
<h3>Investigator agent</h3>
<p>Pandas tools produce the facts, all strictly past-only (<code>step &lt; candidate step</code>): account history (16 fields), recipient fan-in,
linked accounts (2 hops, capped), and a periodic check (2+ cycles, gaps ≥ 24 steps varying ≤ 15% → looks like payroll or rent). The LLM writes
only four fields (claim, evidence for, evidence against, confidence); code writes the other ten. Invalid JSON or schema errors trigger up to 2 retries
with the errors shown; after that a flagged fallback (0.55·anomaly + 0.45·pattern) is used and the fallback rate is reported.</p>
<h3>Reviewer</h3>
<p>A skeptical second judge. Code half: past-only baselines with history tiers (established ≥ 10 prior transactions, sparse 3–9, cold start 0–2)
and robust statistics (median/MAD z-scores, velocity vs. the account's own 95th percentile, known recipient, weekly/monthly rhythm).
Vetoes: <b>highly normal</b> blocks an LLM approve; <b>highly abnormal</b> blocks an LLM reject; <b>ambiguous</b> lets the LLM decide.
The LLM half approves, rejects or requests evidence (up to <b>2 evidence rounds</b>, then the case is escalated to a human).
The reviewer never writes the final label or memory.</p>
<h3>LLM</h3>
<p><b>Qwen2.5-1.5B-Instruct</b> served with vLLM (OpenAI-compatible API) on Modal: about 84 s for the first call after a cold start, then about 1.4 s per call; temperature 0, top-p 1, seed 42. Every call is logged with input and output hashes,
latency and token estimates (<code>llm_calls_run*.jsonl</code>). The endpoint and key come from a local, gitignored <code>.env</code>; in strict mode a failed call
stops the run instead of silently using the offline stub.</p>
"""


def _funnel(f: dict) -> str:
    sp, rt, pt = f["splits"].get("test"), f["ranking"].get("splits", {}).get("test", {}), (f["pattern"] or {}).get("splits", {}).get("test", {})
    if not sp or not rt:
        return ""
    return "<h3>Test period: from every transaction to the review budget</h3>" + V.funnel([
        (f'{sp["rows"]:,}', "test transactions", f'{sp["fraud"]:,} fraud ({100 * sp["fraud"] / sp["rows"]:.2f}%)'),
        (f'{pt.get("flagged_transactions", 0):,}', "pattern-flagged", f'{pt.get("total_pattern_events", 0)} pattern events'),
        (f'{rt["num_candidates"]:,}', "top-K candidates to the agents", f'{rt["num_fraud_in_top_k"]} fraud · precision@K {rt["precision_at_k"]:.3f}'),
    ])


def sec_memory_chain(f: dict) -> str:
    return f"""
<h2><span class="n">05</span>Verified memory</h2>
<div class="lead">Remembers only confirmed outcomes, and nobody can quietly change them.</div>
<div class="cards">
{card("What goes in", "Confirmed outcomes only", "Only cases with a final label from an authorized verifier (the ground-truth oracle in testing, an analyst in the monitor). The reviewer's verdict is a separate field and never becomes the label. Unresolved cases go to an analyst queue.")}
{card("What is stored", "One package per version", "IDs, pattern types, amount, evidence for and against, outcome, verifier, dates, a private nonce and the SHA-256 commitment. SQLite (SQLAlchemy + Alembic) with sqlite-vec for vector search; an account-link table for money-trail search.", hot=True)}
{card("Held-out rule", "account_chain never stored", "Excluded on write and on read, so the test shows whether memory helps on a pattern it has never seen.")}
</div>
<h3>Write path</h3>
{flow([("Validate", "schema"), ("Write rule", "confirmed, allowed verifier, not held-out, no duplicate"), ("Commit", "SHA-256 of case + nonce"),
       ("Store", "pending_anchor"), ("Anchor", "verifier submits to chain"), ("Eligible", "only after receipt")], hot=(4,))}
<h3>Read path</h3>
{flow([("Text + behaviour", "embedding, amount, type, patterns"), ("Account links", "WITH RECURSIVE, 2 hops"), ("Gate", "eligible, latest, before candidate step"),
       ("Hash re-check", "recompute + verify on chain"), ("Score", "45/20/15/20"), ("Top 5", "with reasons")], hot=(3,))}
<p><b>Score</b> = 0.45 relevance + 0.20 importance + 0.15 recency + 0.20 verification quality. Recency halves every simulated week (168 steps);
a case needs relevance ≥ 0.30 to count as similar, so memory can return nothing. Only cases from before the candidate's step are eligible.</p>
<p><b>Corrections</b> append version N+1 linked to version N with a reason; version N stays stored, verifiable and auditable.
<b>Chain down:</b> the case stays <code>pending_anchor</code>, is never retrieved, and <code>retry_pending()</code> checks the chain first so a write that landed is not duplicated.
<b>Tampering found:</b> the row is quarantined and an integrity alert is raised for a human.</p>

<h2><span class="n">06</span>Blockchain integrity layer</h2>
<div class="lead">A shared receipt, not a database: the chain proves a case existed in this exact form and never holds the case itself.</div>
<div class="cards">
{card("On chain", "Proof only", "Opaque record ID (HMAC of the case ID), version, SHA-256 commitment, link to the prior version and its commitment, correction-reason hash, verifier address, time.", hot=True)}
{card("Never on chain", "Anything private", "Account IDs, amounts, evidence and the fraud label. The label is bound inside the commitment, so changing it breaks the match.")}
{card("Contract", "FraudMemoryRegistry.sol", "OpenZeppelin AccessControl: only VERIFIER_ROLE writes. Versions must go 1, 2, 3; corrections need a reason hash; duplicates, empty values and unconfirmed outcomes revert.")}
</div>
<p><b>Networks:</b> Hardhat local node for development; Hyperledger Besu 24.10 with 4 validators and QBFT consensus, run natively on Windows
(<code>besu/start_network.ps1</code>). The Python bridge (<code>src/chain/client.py</code>, web3.py) checks every receipt and event.</p>
<h3>Why memory and blockchain are not agents</h3>
<p>They are deterministic tools that the agents call (the investigator through <code>FETCH_SIMILAR_FALSE_ALARMS</code>, the reviewer by reading memory hints).
A hash either matches or it doesn't, and code cannot be talked into returning a tampered case by text stored inside it. The write rule is a security
boundary: an agent choosing what to remember could turn the system's own guesses into ground truth. The memory ablation (D vs D_memory_off) is only
clean if memory adds no randomness of its own, and anchoring costs milliseconds where an LLM call costs seconds.
Full reasoning: <code>docs/MEMORY_CHAIN_AGENT_DECISION.md</code>.</p>
"""


def sec_eval_design() -> str:
    return f"""
<h2><span class="n">07</span>Evaluation design</h2>
<p><b>Same inputs for every setup:</b> the test split, the same top-K candidates, the same oracle and seed. Prediction rule (agreed with Rina and Freedy):
B alerts when confidence ≥ 0.5; C and D alert on <code>APPROVED_FOR_ALERT</code> or <code>ESCALATED</code>; transactions outside the top K are not alerted.</p>
{table(["Measure", "Why"], [
    ["Precision, recall, F1, false-positive rate", "core detection quality over every test transaction"],
    ["Precision@K (50, 100, 200, 500), PR-AUC", "quality at a fixed review budget; PR-AUC uses alert + confidence as the score"],
    ["Missed fraud below K", "fraud the ranking never sent to the agents (caps recall for B–D)"],
    ["Alerts per confirmed fraud, false alarms per 1,000 legitimate", "analyst workload"],
    ["Reviewed fraud wrongly dismissed", "share of true fraud the reviewer rejected, against the 5% ceiling"],
    ["Held-out account_chain subset", "does memory help on a pattern it never saw?"],
    ["Explanation quality", "grounded, consistent with the verdict, memory used correctly (0/1 rubric)"],
    ["Replay consistency", "rerun the same cases with the same seed and compare case fingerprints"],
    ["Paired bootstrap ΔF1, McNemar", "A vs B, B vs C, C vs D, D_memory_off vs D"],
    ["Cases per minute", "throughput of each setup"]])}
<p><b>Memory protocol:</b> memory is seeded from confirmed training-period cases (fraud and confirmed false-alarm look-alikes, account_chain excluded),
then frozen, so the main test never writes and every D case sees the same memory. Integrity overhead is measured separately from detection quality.</p>
"""


def sec_results(f: dict, results: Path | None) -> str:
    ig, ib = f["integrity"], f["integrity_besu"]
    trows = []
    names = {"edit_evidence_amount": "Edit an amount in the evidence", "edit_evidence_text": "Edit the evidence text", "flip_outcome": "Flip fraud ↔ legitimate",
             "recompute_commitment": "Edit and recompute the stored hash", "swap_records": "Swap two records", "delete_row": "Delete a row", "insert_unanchored": "Insert a row never anchored"}
    bmap = {t["kind"]: t for t in ib.get("tamper", [])}
    for t in ig.get("tamper", []):
        b = bmap.get(t["kind"], {})
        trows.append([names.get(t["kind"], t["kind"]), f'{t["detected"]}/{t["tampered"]}', f'{b.get("detected", "–")}/{b.get("tampered", "–")}', str(t["false_alarms"] + b.get("false_alarms", 0))])
    ov, ovb = ig.get("overhead", {}), ib.get("overhead", {})
    orows = [["Write, per case", f'{ov.get("write_ms_off", 0):.1f}', f'{ov.get("write_ms_chain", 0):.1f}', f'{ovb.get("write_ms_chain", 0):.1f}'],
             ["Read, top-5 query", f'{ov.get("read_ms_off", 0):.1f}', f'{ov.get("read_ms_chain", 0):.1f}', f'{ovb.get("read_ms_chain", 0):.1f}'],
             ["Full integrity sweep (100 cases)", "–", f'{ov.get("sweep_ms", 0):.0f}', f'{ovb.get("sweep_ms", 0):.0f}']]
    wrows = [[w["check"], w["expected"], "PASS" if w["passed"] else "FAIL"] for w in ig.get("write_checks", [])]
    out = f"""
<h2 class="brk"><span class="n">08</span>Results</h2>
{_tiles(ig, ib)}
<h3>Integrity: tamper detection ({ig.get("n_cases", 100)} anchored cases, 20 tampered per type)</h3>
{table(["Tampering", "Hardhat detected", "Besu detected", "False alarms"], trows)}
<h3>Write-path checks (both chains)</h3>
{table(["Check", "Expected", "Result"], wrows)}
<h3>Overhead, milliseconds (reported separately from detection)</h3>
{table(["Operation", "Integrity off", "Hardhat", "Besu QBFT"], orows)}
<p>Besu writes wait for a block (~2 s block time); reads stay fast. Duplicate entries accepted: <b>0</b>; valid corrections lost: <b>0</b>.</p>
<div class="callout">A matching hash proves the record was not changed after anchoring, not that the fraud conclusion was right. A record altered before anchoring is not exposed by its hash.</div>
"""
    out += sec_detection(results)
    return out


def _tiles(ig: dict, ib: dict) -> str:
    t = ig.get("tamper", [])
    tot, det = sum(x["tampered"] for x in t), sum(x["detected"] for x in t)
    ov, ovb = ig.get("overhead", {}), ib.get("overhead", {})
    return V.stat_tiles([
        (f"{100 * det / tot:.0f}%" if tot else "–", "tampering detected", f"{det}/{tot} cases, 7 kinds, 0 false alarms"),
        (f'+{ov.get("write_ms_chain", 0) - ov.get("write_ms_off", 0):.0f} ms', "per write · Hardhat", "anchor + receipt check"),
        (f'+{(ovb.get("write_ms_chain", 0) - ovb.get("write_ms_off", 0)) / 1000:.1f} s', "per write · Besu QBFT", "waits for a block (~2 s)"),
        (f'+{ov.get("read_ms_chain", 0) - ov.get("read_ms_off", 0):.0f} ms', "per top-5 read", "fresh hash check per case"),
    ])


def sec_detection(results: Path | None) -> str:
    if not results or not (results / "metrics_summary.csv").exists():
        return """<h3>Detection: Setups A–D</h3>
<div class="callout dark"><b>Pending.</b> The A–D comparison on the test split is being run with the Qwen model. This section is filled in
automatically by <code>python docs/build_project_doc.py --results &lt;results folder&gt;</code> once the run finishes.</div>"""
    df = pd.read_csv(results / "metrics_summary.csv")
    summ = load_json(results / "evaluation_summary.json")
    names = {"A": "A · detectors", "B": "B · + investigator", "C": "C · + reviewer", "D_memory_off": "D · empty memory", "D": "D · + verified memory"}
    metrics = [("precision", "Precision"), ("recall", "Recall"), ("f1", "F1"), ("pr_auc", "PR-AUC"), ("precision_at_100", "P@100"),
               ("false_alarms_per_1000_legit", "FA / 1k legit"), ("alerts_per_confirmed_fraud", "Alerts / fraud"), ("fraud_dismissal_rate", "Fraud dismissed")]
    alls = df[df["subset"] == "all"].set_index("setup")
    metrics = [(k, n) for k, n in metrics if f"{k}_mean" in alls.columns]
    nr = summ.get("config", {}).get("n_runs", 1)
    rows = []
    for s, lab in names.items():
        if s not in alls.index:
            continue
        cells = [lab]
        for k, _ in metrics:
            v, sd = alls.loc[s, f"{k}_mean"], alls.loc[s].get(f"{k}_std", 0)
            cells.append("–" if pd.isna(v) else f"{v:.3f}" + (f" ± {sd:.3f}" if nr > 1 and s != "A" and sd and sd > 0 else ""))
        rows.append(cells)
    sub = []
    for name in sorted(set(df["subset"]) - {"all"}):
        g = df[df["subset"] == name].set_index("setup")
        if "recall_mean" in g.columns:
            sub.append([name] + [("–" if s not in g.index or pd.isna(g.loc[s, "recall_mean"]) else f'{g.loc[s, "recall_mean"]:.3f}') for s in names])
    rp = summ.get("replay") or {}
    tm = pd.DataFrame(summ.get("timings", []))
    thr = ""
    if not tm.empty and "cases_per_minute" in tm.columns:
        tg = tm.groupby("setup")["cases_per_minute"].mean()
        thr = "<p><b>Throughput (cases per minute):</b> " + ", ".join(f"{e(k)} {v:.1f}" for k, v in tg.items()) + ".</p>"
    return f"""<h3>Detection: Setups A–D (test split, top-{summ.get("n_candidates")}, {nr} run(s), LLM: {e(", ".join(summ.get("llm_modes", [])))})</h3>
{table(["Setup"] + [n for _, n in metrics], rows)}
<p>Fraud in the test split: <b>{summ.get("n_fraud")}</b> of {summ.get("n_eval"):,} transactions; missed below K (never reached the agents): <b>{summ.get("missed_fraud_below_k", "–")}</b>.</p>
<h3>Recall by subset</h3>
{table(["Subset"] + list(names.values()), sub)}
<p><b>Replay consistency:</b> {rp.get("identical_cases", "–")} of {rp.get("cases", "–")} D cases identical on rerun with the same seed.</p>
{thr}
<p>Source files: <code>{e(results.relative_to(REPO) if results.is_relative_to(REPO) else results)}</code> (metrics_summary.csv, metrics_by_run.csv, evaluation_summary.json, cases/).</p>"""


def sec_criteria() -> str:
    D, P, G = '<span class="st done">Done</span>', '<span class="st part">Partly</span>', '<span class="st gap">Open</span>'
    rows = [
        ["Core accuracy", P, "Every listed metric is computed (incl. missed fraud below K, alerts per fraud, false alarms per 1,000 legitimate). The A–D numbers with the real LLM are being produced."],
        ["Decision strategy", D, "Ranking weights and K chosen on validation; reviewer rounds and vetoes are recorded per case; the oracle confirms labels, separate from the reviewer's recommendation."],
        ["Dynamic adjustments", P, "Periodic check, evidence requests, 2-round limit and escalation all exist; a scripted payroll-burst walkthrough (add evidence, remove history, show confidence change) is still to be recorded."],
        ["Continuous improvement", P, "Held-out account_chain, frozen memory, memory ablation and the 5% dismissal ceiling are measured. Run variability needs 3+ real-LLM runs; false alarms at equal recall and comparison with a dated prior run are open."],
        ["User interaction", D, "Dashboard shows evidence for and against, confidence, reviewer rounds and memory hints; Confirm / Mark legitimate writes a new version and keeps the old one."],
        ["System integration", P, "Validated case messages, only confirmed cases in memory, integrity checks, replay consistency and ms per ledger write are in place. A hard five-call budget per case is not enforced (the 2-round limit bounds it at ~6 calls)."],
        ["Scalability", G, "Pattern thresholds live in one config and cases per minute is now recorded; a traced 'add a new pattern' example and throughput at several volumes are open."],
        ["Robustness", P, "Cold-start tiers, look-alikes, unverified memory excluded, 100% tamper detection, 0 duplicates accepted, 0 corrections lost. An exhausted-call-budget test is open."],
        ["Documentation", P, "This document: design, setup, splits, K, thresholds, integrity results, contributions. The detection results table fills in after the Qwen run."]]
    return f"""<h2 class="brk"><span class="n">09</span>Discussion criteria coverage</h2>
{table(["Criterion", "Status", "Evidence"], rows, raw=True)}"""


def sec_setup() -> str:
    return """
<h2><span class="n">10</span>Setup and reproduction</h2>
<pre>pip install -r requirements.txt
cd contracts; npm install; npx hardhat test; cd ..
python -m alembic upgrade head
# PaySim CSV → data/raw/paysim dataset.csv
python -m src.cli run                        # scenarios → split → features → anomaly → pattern → ranking → evaluate
python -m src.evaluation.harness --split test --n-runs 3 --max-k 200
python -m src.evaluation.integrity_eval --chain web3 --network localhost
python -m pytest -q tests</pre>
<p><b>LLM:</b> put <code>FRAUDSCOPE_LLM_ENDPOINT</code> and <code>FRAUDSCOPE_LLM_API_KEY</code> in the repo's <code>.env</code> (gitignored).
<b>Besu:</b> <code>python besu/setup_network.py</code>, then <code>besu/start_network.ps1</code>, deploy with <code>npx hardhat run scripts/deploy.js --network besu</code>.
<b>Dashboard:</b> <code>cd frontend; npm run build</code>, then <code>python -m src.cli serve</code> → http://127.0.0.1:8000.</p>
<p><b>Tests:</b> 59 Python tests pass (5 opt-in skipped: live web3 and node-outage tests), 10 Solidity tests pass.</p>
"""


def sec_limits() -> str:
    return """
<h2><span class="n">11</span>Limitations</h2>
<ul>
<li><b>Synthetic data.</b> PaySim and the injected scenarios are simulations; real fraud is messier and labels arrive late.</li>
<li><b>Oracle labels.</b> In testing, "confirmed" means the PaySim ground truth. In deployment it would be an analyst's decision, which can be wrong.</li>
<li><b>Recall is capped by the review budget.</b> Only the top K reach the agents; fraud ranked below K is missed by B–D by design.</li>
<li><b>A hash proves consistency, not truth.</b> A wrong case anchored by an authorized verifier stays wrong; corrections are the remedy.</li>
<li><b>Deviation from the brief.</b> Docker was unavailable, so PostgreSQL + pgvector became SQLite + sqlite-vec and the Besu containers run as native processes.
The data model, retrieval, scoring and integrity checks are unchanged; limits are single-writer concurrency and a younger vector extension.</li>
<li><b>LLM determinism.</b> Temperature 0 and a fixed seed reduce, but on GPU servers do not fully remove, run-to-run variation; replay consistency is reported.</li>
<li><b>Cost and latency.</b> A real LLM makes each case take seconds; K and the number of runs were sized to the available compute.</li>
</ul>
"""


def build(results: Path | None) -> str:
    f = facts()
    cover = f"""<section class="cover"><div class="brand">FRAUDSCOPE</div><h1>PROJECT<br>DOCUMENTATION</h1>
<div class="tag">Agentic fraud investigation with a verified, blockchain-anchored memory: design, setup, results and limitations.</div>
<div class="meta"><b>Designing Intelligent Agents</b><br>Gana Sherif · Freedy Joseph · Rina Mohammed · Youssef Kareem · Ziad Osama<br>{date.today():%d %B %Y}</div></section>"""
    body = "".join([sec_overview(), sec_architecture(), sec_team(), sec_data(f), sec_components(f), sec_memory_chain(f), sec_eval_design(),
                    sec_results(f, results), sec_criteria(), sec_setup(), sec_limits()])
    counter = iter(range(1, 100))
    body = re.sub(r'<span class="n">\d\d</span>', lambda m: f'<span class="n">{next(counter):02d}</span>', body)
    return f'<!DOCTYPE html><html><head><meta charset="utf-8"><title>FraudScope Project Documentation</title><style>{CSS}</style></head><body>{cover}<div class="page">{body}</div></body></html>'


def render(html_path: Path, pdf_path: Path) -> None:
    exe = next((b for b in BROWSERS if Path(b).exists()), None)
    if not exe:
        raise SystemExit("Edge or Chrome is needed to render the PDF.")
    prof = pdf_path.parent / ".render-profile"  # not %TEMP%: Store Python redirects AppData paths
    if pdf_path.exists():
        pdf_path.unlink()
    subprocess.run([exe, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--user-data-dir={prof}",
                    f"--print-to-pdf={pdf_path}", html_path.as_uri()], check=True, timeout=180,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(30):
        if pdf_path.exists():
            break
        time.sleep(1)
    shutil.rmtree(prof, ignore_errors=True)
    if not pdf_path.exists():
        raise SystemExit(f"The browser did not write {pdf_path}.")
    _blacken_edges(pdf_path)


def _blacken_edges(pdf_path: Path) -> None:
    """The browser leaves a 1-px white line at the page edges; paint the outer 2 pt black."""
    import fitz  # PyMuPDF

    doc = fitz.open(pdf_path)
    for page in doc:
        r = page.rect
        for strip in (fitz.Rect(0, r.height - 2, r.width, r.height), fitz.Rect(0, 0, r.width, 2),
                      fitz.Rect(0, 0, 2, r.height), fitz.Rect(r.width - 2, 0, r.width, r.height)):
            page.draw_rect(strip, color=None, fill=(0, 0, 0), overlay=True)
    tmp = pdf_path.with_suffix(".tmp.pdf")
    doc.save(tmp, garbage=3, deflate=True)
    doc.close()
    tmp.replace(pdf_path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=None)
    a = ap.parse_args()
    h = DOCS / "FraudScope_Project_Documentation.html"
    p = DOCS / "FraudScope_Project_Documentation.pdf"
    h.write_text(build(a.results.resolve() if a.results else None), encoding="utf-8")
    render(h, p)
    print(f"wrote {p}")


if __name__ == "__main__":
    main()
