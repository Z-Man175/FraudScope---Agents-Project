"""The whole FraudScope presentation, condensed to 15 slides in the team deck's style.

    python docs/slides/build_summary_deck.py                                   # results slide shows the plan
    python docs/slides/build_summary_deck.py --results reports/results/qwen_test

Writes docs/slides/FraudScope_Summary_Deck.html and .pdf (1440 x 810 pt pages, like the Canva deck).
Numbers come from outputs/ and reports/results/, so a rebuild after a new run updates them.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import build_jana_slides as J  # noqa: E402
import visuals as V  # noqa: E402

REPO = HERE.parents[1]
e, card, flow, head = J.e, J.card, J.flow, J.head

EXTRA_CSS = """
.cover { display: flex; flex-direction: column; justify-content: center; padding: 0 110px; }
.cover .brand { color: #ff3b09; font-weight: bold; font-size: 22px; letter-spacing: 6px; }
.cover .big { color: #d9d9d9; font-weight: bold; font-size: 150px; line-height: .95; margin-top: 10px; }
.cover .big span { color: #ff3b09; }
.cover .tag { color: #f1f1f1; font-size: 26px; margin-top: 30px; max-width: 900px; line-height: 1.35; }
.cover .names { margin-top: 56px; border-top: 3px solid #7a2200; padding-top: 18px; color: #a6a6a6; font-size: 19px; letter-spacing: 1px; }
.cover .names b { color: #d9d9d9; }
.compact h1 { font-size: 44px; }
.compact .sub { margin-top: 16px; font-size: 20px; }
.compact .row { margin-top: 22px; gap: 22px; }
.compact .card { padding: 16px 18px; }
.compact .card .head { font-size: 18.5px; margin-top: 8px; }
.compact .card .body { font-size: 14.5px; margin-top: 8px; }
.vis { margin-top: 22px; }
.roomy .row { margin-top: 36px; gap: 26px; }
.roomy .card { min-height: 220px; padding: 24px 26px; }
.roomy .card .head { font-size: 22px; margin-top: 12px; }
.roomy .card .body { font-size: 17.5px; margin-top: 12px; line-height: 1.45; }
.roomy .sub { margin-top: 22px; font-size: 22px; }
.roomy .tiles { margin-top: 34px; }
.roomy .tile { padding: 24px 24px; }
.roomy .tile .v { font-size: 56px; }
.roomy .mini td, .roomy .mini th { font-size: 16px; padding: 11px 14px; }
.mini td, .mini th { font-size: 14px; padding: 7px 12px; }
.tiles { display: flex; gap: 18px; margin-top: 22px; }
.tile { flex: 1; background: #121212; border: 1.5px solid #333; padding: 18px 20px; }
.tile.hot { background: #7a2200; border-color: #7a2200; }
.tile .v { color: #ff3b09; font-weight: bold; font-size: 44px; line-height: 1; }
.tile.hot .v { color: #fff; }
.tile .l { color: #d9d9d9; font-weight: bold; font-size: 15px; margin-top: 8px; text-transform: uppercase; }
.tile.hot .l { color: #fff; }
.tile .n { color: #a6a6a6; font-size: 13.5px; margin-top: 5px; }
.tile.hot .n { color: #f0d0c4; }
"""


def tiles(items: list[tuple[str, str, str]], hot: int = 0) -> str:
    return '<div class="tiles">' + "".join(
        f'<div class="tile{" hot" if i == hot else ""}"><div class="v">{e(v)}</div><div class="l">{e(l)}</div><div class="n">{e(n)}</div></div>'
        for i, (v, l, n) in enumerate(items)) + "</div>"


def slide(inner: str, cls: str = "") -> str:
    return f'<section class="slide {cls}">{inner}</section>'


def load(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def facts() -> dict:
    f = {"splits": {}}
    for s in ("train", "val", "test"):
        p = REPO / "data" / "processed" / f"{s}_raw_clean.parquet"
        if p.exists():
            d = pd.read_parquet(p, columns=["step", "isFraud"])
            f["splits"][s] = {"rows": len(d), "fraud": int(d["isFraud"].sum()), "step_min": int(d["step"].min()), "step_max": int(d["step"].max())}
    f["ranking"] = load(REPO / "outputs" / "ranking" / "ranking_summary.json")
    f["anomaly"] = load(REPO / "outputs" / "anomaly" / "anomaly_metadata.json")
    f["pattern"] = load(REPO / "outputs" / "pattern" / "pattern_summary.json")
    f["integ"] = J._norm_integrity(load(REPO / "reports" / "results" / "integrity_results.json"))
    f["integ_besu"] = J._norm_integrity(load(REPO / "reports" / "results" / "integrity_besu_results.json"))
    return f


# --------------------------------------------------------------------------- the 15 slides
def s01_cover() -> str:
    return slide("""<div class="brand">DESIGNING INTELLIGENT AGENTS</div>
<div class="big">FRAUD<span>SCOPE</span></div>
<div class="tag">A team of agents that investigates transactions like a human fraud analyst: it explains, challenges and learns safely.</div>
<div class="names"><b>GANA SHERIF</b> · FREEDY JOSEPH · RINA MOHAMMED · YOUSSEF KAREEM · ZIAD OSAMA</div>""", "cover")


def s02_problem() -> str:
    return slide(f"""{head("The problem and our answer", "Fast, explained, auditable", "Keep the analyst's way of working, but make it fast, consistent and auditable")}
<div class="row">
{card("Classic classifiers", "Fast but blind", "Only a score, no reasoning. Too many false positives, and analysts waste time correcting them.")}
{card("Human analysts", "Precise but slow", "Correct and explainable, but slow and costly. They cannot review every flag.")}
{card("FraudScope", "Agents that work like an analyst", "A case with evidence for and against, a reviewer with a rule-based veto, a memory of confirmed cases only, and hashes anchored on a blockchain.", hot=True)}
</div>
<div class="bar">Two detectors find candidates · an investigator builds the case · a reviewer challenges it · verified memory helps both · the chain keeps memory honest</div>""", "compact roomy")


def s03_architecture() -> str:
    return slide(f"""<div class="kicker">System overview</div><h1 style="font-size:42px">System architecture</h1>
<div style="width:1000px;margin:14px auto 0">{V.architecture("deck")}</div>""", "compact")


def s04_data(f: dict) -> str:
    sp = f["splits"]
    tl = V.split_timeline(sp, "dk") if len(sp) == 3 else ""
    return slide(f"""{head("Data preparation · Ziad", "PaySim, without leaks", "A simulation built for fraud research, cleaned and split by time so no model sees the future")}
<div class="vis">{tl}</div>
<div class="row">
{card("Leaky columns removed", "Balances give the answer away", "oldbalanceOrg, newbalanceOrig, oldbalanceDest, newbalanceDest and the bank's own flag are dropped.")}
{card("Chronological split", "Settings chosen on validation", "Blend weight, alpha, K and thresholds are tuned on validation; the test period is used once.", hot=True)}
{card("Synthetic scenarios · Youssef", "Fraud and look-alikes", "Bursts, structuring and account chains, plus payroll, rent and business forwarding that look suspicious but are legitimate.")}
</div>""", "compact roomy")


def s05_detectors(f: dict) -> str:
    an, pc = f["anomaly"], (f["pattern"] or {}).get("config", {})
    return slide(f"""{head("Detection · Ziad and Youssef", "Two detectors", "One scores each transaction alone; the other watches the crowd")}
<div class="row">
{card("Anomaly agent · Ziad", "Supervised + unsupervised", f"Gradient boosting and an isolation forest over 16 leak-free features, blended as w·rank(gb) + (1−w)·rank(iso) with w = {an.get('best_blend_weight_w', 0.95):.2f}. "
      f"Validation PR-AUC {an.get('val_metrics', {}).get('setup_a_pr_auc', 0):.2f}. Setup A alone is the baseline.", hot=True)}
{card("Pattern agent · Youssef", "Rule-based, no AI", "Fixed rules, no randomness: the same data always gives the same flags, each with a one-sentence reason. Several events combine as 1 − Π(1 − score).")}
</div>
<div class="row">
{card("Burst", f"{pc.get('burst_min_txns', 5)}+ from one sender in {pc.get('burst_window_steps', 6)} steps", "Like a mule account emptying money fast.")}
{card("Repeated recipient", f"{pc.get('repeat_dest_min_txns', 4)}+ small transfers to one account in {pc.get('repeat_dest_window_steps', 24)} steps", "Like splitting a big amount to stay unnoticed.")}
{card("Account chain", f"{pc.get('chain_min_hops', 3)}–{pc.get('chain_max_hops', 5)} hops passing on 80–105% in {pc.get('chain_max_step_gap', 12)} steps", "Like hiding where the money came from. Held out: test period only.")}
</div>""", "compact roomy")


def s06_ranking(f: dict) -> str:
    rk = f["ranking"]
    sp, rt = f["splits"].get("test", {}), rk.get("splits", {}).get("test", {})
    pt = (f["pattern"] or {}).get("splits", {}).get("test", {})
    fun = V.funnel([(f'{sp.get("rows", 0):,}', "test transactions", f'{sp.get("fraud", 0):,} fraud'),
                    (f'{pt.get("flagged_transactions", 0):,}', "pattern-flagged", f'{pt.get("total_pattern_events", 0)} events'),
                    (f'{rt.get("num_candidates", 0):,}', "candidates to the agents", f'{rt.get("num_fraud_in_top_k", 0)} fraud · precision@K {rt.get("precision_at_k", 0):.3f}')], "dr") if sp and rt else ""
    return slide(f"""{head("Ranking · Ziad and Youssef", "One ranked list", "score = α · anomaly + (1 − α) · pattern, then the top K go to the agents")}
<div class="vis" style="width:1150px;margin:22px auto 0">{fun}</div>
<div class="row">
{card("Tuned on validation", f"α = {rk.get('chosen_alpha')}, K = {rk.get('chosen_top_k')}", "K is the review budget: how many cases the investigator can afford. Fraud ranked below K is reported as missed.")}
{card("The held-out test", "account_chain: test period only", "Memory never sees chain fraud before the test, so we can check whether it helps on a pattern it has never met.", hot=True)}
{card("A flag means look", "Not fraud", "The pattern agent ignores account history on purpose. The reviewer uses it to clear payroll and rent.")}
</div>""", "compact roomy")


def s07_investigator() -> str:
    return slide(f"""{head("Investigator agent · Rina", "Code finds facts, the LLM weighs them", "investigate_candidate() takes one flagged transaction and returns one validated case")}
{flow([("Input", "candidate row + past-only history"), ("Tools", "account, recipient, linked accounts, periodic check"), ("LLM", "reads summaries and scores"),
       ("Validate", "schema check, up to 2 retries"), ("Case", "InvestigationCase, 14 fields")], hot={2})}
<div class="row">
{card("Pandas tools", "Facts and math", "Counting, averages, unique senders and recipients, money trail (2 hops, capped), repeating schedule. Exact, free, and the past-only rule (step &lt; t) is enforced here.")}
{card("The LLM writes 4 fields", "claim · evidence for · evidence against · confidence", "Its opinion and nothing else. It does no counting and fetches no data.", hot=True)}
{card("Code writes the other 10", "IDs, scores, tool summaries, versions, seed", "So the LLM cannot change the transaction, the IDs or the evidence. Fewer ways to fail validation.")}
</div>""", "compact")


def s08_evidence() -> str:
    return slide(f"""{head("Investigator agent · Rina", "Evidence rounds and retries", "LLM output is untrusted: it is validated, retried, and bounded")}
<div class="flowlab">When the answer is invalid</div>
{flow([("Attempt 1", "first try"), ("Retry 1", "exact errors added to the prompt"), ("Retry 2", "errors added again"), ("Fallback", "0.55 × anomaly + 0.45 × pattern, flagged")], hot={3})}
<div class="flowlab">When the reviewer asks for more</div>
{flow([("Reviewer asks", "request type + payload"), ("Fetch", "allowed tool, past data only"), ("Merge", "new results added, nothing overwritten"), ("Re-run", "review_round + 1, new case")], hot={1})}
<div class="row">
{card("The 4 allowed requests", "Nothing else can be fetched", "CHECK_PERIODIC_HISTORY · QUERY_RECIPIENT_FAN_IN · TRACE_DOWNSTREAM_HOPS · FETCH_SIMILAR_FALSE_ALARMS (needs verified memory).")}
{card("Periodic check", "Looks like payroll or rent?", "2+ cycles, gaps of 24+ steps that vary by at most 15% → evidence against fraud.")}
</div>""", "compact")


def s09_reviewer() -> str:
    rows = [("HIGHLY_NORMAL", "Established + normal amount and pace + known or periodic", "Blocks LLM approve → reject"),
            ("HIGHLY_ABNORMAL", "Extreme z-score or ratio, or high burst + new recipient", "Blocks LLM reject → evidence or approve"),
            ("AMBIGUOUS", "Sparse, cold-start or mixed signals", "No veto: the LLM decides")]
    t = "".join(f"<tr><td><b style='color:#fff'>{a}</b></td><td>{e(b)}</td><td class='ok'>{e(c)}</td></tr>" for a, b, c in rows)
    return slide(f"""{head("False-positive reviewer · Freedy", "Is it unusual for this account?", "A skeptical second judge that clears routines like payroll and rent")}
<div class="row">
{card("Code half", "Past-only baselines", "Full history + 30-day window, step &lt; t. Median/MAD robust z-scores, velocity vs. the account's own 95th percentile, known recipient, weekly or monthly rhythm.")}
{card("History tiers", "Safe with thin history", "Established: full baselines and routine vetoes. Sparse (3–9 txns): low confidence, no auto-reject. Cold start (0–2): peer percentiles only.")}
{card("Firewall", "Opinion, never truth", "The reviewer outputs approve, reject or a request for evidence. It never writes the final label or memory.", hot=True)}
</div>
<div style="margin-top:20px"><table class="mini"><tr><th>Normality band</th><th>Code-half condition</th><th>Python veto</th></tr>{t}</table></div>""", "compact roomy")


def s10_llm() -> str:
    return slide(f"""{head("LLM client · Rina", "A real model, connected", "Qwen2.5-1.5B-Instruct served with vLLM on Modal, behind one audited client")}
{tiles([("84 s", "first call", "cold start: the server wakes up"), ("1.4 s", "per call, warm", "measured on the live endpoint"),
        ("temp 0", "seed 42 · top-p 1", "same prompt, same answer where the server honours it"), ("100%", "calls logged", "input/output hashes, latency, tokens")], hot=0)}
<div class="row">
{card("One client", "LLMClient.generate()", "OpenAI-compatible chat call; the endpoint and key come from a gitignored .env. Retries with back-off on network errors.")}
{card("Strict mode", "No silent fallback", "During evaluation a failed call stops the run instead of quietly using the offline stub, so results are never mixed.", hot=True)}
{card("Honest limits", "Small model, GPU noise", "A 1.5B model is fast and cheap but weaker at judgment. GPU servers are not perfectly deterministic, so replay consistency is measured.")}
</div>""", "compact roomy")


def s11_memory() -> str:
    return slide(f"""{head("Verified memory · Gana", "Remembers only what was confirmed", "Nothing is used before it is anchored, and nothing is returned without a fresh hash check")}
<div class="flowlab">Write</div>
{flow([("Validate", "schema"), ("Write rule", "confirmed · allowed verifier · not held-out"), ("Commit", "SHA-256 of case + nonce"), ("Store", "pending"), ("Anchor", "verifier submits"), ("Eligible", "after the receipt")], hot={4})}
<div class="flowlab">Read</div>
{flow([("Text + behaviour", "embedding, amount, type, patterns"), ("Account links", "money trail, 2 hops"), ("Gate", "before the candidate's step"), ("Hash re-check", "verify on chain"), ("Score", "45/20/15/20"), ("Top 5", "with reasons")], hot={3})}
<div class="row">
{card("What goes in", "Confirmed outcomes only", "The reviewer's opinion is never stored as truth. Unclear cases go to an analyst queue; account_chain is excluded on write and read.")}
{card("Corrections", "Version 2 links to version 1", "The old version stays stored and verifiable. If the chain is down, a case stays pending and is never retrieved.", hot=True)}
</div>""", "compact")


def s12_chain() -> str:
    return slide(f"""{head("Blockchain layer · Gana", "A shared receipt, not a database", "The chain proves a case existed in this exact form. It never holds the case itself")}
<div class="row" style="margin-top:34px">
{card("On chain", "Proof only", "Opaque record ID (HMAC of the case ID), version, SHA-256 commitment, link to the prior version, verifier address, time.", hot=True)}
{card("Never on chain", "Anything private", "Account IDs, amounts, evidence and the fraud label. The label is bound inside the hash, so changing it breaks the match.")}
{card("FraudMemoryRegistry.sol", "Rules enforced by the contract", "Only VERIFIER_ROLE writes. Versions go 1, 2, 3 with no gaps. Corrections need a reason hash. Duplicates and unconfirmed outcomes revert.")}
</div>
<div class="bar dark"><b>NETWORKS</b> &nbsp; Hardhat local node for development &nbsp;·&nbsp; Hyperledger Besu 24.10: 4 validators, QBFT consensus, run natively</div>""", "compact roomy")


def s15_evaluation(results: Path | None, f: dict) -> str:
    if results and (results / "metrics_summary.csv").exists():
        inner = J.slide_results(results)
        return inner
    rt = f["ranking"].get("splits", {}).get("test", {})
    return slide(f"""{head("Evaluation · Gana", "Four setups, one test period", "Same candidates, same oracle, same seed: only the layers change")}
<div class="vis" style="width:1100px;margin:18px auto 0">{V.setups_ladder("dl")}</div>
<div class="row">
{card("Detection", "Precision, recall, F1, PR-AUC, precision@K", "Plus missed fraud below K, alerts per confirmed fraud and false alarms per 1,000 legitimate transactions.")}
{card("Review and memory", "Reviewed fraud wrongly dismissed (≤ 5%)", "D vs D-with-empty-memory, reported overall and separately for the held-out account_chain.", hot=True)}
{card("Trust", "Replay, explanations, statistics", f"Replay consistency, an explanation-quality rubric, paired bootstrap and McNemar tests. Ranking alone already reaches precision@K {rt.get('precision_at_k', 0):.3f} on test.")}
</div>""", "compact")


def build(results: Path | None) -> str:
    f = facts()
    slides = [s01_cover(), s02_problem(), s03_architecture(), s04_data(f), s05_detectors(f), s06_ranking(f), s07_investigator(),
              s08_evidence(), s09_reviewer(), s10_llm(), s11_memory(), s12_chain(), J.slide_tamper(f["integ"], f["integ_besu"]),
              J.slide_agents(), s15_evaluation(results, f)]
    assert len(slides) <= 15
    return (f'<!DOCTYPE html><html><head><meta charset="utf-8"><title>FraudScope</title><style>{J.CSS}{EXTRA_CSS}</style></head>'
            f'<body>{"".join(slides)}</body></html>')


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=None)
    a = ap.parse_args()
    h, p = HERE / "FraudScope_Summary_Deck.html", HERE / "FraudScope_Summary_Deck.pdf"
    h.write_text(build(a.results.resolve() if a.results else None), encoding="utf-8")
    if p.exists():
        p.unlink()
    J.render_pdf(h, p)
    # same page size as the Canva deck (1440 x 810 pt); the browser prints at 0.75 pt per px
    import fitz

    src = fitz.open(p)
    out = fitz.open()
    for i in range(len(src)):
        r = src[i].rect
        pg = out.new_page(width=1440, height=810)
        pg.draw_rect(pg.rect, color=None, fill=(0, 0, 0))
        pg.show_pdf_page(pg.rect, src, i, clip=fitz.Rect(0, 0, r.width, r.width * 810 / 1440))
    src.close()
    tmp = p.with_suffix(".tmp.pdf")
    out.save(tmp, garbage=3, deflate=True)
    out.close()
    tmp.replace(p)
    print(f"wrote {p} ({len(fitz.open(p))} slides)")


if __name__ == "__main__":
    main()
