"""Build Jana's memory / blockchain / evaluation slides in the team deck's style and append them.

    python docs/slides/build_jana_slides.py --deck "<team deck>.pdf" --results reports/results/qwen_test

Writes docs/slides/jana_slides.html, docs/slides/jana_slides.pdf and docs/slides/FraudScope_deck_with_jana.pdf
(the team deck with these slides inserted after its last slide). Needs Microsoft Edge or Chrome (headless).
"""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
import subprocess

import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
BROWSERS = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
]

CSS = """
@page { size: 1440px 810px; margin: 0; }
* { box-sizing: border-box; margin: 0; padding: 0; }
html, body { background: #000; }
body { font-family: Arial, Helvetica, sans-serif; color: #a6a6a6; }
.slide { width: 1440px; height: 810px; background: #000; padding: 58px 72px 0 72px; position: relative;
         page-break-after: always; overflow: hidden; }
.slide:last-of-type { page-break-after: auto; }
.kicker { color: #ff3b09; font-weight: bold; font-size: 17px; letter-spacing: .3px; text-transform: uppercase; }
h1 { color: #d9d9d9; font-weight: bold; font-size: 52px; line-height: 1.08; text-transform: uppercase; margin-top: 8px; }
.sub { color: #f1f1f1; font-size: 22px; margin-top: 26px; display: flex; gap: 22px; align-items: center; }
.sub .arr { color: #ff3b09; font-size: 26px; }
.row { display: flex; gap: 30px; margin-top: 34px; }
.card { flex: 1; background: #121212; border: 1.5px solid #333; padding: 22px 24px; }
.card.hot { background: #7a2200; border-color: #7a2200; }
.card .lab { color: #ff3b09; font-weight: bold; font-size: 16px; text-transform: uppercase; }
.card.hot .lab { color: #ffb199; }
.card .head { color: #fff; font-weight: bold; font-size: 21px; margin-top: 12px; line-height: 1.25; }
.card .body { color: #a6a6a6; font-size: 16.5px; margin-top: 12px; line-height: 1.4; }
.card.hot .body { color: #f0d0c4; }
.bar { position: absolute; left: 72px; right: 72px; bottom: 54px; background: #7a2200; color: #fff; font-weight: bold;
       font-size: 18px; text-align: center; padding: 22px 30px; }
.bar.dark { background: #121212; border: 1.5px solid #333; color: #d9d9d9; font-weight: normal; }
.bar b { color: #ff3b09; }
.flow { display: flex; align-items: stretch; gap: 0; margin-top: 14px; }
.step { flex: 1; background: #121212; border: 1.5px solid #333; padding: 14px 12px; text-align: center;
        color: #d9d9d9; font-weight: bold; font-size: 15.5px; display: flex; flex-direction: column; justify-content: center; }
.step small { display: block; color: #a6a6a6; font-weight: normal; font-size: 13.5px; margin-top: 6px; }
.step.hot { background: #7a2200; border-color: #7a2200; color: #fff; }
.step.hot small { color: #f0d0c4; }
.chev { color: #ff3b09; font-size: 22px; font-weight: bold; padding: 0 9px; display: flex; align-items: center; }
.flowlab { color: #ff3b09; font-weight: bold; font-size: 16px; margin-top: 30px; text-transform: uppercase; }
table { border-collapse: separate; border-spacing: 0 6px; width: 100%; }
th { background: #7a2200; color: #fff; font-size: 15.5px; text-transform: uppercase; padding: 11px 14px; text-align: left; }
td { background: #121212; border-top: 1.5px solid #333; border-bottom: 1.5px solid #333; color: #d9d9d9; font-size: 15.5px; padding: 9px 14px; }
td:first-child { border-left: 1.5px solid #333; }
td:last-child { border-right: 1.5px solid #333; }
td.ok { color: #ff3b09; font-weight: bold; }
td.best { color: #ff3b09; font-weight: bold; }
.note { color: #a6a6a6; font-size: 14px; margin-top: 10px; line-height: 1.4; }
.verdict { margin-top: 30px; background: #7a2200; padding: 26px 30px; display: flex; align-items: center; gap: 30px; }
.verdict .big { color: #fff; font-weight: bold; font-size: 46px; }
.verdict .why { color: #f0d0c4; font-size: 19px; line-height: 1.4; }
"""


def e(s: str) -> str:
    return html.escape(s)


def card(lab: str, head: str, body: str, hot: bool = False) -> str:
    return (f'<div class="card{" hot" if hot else ""}"><div class="lab">{e(lab)}</div>'
            f'<div class="head">{e(head)}</div><div class="body">{body}</div></div>')


def flow(steps: list[tuple[str, str]], hot: frozenset[int] | set[int] = frozenset()) -> str:
    parts = []
    for i, (t, s) in enumerate(steps):
        if i:
            parts.append('<div class="chev">›</div>')
        parts.append(f'<div class="step{" hot" if i in hot else ""}">{e(t)}<small>{e(s)}</small></div>')
    return f'<div class="flow">{"".join(parts)}</div>'


def head(kicker: str, title: str, sub: str) -> str:
    return (f'<div class="kicker">{e(kicker)}</div><h1>{e(title)}</h1>'
            f'<div class="sub"><span class="arr">↗</span><span>{e(sub)}</span></div>')


# --------------------------------------------------------------------------- slides
def slide_memory() -> str:
    return f"""<section class="slide">
{head("Verified memory · Gana", "Verified memory", "Remembers only what was confirmed, and nobody can quietly change it")}
<div class="row" style="margin-top:44px">
{card("What goes in", "Confirmed outcomes only",
      "A case is stored only with a final label from an authorized verifier (the ground-truth oracle in testing). "
      "The reviewer's opinion is never written. Unclear or escalated cases go to an analyst queue instead.")}
{card("What is stored", "One case package per version",
      "Transaction and account IDs, pattern types, amount, evidence for and against, outcome, verifier and dates. "
      "SQLite with sqlite-vec for vector search, plus an account-link table for money-trail search.", hot=True)}
{card("The held-out rule", "account_chain is never stored",
      "Blocked on write and on read, so the test can show whether memory helps on a pattern it has never seen, "
      "or only on patterns it already knows.")}
</div>
<div class="bar">Corrections add version 2 linked to version 1. The old version stays stored and auditable.</div>
</section>"""


def slide_paths() -> str:
    write = flow([("Validate", "schema check"), ("Write rule", "confirmed, allowed verifier, not held-out"),
                  ("Commitment", "SHA-256 of case + nonce"), ("Store", "status: pending"),
                  ("Anchor", "verifier submits to chain"), ("Eligible", "only after the receipt")], hot={4})
    read = flow([("Text + behaviour", "embedding and amount/type/pattern match"), ("Account links", "money trail, 2 hops"),
                 ("Gate", "eligible, latest, before the candidate's step"), ("Hash re-check", "recompute and verify on chain"),
                 ("Score", "relevance, importance, recency, quality"), ("Top 5", "with IDs, evidence and reasons")], hot={3})
    return f"""<section class="slide">
{head("Verified memory · Gana", "Write and read paths", "Nothing is used before it is anchored, and nothing is returned without a fresh hash check")}
<div class="flowlab">Write path</div>{write}
<div class="flowlab">Read path</div>{read}
<div class="row" style="margin-top:30px">
{card("Scoring", "0.45 relevance + 0.20 importance + 0.15 recency + 0.20 quality",
      "Recency halves every simulated week. A case must reach relevance 0.30 to count as similar, so memory can return nothing.")}
{card("If the chain is down", "The case stays pending",
      "Pending cases are never retrieved. <code>retry_pending()</code> checks the chain first, so a write that already landed is not submitted twice.")}
</div>
</section>"""


def slide_chain() -> str:
    return f"""<section class="slide">
{head("Blockchain layer · Gana", "A shared receipt, not a database", "The chain proves a case existed in this exact form. It never holds the case itself")}
<div class="row" style="margin-top:44px">
{card("On chain", "Proof only",
      "Opaque record ID (HMAC of the case ID), version number, SHA-256 commitment, link to the prior version, "
      "the verifier's address and the time.", hot=True)}
{card("Never on chain", "Anything private",
      "Account IDs, amounts, evidence and the fraud label itself. The label is bound inside the hash, "
      "so changing it breaks the match.")}
{card("Contract rules", "FraudMemoryRegistry.sol",
      "Only accounts with VERIFIER_ROLE can write. Versions must go 1, 2, 3 with no gaps. Corrections need a reason hash. "
      "Duplicates and unconfirmed outcomes are rejected.")}
</div>
<div class="bar dark"><b>NETWORKS</b> &nbsp; Hardhat local node for development &nbsp;·&nbsp; Hyperledger Besu: 4 validators, QBFT consensus, run natively</div>
</section>"""


def slide_tamper(integ: dict, integ_besu: dict) -> str:
    names = {"edit_evidence_amount": "Edit an amount in the evidence", "edit_evidence_text": "Edit the evidence text",
             "flip_outcome": "Flip fraud ↔ legitimate", "recompute_commitment": "Edit, then recompute the stored hash",
             "swap_records": "Swap two records", "delete_row": "Delete a row", "insert_unanchored": "Insert a row never anchored"}
    rows = []
    for k, label in names.items():
        a = integ["tamper"].get(k, {}) if integ else {}
        b = integ_besu["tamper"].get(k, {}) if integ_besu else {}
        f = lambda d: f'{d.get("detected", "–")}/{d.get("tampered", "–")}' if d else "–"
        rows.append(f'<tr><td>{e(label)}</td><td class="ok">{f(a)}</td><td class="ok">{f(b)}</td>'
                    f'<td>{a.get("false_alarms", 0) + b.get("false_alarms", 0) if (a or b) else "–"}</td></tr>')
    oh = lambda d, k: d["overhead"][k] if d else {}
    hw, hr = oh(integ, "write_ms"), oh(integ, "read_ms")
    bw, br = oh(integ_besu, "write_ms"), oh(integ_besu, "read_ms")
    fmt = lambda d: f'+{d["chain"] - d["off"]:.0f} ms' if d else "–"
    return f"""<section class="slide">
{head("Blockchain layer · Gana", "Tamper tests and overhead", "Every tampering we tried was caught, with no false alarms on untouched rows")}
<div class="row" style="margin-top:30px; gap:40px">
<div style="flex:1.45"><table>
<tr><th>Tampering (20 cases each)</th><th>Hardhat</th><th>Besu</th><th>False alarms</th></tr>
{''.join(rows)}
</table></div>
<div style="flex:1"><table>
<tr><th>Overhead</th><th>Hardhat</th><th>Besu</th></tr>
<tr><td>Write, per case</td><td>{fmt(hw)}</td><td>{fmt(bw)}</td></tr>
<tr><td>Read, top-5 query</td><td>{fmt(hr)}</td><td>{fmt(br)}</td></tr>
</table>
<div class="note">Besu writes wait for a block (~2 s block time). Reads are fast on both.<br>
All 8 write-path checks pass on both chains: unauthorized writer, unconfirmed case, duplicate, broken version link,
correction without reason, and more.</div></div>
</div>
<div class="bar">A matching hash proves the record was not changed after anchoring, not that the fraud conclusion was right.</div>
</section>"""


def slide_agents() -> str:
    return f"""<section class="slide">
{head("Design decision · Gana", "Do memory and blockchain need agents?", "We decided no: they are tools the agents use, not agents themselves")}
<div class="verdict"><div class="big">NO</div><div class="why">The investigator calls memory through <b>FETCH_SIMILAR_FALSE_ALARMS</b> and the reviewer reads the hints.
Memory and the chain stay fixed, rule-based code with no LLM inside.</div></div>
<div class="row" style="margin-top:28px; gap:22px">
{card("Exact, not persuadable", "A hash matches or it doesn't", "An LLM could be talked into returning a case. Stored evidence text is untrusted input, so it is open to prompt injection.")}
{card("Security boundary", "Only confirmed truth goes in", "If an agent chose what to remember, the system's own guesses could become ground truth and reinforce mistakes.")}
{card("Clean experiment", "Memory must behave the same", "D vs D-without-memory only measures memory if memory adds no randomness of its own.")}
{card("Cost", "Milliseconds, not seconds", "Anchoring costs about 31 ms per write. An LLM call per write and per read would add seconds and tokens.")}
</div>
<div class="bar dark">The LLM touches memory only on the agent side: the investigator and reviewer <b>read</b> the hints and weigh them. The reviewer's code half stays memory-blind.</div>
</section>"""


SETUP_NAMES = {"A": "A · Detectors only", "B": "B · + Investigator", "C": "C · + Reviewer",
               "D_memory_off": "D · empty memory", "D": "D · + Verified memory"}


def slide_results(results_dir: Path | None) -> str:
    sub = "Same test candidates for every setup; the LLM is Qwen served with vLLM"
    if not results_dir or not (results_dir / "metrics_summary.csv").exists():
        return ""  # no slide until real results exist
    df = pd.read_csv(results_dir / "metrics_summary.csv")
    summ = json.loads((results_dir / "evaluation_summary.json").read_text(encoding="utf-8"))
    allrows = df[df["subset"] == "all"].set_index("setup")
    cols = [("precision", "Precision"), ("recall", "Recall"), ("f1", "F1"), ("fpr", "False-pos. rate"),
            ("alerts_per_fraud", "Alerts per fraud")]
    cols = [(k, n) for k, n in cols if f"{k}_mean" in allrows.columns]
    best = {k: (allrows[f"{k}_mean"].idxmin() if k in ("fpr", "alerts_per_fraud") else allrows[f"{k}_mean"].idxmax()) for k, _ in cols}
    rows = []
    for s in [x for x in SETUP_NAMES if x in allrows.index]:
        r = allrows.loc[s]
        cells = []
        for k, _ in cols:
            v = r[f"{k}_mean"]
            sd = r.get(f"{k}_std", 0.0)
            txt = "–" if pd.isna(v) else (f"{v:.3f}" + (f" ± {sd:.3f}" if summ["config"]["n_runs"] > 1 and s != "A" and sd > 0 else ""))
            cells.append(f'<td class="{"best" if best[k] == s else ""}">{txt}</td>')
        rows.append(f"<tr><td>{e(SETUP_NAMES[s])}</td>{''.join(cells)}</tr>")
    held = df[df["subset"].str.contains("held_out", na=False)].set_index("setup")
    held_txt = ""
    if {"D", "D_memory_off"} <= set(held.index) and "recall_mean" in held.columns:
        held_txt = (f"Held-out account_chain (never in memory): recall {held.loc['D_memory_off', 'recall_mean']:.3f} with empty memory "
                    f"vs {held.loc['D', 'recall_mean']:.3f} with memory.")
    rp = summ.get("replay") or {}
    rp_txt = f" Replay: {rp.get('identical_cases', '–')}/{rp.get('cases', '–')} cases identical on rerun." if rp else ""
    n = summ.get("n_candidates")
    note = (f"Test split, top-{n} candidates, {summ['config']['n_runs']} run(s). "
            f"Transactions outside the top-K count as not alerted, so recall is capped by ranking. {held_txt}{rp_txt}")
    return f"""<section class="slide">
{head("Evaluation · Gana", "Results", sub)}
<div style="margin-top:28px"><table>
<tr><th>Setup</th>{''.join(f'<th>{e(n)}</th>' for _, n in cols)}</tr>
{''.join(rows)}
</table>
<div class="note" style="font-size:15.5px; margin-top:16px">{e(note)}</div></div>
</section>"""


def build(results_dir: Path | None) -> str:
    integ_p = REPO / "reports" / "results" / "integrity_results.json"
    integ_b = REPO / "reports" / "results" / "integrity_besu_results.json"
    integ = _norm_integrity(json.loads(integ_p.read_text(encoding="utf-8"))) if integ_p.exists() else {}
    besu = _norm_integrity(json.loads(integ_b.read_text(encoding="utf-8"))) if integ_b.exists() else {}
    slides = [slide_memory(), slide_paths(), slide_chain(), slide_tamper(integ, besu), slide_agents(), slide_results(results_dir)]
    return f'<!DOCTYPE html><html><head><meta charset="utf-8"><style>{CSS}</style></head><body>{"".join(slides)}</body></html>'


def _norm_integrity(raw: dict) -> dict:
    """integrity_eval JSON -> {'tamper': {kind: {tampered, detected, false_alarms}}, 'overhead': {...}}."""
    tamper = {}
    for t in raw.get("tamper", raw.get("tamper_detection", [])):
        if isinstance(t, dict):
            kind = t.get("kind") or t.get("tampering") or t.get("type")
            tamper[kind] = {"tampered": t.get("tampered", t.get("cases_tampered")), "detected": t.get("detected"),
                            "false_alarms": t.get("false_alarms", t.get("false_alarms_on_untouched", 0)) or 0}
    if isinstance(raw.get("tamper"), dict):
        tamper = raw["tamper"]
    ov = raw.get("overhead", {})
    pair = lambda k: {"off": ov[f"{k}_off"], "chain": ov[f"{k}_chain"]} if f"{k}_chain" in ov else {}
    return {"tamper": tamper, "overhead": {"write_ms": pair("write_ms"), "read_ms": pair("read_ms")}}


def render_pdf(html_path: Path, pdf_path: Path) -> None:
    exe = next((b for b in BROWSERS if Path(b).exists()), None)
    if exe is None:
        raise SystemExit("Edge or Chrome is needed to render the slides.")
    import shutil
    import time

    # a throwaway profile next to the output: otherwise an already-open browser swallows the job.
    # (Not in %TEMP%: the Microsoft Store Python redirects AppData paths, so the browser never sees them.)
    prof = pdf_path.parent / ".render-profile"
    subprocess.run([exe, "--headless=new", "--disable-gpu", "--no-pdf-header-footer", f"--user-data-dir={prof}",
                    f"--print-to-pdf={pdf_path}", html_path.as_uri()], check=True, timeout=120,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(30):
        if pdf_path.exists():
            break
        time.sleep(1)
    shutil.rmtree(prof, ignore_errors=True)
    if not pdf_path.exists():
        raise SystemExit(f"The browser did not write {pdf_path}.")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--deck", type=Path, default=None)
    ap.add_argument("--results", type=Path, default=None)
    a = ap.parse_args()
    html_path = HERE / "jana_slides.html"
    pdf_path = HERE / "jana_slides.pdf"
    html_path.write_text(build(a.results), encoding="utf-8")
    render_pdf(html_path, pdf_path)
    print(f"wrote {pdf_path}")
    if a.deck:
        import fitz  # PyMuPDF

        deck = fitz.open(a.deck)
        new = fitz.open(pdf_path)
        size = deck[-1].rect
        for i in range(len(new)):  # same page size as the deck (the browser prints at 0.75 pt/px)
            src = new[i].rect
            pg = deck.new_page(width=size.width, height=size.height)
            pg.show_pdf_page(pg.rect, new, i, clip=fitz.Rect(0, 0, src.width, src.width * size.height / size.width))
        out = HERE / "FraudScope_deck_with_jana.pdf"
        deck.save(out)
        print(f"wrote {out} ({len(deck)} pages)")


if __name__ == "__main__":
    main()
