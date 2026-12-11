"""Build docs/Jana_Status_Report.pdf from the current results files.

    python docs/make_status_report.py

Reads reports/results/integrity_results.json (Hardhat) and, if present,
reports/results/integrity_besu_results.json (native Besu). Edit STATUS / MISSING below as work moves.
"""

from __future__ import annotations

from datetime import date
import json
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

REPO = Path(__file__).resolve().parents[1]
RES = REPO / "reports" / "results"
OUT = REPO / "docs" / "Jana_Status_Report.pdf"
TODAY = date.today()
DATE_LONG = f"{TODAY.day} {TODAY.strftime('%B %Y')}"
DATE_SHORT = f"{TODAY.day} {TODAY.strftime('%b %Y')}"

PURPLE = colors.HexColor("#5b3fd6")
HEAD_BG = colors.HexColor("#ece8fb")
GRID = colors.HexColor("#d9d9e3")
TEXT2 = colors.HexColor("#6b6b6b")
FILL = {
    "done": colors.HexColor("#e3f6ea"),
    "partial": colors.HexColor("#fdf3d0"),
    "blocked": colors.HexColor("#fde2e2"),
}

ss = getSampleStyleSheet()
H1 = ParagraphStyle("h1", parent=ss["Title"], alignment=TA_LEFT, textColor=PURPLE, fontName="Helvetica-Bold", fontSize=20, leading=24, spaceAfter=4)
H2 = ParagraphStyle("h2", parent=ss["Heading2"], textColor=PURPLE, fontName="Helvetica-Bold", fontSize=13, spaceBefore=10, spaceAfter=5)
BODY = ParagraphStyle("b", parent=ss["BodyText"], fontName="Helvetica", fontSize=8.6, leading=11.2)
SUB = ParagraphStyle("sub", parent=BODY, textColor=TEXT2, fontSize=9.5, leading=12.5)
CELL = ParagraphStyle("c", parent=BODY, fontSize=7.8, leading=9.8)
CELLB = ParagraphStyle("cb", parent=CELL, fontName="Helvetica-Bold")
BOX = ParagraphStyle("box", parent=BODY, fontSize=9, leading=12, borderColor=PURPLE, borderWidth=0.8,
                     borderPadding=6, backColor=colors.HexColor("#f5f3fe"), spaceBefore=6, spaceAfter=10)


def _load(name: str) -> dict | None:
    p = RES / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


HH = _load("integrity_results.json")
BESU = _load("integrity_besu_results.json")


def table(rows, widths, status_col=None, header=True):
    data = [[Paragraph(str(c), CELLB if (header and i == 0) else CELL) for c in r] for i, r in enumerate(rows)]
    t = Table(data, colWidths=[w * mm for w in widths], repeatRows=1 if header else 0)
    st = [("VALIGN", (0, 0), (-1, -1), "TOP"), ("LINEBELOW", (0, 0), (-1, -1), 0.4, GRID),
          ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4)]
    if header:
        st.append(("BACKGROUND", (0, 0), (-1, 0), HEAD_BG))
    if status_col is not None:
        for i, r in enumerate(rows[1:] if header else rows, start=1 if header else 0):
            s = str(r[status_col]).lower()
            key = "blocked" if ("block" in s or "missing" in s) else "partial" if ("partial" in s or "pending" in s or "opt-in" in s) else "done"
            st.append(("BACKGROUND", (status_col, i), (status_col, i), FILL[key]))
    t.setStyle(TableStyle(st))
    return t


def tamper_summary(res: dict | None) -> str:
    if not res:
        return "not run"
    t = res["tamper"]
    det = sum(x["detected"] for x in t)
    tot = sum(x["tampered"] for x in t)
    fa = sum(x["false_alarms"] for x in t)
    full = sum(1 for x in t if x["detected"] == x["tampered"])
    return f"{full} / {len(t)} types detected 100% ({det}/{tot} tampered rows), {fa} false alarms"


def checks_summary(res: dict | None) -> str:
    if not res:
        return "not run"
    c = res["write_checks"]
    return f"{sum(x['passed'] for x in c)} / {len(c)} pass"


def ovh(res: dict | None, kind: str) -> str:
    if not res:
        return "n/a"
    o = res["overhead"]
    if kind == "sweep":
        return f"{o['sweep_ms'] / 1000:.1f} s"
    off, on = o[f"{kind}_ms_off"], o[f"{kind}_ms_chain"]
    return f"{off:.1f} → {on:.1f} ms (+{on - off:.0f} ms)"


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("Helvetica", 7)
    canvas.setFillColor(TEXT2)
    canvas.drawString(18 * mm, 10 * mm, f"FraudScope  |  Jana: Verified Memory, Blockchain layer and Evaluation harness  |  status as of {DATE_SHORT}")
    canvas.drawRightString(192 * mm, 10 * mm, str(doc.page))
    canvas.restoreState()


def build(python_tests: str, contract_tests: str, outage: str) -> Path:
    besu_ok = BESU is not None
    story = [
        Paragraph("FraudScope: Jana's Part, Status Report", H1),
        Paragraph(f"Verified memory, blockchain layer and evaluation harness: what is finished, what is missing, and what it "
                  f"needs. Status as of {DATE_LONG}, branch <b>jana/memory-chain-eval</b> (not committed yet).", SUB),
        Paragraph("<b>In one sentence:</b> all three parts are built and tested without Docker. The memory runs on SQLite with "
                  "sqlite-vec vector search, and the blockchain layer has been run on a local Hardhat chain"
                  + (" and on a real four-validator Besu QBFT network started natively on Windows" if besu_ok else "")
                  + ". What remains is the PaySim run, blocked on the team's data outputs, and real-LLM results, blocked on the model "
                  "being connected.", BOX),
        Paragraph("Summary", H2),
        table([
            ["Area", "Status", "What that means"],
            ["Verified memory", "Done", "Store, write rule, versions/corrections, analyst queue, eligibility gate, hybrid retrieval, scoring with explanations, held-out exclusion, pipeline hooks."],
            ["Storage + vector search", "Done (SQLite + sqlite-vec)", "Replaces PostgreSQL + pgvector (Docker unavailable). Same models and migrations; vec0 cosine index; matches the exact numpy top-5. Postgres path kept, unused."],
            ["Blockchain layer", "Done", "Solidity contract, SHA-256 commitments, web3.py bridge, on-write and on-read checks, deletion reconciliation, tamper tests."],
            ["Besu QBFT demo", "Done (native)" if besu_ok else "Pending", "Four validators as local processes (no Docker): start/stop scripts, Python key/genesis generator, contract deployed, tamper and write-path checks rerun."],
            ["Pending-write test, real chain", outage, "Stops the RPC validator before a write and between send and receipt; the case stays pending, is never retrieved, and is anchored exactly once after restart."],
            ["Explanation quality", "Done (code)", "Rubric: grounded / consistent / memory used correctly, mean per setup in RESULTS.md. Runs on stub output now."],
            ["Evaluation harness", "Done (code)", "Setups A-D, all metrics, memory test, repeats, significance tests, replay check, tables and charts. --split val|test added for tuning."],
            ["Results on PaySim", "Blocked", "Needs the team's data/agent outputs (docs/JANA_TEAM_REQUESTS.md) and a real LLM."],
        ], [36, 30, 108], status_col=1),
        Spacer(1, 6),
        table([
            ["Check", "Result"],
            ["Python test suite", python_tests],
            ["Contract tests (Hardhat)", contract_tests],
            ["Tamper detection, Hardhat, 100 cases", tamper_summary(HH)],
            ["Tamper detection, Besu QBFT, 100 cases", tamper_summary(BESU)],
            ["Write-path checks (Hardhat / Besu)", f"{checks_summary(HH)} / {checks_summary(BESU)}"],
            ["Original team tests", "Still pass (nothing of theirs was changed)"],
        ], [70, 104]),
    ]

    story += [
        Paragraph("1. What changed in this round", H2),
        table([
            ["Change", "Where"],
            ["sqlite-vec loaded on every SQLite connection; memory_vectors vec0 table (384-dim, cosine) kept in sync on every insert, correction and delete; KNN search with over-fetch, then the usual filters. numpy fallback if the extension cannot load.", "src/memory/db.py, src/memory/store.py"],
            ["Alembic revision 0002_sqlite_vec (SQLite only; no-op on PostgreSQL).", "migrations/versions/0002_sqlite_vec.py"],
            ["Tests: sqlite-vec and numpy agree on the top-5 (up to exact ties); vector table stays in sync after correction and delete.", "tests/test_memory.py"],
            ["Native Besu: keys and QBFT genesis generated in Python, per-node localhost configs, start/stop scripts, portable Java 21. Genesis now enables Shanghai/Cancun (the contract uses Cancun opcodes).", "besu/"],
            ["Integrity report records the vector backend; Besu results written separately.", "reports/results/INTEGRITY.md, INTEGRITY_besu.md"],
            ["Opt-in outage test on Besu: node down before the write, and node dying between send and receipt.", "tests/test_chain_outage.py"],
            ["Explanation-quality rubric and RetrievalLog; harness reports it per setup.", "src/evaluation/metrics.py, harness.py, report.py"],
            ["Docs: no-Docker setup, Besu commands, 'Deviation from the brief'; teammate request list.", "docs/JANA_SETUP.md, docs/JANA_TEAM_REQUESTS.md"],
        ], [124, 50]),
    ]

    res_rows = [["Measure", "Local Hardhat node", "Native Besu QBFT (4 validators)"],
                ["Tamper detection (7 types)", tamper_summary(HH), tamper_summary(BESU)],
                ["Write-path checks", checks_summary(HH), checks_summary(BESU)],
                ["Write, per case", ovh(HH, "write"), ovh(BESU, "write")],
                ["Retrieval (top 5), per query", ovh(HH, "read"), ovh(BESU, "read")],
                ["Full integrity sweep (100 cases)", ovh(HH, "sweep"), ovh(BESU, "sweep")]]
    tam = [["Tampering", "Hardhat detected", "Besu detected", "False alarms (HH / Besu)"]]
    besu_t = {x["kind"]: x for x in (BESU or {}).get("tamper", [])}
    for x in (HH or {}).get("tamper", []):
        b = besu_t.get(x["kind"])
        tam.append([x["kind"].replace("_", " "), f"{x['detected']}/{x['tampered']}",
                    f"{b['detected']}/{b['tampered']}" if b else "n/a", f"{x['false_alarms']} / {b['false_alarms'] if b else 'n/a'}"])
    story += [
        Paragraph("2. Results so far (100 synthetic demo cases, SQLite + sqlite-vec)", H2),
        table(res_rows, [44, 65, 65]),
        Spacer(1, 6),
        table(tam, [56, 38, 38, 42]),
        Spacer(1, 4),
        Paragraph("Besu writes wait for a block (2-second period), so its write overhead is dominated by block time, not by the "
                  "integrity logic. These are synthetic demo cases on one laptop, not PaySim cases or four independent banks. "
                  "A matching hash proves consistency with an anchored version, not that the evidence or the fraud conclusion was true.", BODY),
    ]

    story += [
        Paragraph("3. Deviation from the brief", H2),
        Paragraph("PostgreSQL + pgvector were replaced by <b>SQLite + sqlite-vec</b>, and the Besu containers by <b>native Besu "
                  "processes</b>, because Docker cannot run on the development machine. The data model, hybrid retrieval "
                  "(semantic search in SQL + recursive account-link search), the scoring rule and all integrity checks are "
                  "unchanged. The PostgreSQL path and both docker-compose files are kept, unused, so the team can switch back by "
                  "setting FRAUDSCOPE_DATABASE_URL. Limits: SQLite allows a single writer at a time, and sqlite-vec is a younger "
                  "extension than pgvector, with brute-force rather than approximate (HNSW) search.", BODY),
    ]

    story += [
        Paragraph("4. What is still missing", H2),
        table([
            ["Missing item", "Status", "Blocked on", "What it needs"],
            ["Real results on PaySim (Setups A-D, memory test)", "Blocked", "Ziad, Youssef", "Inspect_and_split -> scenarios -> features -> anomaly_agent -> pattern_agent (train, val, test) -> ranking (docs/JANA_TEAM_REQUESTS.md)."],
            ["Tune weights, min_relevance, recency decay, similarity floor", "Blocked", "Same data", "Small grid search on the val split (harness --split val), freeze in a config, then one test run with --n-runs 3."],
            ["Real LLM runs and run-to-run variability", "Blocked", "Rina", "Connect the chosen model; rerun with --n-runs 5 and report mean ± std."],
            ["Explanation-quality numbers", "Partial", "Real LLM", "Rubric runs; on the stub every case is trivially grounded and consistent."],
            ["Confirm held-out pattern and alert rule", "Pending", "Ziad, Youssef, Rina, Freedy", "account_chain held out; B: conf >= 0.5; C/D: approved or escalated."],
            ["Final report write-up", "Missing", "PaySim results", "Use RESULTS.md, INTEGRITY.md, INTEGRITY_besu.md and the charts."],
            ["Commit and push", "Missing", "Jana", "Review the diff, commit on jana/memory-chain-eval, open a PR."],
        ], [44, 18, 28, 84], status_col=1),
    ]

    story += [
        Paragraph("5. Where everything is", H2),
        table([
            ["Path", "Contents"],
            ["src/memory/", "Episode schema, serialization/hashing, DB models + sqlite-vec index, embeddings, policy, VerifiedMemory store"],
            ["src/chain/", "Chain interface, contract-rule mirror for tests, web3.py bridge"],
            ["contracts/", "FraudMemoryRegistry.sol, Hardhat config, deploy script, contract tests"],
            ["besu/", "setup_network.py, start_network.ps1, stop_network.ps1, QBFT config; tools/ (portable Besu + Java, gitignored); docker-compose.yml (unused)"],
            ["src/evaluation/", "harness.py, metrics.py (incl. explanation quality), integrity_eval.py, report.py"],
            ["tests/", "test_memory.py, test_harness.py, test_chain_web3.py, test_chain_outage.py (opt-in)"],
            ["migrations/, alembic.ini", "0001 tables, 0002 sqlite-vec index"],
            ["docs/", "JANA_SETUP.md, JANA_TEAM_REQUESTS.md, this report and make_status_report.py"],
            ["reports/results/", "INTEGRITY.md (Hardhat), INTEGRITY_besu.md (Besu), JSON results"],
        ], [40, 134]),
    ]

    doc = SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm,
                            bottomMargin=18 * mm, title="FraudScope: Jana's Part, Status Report", author="Jana")
    doc.build(story, onFirstPage=footer, onLaterPages=footer)
    return OUT


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--python-tests", default="see pytest")
    ap.add_argument("--contract-tests", default="see npx hardhat test")
    ap.add_argument("--outage", default="Opt-in")
    a = ap.parse_args()
    print(build(a.python_tests, a.contract_tests, a.outage))
