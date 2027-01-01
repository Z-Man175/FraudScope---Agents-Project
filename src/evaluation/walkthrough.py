"""Payroll-burst walkthrough (criterion: Dynamic adjustments).

Takes a REAL legitimate payroll payment from the test period that the detectors flagged as a burst
and runs the investigator + reviewer on it three times:

  1. full history          - the account's weekly payroll history is visible
  2. evidence added        - a CHECK_PERIODIC_HISTORY result is added to the case (legitimate-payment evidence)
  3. history removed       - every earlier transaction of the paying account is removed (it looks brand new)

For each it records the investigator's confidence and claim, every reviewer round (verdict, requests),
how many of the 2 allowed evidence rounds were used, and the final status (alert / cleared / escalated
to a human). Output: reports/results/walkthrough/PAYROLL_WALKTHROUGH.md and walkthrough.json.

    python -m src.evaluation.walkthrough            # uses the LLM in .env if set, else the offline stub
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

import src.orchestrator.pipeline as P  # noqa: F401  (import order: pipeline before the investigator)
from src.agents.investigator_agent import investigate_candidate, update_case_with_evidence
from src.evaluation.harness import HarnessConfig, _jsonable, load_inputs, reviewer_with
from src.orchestrator.llm_client import LLMClient, LLMConfig, load_dotenv
from src.orchestrator.pipeline import run_pipeline

REPO = Path(__file__).resolve().parents[2]


def pick_payroll_candidate(cands: pd.DataFrame, meta: pd.DataFrame, history: pd.DataFrame) -> dict[str, Any]:
    pay = meta[meta["pattern_name"] == "payroll_or_batch_legit"]
    hit = cands[cands["txn_id"].isin(pay["txn_id"])].copy()
    if hit.empty:
        raise SystemExit("No payroll look-alike among the test candidates.")
    # the one whose paying account has the longest visible history
    prior = {r.txn_id: int(((history["nameOrig"] == r.nameOrig) & (history["step"] < r.step)).sum()) for r in hit.itertuples()}
    hit["prior_txns"] = hit["txn_id"].map(prior)
    return hit.sort_values(["prior_txns", "rank"], ascending=[False, True]).iloc[0].to_dict()


def summarize(label: str, record: dict[str, Any] | None = None, case: Any = None, note: str = "") -> dict[str, Any]:
    c = (record or {}).get("case") or (case.to_dict() if case is not None else {})
    rounds = []
    for r in (record or {}).get("review_history", []):
        reqs = [q.get("request_type") if isinstance(q, dict) else str(q) for q in (r.get("evidence_requests") or [])]
        rounds.append({"round": r.get("round"), "verdict": r.get("verdict"), "confidence": r.get("confidence"),
                       "requests": reqs, "reason": str(r.get("reason", ""))[:240]})
    ts = c.get("tool_summaries") or {}
    acct = ts.get("account_history") or ts.get("query_account_history") or {}
    return {
        "scenario": label,
        "note": note,
        "sender_prior_txns": acct.get("prior_txn_count"),
        "periodic_hint": acct.get("periodic_hint"),
        "investigator_confidence": c.get("confidence"),
        "claim": c.get("claim"),
        "evidence_for": (c.get("evidence_for") or [])[:3],
        "evidence_against": (c.get("evidence_against") or [])[:3],
        "review_rounds": rounds,
        "evidence_rounds_used": (record or {}).get("evidence_rounds_used"),
        "status": (record or {}).get("status"),
        "fallback_used": "validation_fallback" in ts,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=REPO / "reports" / "results" / "walkthrough")
    a = ap.parse_args()
    load_dotenv()
    out = a.out_dir
    out.mkdir(parents=True, exist_ok=True)

    inp = load_inputs(HarnessConfig(split="test", seed_n_fraud=1, seed_n_legit=1))
    hist = inp.history.drop(columns=["isFraud"], errors="ignore")
    cand = pick_payroll_candidate(inp.candidates, inp.scenario_meta, inp.history)
    cand_nolabel = {k: v for k, v in cand.items() if k not in ("isFraud", "prior_txns")}
    cdf = pd.DataFrame([cand_nolabel])
    client = LLMClient(LLMConfig(log_path=out / "llm_calls_walkthrough.jsonl"))
    rev = reviewer_with(client, cdf.assign(isFraud=0))
    results = []

    # 1) full history
    r1 = run_pipeline(cdf, hist, setup="C", llm_client=client, reviewer_fn=rev, out_dir=None, max_evidence_rounds=2).records[0]
    results.append(summarize("1. Full history", r1, note="The paying account's weekly payroll history is visible to every tool."))

    # 2) legitimate-payment evidence added explicitly, then the same review loop
    case0 = investigate_candidate(cand_nolabel, hist, llm_client=client, case_id=f"CASE_{cand['txn_id']}")
    case1 = update_case_with_evidence(case0, cand_nolabel, hist,
                                      [{"request_type": "CHECK_PERIODIC_HISTORY", "payload": {"account_id": cand["nameOrig"]}}],
                                      llm_client=client)
    before, after = case0.confidence, case1.confidence
    rv = rev(case1, hist[hist["step"] < int(cand["step"])])
    v = rv if isinstance(rv, dict) else getattr(rv, "__dict__", {})
    s2 = summarize("2. Evidence for a legitimate payment added", case=case1,
                   note=f"CHECK_PERIODIC_HISTORY added to the case; investigator confidence {before} → {after}.")
    s2["confidence_before_evidence"] = before
    s2["review_rounds"] = [{"round": case1.review_round, "verdict": v.get("verdict"), "confidence": v.get("reviewer_confidence", v.get("confidence")),
                            "requests": [q.get("request_type") if isinstance(q, dict) else getattr(q, "request_type", str(q)) for q in (v.get("evidence_requests") or [])],
                            "reason": str(v.get("disproving_rationale", v.get("reason", "")))[:240]}]
    results.append(s2)

    # 3) account history removed: the paying account now looks brand new (cold start)
    no_hist = hist[~((hist["nameOrig"] == cand["nameOrig"]) | (hist["nameDest"] == cand["nameOrig"])) | (hist["txn_id"] == cand["txn_id"])]
    r3 = run_pipeline(cdf, no_hist, setup="C", llm_client=client, reviewer_fn=rev, out_dir=None, max_evidence_rounds=2).records[0]
    results.append(summarize("3. Account history removed", r3, note="All earlier transactions of the paying account are hidden: cold start."))

    modes = sorted({json.loads(l)["mode"] for l in (out / "llm_calls_walkthrough.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()})
    payload = {"candidate": _jsonable(cand), "llm_modes": modes, "scenarios": _jsonable(results)}
    (out / "walkthrough.json").write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")

    md = ["# Payroll-burst walkthrough (Dynamic adjustments)\n\n",
          f"**Transaction:** `{cand['txn_id']}`, a real legitimate payroll payment (scenario `payroll_or_batch_legit`, isFraud = 0) at step {cand['step']}: "
          f"{cand['type']} of {cand['amount']:,.2f} from `{cand['nameOrig']}` to `{cand['nameDest']}`.\n\n",
          f"The detectors flagged it: pattern `{cand.get('pattern_types')}` (score {cand.get('pattern_score', 0):.2f}), anomaly score "
          f"{cand.get('combined_anomaly_score', 0):.2f}, rank {cand.get('rank')} of the top-K. LLM: {', '.join(modes)}.\n\n",
          "| Scenario | Sender's prior txns | Investigator confidence | Reviewer rounds (verdict → requests) | Evidence rounds used (max 2) | Final status |\n|---|---|---|---|---|---|\n"]
    for s in results:
        rounds = "<br>".join(f"R{r['round']}: {r['verdict']}" + (f" → {', '.join(r['requests'])}" if r["requests"] else "") for r in s["review_rounds"]) or "–"
        conf = s["investigator_confidence"]
        if s.get("confidence_before_evidence") is not None:
            conf = f"{s['confidence_before_evidence']} → {conf}"
        md.append(f"| {s['scenario']} | {s['sender_prior_txns']} | {conf} | {rounds} | {s['evidence_rounds_used'] if s['evidence_rounds_used'] is not None else '–'} | {s['status'] or 'reviewed once (see verdict)'} |\n")
    md.append("\n## Details\n")
    for s in results:
        md.append(f"\n### {s['scenario']}\n\n{s['note']}\n\n- Claim: **{s['claim']}**\n- Evidence for: {s['evidence_for']}\n"
                  f"- Evidence against: {s['evidence_against']}\n")
        for r in s["review_rounds"]:
            md.append(f"- Reviewer round {r['round']}: **{r['verdict']}** (confidence {r['confidence']}); {r['reason']}\n")
    md.append("\nRules shown: the reviewer may ask for evidence at most twice (`max_evidence_rounds = 2`); a case still unresolved "
              "after that is ESCALATED to a human analyst, never silently approved or rejected. The reviewer's verdict is an opinion; "
              "only a confirmation can make it a label.\n")
    (out / "PAYROLL_WALKTHROUGH.md").write_text("".join(md), encoding="utf-8")
    print(f"wrote {out / 'PAYROLL_WALKTHROUGH.md'}")


if __name__ == "__main__":
    main()
