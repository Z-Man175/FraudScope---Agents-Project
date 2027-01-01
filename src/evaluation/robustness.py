"""Robustness and scalability checks, counted (criteria: Robustness, Scalability).

Agent side (real test-period candidates, the LLM in .env or the offline stub):
  cold_start          senders with 0-2 prior transactions: tier, low-history flag, outcome
  lookalikes          legitimate look-alike scenarios (payroll, merchant bursts...) that reached top-K: how many were cleared
  missing_evidence    the sender's history is removed / the whole history is empty: no crash, a status for every case
  exhausted_budget    a call budget of 1 or 2 per case: no crash, a status for every case, fallbacks flagged
Memory side (in-memory chain mirror, synthetic confirmed cases):
  duplicates          every case resubmitted: duplicates accepted (want 0)
  corrections         a share of cases corrected once or twice: corrections lost (want 0)
  unverified_excluded pending (chain down) and tampered cases: how often retrieval returned one (want 0)
  tamper              7 kinds of alteration: detected / tampered
Scalability:
  throughput          Setup C cases per minute at several volumes, fixed call budget
  memory_scaling      retrieval latency as verified memory grows

    python -m src.evaluation.robustness --out-dir reports/results/robustness
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import statistics
import time
from typing import Any

import numpy as np
import pandas as pd

import src.orchestrator.pipeline as P  # noqa: F401  (import order)
from src.chain.backend import InMemoryChain
from src.evaluation.budget import BudgetedClient
from src.evaluation.harness import HarnessConfig, load_inputs, reviewer_with
from src.evaluation.integrity_eval import VERIFIER, _memory, demo_episode, run_tamper_suite
from src.memory.db import MemoryCase
from src.orchestrator.llm_client import LLMClient, LLMConfig, load_dotenv
from src.orchestrator.pipeline import run_pipeline
from src.reviewer.baselines import compute_account_baselines

REPO = Path(__file__).resolve().parents[2]


def _client(out: Path, name: str, budget: int) -> BudgetedClient:
    return BudgetedClient(LLMClient(LLMConfig(log_path=out / "logs" / f"{name}.jsonl")), budget)


def _run(cands: pd.DataFrame, hist: pd.DataFrame, client: BudgetedClient, scope: str) -> list[dict[str, Any]]:
    client.scope = scope
    res = run_pipeline(cands.drop(columns=["isFraud"], errors="ignore"), hist, setup="C", llm_client=client,
                       reviewer_fn=reviewer_with(client, cands), out_dir=None)
    return res.records


def _statuses(recs: list[dict[str, Any]]) -> dict[str, int]:
    out: dict[str, int] = {}
    for r in recs:
        out[str(r["status"])] = out.get(str(r["status"]), 0) + 1
    return out


def _fallbacks(recs: list[dict[str, Any]]) -> int:
    return sum(1 for r in recs if "validation_fallback" in ((r.get("case") or {}).get("tool_summaries") or {}))


# ------------------------------------------------------------------------------------------------ agent side

def agent_checks(out: Path, n: int, budget: int) -> dict[str, Any]:
    inp = load_inputs(HarnessConfig(split="test", seed_n_fraud=1, seed_n_legit=1))
    hist = inp.history.drop(columns=["isFraud"], errors="ignore")
    cands, meta = inp.candidates, inp.scenario_meta
    rnd = np.random.default_rng(7)
    result: dict[str, Any] = {}
    client = _client(out, "robustness", budget)

    # cold start: tier by the reviewer's own code half
    def tier(row) -> tuple[str, bool]:
        m = compute_account_baselines(history_df=hist[hist["nameOrig"] == row["nameOrig"]], current_txn=dict(row))
        return m.history_status.value, bool(m.low_history_confidence)

    sample = cands.iloc[rnd.permutation(len(cands))[: max(n * 4, 40)]]
    tiers = [tier(r) for _, r in sample.iterrows()]
    sample = sample.assign(tier=[t for t, _ in tiers], low_conf=[f for _, f in tiers])
    cold = sample[sample["tier"] == "COLD_START"].head(n)
    est = sample[sample["tier"] != "COLD_START"].head(n)
    rc, re_ = _run(cold, hist, client, "cold_start"), _run(est, hist, client, "with_history")
    yc, ye = cold["isFraud"].to_numpy(), est["isFraud"].to_numpy()
    alert = lambda recs: np.array([r["status"] in ("APPROVED_FOR_ALERT", "ESCALATED") for r in recs])
    ac, ae = alert(rc), alert(re_)
    result["cold_start"] = {
        "tier_counts_in_sample": sample["tier"].value_counts().to_dict(),
        "cold_cases": len(cold), "cold_low_history_flag": int(cold["low_conf"].sum()),
        "cold_statuses": _statuses(rc), "with_history_statuses": _statuses(re_),
        "cold_fraud": int(yc.sum()), "cold_fraud_caught": int((ac & (yc == 1)).sum()),
        "cold_legit": int((yc == 0).sum()), "cold_legit_alerted": int((ac & (yc == 0)).sum()),
        "with_history_fraud_caught": f"{int((ae & (ye == 1)).sum())}/{int(ye.sum())}",
        "with_history_legit_alerted": f"{int((ae & (ye == 0)).sum())}/{int((ye == 0).sum())}",
    }

    # look-alikes that reached the top-K
    look = cands[cands["txn_id"].isin(meta.loc[meta["is_lookalike"].astype(bool), "txn_id"])] if meta is not None else cands.head(0)
    rl = _run(look.head(n), hist, client, "lookalikes") if len(look) else []
    pat = meta.set_index("txn_id")["pattern_name"] if meta is not None else pd.Series(dtype=str)
    result["lookalikes"] = {
        "lookalikes_in_topk": int(len(look)), "investigated": len(rl), "statuses": _statuses(rl),
        "cleared": sum(1 for r in rl if str(r["status"]).startswith("REJECT")),
        "by_pattern": {k: int(v) for k, v in look.head(n)["txn_id"].map(pat).value_counts().items()},
    }

    # missing evidence
    few = cands.iloc[rnd.permutation(len(cands))[:max(3, n // 3)]]
    senders = set(few["nameOrig"].astype(str))
    no_sender = hist[~(hist["nameOrig"].isin(list(senders)) | hist["nameDest"].isin(list(senders)))]
    empty = hist.head(0)
    out_m: dict[str, Any] = {}
    for label, h in (("sender_history_removed", no_sender), ("history_empty", empty)):
        try:
            recs = _run(few, h, client, f"missing_{label}")
            out_m[label] = {"cases": len(few), "with_status": sum(1 for r in recs if r.get("status")), "statuses": _statuses(recs),
                            "crashed": False, "investigator_fallbacks": _fallbacks(recs)}
        except Exception as exc:  # reported, not hidden
            out_m[label] = {"cases": len(few), "crashed": True, "error": f"{type(exc).__name__}: {exc}"}
    result["missing_evidence"] = out_m

    # exhausted call budget
    out_b: dict[str, Any] = {}
    for b in (1, 2):
        bc = _client(out, f"budget_{b}", b)
        try:
            recs = _run(few, hist, bc, f"budget_{b}")
            st = bc.stats().get(f"budget_{b}", {})
            out_b[f"budget_{b}"] = {"cases": len(few), "with_status": sum(1 for r in recs if r.get("status")),
                                   "statuses": _statuses(recs), "crashed": False, "blocked_calls": st.get("blocked_calls"),
                                   "cases_hitting_budget": st.get("cases_hitting_budget"), "max_calls_per_case": st.get("max_calls_per_case"),
                                   "investigator_fallbacks": _fallbacks(recs)}
        except Exception as exc:
            out_b[f"budget_{b}"] = {"cases": len(few), "crashed": True, "error": f"{type(exc).__name__}: {exc}"}
    result["exhausted_budget"] = out_b

    # throughput at several volumes, fixed budget; the one-time history index build is included
    thr = []
    for vol in sorted({max(5, n // 4), max(10, n // 2), n}):
        c = cands.iloc[rnd.permutation(len(cands))[:vol]]
        tc = _client(out, f"throughput_{vol}", budget)
        t0 = time.perf_counter()
        _run(c, hist, tc, f"throughput_{vol}")
        sec = time.perf_counter() - t0
        st = tc.stats().get(f"throughput_{vol}", {})
        thr.append({"cases": vol, "seconds": round(sec, 1), "cases_per_minute": round(60 * vol / sec, 2),
                    "mean_llm_calls_per_case": st.get("mean_calls_per_case"), "call_budget": budget})
    result["throughput"] = thr
    modes = set()
    for f in (out / "logs").glob("*.jsonl"):
        modes |= {json.loads(l)["mode"] for l in f.read_text(encoding="utf-8").splitlines() if l.strip()}
    result["llm_modes"] = sorted(modes)
    return result


# ------------------------------------------------------------------------------------------------ memory side

def memory_checks(n_cases: int = 200) -> dict[str, Any]:
    factory = lambda: InMemoryChain(verifiers={VERIFIER})
    res: dict[str, Any] = {}

    # duplicates
    mem = _memory(factory(), "dup-scale")
    for i in range(n_cases):
        mem.submit(demo_episode(i, "DS"))
    accepted = sum(1 for i in range(n_cases) if mem.submit(demo_episode(i, "DS")).status != "rejected")
    res["duplicates"] = {"attempts": n_cases, "accepted": accepted, "stored_rows": mem.counts().get("eligible")}

    # corrections: 25% corrected once, 10% corrected twice
    rnd = random.Random(3)
    once = rnd.sample(range(n_cases), n_cases // 4)
    twice = once[: n_cases // 10]
    expected = {}
    for i in once:
        cid = f"CASE_DS_{i:05d}"
        mem.correct(cid, {"amount": 111.0 + i}, reason="analyst corrected amount", verifier=VERIFIER)
        expected[cid] = (2, 111.0 + i)
    for i in twice:
        cid = f"CASE_DS_{i:05d}"
        mem.correct(cid, {"amount": 222.0 + i}, reason="second correction", verifier=VERIFIER)
        expected[cid] = (3, 222.0 + i)
    lost, trail_broken = 0, 0
    with mem.Session() as s:
        for cid, (ver, amt) in expected.items():
            rows = s.query(MemoryCase).filter_by(case_id=cid).order_by(MemoryCase.version).all()
            latest = [r for r in rows if r.is_latest]
            if len(latest) != 1 or latest[0].version != ver or float(latest[0].payload.get("amount")) != amt:
                lost += 1
            if [r.version for r in rows] != list(range(1, ver + 1)) or not all(mem.verify_row(r) is True for r in rows) \
                    or any(r.payload.get("prior_version") != r.version - 1 for r in rows[1:]):
                trail_broken += 1
    res["corrections"] = {"corrected_cases": len(expected), "corrections": len(once) + len(twice),
                          "corrections_lost": lost, "correction_trails_broken": trail_broken}

    # unverified memory is never returned: pending (chain down) + tampered rows
    chain = factory()
    mem = _memory(chain, "unverified")
    for i in range(60):
        mem.submit(demo_episode(i, "UV", step=100 + i))
    chain.available = False
    pending_ids = set()
    for i in range(60, 80):
        r = mem.submit(demo_episode(i, "UV", step=100 + i))
        if r.status == "pending_anchor":
            pending_ids.add(r.case_id)
    chain.available = True
    tampered_ids = set()
    with mem.Session() as s:
        rows = s.query(MemoryCase).filter(MemoryCase.status == "eligible").order_by(MemoryCase.id).limit(10).all()
        for r in rows:
            p = dict(r.payload)
            p["final_outcome"] = "LEGITIMATE" if p.get("final_outcome") == "FRAUD" else "FRAUD"
            r.payload = p
            tampered_ids.add(r.case_id)
        s.commit()
    mem.integrity_check()
    leaks, queries = 0, 0
    for i in range(80):
        ep = demo_episode(i, "UV", step=100 + i)
        hits = mem.retrieve({"step": 10_000, "nameOrig": ep.accounts[0]["account_id"], "amount": ep.amount,
                             "pattern_types": ",".join(ep.pattern_types)})
        queries += 1
        leaks += sum(1 for h in hits if h["case_id"] in pending_ids | tampered_ids)
    res["unverified_excluded"] = {"pending_cases": len(pending_ids), "tampered_cases": len(tampered_ids),
                                  "queries": queries, "unverified_returned": leaks}

    tam = run_tamper_suite(factory, 100)
    res["tamper"] = {"kinds": len(tam), "tampered": sum(t["tampered"] for t in tam), "detected": sum(t["detected"] for t in tam),
                     "false_alarms": sum(t["false_alarms"] for t in tam)}

    # retrieval latency as memory grows
    scaling = []
    for size in (100, 500, 2000):
        mem = _memory(factory(), f"scale-{size}")
        for i in range(size):
            mem.submit(demo_episode(i, "SC", step=10 + i % 400))
        times = []
        for q in range(30):
            ep = demo_episode(q * 7 % size, "SC")
            t0 = time.perf_counter()
            mem.retrieve({"step": 10_000, "nameOrig": ep.accounts[0]["account_id"], "amount": ep.amount})
            times.append((time.perf_counter() - t0) * 1000)
        scaling.append({"memory_cases": size, "retrieval_ms_median": round(statistics.median(times), 2),
                        "retrieval_ms_p95": round(sorted(times)[int(0.95 * len(times)) - 1], 2)})
    res["memory_scaling"] = scaling
    return res


def write_md(out: Path, r: dict[str, Any]) -> Path:
    a, m = r.get("agent", {}), r["memory"]
    L = ["# Robustness and scalability checks\n\n", f"LLM: {', '.join(a.get('llm_modes', ['not run']))}. Run: {r['run_date']}.\n\n",
         "| Check | What was done | Result | Want |\n|---|---|---|---|\n"]
    if a:
        cs = a["cold_start"]
        L.append(f"| Cold start | {cs['cold_cases']} senders with 0–2 prior txns, Setup C | low-history flag on {cs['cold_low_history_flag']}/{cs['cold_cases']}; "
                 f"fraud caught {cs['cold_fraud_caught']}/{cs['cold_fraud']}; legit alerted {cs['cold_legit_alerted']}/{cs['cold_legit']}; "
                 f"statuses {cs['cold_statuses']} (with history: fraud {cs['with_history_fraud_caught']}, legit alerted {cs['with_history_legit_alerted']}) | flagged as low-history, still decided |\n")
        lk = a["lookalikes"]
        L.append(f"| Look-alikes | {lk['investigated']} of {lk['lookalikes_in_topk']} legitimate look-alikes in top-K ({lk['by_pattern']}) | "
                 f"cleared {lk['cleared']}/{lk['investigated']}; {lk['statuses']} | most cleared |\n")
        for k, v in a["missing_evidence"].items():
            L.append(f"| Missing evidence: {k.replace('_', ' ')} | {v['cases']} cases | "
                     + ("**crashed**: " + v["error"] if v.get("crashed") else f"status for {v['with_status']}/{v['cases']}; {v['statuses']}; investigator fallbacks {v['investigator_fallbacks']}")
                     + " | no crash, every case gets a status |\n")
        for k, v in a["exhausted_budget"].items():
            L.append(f"| Exhausted call budget ({k.split('_')[1]} call/case) | {v['cases']} cases | "
                     + ("**crashed**: " + v["error"] if v.get("crashed") else f"status for {v['with_status']}/{v['cases']}; calls blocked {v['blocked_calls']:.0f}; "
                        f"cases that hit the budget {v['cases_hitting_budget']:.0f}; max calls used {v['max_calls_per_case']:.0f}; {v['statuses']}")
                     + " | no crash, never more calls than the budget |\n")
    d, c, u, t = m["duplicates"], m["corrections"], m["unverified_excluded"], m["tamper"]
    L.append(f"| Duplicates | {d['attempts']} confirmed cases resubmitted | duplicates accepted: **{d['accepted']}** | 0 |\n")
    L.append(f"| Corrections | {c['corrections']} corrections on {c['corrected_cases']} cases | corrections lost: **{c['corrections_lost']}**; "
             f"trails broken: **{c['correction_trails_broken']}** (every version kept, linked, hash-verified) | 0 |\n")
    L.append(f"| Unverified memory | {u['pending_cases']} pending (chain down) + {u['tampered_cases']} tampered, {u['queries']} retrievals | "
             f"unverified cases returned: **{u['unverified_returned']}** | 0 |\n")
    L.append(f"| Altered records | {t['kinds']} tamper kinds | detected **{t['detected']}/{t['tampered']}**, false alarms {t['false_alarms']} | all, 0 |\n")
    if a:
        L.append("\n## Throughput (Setup C, fixed call budget; includes the one-time history index build)\n\n| Cases | Seconds | Cases per minute | LLM calls per case | Budget |\n|---|---|---|---|---|\n")
        for x in a["throughput"]:
            L.append(f"| {x['cases']} | {x['seconds']} | {x['cases_per_minute']} | {x['mean_llm_calls_per_case']} | {x['call_budget']} |\n")
    L.append("\n## Memory retrieval as memory grows\n\n| Verified cases in memory | Median ms | p95 ms |\n|---|---|---|\n")
    for x in m["memory_scaling"]:
        L.append(f"| {x['memory_cases']} | {x['retrieval_ms_median']} | {x['retrieval_ms_p95']} |\n")
    (out / "ROBUSTNESS.md").write_text("".join(L), encoding="utf-8")
    return out / "ROBUSTNESS.md"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=REPO / "reports" / "results" / "robustness")
    ap.add_argument("--n", type=int, default=20, help="cases per agent check")
    ap.add_argument("--call-budget", type=int, default=5)
    ap.add_argument("--memory-only", action="store_true")
    a = ap.parse_args()
    load_dotenv()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    from datetime import datetime, timezone

    r: dict[str, Any] = {"run_date": datetime.now(timezone.utc).isoformat(timespec="seconds"), "memory": memory_checks()}
    if not a.memory_only:
        r["agent"] = agent_checks(a.out_dir, a.n, a.call_budget)
    (a.out_dir / "robustness.json").write_text(json.dumps(r, indent=2, default=str), encoding="utf-8")
    print(f"wrote {write_md(a.out_dir, r)}")


if __name__ == "__main__":
    main()
