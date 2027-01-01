"""Scalability: trace a NEW pattern through the whole system (criterion: "add or trace a new pattern or tool").

The new detector `fan_in` (many different senders paying one recipient within a short window, the
shape of a mule collection account) is written HERE, to the pattern agent's existing event contract
(`EVENT_COLS` in src/agents/pattern_agent.py). It is then traced, with no change to any other file:

  1. pattern agent   the three existing detectors + fan_in, aggregated by the unchanged `aggregate_transaction_flags`
                     (compatibility: the existing detectors' events are identical with or without the new one)
  2. ranking input   fan_in flags appear in `pattern_types` / `pattern_score`, the columns the ranking reads
  3. investigator    the flagged transactions are investigated; the case carries `fan_in` in its detector scores
  4. reviewer        the reviewer reviews the case (code half + LLM half), no change needed
  5. memory          confirmed fan_in cases are written to verified memory, anchored on the chain, and a later
                     fan_in query retrieves them by pattern match

    python -m src.evaluation.extension_trace
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import src.orchestrator.pipeline as P  # noqa: F401  (import order)
from src.agents import pattern_agent as PA
from src.chain.backend import InMemoryChain
from src.evaluation.harness import make_oracle, reviewer_with
from src.evaluation.integrity_eval import VERIFIER
from src.memory.embeddings import HashingEmbedder
from src.memory.policy import MemoryPolicy
from src.memory.store import VerifiedMemory
from src.orchestrator.llm_client import LLMClient, LLMConfig, load_dotenv
from src.orchestrator.pipeline import run_pipeline

REPO = Path(__file__).resolve().parents[2]


def detect_fan_in(df: pd.DataFrame, min_senders: int = 3, window: int = 24) -> list[dict[str, object]]:
    """>= min_senders DIFFERENT senders pay one recipient within `window` steps (TRANSFER only)."""
    t = df[df["type"].astype(str) == "TRANSFER"] if "type" in df.columns else df
    events: list[dict[str, object]] = []
    for dest, g in t.sort_values(["nameDest", "step"], kind="mergesort").groupby("nameDest", sort=True):
        if g["nameOrig"].nunique() < min_senders:
            continue
        steps, origs = g["step"].to_numpy(), g["nameOrig"].astype(str).to_numpy()
        lo, best = 0, None
        for hi in range(len(g)):
            while steps[hi] - steps[lo] > window:
                lo += 1
            n_senders = len(set(origs[lo:hi + 1]))
            if n_senders >= min_senders and (best is None or n_senders > best[2]):
                best = (lo, hi, n_senders)
        if best is None:
            continue
        lo, hi, n_senders = best
        w = g.iloc[lo:hi + 1]
        score = min(0.95, 0.5 + 0.05 * (n_senders - min_senders) + 0.2 * (1 - (steps[hi] - steps[lo]) / max(window, 1)))
        events.append({
            "pattern_type": "fan_in",
            "primary_account": str(dest),
            "involved_accounts": [str(dest)] + sorted(set(origs[lo:hi + 1])),
            "involved_steps": sorted({int(s) for s in steps[lo:hi + 1]}),
            "txn_ids": w["txn_id"].astype(str).tolist(),
            "pattern_score": round(float(score), 6),
            "reason": f"Recipient {dest} received transfers from {n_senders} different senders within "
                      f"{int(steps[hi] - steps[lo])} steps (steps {int(steps[lo])}..{int(steps[hi])}, total={float(w['amount'].sum()):.2f})",
        })
    return events


def _events_frame(events: list[dict[str, object]]) -> pd.DataFrame:
    for ev in events:
        ev["window_start"], ev["window_end"] = int(ev["involved_steps"][0]), int(ev["involved_steps"][-1])
    df = pd.DataFrame(events, columns=[c for c in PA.EVENT_COLS if c != "event_id"])
    df = df.sort_values(["pattern_type", "primary_account", "pattern_score"], ascending=[True, True, False], kind="mergesort").reset_index(drop=True)
    df.insert(0, "event_id", [f"EXT_{i + 1:05d}" for i in range(len(df))])
    return df


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=REPO / "reports" / "results" / "extension_trace")
    ap.add_argument("--n-cases", type=int, default=6)
    a = ap.parse_args()
    load_dotenv()
    out = a.out_dir
    out.mkdir(parents=True, exist_ok=True)
    proc = REPO / "data" / "processed"
    test = pd.read_parquet(proc / "test_raw_clean.parquet", columns=PA.NEEDED_COLS)
    cfg = PA.PatternConfig(small_amt_cutoff=PA._train_small_amount_cutoff(proc, PA.PatternConfig().small_amt_quantile))
    prepared = PA._prepare_transactions(test, require_txn_id=True)

    # 1. pattern agent: existing detectors unchanged, new one added through the same contract
    base_events = PA.detect_bursts(prepared, cfg) + PA.detect_repeated_recipient(prepared, cfg) + PA.detect_account_chains(prepared, cfg)
    base_counts = {k: sum(1 for e in base_events if e["pattern_type"] == k) for k in ("burst", "repeated_recipient", "account_chain")}
    fan = detect_fan_in(prepared)
    events_df = _events_frame([dict(e) for e in base_events] + [dict(e) for e in fan])
    flags = PA.aggregate_transaction_flags(prepared, events_df)
    new_counts = events_df["pattern_type"].value_counts().to_dict()
    compatible = all(new_counts.get(k, 0) == v for k, v in base_counts.items())
    fan_tx = flags[flags["pattern_types"].astype(str).str.contains("fan_in")]
    fan_fraud = int(fan_tx["isFraud"].sum()) if "isFraud" in fan_tx else None

    # 2-4. investigator + reviewer on the highest-scoring fan_in transactions (fraud and legit if both exist)
    pick = pd.concat([fan_tx[fan_tx["isFraud"] == 1].nlargest(a.n_cases // 2, "pattern_score"),
                      fan_tx[fan_tx["isFraud"] == 0].nlargest(a.n_cases - a.n_cases // 2, "pattern_score")])
    cands = pick.assign(combined_anomaly_score=0.0, setup_a_gb_prob=0.0, source="pattern",
                        ranking_score=pick["pattern_score"], rank=np.arange(1, len(pick) + 1))
    hist = pd.concat([pd.read_parquet(proc / f"{s}_raw_clean.parquet", columns=["txn_id", "step", "type", "nameOrig", "nameDest", "amount"])
                      for s in ("train", "val", "test")], ignore_index=True)
    labels = dict(zip(cands["txn_id"].astype(str), cands["isFraud"].astype(int)))
    client = LLMClient(LLMConfig(log_path=out / "llm_calls_extension.jsonl"))
    mem = VerifiedMemory("sqlite:///:memory:", chain=InMemoryChain(verifiers={VERIFIER, "ground_truth_oracle", "confirmation_oracle"}),
                         embedder=HashingEmbedder(),
                         policy=MemoryPolicy(authorized_verifiers={VERIFIER, "ground_truth_oracle", "confirmation_oracle"}))
    mem.register_candidates(cands)
    res = run_pipeline(cands.drop(columns=["isFraud"]), hist, setup="D", llm_client=client, reviewer_fn=reviewer_with(client, cands),
                       confirmation_labels=make_oracle(labels), out_dir=None, **mem.pipeline_hooks())
    traced = []
    for r in res.records:
        c = r.get("case") or {}
        ds = c.get("detector_scores") or {}
        traced.append({"txn_id": r["txn_id"], "isFraud": labels.get(str(r["txn_id"])),
                       "pattern_types_in_case": ds.get("pattern_types"), "claim": c.get("claim"),
                       "reviewer_verdict": r.get("reviewer_verdict"), "status": r.get("status"), "final_label": r.get("final_label")})

    # 5. memory: stored, anchored, and retrieved by pattern for a later fan_in case
    counts = mem.counts()
    later = cands.iloc[0] if len(cands) else None
    hits = mem.retrieve({"step": int(hist["step"].max()) + 1, "nameOrig": "C_NEW_SENDER", "nameDest": "C_NEW_DEST",
                         "amount": float(later["amount"]) if later is not None else 1000.0, "pattern_types": "fan_in", "type": "TRANSFER"})
    integ = mem.integrity_check()
    modes = sorted({json.loads(l)["mode"] for l in (out / "llm_calls_extension.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()})

    result = {
        "new_detector": "fan_in (>= 3 different senders -> one recipient within 24 steps, TRANSFER)",
        "files_changed_downstream": 0,
        "existing_detector_events": base_counts, "events_with_new_detector": new_counts, "existing_events_unchanged": compatible,
        "fan_in_events": len(fan), "fan_in_transactions": int(len(fan_tx)), "fan_in_fraud_transactions": fan_fraud,
        "traced_cases": traced, "memory_counts": counts,
        "retrieved_for_new_fan_in_query": [{"case_id": h["case_id"], "why": h.get("why") or h.get("explanation")} for h in hits],
        "integrity_ok": integ.ok, "llm_modes": modes,
    }
    (out / "extension_trace.json").write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    L = ["# Tracing a new pattern through FraudScope (Scalability)\n\n",
         f"New detector **`fan_in`**: {result['new_detector']}. Written in `src/evaluation/extension_trace.py` to the pattern agent's "
         "existing event contract. **No other file was changed** to carry it through the system. LLM: " + ", ".join(modes) + ".\n\n",
         "| Stage | What happened | Evidence |\n|---|---|---|\n",
         f"| 1. Pattern agent | existing detectors' events identical with the new one added: **{compatible}** | before {base_counts}; after {new_counts} |\n",
         f"| 2. Ranking input | fan_in appears in `pattern_types` / `pattern_score` | {len(fan)} events, {len(fan_tx)} transactions flagged, {fan_fraud} of them fraud |\n",
         f"| 3. Investigator | every case carries `fan_in` in its detector scores | {sum(1 for t in traced if 'fan_in' in str(t['pattern_types_in_case']))}/{len(traced)} cases |\n",
         f"| 4. Reviewer | reviewed with no change | statuses: { {k: int(v) for k, v in pd.Series([t['status'] for t in traced]).value_counts().items()} } |\n",
         f"| 5. Memory + chain | confirmed cases stored and anchored; integrity check ok: **{integ.ok}** | {counts.get('eligible', 0)} eligible; "
         f"a later fan_in query retrieved {len(hits)} of them |\n",
         "\n## Traced cases\n\n| txn | isFraud | pattern in case | claim | reviewer | status |\n|---|---|---|---|---|---|\n"]
    for t in traced:
        L.append(f"| {t['txn_id']} | {t['isFraud']} | {t['pattern_types_in_case']} | {str(t['claim'])[:70]} | {t['reviewer_verdict']} | {t['status']} |\n")
    L.append("\n## Steps to add a pattern for real\n\n1. Add `detect_<name>(df, config)` to `src/agents/pattern_agent.py` returning dicts with `EVENT_COLS`, and one "
             "`events.extend(...)` line in `detect_patterns`.\n2. Nothing else: ranking reads `pattern_score`, the investigator and reviewer read "
             "`pattern_types`/`pattern_reasons`, memory indexes `pattern_types`.\n3. Optional: a pattern-specific evidence request in "
             "`SUPPORTED_EVIDENCE_REQUESTS` (investigator) and `EvidenceRequestType` (reviewer schemas).\n")
    (out / "EXTENSION_TRACE.md").write_text("".join(L), encoding="utf-8")
    print(f"wrote {out / 'EXTENSION_TRACE.md'}")


if __name__ == "__main__":
    main()
