"""Data entry: check one hand-typed transaction with the team's pipeline and say what it is.

The transaction goes through the same stages as everything else, unchanged:
    features      add_leak_free_features over the two accounts' earlier activity (Ziad)
    anomaly       the saved models; the blend w * to_unit_rank(gb) + (1 - w) * to_unit_rank(iso) is taken
                  over the validation period plus this transaction, i.e. the anomaly agent's own scoring
                  of that batch (Ziad)
    patterns      detect_patterns over the accounts' activity including this transaction (Youssef)
    ranking       merge_anomaly_and_pattern + score_and_sort_candidates with the validated alpha (Ziad)
    investigation run_pipeline, Setup D: investigator, reviewer, verified memory (Rina, Freedy, Jana)

History comes from a monitoring run that has data loaded (its earlier transactions of the same
accounts); without one, the accounts are treated as new.
"""

from __future__ import annotations

import secrets
import time
from typing import Any

import numpy as np
import pandas as pd

from src.monitor.engine import HISTORY_COLS, CAND_COLS, MonitorService, Stream, _jsonable
from src.monitor.schema import Mapping, clean_transactions

FIELDS = ("step", "timestamp", "type", "amount", "nameOrig", "nameDest")


def _validation_scores(svc: MonitorService) -> pd.DataFrame:
    path = svc.ws.anomaly / "val_anomaly_scores.parquet"
    key = path.stat().st_mtime if path.exists() else None
    cached = getattr(svc, "_val_scores", None)
    if cached is None or cached[0] != key:
        df = pd.read_parquet(path, columns=["setup_a_gb_prob", "iso_anomaly_score"]) if key else pd.DataFrame(columns=["setup_a_gb_prob", "iso_anomaly_score"])
        svc._val_scores = (key, df)  # type: ignore[attr-defined]
    return svc._val_scores[1]  # type: ignore[attr-defined]


def example(stream: Stream, kind: str) -> dict[str, Any]:
    """A real transaction from a run's data to pre-fill the form (labelled fraud or normal)."""
    df = stream.df
    if df is None:
        raise ValueError("This run's data is not loaded.")
    pool = df
    if "isFraud" in df.columns:
        lab = pd.to_numeric(df["isFraud"], errors="coerce").fillna(0)
        pool = df[lab == (1 if kind == "fraud" else 0)]
    if kind != "fraud":
        pool = pool[pool["type"].isin(["TRANSFER", "CASH_OUT"])] if len(pool) else pool
    if pool.empty:
        raise ValueError(f"No {kind} transactions in this run.")
    r = pool.iloc[secrets.randbelow(len(pool))]
    out = {"step": int(r["step"]), "type": str(r["type"]), "amount": float(r["amount"]),
           "nameOrig": str(r["nameOrig"]), "nameDest": str(r["nameDest"]), "txn_id": str(r["txn_id"])}
    out["timestamp"] = stream.hour_time(int(r["step"]))
    if "isFraud" in r.index and pd.notna(r["isFraud"]):
        out["label"] = int(r["isFraud"])
    return out


def check_transaction(svc: MonitorService, fields: dict[str, Any], stream: Stream | None = None,
                      exclude_txn_id: str | None = None) -> dict[str, Any]:
    from src.agents.anomaly_agent import to_unit_rank
    from src.agents.pattern_agent import detect_patterns
    from src.agents.ranking import merge_anomaly_and_pattern, score_and_sort_candidates
    from src.data.features import add_leak_free_features
    from src.orchestrator import run_pipeline

    t0 = time.perf_counter()
    scorer = svc.scorer()
    raw = pd.DataFrame([{k: fields.get(k) for k in FIELDS if fields.get(k) not in (None, "")}])
    for k in ("amount", "nameOrig", "nameDest"):
        if k not in raw.columns:
            raise ValueError(f"Fill in {k}.")
    if "step" not in raw.columns and "timestamp" not in raw.columns:
        if stream is not None and stream.meta.current_step is not None:
            raw["step"] = stream.meta.current_step  # "now" in that run's data time
        else:
            raw["step"] = 1
    start = stream.meta.start_time if stream is not None else None
    mp = {k: (k if k in raw.columns else None) for k in ("step", "timestamp", "type", "amount", "nameOrig", "nameDest")}
    if mp["step"] and mp["timestamp"]:
        mp["timestamp"] = None
    if mp["timestamp"] and not start:
        raise ValueError("This run has no calendar time; enter an hour step instead of a date.")
    if mp["timestamp"]:  # place the time on the run's hour clock
        ts = pd.Timestamp(raw["timestamp"].iloc[0])
        raw["step"] = int((ts - pd.Timestamp(start).floor("h")) // pd.Timedelta(hours=1)) + 1
        mp["step"], mp["timestamp"] = "step", None
    res = clean_transactions(raw, Mapping.from_dict(mp), start, id_prefix="ENTRY_")
    row = res.df.iloc[[0]].copy()
    row["txn_id"] = f"ENTRY_{secrets.token_hex(4)}"
    t = int(row["step"].iloc[0])

    # earlier activity of the two accounts (and, for the investigator, their counterparties)
    hist_accounts = row.iloc[0:0][HISTORY_COLS]  # empty, but with the right column types
    hist_inv = hist_accounts
    if stream is not None and stream.df is not None and stream.index is not None:
        df = stream.df
        step = df["step"].to_numpy()
        accts = {row["nameOrig"].iloc[0], row["nameDest"].iloc[0]}
        r1 = stream.index.rows(accts)
        r1 = r1[step[r1] <= t]
        if exclude_txn_id:
            r1 = r1[df["txn_id"].to_numpy()[r1] != exclude_txn_id]
        hist_accounts = df.iloc[r1][HISTORY_COLS]
        hop = (set(hist_accounts["nameOrig"]) | set(hist_accounts["nameDest"])) - accts
        r2 = stream.index.rows(hop) if hop else np.zeros(0, dtype=np.int64)
        r2 = r2[step[r2] <= t]
        if exclude_txn_id:
            r2 = r2[df["txn_id"].to_numpy()[r2] != exclude_txn_id]
        hist_inv = df.iloc[np.union1d(r1, r2)][HISTORY_COLS]

    # Ziad: leak-free features over earlier rows; the entry goes last within its hour
    combined_rows = pd.concat([hist_accounts, row[HISTORY_COLS]], ignore_index=True)
    feats = add_leak_free_features(combined_rows)
    me = feats[feats["txn_id"] == row["txn_id"].iloc[0]]
    ms = scorer.model_scores(me)
    val = _validation_scores(svc)
    gb_all = np.append(val["setup_a_gb_prob"].to_numpy(float), ms["setup_a_gb_prob"].iloc[0])
    iso_all = np.append(val["iso_anomaly_score"].to_numpy(float), ms["iso_anomaly_score"].iloc[0])
    combined = float(scorer.w * to_unit_rank(gb_all)[-1] + (1 - scorer.w) * to_unit_rank(iso_all)[-1])

    # Youssef: patterns over the accounts' activity including this transaction
    events, flags = detect_patterns(combined_rows[["txn_id", "step", "type", "amount", "nameOrig", "nameDest"]],
                                    scorer.pattern_config, require_txn_id=True, id_prefix="EV_ENTRY")
    my_flags = flags[flags["txn_id"] == row["txn_id"].iloc[0]]
    my_events = events[events["txn_ids"].apply(lambda ids: row["txn_id"].iloc[0] in set(map(str, ids)))] if len(events) else events

    # Ziad: ranking score with the validated alpha
    anomaly_df = row.assign(setup_a_gb_prob=ms["setup_a_gb_prob"].to_numpy(), setup_a_pred=ms["setup_a_pred"].to_numpy(),
                            iso_anomaly_score=ms["iso_anomaly_score"].to_numpy(), combined_anomaly_score=combined)
    ranked = score_and_sort_candidates(merge_anomaly_and_pattern(anomaly_df, my_flags), alpha=scorer.alpha)
    ranked["source"] = np.where(ranked["pattern_score"] > 0, "both", "anomaly")

    # Rina + Freedy + Jana: investigation with verified memory
    mem = svc.memory.mem
    hooks = {"memory_retriever": mem.retrieve} if mem is not None else {}
    history = pd.concat([hist_inv, row[HISTORY_COLS]], ignore_index=True)
    res_p = run_pipeline(ranked[[c for c in CAND_COLS if c in ranked.columns]], history, setup="D",
                         llm_client=svc.llm(), out_dir=None, **hooks)
    record = _jsonable(res_p.records[0])
    status = record.get("status")
    verdict = "alert" if status == "APPROVED_FOR_ALERT" else "review" if status == "ESCALATED" else "cleared"

    from src.evaluation.metrics import explanation_scores

    return {
        "verdict": verdict,
        "transaction": {k: (row[k].iloc[0].item() if hasattr(row[k].iloc[0], "item") else row[k].iloc[0])
                        for k in ("txn_id", "step", "type", "amount", "nameOrig", "nameDest")},
        "time": stream.hour_time(t) if stream is not None else None,
        "context": {"stream": stream.meta.name if stream is not None else None,
                    "sender_history": int((hist_accounts["nameOrig"] == row["nameOrig"].iloc[0]).sum() + (hist_accounts["nameDest"] == row["nameOrig"].iloc[0]).sum()),
                    "receiver_history": int((hist_accounts["nameOrig"] == row["nameDest"].iloc[0]).sum() + (hist_accounts["nameDest"] == row["nameDest"].iloc[0]).sum())},
        "scores": {
            "gb_probability": float(ms["setup_a_gb_prob"].iloc[0]),
            "setup_a_flag": int(ms["setup_a_pred"].iloc[0]),
            "gb_threshold": scorer.gb_threshold,
            "combined_anomaly_score": combined,
            "pattern_score": float(ranked["pattern_score"].iloc[0]),
            "ranking_score": float(ranked["ranking_score"].iloc[0]),
            "alpha": scorer.alpha, "blend_w": scorer.w, "validation_rows": int(len(val)),
        },
        "patterns": [{"type": e["pattern_type"], "score": float(e["pattern_score"]), "reason": str(e["reason"]),
                      "transactions": len(e["txn_ids"])} for _, e in my_events.iterrows()],
        "features": {k: (None if pd.isna(v) else float(v)) for k, v in me.iloc[0].items()
                     if k in ("hour_of_day", "time_since_prev_orig", "is_first_orig_txn", "amt_to_orig_prev_mean",
                              "orig_dest_prior_count", "dest_prior_in_count", "orig_prior_txn_count", "orig_cnt_24", "dest_in_cnt_24")},
        "record": record,
        "explanation": explanation_scores(record),
        "seconds": round(time.perf_counter() - t0, 2),
    }
