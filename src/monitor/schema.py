"""Uploaded transaction files: column detection, mapping and cleaning.

The cleaning follows the team's PaySim preparation (src/data/Inspect_and_split.py): balance columns
and the bank's own fraud flag are never used, rows are sorted by time with the original order as
tie-breaker, and every row gets a stable unique transaction id. An optional label column is kept
only to show how well alerts matched known outcomes; the agents never see it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any

import numpy as np
import pandas as pd

# fields the models need -> common column names in bank / payment exports
ALIASES: dict[str, list[str]] = {
    "step": ["step", "hour", "time_step", "timestep"],
    "timestamp": ["timestamp", "datetime", "date_time", "transaction_time", "trans_date_trans_time", "created_at",
                  "event_time", "time", "date", "trans_date", "transaction_date"],
    "type": ["type", "txn_type", "transaction_type", "trans_type", "category", "channel", "payment_type"],
    "amount": ["amount", "amt", "value", "transaction_amount", "txn_amount", "amount_usd"],
    "nameOrig": ["nameorig", "sender", "sender_account", "source_account", "from_account", "orig", "origin",
                 "payer", "account_id", "account", "customer_id", "cc_num", "src_account"],
    "nameDest": ["namedest", "receiver", "recipient", "receiver_account", "destination", "dest_account",
                 "to_account", "payee", "merchant", "beneficiary", "dst_account"],
    "isFraud": ["isfraud", "is_fraud", "fraud", "label", "fraud_label", "target"],
}
REQUIRED = ("amount", "nameOrig", "nameDest")
LEAKY = ("oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest", "isFlaggedFraud")
PAYSIM_TYPES = {"CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"}
MAX_STEPS = 90_000  # feature windows need step < 100000 (src/data/features.py)


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def guess_mapping(columns: list[str]) -> dict[str, str | None]:
    """Best guess of which column holds each field (exact alias match first, then containment)."""
    normed = {c: _norm(c) for c in columns}
    used: set[str] = set()
    out: dict[str, str | None] = {}
    for fld, names in ALIASES.items():
        hit = None
        for alias in names:
            a = _norm(alias)
            hit = next((c for c, n in normed.items() if n == a and c not in used), None)
            if hit:
                break
        if hit is None and fld not in ("timestamp", "step"):
            for alias in names:
                a = _norm(alias)
                if len(a) >= 4:
                    hit = next((c for c, n in normed.items() if a in n and c not in used), None)
                if hit:
                    break
        out[fld] = hit
        if hit:
            used.add(hit)
    if out["step"] and out["timestamp"]:
        out["timestamp"] = None  # an explicit step column wins
    return out


def is_paysim(columns: list[str]) -> bool:
    return {"step", "type", "amount", "nameOrig", "nameDest"} <= set(columns)


@dataclass
class Mapping:
    amount: str
    nameOrig: str
    nameDest: str
    step: str | None = None
    timestamp: str | None = None
    type: str | None = None
    isFraud: str | None = None

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Mapping":
        clean = {k: (v or None) for k, v in d.items() if k in cls.__dataclass_fields__}
        missing = [f for f in REQUIRED if not clean.get(f)]
        if missing:
            raise ValueError(f"Map a column to: {', '.join(missing)}")
        if not clean.get("step") and not clean.get("timestamp"):
            raise ValueError("Map either a time-step column or a date/time column")
        return cls(**clean)  # type: ignore[arg-type]

    def columns(self) -> list[str]:
        return [c for c in (self.step, self.timestamp, self.type, self.amount, self.nameOrig, self.nameDest, self.isFraud) if c]


@dataclass
class CleanResult:
    df: pd.DataFrame
    dropped: dict[str, int] = field(default_factory=dict)
    has_labels: bool = False
    time_mode: str = "step"  # "step" (hours) or "timestamp"
    start_time: str | None = None


def _to_label(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s.astype("Int8")
    num = pd.to_numeric(s, errors="coerce")
    txt = s.astype(str).str.strip().str.lower()
    num = num.where(num.notna(), txt.map({"true": 1, "yes": 1, "fraud": 1, "false": 0, "no": 0, "legit": 0, "legitimate": 0}))
    return (num > 0).astype("Int8").where(num.notna())


def clean_transactions(raw: pd.DataFrame, mapping: Mapping, start_time: str | None = None, id_prefix: str = "TX_") -> CleanResult:
    """Map, validate and clean an uploaded table into the pipeline's transaction schema."""
    dropped: dict[str, int] = {}
    df = pd.DataFrame({"_orig_idx": np.arange(len(raw))})
    df["amount"] = pd.to_numeric(raw[mapping.amount], errors="coerce").to_numpy()
    df["nameOrig"] = raw[mapping.nameOrig].astype(str).str.strip().to_numpy()
    df["nameDest"] = raw[mapping.nameDest].astype(str).str.strip().to_numpy()
    if mapping.type:
        t = raw[mapping.type].astype(str).str.strip().str.upper().str.replace(r"[\s-]+", "_", regex=True)
        df["type"] = t.to_numpy()
    else:
        df["type"] = "UNKNOWN"

    time_mode = "step"
    start = pd.Timestamp(start_time) if start_time else None
    if mapping.step:
        df["step"] = pd.to_numeric(raw[mapping.step], errors="coerce").to_numpy()
        if start is not None:
            df["timestamp"] = start + pd.to_timedelta(df["step"] - 1, unit="h")
    else:
        time_mode = "timestamp"
        ts = pd.to_datetime(raw[mapping.timestamp], errors="coerce", utc=True).dt.tz_convert(None)
        df["timestamp"] = ts.to_numpy()
        base = ts.min().floor("h") if ts.notna().any() else pd.Timestamp("1970-01-01")
        start = base
        df["step"] = ((ts - base) // pd.Timedelta(hours=1) + 1).to_numpy()

    if mapping.isFraud:
        df["isFraud"] = _to_label(raw[mapping.isFraud]).to_numpy()

    bad = df["amount"].isna() | df["step"].isna() | (df["nameOrig"] == "") | (df["nameDest"] == "") | \
        df["nameOrig"].isin(["nan", "None"]) | df["nameDest"].isin(["nan", "None"])
    if bad.any():
        dropped["missing or unreadable values"] = int(bad.sum())
        df = df[~bad]
    neg = df["amount"] < 0
    if neg.any():
        dropped["negative amounts"] = int(neg.sum())
        df = df[~neg]
    if df.empty:
        raise ValueError("No usable rows after cleaning: check the column mapping.")
    df["step"] = df["step"].astype(np.int64)
    if df["step"].min() < 0:
        raise ValueError("Time steps must not be negative.")
    if df["step"].max() >= MAX_STEPS:
        raise ValueError(f"The data spans {int(df['step'].max())} hours; the monitor supports up to {MAX_STEPS} (about 10 years).")

    # same order rule as the team's cleaning: by time, original row order breaks ties
    df = df.sort_values(["step", "_orig_idx"], kind="mergesort").reset_index(drop=True)
    df.insert(0, "txn_id", id_prefix + pd.Series(df["_orig_idx"].to_numpy()).astype(str).str.zfill(7))
    df = df.drop(columns=["_orig_idx"])
    has_labels = "isFraud" in df and df["isFraud"].notna().any()
    return CleanResult(df=df, dropped=dropped, has_labels=bool(has_labels), time_mode=time_mode,
                       start_time=start.isoformat() if start is not None else None)


def preview(raw: pd.DataFrame, n: int = 5) -> dict[str, Any]:
    cols = [str(c) for c in raw.columns]
    sample = raw.head(n).astype(object).where(raw.head(n).notna(), None)
    return {
        "columns": cols,
        "sample": sample.to_dict("records"),
        "guess": guess_mapping(cols),
        "paysim": is_paysim(cols),
        "ignored": [c for c in cols if c in LEAKY],
    }
