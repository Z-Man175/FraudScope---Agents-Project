"""Live transaction monitor: uploads are replayed hour by hour, pushed transactions are checked as
they arrive, and every flag carries the agents' explanation and confidence.

Per stream:
    prepare   clean (schema.py) -> team's leak-free features (src/data/features.py) -> anomaly
              scores from the trained models (scoring.py) -> pattern events (src/agents/pattern_agent.py)
    replay    hour t: new transactions + pattern events completed at t -> ranking score -> candidates
              above the validated threshold -> investigator + reviewer with verified memory
              (src/orchestrator.run_pipeline, setup D) -> alerts
    decide    an analyst confirms or dismisses an alert; the outcome is written to verified memory

The features only ever look at earlier rows, so computing them for a whole upload at once gives the
same values a transaction would get live. A pattern event becomes visible at the hour of its last
transaction, which is when a live detector could first have seen it.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import secrets
import threading
import time
import traceback
from typing import Any, Callable

import numpy as np
import pandas as pd

from src.cli import Workspace
from src.monitor.schema import Mapping, clean_transactions, preview
from src.monitor.scoring import ModelsMissing, Scorer

HISTORY_COLS = ["txn_id", "step", "type", "amount", "nameOrig", "nameDest"]
CAND_COLS = ["txn_id", "step", "type", "amount", "nameOrig", "nameDest", "setup_a_gb_prob", "setup_a_pred",
             "iso_anomaly_score", "combined_anomaly_score", "pattern_score", "pattern_types", "pattern_flag_count",
             "pattern_reasons", "pattern_event_ids", "source", "ranking_score", "rank"]
LIVE_PATTERN_WINDOW = 72  # hours of history the live pattern check looks back over
HISTORY_ROW_CAP = 250_000


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _jsonable(obj: Any) -> Any:
    from src.evaluation.harness import _jsonable as j

    return j(obj)


# ============================================================================ account index

class AccountIndex:
    """Row lookup by account (as sender or receiver) without a dict per account."""

    def __init__(self, df: pd.DataFrame) -> None:
        names = pd.concat([df["nameOrig"], df["nameDest"]], ignore_index=True)
        codes, self.uniques = pd.factorize(names)
        n = len(df)
        self.co, self.cd = codes[:n], codes[n:]
        self.so = np.argsort(self.co, kind="stable")
        self.sd = np.argsort(self.cd, kind="stable")
        self.co_sorted, self.cd_sorted = self.co[self.so], self.cd[self.sd]

    def rows(self, accounts: set[str] | list[str]) -> np.ndarray:
        codes = self.uniques.get_indexer(list(accounts))
        codes = codes[codes >= 0]
        if codes.size == 0:
            return np.zeros(0, dtype=np.int64)
        parts = []
        for srt, order in ((self.co_sorted, self.so), (self.cd_sorted, self.sd)):
            lo = np.searchsorted(srt, codes, side="left")
            hi = np.searchsorted(srt, codes, side="right")
            for a, b in zip(lo, hi):
                if b > a:
                    parts.append(order[a:b])
        return np.unique(np.concatenate(parts)) if parts else np.zeros(0, dtype=np.int64)


# ============================================================================ memory

class MonitorMemory:
    """Verified memory for the monitor: seeded from confirmed training-period cases, then grown by
    analyst decisions. Anchored on a running chain if one is configured, else on a file mirror."""

    def __init__(self, ws: Workspace) -> None:
        self.ws = ws
        self.dir = ws.outputs / "monitor" / "memory"
        self.mem = None
        self.state = "not_started"
        self.detail = ""
        self.chain_name = ""
        self.lock = threading.Lock()
        self._thread: threading.Thread | None = None

    def ensure(self) -> None:
        with self.lock:
            if self._thread is None:
                self._thread = threading.Thread(target=self._init, name="monitor-memory", daemon=True)
                self._thread.start()

    def wait(self, timeout: float | None = None) -> None:
        self.ensure()
        if self._thread:
            self._thread.join(timeout)

    def _init(self) -> None:
        try:
            from src.memory import MemoryPolicy, VerifiedMemory
            from src.memory.embeddings import get_embedder

            self.dir.mkdir(parents=True, exist_ok=True)
            self.state, self.detail = "loading", "opening the memory store"
            chain = None
            if os.environ.get("FRAUDSCOPE_MONITOR_CHAIN") == "web3":
                from src.chain.client import Web3Chain

                chain = Web3Chain(network=os.environ.get("FRAUDSCOPE_MONITOR_NETWORK", "localhost"))
            if chain is None:
                from src.chain import FileMirrorChain

                chain = FileMirrorChain(self.dir / "chain_mirror.jsonl")
            self.chain_name = getattr(chain, "name", type(chain).__name__)
            try:
                emb = get_embedder(os.environ.get("FRAUDSCOPE_MONITOR_EMBEDDER", "minilm"))
                emb.embed(["warm up"])
            except Exception:
                emb = get_embedder("hashing")
            policy = MemoryPolicy(authorized_verifiers={"ground_truth_oracle", "confirmation_oracle", "analyst"})
            mem = VerifiedMemory(f"sqlite:///{(self.dir / 'memory.db').as_posix()}", chain=chain, embedder=emb,
                                 policy=policy, org_key=hashlib.sha256(b"fraudscope-monitor").digest())
            if mem.counts().get("eligible", 0) == 0:
                self._seed(mem)
            mem.frozen = False
            self.mem = mem
            self.state, self.detail = "ready", f"{mem.counts().get('eligible', 0)} verified cases"
        except Exception as exc:  # the monitor still runs, just without memory hints
            self.state, self.detail = "unavailable", f"{type(exc).__name__}: {exc}"

    def _seed(self, mem) -> None:
        from src.evaluation.harness import build_seed_candidates, seed_memory
        from src.orchestrator import LLMClient, LLMConfig

        train_p = self.ws.processed / "train_raw_clean.parquet"
        if not train_p.exists():
            self.detail = "no training data to seed from; memory starts empty"
            return
        self.state, self.detail = "seeding", "learning from confirmed training-period cases"
        train = pd.read_parquet(train_p, columns=HISTORY_COLS + ["isFraud"])
        flags_p = self.ws.pattern / "train_pattern_flags.parquet"
        flags = pd.read_parquet(flags_p) if flags_p.exists() else None
        seed = build_seed_candidates(train, n_fraud=300, n_legit=300, seed=42, exclude_txn_ids=set(), pattern_flags=flags)
        # only the seed accounts' own history is needed for their investigations
        idx = AccountIndex(train)
        rows = idx.rows(set(seed["nameOrig"]) | set(seed["nameDest"]))
        hist = train.iloc[rows]
        client = LLMClient(LLMConfig(log_path=self.dir / "llm_seed_calls.jsonl"))
        seed_memory(mem, seed, hist, client)

    def info(self) -> dict[str, Any]:
        counts = self.mem.counts() if self.mem is not None else {}
        return {"state": self.state, "detail": self.detail, "chain": self.chain_name, "counts": counts}


# ============================================================================ stream

@dataclass
class StreamMeta:
    id: str
    name: str
    kind: str  # "replay" (uploaded file) or "live" (pushed transactions)
    created_at: str
    status: str = "preparing"  # preparing | ready | running | paused | done | stopped | failed | interrupted
    phase: str = ""
    mapping: dict[str, Any] = field(default_factory=dict)
    source_file: str | None = None
    time_mode: str = "step"
    start_time: str | None = None
    has_labels: bool = False
    speed: float = 0.3  # seconds per hour of data in a replay (0 = as fast as possible)
    max_cases_per_hour: int = 10
    first_step: int | None = None
    last_step: int | None = None
    current_step: int | None = None
    rows_total: int = 0
    rows_seen: int = 0
    dropped: dict[str, int] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=lambda: {"candidates": 0, "investigated": 0, "alerts": 0,
                                                             "review": 0, "cleared": 0,
                                                             "pattern_events": 0, "true_alerts": 0, "labelled_fraud_seen": 0})
    error: str | None = None
    finished_at: str | None = None


class Stream:
    def __init__(self, service: "MonitorService", meta: StreamMeta) -> None:
        self.svc = service
        self.meta = meta
        self.dir = service.root / "streams" / meta.id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.df: pd.DataFrame | None = None
        self.events: pd.DataFrame | None = None
        self.index: AccountIndex | None = None
        self.step_bounds: dict[int, tuple[int, int]] = {}
        self.pattern_info: dict[str, list[int]] = {}  # txn_id -> revealed event rows
        self.investigated: set[str] = set()
        self.cases: dict[str, dict[str, Any]] = {}
        self.order: list[str] = []
        self.decisions: dict[str, dict[str, Any]] = {}
        self.series: list[dict[str, Any]] = []
        self.seen_events: set[tuple] = set()
        self._thread: threading.Thread | None = None
        self._pause = threading.Event()
        self._stop = threading.Event()
        self._live_queue: list[pd.DataFrame] = []
        self._live_wake = threading.Event()
        self._last_meta_write = 0.0

    # ------------------------------------------------------------------ persistence
    def save_meta(self, force: bool = False) -> None:
        if not force and time.monotonic() - self._last_meta_write < 0.5:
            return
        self._last_meta_write = time.monotonic()
        tmp = self.dir / "meta.json.tmp"
        with self.lock:
            tmp.write_text(json.dumps({"meta": asdict(self.meta), "series": self.series[-5000:]}), encoding="utf-8")
        os.replace(tmp, self.dir / "meta.json")

    def _append_case(self, entry: dict[str, Any]) -> None:
        with (self.dir / "cases.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, default=str) + "\n")

    @classmethod
    def load(cls, service: "MonitorService", d: Path) -> "Stream | None":
        try:
            raw = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        meta = StreamMeta(**{k: v for k, v in raw["meta"].items() if k in StreamMeta.__dataclass_fields__})
        s = cls(service, meta)
        s.series = raw.get("series", [])
        if (d / "cases.jsonl").exists():
            for line in (d / "cases.jsonl").read_text(encoding="utf-8").splitlines():
                if line.strip():
                    e = json.loads(line)
                    s.cases[e["case_id"]] = e
                    s.order.append(e["case_id"])
                    s.investigated.add(e["txn_id"])
        if (d / "decisions.json").exists():
            s.decisions = json.loads((d / "decisions.json").read_text(encoding="utf-8"))
        if meta.status in ("preparing", "running", "paused"):
            meta.status = "interrupted"
            meta.phase = "The server stopped while this stream was active."
        return s

    # ------------------------------------------------------------------ time helpers
    def hour_time(self, step: int | None) -> str | None:
        if step is None or not self.meta.start_time:
            return None
        return (pd.Timestamp(self.meta.start_time) + pd.Timedelta(hours=int(step) - 1)).isoformat()

    # ------------------------------------------------------------------ preparation (replay)
    def prepare_file(self, path: Path, mapping: Mapping, start_time: str | None) -> None:
        from src.agents.pattern_agent import detect_patterns
        from src.data.features import add_leak_free_features

        m = self.meta
        try:
            m.phase = "Reading the file"
            self.save_meta(True)
            raw = pd.read_csv(path, usecols=mapping.columns(), low_memory=False)
            m.phase = "Cleaning (team rules: no balance columns, time order, unique ids)"
            res = clean_transactions(raw, mapping, start_time, id_prefix=f"{m.id}_")
            del raw
            df = res.df
            m.dropped, m.has_labels, m.time_mode, m.start_time = res.dropped, res.has_labels, res.time_mode, res.start_time
            m.rows_total = int(len(df))
            m.first_step, m.last_step = int(df["step"].min()), int(df["step"].max())
            self.save_meta(True)

            m.phase = f"Computing leak-free account features for {len(df):,} transactions"
            self.save_meta(True)
            feats = add_leak_free_features(df)
            m.phase = "Scoring with the trained anomaly models"
            self.save_meta(True)
            scorer = self.svc.scorer()
            scores = scorer.model_scores(feats)
            keep = [c for c in ("txn_id", "step", "type", "amount", "nameOrig", "nameDest", "isFraud", "timestamp") if c in feats]
            df = pd.concat([feats[keep], scores], axis=1)
            del feats

            m.phase = "Detecting multi-transaction patterns"
            self.save_meta(True)
            events, _ = detect_patterns(df[["txn_id", "step", "type", "amount", "nameOrig", "nameDest"]],
                                        scorer.pattern_config, require_txn_id=True, id_prefix=f"EV_{m.id}")
            self._set_data(df, events)
            m.phase = "Waiting for the verified memory"
            self.save_meta(True)
            self.svc.memory.wait()
            m.status, m.phase = "ready", ""
            self.save_meta(True)
        except Exception as exc:
            m.status, m.error, m.phase = "failed", f"{type(exc).__name__}: {exc}", ""
            (self.dir / "error.log").write_text(traceback.format_exc(), encoding="utf-8")
            self.save_meta(True)

    def _set_data(self, df: pd.DataFrame, events: pd.DataFrame) -> None:
        df = df.sort_values(["step"], kind="mergesort").reset_index(drop=True)
        steps = df["step"].to_numpy()
        uniq, first = np.unique(steps, return_index=True)
        ends = list(first[1:]) + [len(df)]
        self.step_bounds = {int(s): (int(a), int(b)) for s, a, b in zip(uniq, first, ends)}
        self.df = df
        self.index = AccountIndex(df)
        self.events = events
        self.meta.counts["pattern_events"] = 0

    # ------------------------------------------------------------------ control
    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            self._pause.clear()
            return
        self._stop.clear()
        self._pause.clear()
        target = self._run_replay if self.meta.kind == "replay" else self._run_live
        self._thread = threading.Thread(target=target, name=f"monitor-{self.meta.id}", daemon=True)
        self._thread.start()

    def pause(self) -> None:
        self._pause.set()
        self.meta.status = "paused"
        self.save_meta(True)

    def stop(self) -> None:
        self._stop.set()
        self._pause.clear()
        self._live_wake.set()

    # ------------------------------------------------------------------ replay loop
    def _run_replay(self) -> None:
        m = self.meta
        try:
            if self.df is None:
                raise RuntimeError("This stream's data is not loaded; upload the file again.")
            m.status = "running"
            self.save_meta(True)
            reveal: dict[int, list[int]] = {}
            if self.events is not None and len(self.events):
                for i, ws_end in enumerate(self.events["window_end"].to_numpy()):
                    reveal.setdefault(int(ws_end), []).append(i)
            start_step = (m.current_step + 1) if m.current_step is not None else m.first_step
            for t in sorted(s for s in self.step_bounds if s >= (start_step or 0)):
                while self._pause.is_set() and not self._stop.is_set():
                    time.sleep(0.2)
                if self._stop.is_set():
                    m.status = "stopped"
                    break
                t0 = time.perf_counter()
                a, b = self.step_bounds[t]
                self._process_hour(t, np.arange(a, b), reveal.get(t, []))
                spare = m.speed - (time.perf_counter() - t0)
                if spare > 0:
                    time.sleep(spare)
            else:
                m.status = "done"
            m.finished_at = _now()
        except Exception as exc:
            m.status, m.error = "failed", f"{type(exc).__name__}: {exc}"
            (self.dir / "error.log").write_text(traceback.format_exc(), encoding="utf-8")
        self.save_meta(True)

    # ------------------------------------------------------------------ live ingest
    def ingest(self, rows: list[dict[str, Any]]) -> dict[str, Any]:
        if self.meta.kind != "live":
            raise ValueError("Transactions can only be pushed to a live stream.")
        raw = pd.DataFrame(rows)
        if raw.empty:
            return {"accepted": 0}
        cols = list(raw.columns)
        mp = {k: (k if k in cols else None) for k in ("step", "timestamp", "type", "amount", "nameOrig", "nameDest", "isFraud")}
        if mp["step"] and mp["timestamp"]:
            mp["timestamp"] = None
        mapping = Mapping.from_dict(mp)
        with self.lock:
            offset = self.meta.rows_total
        res = clean_transactions(raw, mapping, self.meta.start_time, id_prefix=f"{self.meta.id}_")
        df = res.df
        df["txn_id"] = [f"{self.meta.id}_{offset + i:07d}" for i in range(len(df))]
        if "txn_id" in raw.columns:
            df["external_id"] = raw["txn_id"].astype(str).iloc[: len(df)].to_numpy()
        with self.lock:
            if self.meta.start_time is None and res.start_time:
                self.meta.start_time = res.start_time
            self.meta.time_mode = res.time_mode
            self.meta.has_labels = self.meta.has_labels or res.has_labels
            self.meta.rows_total += len(df)
            self._live_queue.append(df)
        self._live_wake.set()
        return {"accepted": int(len(df)), "dropped": res.dropped, "first_txn_id": df["txn_id"].iloc[0]}

    def _run_live(self) -> None:
        from src.agents.pattern_agent import detect_patterns
        from src.data.features import add_leak_free_features

        m = self.meta
        m.status = "running"
        self.save_meta(True)
        try:
            while not self._stop.is_set():
                self._live_wake.wait(1.0)
                self._live_wake.clear()
                with self.lock:
                    batch = pd.concat(self._live_queue, ignore_index=True) if self._live_queue else None
                    self._live_queue = []
                if batch is None:
                    continue
                scorer = self.svc.scorer()
                base = self.df if self.df is not None else batch.iloc[0:0]
                # features for the new rows from their own accounts' history only (exact: every
                # feature groups by sender, receiver or the pair)
                involved = base[base["nameOrig"].isin(set(batch["nameOrig"])) | base["nameDest"].isin(set(batch["nameDest"]))]
                sub = pd.concat([involved[[c for c in batch.columns if c in involved.columns]], batch], ignore_index=True)
                feats = add_leak_free_features(sub)
                feats = feats[feats["txn_id"].isin(set(batch["txn_id"]))]
                scores = scorer.model_scores(feats)
                new = pd.concat([feats[[c for c in batch.columns if c in feats.columns]], scores], axis=1)
                full = pd.concat([base, new], ignore_index=True) if len(base) else new.reset_index(drop=True)
                tmax = int(full["step"].max())
                window = full[full["step"] >= tmax - LIVE_PATTERN_WINDOW]
                events, _ = detect_patterns(window[["txn_id", "step", "type", "amount", "nameOrig", "nameDest"]],
                                            scorer.pattern_config, require_txn_id=True, id_prefix=f"EV_{m.id}_{tmax}")
                new_ids = set(new["txn_id"])
                fresh = []
                for i, ev in events.iterrows():
                    key = (ev["pattern_type"], ev["primary_account"], int(ev["window_start"]))
                    if key not in self.seen_events and new_ids & set(ev["txn_ids"]):
                        self.seen_events.add(key)
                        fresh.append(i)
                with self.lock:
                    self._set_data(full, events)
                    if m.first_step is None:
                        m.first_step = int(full["step"].min())
                    m.last_step = tmax
                steps = sorted(int(s) for s in new["step"].unique())
                for t in steps:
                    a, b = self.step_bounds[t]
                    idx = np.arange(a, b)
                    idx = idx[self.df["txn_id"].iloc[idx].isin(new_ids).to_numpy()]
                    self._process_hour(t, idx, fresh if t == steps[-1] else [])
        except Exception as exc:
            m.status, m.error = "failed", f"{type(exc).__name__}: {exc}"
            (self.dir / "error.log").write_text(traceback.format_exc(), encoding="utf-8")
        else:
            m.status = "stopped"
            m.finished_at = _now()
        self.save_meta(True)

    # ------------------------------------------------------------------ one hour of data
    def _process_hour(self, t: int, row_idx: np.ndarray, revealed: list[int]) -> None:
        from src.orchestrator import run_pipeline

        m, df, scorer = self.meta, self.df, self.svc.scorer()
        assert df is not None

        from src.agents.pattern_agent import aggregate_transaction_flags
        from src.agents.ranking import rank_candidates

        # pattern events completed this hour become visible now (a live detector could not know earlier)
        pattern_txns: set[str] = set()
        if revealed and self.events is not None:
            for i in revealed:
                for tx in self.events.iloc[i]["txn_ids"]:
                    self.pattern_info.setdefault(str(tx), []).append(i)
                    pattern_txns.add(str(tx))
            m.counts["pattern_events"] += len(revealed)

        # this hour's batch: its new transactions plus those in patterns that just completed
        pool = set(row_idx.tolist())
        if pattern_txns:
            id_to_row = pd.Series(np.arange(len(df)), index=df["txn_id"].to_numpy())
            pool |= set(id_to_row.reindex(list(pattern_txns)).dropna().astype(int).tolist())
        batch = df.iloc[np.array(sorted(pool), dtype=np.int64)]
        batch = batch[~batch["txn_id"].isin(self.investigated)].reset_index(drop=True)
        n_cand = len(batch)
        cands = batch.iloc[0:0]
        if n_cand:
            # the team's stages, unchanged: anomaly blend (Ziad), pattern flags (Youssef), ranking (Ziad)
            anomaly_df = batch.assign(combined_anomaly_score=scorer.combined(batch))
            ev_idx = sorted({i for tx in batch["txn_id"] for i in self.pattern_info.get(tx, [])})
            ev = self.events.iloc[ev_idx] if (self.events is not None and ev_idx) else pd.DataFrame(columns=["event_id", "pattern_type", "txn_ids", "pattern_score", "reason"])
            flags = aggregate_transaction_flags(batch, ev)
            cands = rank_candidates(anomaly_df, flags, top_k=m.max_cases_per_hour, alpha=scorer.alpha)
            extra = [c for c in ("timestamp", "external_id", "isFraud") if c in batch.columns and c not in cands.columns]
            if extra:
                cands = cands.merge(batch[["txn_id"] + extra], on="txn_id", how="left")

        records: list[dict[str, Any]] = []
        if len(cands):
            hist = self._history_for(cands, t)
            mem = self.svc.memory.mem
            hooks: dict[str, Callable] = {"memory_retriever": mem.retrieve} if mem is not None else {}
            res = run_pipeline(cands[[c for c in CAND_COLS if c in cands.columns]], hist, setup="D",
                               llm_client=self.svc.llm(), out_dir=None, **hooks)
            records = [_jsonable(r) for r in res.records]

        n_alert = n_review = 0
        flagged_at = self.hour_time(t)
        by_id = cands.set_index("txn_id")
        for rec in records:
            tx = str(rec.get("txn_id"))
            row = by_id.loc[tx]
            status = rec.get("status")
            verdict = "alert" if status == "APPROVED_FOR_ALERT" else "review" if status == "ESCALATED" else "cleared"
            n_alert += verdict == "alert"
            n_review += verdict == "review"
            c = rec.get("case") or {}
            truth = None
            if m.has_labels and "isFraud" in row.index and pd.notna(row["isFraud"]):
                truth = int(row["isFraud"])
            entry = {
                "case_id": rec.get("case_id"), "txn_id": tx, "verdict": verdict, "status": status,
                "flagged_step": int(t), "flagged_at": flagged_at,
                "txn_step": int(row["step"]),
                "txn_time": (pd.Timestamp(row["timestamp"]).isoformat() if "timestamp" in row.index and pd.notna(row["timestamp"]) else self.hour_time(int(row["step"]))),
                "external_id": row.get("external_id") if "external_id" in row.index else None,
                "nameOrig": row["nameOrig"], "nameDest": row["nameDest"], "amount": float(row["amount"]), "type": row["type"],
                "confidence": c.get("confidence"), "claim": c.get("claim"),
                "evidence_for": c.get("evidence_for") or [], "evidence_against": c.get("evidence_against") or [],
                "reviewer_verdict": rec.get("reviewer_verdict"),
                "reviewer_reason": ((rec.get("review_history") or [{}])[-1] or {}).get("reason"),
                "pattern_types": row["pattern_types"], "source": row["source"], "ranking_score": float(row["ranking_score"]),
                "anomaly_score": float(row["combined_anomaly_score"]), "pattern_score": float(row["pattern_score"]),
                "memory_hints": len(c.get("memory_hints") or []), "truth": truth, "record": rec,
            }
            with self.lock:
                self.cases[entry["case_id"]] = entry
                self.order.append(entry["case_id"])
                self.investigated.add(tx)
                if truth == 1 and verdict != "cleared":
                    m.counts["true_alerts"] += 1
            self._append_case(entry)

        with self.lock:
            m.current_step = int(t)
            m.rows_seen += int(len(row_idx))
            m.counts["candidates"] += n_cand
            m.counts["investigated"] += len(records)
            m.counts["alerts"] += n_alert
            m.counts["review"] += n_review
            m.counts["cleared"] += len(records) - n_alert - n_review
            if m.has_labels and "isFraud" in df.columns:
                m.counts["labelled_fraud_seen"] += int(pd.to_numeric(df["isFraud"].iloc[row_idx], errors="coerce").fillna(0).sum())
            self.series.append({"step": int(t), "time": flagged_at, "txns": int(len(row_idx)), "candidates": n_cand,
                                "alerts": n_alert, "review": n_review})
        self.save_meta()

    def _history_for(self, cands: pd.DataFrame, t: int) -> pd.DataFrame:
        """Past transactions the investigator's tools can need: the candidates' accounts and their
        direct counterparties (the linked-accounts tool looks two hops out)."""
        df, idx = self.df, self.index
        assert df is not None and idx is not None
        step = df["step"].to_numpy()
        accts = set(cands["nameOrig"]) | set(cands["nameDest"])
        r1 = idx.rows(accts)
        r1 = r1[step[r1] <= t]
        hop = (set(df["nameOrig"].iloc[r1]) | set(df["nameDest"].iloc[r1])) - accts
        r2 = idx.rows(hop) if hop else np.zeros(0, dtype=np.int64)
        r2 = r2[step[r2] <= t]
        rows = np.union1d(r1, r2)
        if len(rows) > HISTORY_ROW_CAP:
            rows = np.union1d(r1, r2[-(HISTORY_ROW_CAP - len(r1)):]) if len(r1) < HISTORY_ROW_CAP else r1[-HISTORY_ROW_CAP:]
        return df.iloc[rows][HISTORY_COLS].reset_index(drop=True)

    # ------------------------------------------------------------------ analyst decisions
    def decide(self, case_id: str, label: int, note: str = "") -> dict[str, Any]:
        entry = self.cases.get(case_id)
        if entry is None:
            raise KeyError(case_id)
        mem = self.svc.memory.mem
        result: dict[str, Any] = {"memory": "unavailable"}
        if mem is not None:
            outcome = "fraud" if label else "legitimate"
            prev = self.decisions.get(case_id)
            if prev and prev.get("memory_status") in ("eligible", "anchored", "superseded", "written"):
                wr = mem.correct(case_id, {"final_outcome": outcome, "final_label": int(label)},
                                 reason=f"analyst changed decision: {note or 'no note'}", verifier="analyst",
                                 confirmation_source="analyst_confirmation")
            else:
                rec = deepcopy(entry["record"])
                rec["final_label"] = int(label)
                rec["label_source"] = "analyst_confirmation"
                rec["verifier"] = "analyst"
                mem.register_candidates(pd.DataFrame([{k: entry[k] for k in ("txn_id", "amount", "type", "pattern_types")} | {"step": entry["txn_step"]}]))
                wr = mem.ingest_pipeline_record(rec)
            result = {"memory": wr.status, "version": wr.version, "reasons": list(wr.reasons or [])}
            if wr.status in ("eligible", "anchored"):
                result["memory_status"] = "eligible"
        dec = {"label": int(label), "note": note, "decided_at": _now(), **result,
               "memory_status": result.get("memory_status", result.get("memory"))}
        with self.lock:
            self.decisions[case_id] = dec
        (self.dir / "decisions.json").write_text(json.dumps(self.decisions, indent=1), encoding="utf-8")
        return dec

    # ------------------------------------------------------------------ views
    def summary(self) -> dict[str, Any]:
        with self.lock:
            d = asdict(self.meta)
            d["decided"] = len(self.decisions)
            d["loaded"] = self.df is not None
            d["progress"] = (self.meta.rows_seen / self.meta.rows_total) if self.meta.rows_total else 0.0
            return d


# ============================================================================ service

class MonitorService:
    def __init__(self, ws: Workspace) -> None:
        self.ws = ws
        self.root = ws.outputs / "monitor"
        (self.root / "uploads").mkdir(parents=True, exist_ok=True)
        (self.root / "streams").mkdir(parents=True, exist_ok=True)
        self.memory = MonitorMemory(ws)
        self.streams: dict[str, Stream] = {}
        self._scorer: Scorer | None = None
        self._scorer_key: tuple | None = None
        self._llm = None
        self.lock = threading.Lock()
        for d in sorted((self.root / "streams").iterdir()):
            if d.is_dir():
                s = Stream.load(self, d)
                if s:
                    self.streams[s.meta.id] = s

    def scorer(self) -> Scorer:
        key = tuple((p.stat().st_mtime if p.exists() else -1) for p in
                    (self.ws.anomaly / "gb_model.joblib", self.ws.anomaly / "anomaly_metadata.json", self.ws.ranking / "ranking_summary.json"))
        with self.lock:
            if self._scorer is None or key != self._scorer_key:
                self._scorer = Scorer.load(self.ws)
                self._scorer_key = key
            return self._scorer

    def llm(self):
        from src.orchestrator import LLMClient, LLMConfig

        if self._llm is None:
            self._llm = LLMClient(LLMConfig(log_path=self.root / "llm_calls.jsonl"))
        return self._llm

    def models_ready(self) -> tuple[bool, str]:
        try:
            self.scorer()
            return True, ""
        except ModelsMissing as exc:
            return False, str(exc)

    # uploads ------------------------------------------------------------
    def save_upload(self, filename: str, fileobj) -> dict[str, Any]:
        uid = secrets.token_hex(4)
        safe = "".join(ch for ch in Path(filename or "upload.csv").name if ch.isalnum() or ch in "._- ") or "upload.csv"
        path = self.root / "uploads" / f"{uid}_{safe}"
        with path.open("wb") as out:
            while chunk := fileobj.read(1 << 22):
                out.write(chunk)
        return self.describe_upload(path)

    def describe_upload(self, path: Path) -> dict[str, Any]:
        head = pd.read_csv(path, nrows=200, low_memory=False)
        with path.open("rb") as fh:
            rows = sum(chunk.count(b"\n") for chunk in iter(lambda: fh.read(1 << 24), b"")) - 1
        uid = path.name.split("_", 1)[0] if path.parent == self.root / "uploads" else "server"
        return {"upload_id": uid, "file": path.name, "path": str(path), "size_mb": round(path.stat().st_size / 1e6, 1),
                "rows": max(0, rows), **preview(head)}

    def upload_path(self, upload_id: str) -> Path:
        if upload_id == "paysim":
            return self.ws.csv
        hits = sorted((self.root / "uploads").glob(f"{upload_id}_*"))
        if not hits:
            raise FileNotFoundError(upload_id)
        return hits[0]

    # streams ------------------------------------------------------------
    def create_replay(self, upload_id: str, mapping: dict[str, Any], name: str, start_time: str | None,
                      speed: float, max_cases_per_hour: int) -> Stream:
        ok, msg = self.models_ready()
        if not ok:
            raise ModelsMissing(msg)
        path = self.upload_path(upload_id)
        mp = Mapping.from_dict(mapping)
        sid = f"S{len(self.streams) + 1:03d}{secrets.token_hex(2)}"
        meta = StreamMeta(id=sid, name=name or path.name, kind="replay", created_at=_now(), mapping=asdict(mp),
                          source_file=path.name, start_time=start_time, speed=max(0.0, float(speed)),
                          max_cases_per_hour=max(1, int(max_cases_per_hour)))
        s = Stream(self, meta)
        self.streams[sid] = s
        s.save_meta(True)
        self.memory.ensure()

        def go() -> None:
            s.prepare_file(path, mp, start_time)
            if s.meta.status == "ready":
                s.start()

        threading.Thread(target=go, name=f"prepare-{sid}", daemon=True).start()
        return s

    def create_live(self, name: str, start_time: str | None, max_cases_per_hour: int) -> Stream:
        ok, msg = self.models_ready()
        if not ok:
            raise ModelsMissing(msg)
        sid = f"L{len(self.streams) + 1:03d}{secrets.token_hex(2)}"
        meta = StreamMeta(id=sid, name=name or "Live feed", kind="live", created_at=_now(), start_time=start_time,
                          speed=0.0, max_cases_per_hour=max(1, int(max_cases_per_hour)), status="ready")
        s = Stream(self, meta)
        self.streams[sid] = s
        s.save_meta(True)
        self.memory.ensure()
        self.memory.wait()
        s.start()
        return s

    def get(self, sid: str) -> Stream:
        if sid not in self.streams:
            raise KeyError(sid)
        return self.streams[sid]


_SERVICES: dict[str, MonitorService] = {}
_SERVICES_LOCK = threading.Lock()


def service_for(ws: Workspace) -> MonitorService:
    key = str(ws.root.resolve())
    with _SERVICES_LOCK:
        if key not in _SERVICES:
            _SERVICES[key] = MonitorService(ws)
        return _SERVICES[key]
