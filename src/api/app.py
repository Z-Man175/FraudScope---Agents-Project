"""FraudScope API. Run with `python -m src.cli serve` (dashboard + API on http://127.0.0.1:8000).

Read endpoints serve the pipeline's outputs from the workspace (default: the repository;
override with FRAUDSCOPE_WORKSPACE). Action endpoints start a pipeline run, investigate one
candidate live through the agents, search verified memory, and re-check integrity on the chain.
"""

from __future__ import annotations

from contextlib import contextmanager
from functools import lru_cache
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
import pandas as pd
from pydantic import BaseModel, Field

from src.api import data as D
from src.cli import DEFAULT_STAGES, OWNERS, REPO_ROOT, STAGES, read_status, stage_overview

app = FastAPI(title="FraudScope API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

from src.api.monitor_routes import router as monitor_router  # noqa: E402

app.include_router(monitor_router)

TEAM = [
    {"name": "Ziad", "role": "Data preparation, leak-free features, anomaly agent (Setup A), ranking"},
    {"name": "Youssef", "role": "Synthetic scenarios, pattern analysis agent, held-out account_chain"},
    {"name": "Rina", "role": "Investigation agent, LLM client, orchestrator (Setups B-D)"},
    {"name": "Freedy", "role": "Reviewer: account baselines, veto rules, LLM reviewer"},
    {"name": "Jana", "role": "Verified memory, blockchain integrity layer, evaluation harness"},
]
SETUPS = {
    "A": "Anomaly baseline",
    "B": "Investigator only",
    "C": "Investigator + reviewer",
    "D_memory_off": "Full system, memory off",
    "D": "Full system with verified memory",
}
CASE_SETUPS = ["B", "C", "D_memory_off", "D"]

_run_lock = threading.Lock()
_run_proc: subprocess.Popen | None = None


# ============================================================================ overview

@app.get("/api/health")
def health() -> dict[str, Any]:
    return {"ok": True, "workspace": str(D.ws().root)}


@app.get("/api/overview")
def overview() -> dict[str, Any]:
    w = D.ws()
    splits = {}
    for s in ("train", "val", "test"):
        p = w.processed / f"{s}_raw_clean.parquet"
        df = D.parquet(p, ["isFraud", "step"])
        if df is not None:
            splits[s] = {"rows": int(len(df)), "fraud": int(df["isFraud"].sum()),
                         "step_min": int(df["step"].min()), "step_max": int(df["step"].max())}
    cands = D.candidates("test")
    ev = D.eval_summary()
    ms = D.metrics_summary()
    setups = []
    if ms is not None:
        for _, r in ms[ms["subset"] == "all"].iterrows():
            setups.append({"setup": r["setup"], "label": SETUPS.get(r["setup"], r["setup"]),
                           **{m: r.get(f"{m}_mean") for m in ("precision", "recall", "f1", "fpr", "pr_auc", "alerts_per_confirmed_fraud", "alerts", "tp")}})
    csv = w.csv
    return D.clean({
        "workspace": str(w.root),
        "data_source": {"csv": str(csv), "present": csv.exists(),
                        "size_mb": round(csv.stat().st_size / 1e6, 1) if csv.exists() else None,
                        "synthetic_scenarios": w.synthetic.exists()},
        "splits": splits,
        "candidates": {"count": int(len(cands)) if cands is not None else 0,
                       "fraud": int(cands["isFraud"].sum()) if cands is not None and "isFraud" in cands else 0,
                       "by_source": cands["source"].value_counts().to_dict() if cands is not None and "source" in cands else {}},
        "evaluation": {k: ev.get(k) for k in ("n_eval", "n_fraud", "n_candidates", "llm_modes", "replay")},
        "memory": D.memory_run_info(0),
        "setups": setups,
        "stages": stage_overview(w),
        "team": TEAM,
    })


# ============================================================================ pipeline

def _running() -> bool:
    global _run_proc
    if _run_proc is not None and _run_proc.poll() is None:
        return True
    # a run started outside the server (CLI) also counts while its pid is alive
    run = read_status(D.ws()).get("run") or {}
    if run.get("state") == "running" and run.get("pid"):
        try:
            import psutil  # optional

            return psutil.pid_exists(int(run["pid"]))
        except ImportError:
            return False
    return False


@app.get("/api/pipeline")
def pipeline() -> dict[str, Any]:
    w = D.ws()
    st = read_status(w)
    return D.clean({"stages": stage_overview(w), "run": st.get("run"), "running": _running(),
                    "all_stages": STAGES, "default_stages": DEFAULT_STAGES, "owners": OWNERS})


@app.get("/api/pipeline/log")
def pipeline_log(offset: int = 0, max_bytes: int = 200_000) -> dict[str, Any]:
    p = D.ws().log_file
    if not p.exists():
        return {"text": "", "offset": 0, "size": 0}
    size = p.stat().st_size
    if offset > size:  # log was truncated / replaced
        offset = 0
    if offset == 0 and size > max_bytes:
        offset = size - max_bytes
    with p.open("rb") as fh:
        fh.seek(offset)
        chunk = fh.read(max_bytes)
    return {"text": chunk.decode("utf-8", errors="replace"), "offset": offset + len(chunk), "size": size}


class RunRequest(BaseModel):
    stages: list[str] | None = None
    from_stage: str | None = None
    n_runs: int = Field(1, ge=1, le=10)
    chain: str = Field("memory", pattern="^(memory|web3)$")
    embedder: str = Field("minilm", pattern="^(minilm|hashing)$")
    split: str = Field("test", pattern="^(val|test)$")


@app.post("/api/pipeline/run")
def pipeline_run(req: RunRequest) -> dict[str, Any]:
    global _run_proc
    with _run_lock:
        if _running():
            raise HTTPException(409, "A pipeline run is already in progress.")
        cmd = [sys.executable, "-m", "src.cli", "--workspace", str(D.ws().root), "run",
               "--n-runs", str(req.n_runs), "--chain", req.chain, "--embedder", req.embedder, "--split", req.split]
        if req.stages:
            bad = [s for s in req.stages if s not in STAGES]
            if bad:
                raise HTTPException(422, f"Unknown stages: {bad}")
            cmd += ["--only", *req.stages]
        elif req.from_stage:
            if req.from_stage not in STAGES:
                raise HTTPException(422, f"Unknown stage: {req.from_stage}")
            cmd += ["--from", req.from_stage]
        _run_proc = subprocess.Popen(cmd, cwd=str(REPO_ROOT), stdin=subprocess.DEVNULL,
                                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                     env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    return {"started": True, "pid": _run_proc.pid, "command": " ".join(cmd[1:])}


# ============================================================================ metrics

@app.get("/api/metrics")
def metrics() -> dict[str, Any]:
    ms = D.metrics_summary()
    ev = D.eval_summary()
    by_run = D.ws().results / "metrics_by_run.csv"
    return D.clean({
        "summary": D.records(ms) if ms is not None else [],
        "by_run": D.records(pd.read_csv(by_run)) if by_run.exists() else [],
        "stats": ev.get("stats", {}),
        "explanation_quality": ev.get("explanation_quality", {}),
        "replay": ev.get("replay"),
        "timings": ev.get("timings", []),
        "llm_modes": ev.get("llm_modes", []),
        "setups": SETUPS,
    })


# ============================================================================ candidates & patterns

CAND_COLS = ["rank", "txn_id", "step", "type", "amount", "nameOrig", "nameDest", "source", "ranking_score",
             "combined_anomaly_score", "setup_a_gb_prob", "pattern_score", "pattern_types", "pattern_reasons", "isFraud"]


@app.get("/api/candidates")
def list_candidates(split: str = Query("test", pattern="^(val|test)$"), q: str = "", source: str = "",
                    limit: int = Query(50, ge=1, le=1000), offset: int = Query(0, ge=0)) -> dict[str, Any]:
    df = D.candidates(split)
    if df is None:
        return {"total": 0, "rows": []}
    df = df[[c for c in CAND_COLS if c in df.columns]]
    if source:
        df = df[df["source"] == source]
    if q:
        ql = q.lower()
        mask = pd.Series(False, index=df.index)
        for c in ("txn_id", "nameOrig", "nameDest", "pattern_types", "type"):
            if c in df:
                mask |= df[c].astype(str).str.lower().str.contains(ql, regex=False)
        df = df[mask]
    df = df.sort_values("rank") if "rank" in df else df
    return {"total": int(len(df)), "rows": D.records(df.iloc[offset: offset + limit])}


@app.get("/api/patterns")
def patterns(split: str = Query("test", pattern="^(train|val|test)$")) -> dict[str, Any]:
    w = D.ws()
    ev = D.parquet(w.pattern / f"{split}_pattern_events.parquet")
    summary = D.read_json(w.pattern / "pattern_summary.json")
    events = []
    if ev is not None:
        events = D.records(ev.sort_values(["pattern_score", "window_start"], ascending=[False, True]))
        meta = D.parquet(w.processed / "synthetic_scenarios_meta.parquet", ["txn_id", "pattern_name", "isFraud", "is_lookalike"])
        if meta is not None:
            lookup = meta.set_index("txn_id")
            for e in events:
                ids = [t for t in (e.get("txn_ids") or []) if t in lookup.index]
                if ids:
                    sub = lookup.loc[ids]
                    e["scenario"] = {"pattern_name": str(sub["pattern_name"].iloc[0]), "fraud": bool(sub["isFraud"].max()),
                                     "lookalike": bool(sub["is_lookalike"].any())}
    counts: dict[str, int] = {}
    for e in events:
        counts[e["pattern_type"]] = counts.get(e["pattern_type"], 0) + 1
    return D.clean({"split": split, "events": events, "counts": counts, "summary": summary})


# ============================================================================ cases

def _case_summary(r: dict[str, Any], cand: dict[str, Any] | None) -> dict[str, Any]:
    c = r.get("case") or {}
    return {
        "case_id": r.get("case_id"), "txn_id": r.get("txn_id"), "step": r.get("step"), "status": r.get("status"),
        "reviewer_verdict": r.get("reviewer_verdict"), "final_label": r.get("final_label"),
        "claim": c.get("claim"), "confidence": c.get("confidence"),
        "evidence_rounds_used": r.get("evidence_rounds_used", 0),
        "memory_hints": len(c.get("memory_hints") or []),
        "pattern_types": (c.get("detector_scores") or {}).get("pattern_types") or "",
        "amount": (cand or {}).get("amount"), "type": (cand or {}).get("type"), "rank": (cand or {}).get("rank"),
    }


@lru_cache(maxsize=4)
def _cand_lookup(_mtime: float) -> dict[str, dict[str, Any]]:
    df = D.candidates("test")
    if df is None:
        return {}
    return {str(r["txn_id"]): r for r in D.records(df[[c for c in CAND_COLS if c in df.columns]])}


def cand_lookup() -> dict[str, dict[str, Any]]:
    p = D.ws().ranking / "test_top_k_candidates.parquet"
    return _cand_lookup(p.stat().st_mtime if p.exists() else -1)


@app.get("/api/cases")
def list_cases(setup: str = Query("D", pattern="^(B|C|D|D_memory_off)$"), status: str = "", q: str = "",
               limit: int = Query(50, ge=1, le=1000), offset: int = Query(0, ge=0)) -> dict[str, Any]:
    recs = D.cases(setup)
    lookup = cand_lookup()
    rows = [_case_summary(r, lookup.get(str(r.get("txn_id")))) for r in recs]
    status_counts: dict[str, int] = {}
    for r in rows:
        status_counts[r["status"]] = status_counts.get(r["status"], 0) + 1
    if status:
        rows = [r for r in rows if r["status"] == status]
    if q:
        ql = q.lower()
        rows = [r for r in rows if ql in str(r["case_id"]).lower() or ql in str(r["txn_id"]).lower()
                or ql in str(r["pattern_types"]).lower() or ql in str(r["claim"]).lower()]
    rows.sort(key=lambda r: (r["rank"] if r["rank"] is not None else 10**9))
    return D.clean({"setup": setup, "total": len(rows), "status_counts": status_counts, "rows": rows[offset: offset + limit]})


@app.get("/api/cases/{setup}/{case_id}")
def get_case(setup: str, case_id: str) -> dict[str, Any]:
    if setup not in CASE_SETUPS:
        raise HTTPException(404, "Unknown setup")
    rec = next((r for r in D.cases(setup) if r.get("case_id") == case_id), None)
    if rec is None:
        raise HTTPException(404, f"No case {case_id} in setup {setup}")
    from src.evaluation.metrics import explanation_scores

    other = {}
    for s in CASE_SETUPS:  # the same candidate under the other setups, for comparison
        r2 = next((r for r in D.cases(s) if r.get("case_id") == case_id), None)
        if r2:
            other[s] = {"status": r2.get("status"), "confidence": (r2.get("case") or {}).get("confidence"),
                        "reviewer_verdict": r2.get("reviewer_verdict")}
    return D.clean({"record": rec, "candidate": cand_lookup().get(str(rec.get("txn_id"))),
                    "explanation": explanation_scores(rec), "across_setups": other})


# ============================================================================ verified memory

class _MemoryHandle:
    def __init__(self) -> None:
        self.key: tuple | None = None
        self.mem = None
        self.verified = False
        self.chain_name = ""
        self.lock = threading.Lock()

    def get(self):
        info = D.memory_run_info(0)
        if not info:
            return None
        url = str(info.get("database") or "")
        path = Path(url.removeprefix("sqlite:///")) if url.startswith("sqlite:///") else None
        key = (url, path.stat().st_mtime if path and path.exists() else None, info.get("chain"))
        with self.lock:
            if self.key != key:
                self.mem = self._open(info, url)
                self.key = key
        return self.mem

    def _open(self, info: dict[str, Any], url: str):
        from src.memory import MemoryPolicy, VerifiedMemory
        from src.memory.embeddings import get_embedder

        if not url:
            return None
        emb = "hashing" if str(info.get("embedder", "")).startswith("hashing") else "minilm"
        chain_name = str(info.get("chain") or "")
        chain, mode = None, "off"
        if chain_name.startswith("web3:"):
            try:
                from src.chain.client import Web3Chain

                c = Web3Chain(network=chain_name.split(":", 1)[1])
                if info.get("chain_verifier"):
                    c.sender = c._Web3.to_checksum_address(info["chain_verifier"])
                if c.is_connected():
                    chain, mode = c, "chain"
            except Exception:
                chain, mode = None, "off"
        elif chain_name == "file_mirror" and info.get("chain_file") and Path(str(info["chain_file"])).exists():
            from src.chain.backend import FileMirrorChain

            chain, mode = FileMirrorChain(str(info["chain_file"]), verifiers={"ground_truth_oracle"}), "chain"
        self.verified = mode == "chain"
        self.chain_name = chain_name
        policy = MemoryPolicy(authorized_verifiers={"ground_truth_oracle", "confirmation_oracle"})
        return VerifiedMemory(url, chain=chain, embedder=get_embedder(emb), policy=policy,
                              integrity_mode=mode, org_key=D.org_key(str(info.get("run_tag") or "run0")))


MEMORY = _MemoryHandle()


@contextmanager
def memory_store():
    """The run-0 memory store; its database file is released after each request, so a new
    pipeline run can replace it (Windows will not delete an open file)."""
    mem = MEMORY.get()
    try:
        yield mem
    finally:
        if mem is not None:
            mem.engine.dispose()


@app.get("/api/memory")
def memory_overview(limit: int = Query(100, ge=1, le=2000), outcome: str = "", q: str = "") -> dict[str, Any]:
    with memory_store() as mem:
        return _memory_overview(mem, limit, outcome, q)


def _memory_overview(mem, limit: int, outcome: str, q: str) -> dict[str, Any]:
    if mem is None:
        return {"available": False}
    from sqlalchemy import select

    from src.memory.db import IntegrityAlert, MemoryCase

    with mem.Session() as s:
        rows = s.scalars(select(MemoryCase).order_by(MemoryCase.event_step.desc())).all()
        alerts = s.scalars(select(IntegrityAlert).order_by(IntegrityAlert.id.desc()).limit(50)).all()
        items = [{
            "case_id": r.case_id, "version": r.version, "status": r.status, "outcome": r.outcome,
            "pattern_types": r.pattern_types, "amount": r.amount, "event_step": r.event_step,
            "record_id": r.record_id, "commitment": r.commitment, "tx_hash": r.tx_hash,
            "anchored_at": r.anchored_at.isoformat() if r.anchored_at else None, "summary": r.summary,
            "importance": r.importance, "quality": r.quality,
        } for r in rows]
        alert_items = [{"kind": a.kind, "case_id": a.case_id, "detail": a.detail,
                        "created_at": a.created_at.isoformat() if a.created_at else None} for a in alerts]
    by_outcome: dict[str, int] = {}
    by_pattern: dict[str, int] = {}
    for it in items:
        if it["status"] == "eligible":
            by_outcome[it["outcome"]] = by_outcome.get(it["outcome"], 0) + 1
            for p in (it["pattern_types"] or "none").split(","):
                by_pattern[p or "none"] = by_pattern.get(p or "none", 0) + 1
    if outcome:
        items = [i for i in items if i["outcome"] == outcome]
    if q:
        ql = q.lower()
        items = [i for i in items if ql in i["case_id"].lower() or ql in (i["pattern_types"] or "").lower()]
    return D.clean({"available": True, "counts": mem.counts(), "by_outcome": by_outcome, "by_pattern": by_pattern,
                    "verified_against_chain": MEMORY.verified, "chain": MEMORY.chain_name,
                    "embedder": mem.embedder.name, "total": len(items), "items": items[:limit], "alerts": alert_items})


@app.get("/api/memory/case/{case_id}")
def memory_case(case_id: str) -> dict[str, Any]:
    with memory_store() as mem:
        return _memory_case(mem, case_id)


def _memory_case(mem, case_id: str) -> dict[str, Any]:
    if mem is None:
        raise HTTPException(404, "No memory store yet")
    from sqlalchemy import select

    from src.memory.db import MemoryCase

    with mem.Session() as s:
        rows = s.scalars(select(MemoryCase).where(MemoryCase.case_id == case_id).order_by(MemoryCase.version)).all()
        if not rows:
            raise HTTPException(404, f"{case_id} not in memory")
        versions = []
        for r in rows:
            ok = mem.verify_row(r) if MEMORY.verified else None
            versions.append({"version": r.version, "status": r.status, "outcome": r.outcome, "payload": r.payload,
                             "record_id": r.record_id, "commitment": r.commitment, "tx_hash": r.tx_hash,
                             "correction_reason": r.correction_reason, "chain_check": ok})
    return D.clean({"case_id": case_id, "versions": versions, "verified_against_chain": MEMORY.verified})


class MemoryQuery(BaseModel):
    txn_id: str | None = None
    step: int | None = None
    nameOrig: str | None = None
    nameDest: str | None = None
    amount: float | None = None
    type: str | None = None
    pattern_types: str | None = None
    query_text: str | None = None


@app.post("/api/memory/search")
def memory_search(q: MemoryQuery) -> dict[str, Any]:
    with memory_store() as mem:
        return _memory_search(mem, q)


def _memory_search(mem, q: MemoryQuery) -> dict[str, Any]:
    if mem is None:
        raise HTTPException(404, "No memory store yet. Run the evaluate stage first.")
    payload = {k: v for k, v in q.model_dump().items() if v not in (None, "")}
    if q.txn_id and q.txn_id in cand_lookup():
        c = cand_lookup()[q.txn_id]
        for k in ("step", "nameOrig", "nameDest", "amount", "type", "pattern_types"):
            payload.setdefault(k, c.get(k))
    payload.setdefault("step", 10**6)  # no candidate: search everything before "now"
    t0 = time.perf_counter()
    hits = mem.retrieve(payload, requester="investigation_agent")
    return D.clean({"query": payload, "hits": hits, "ms": round((time.perf_counter() - t0) * 1000, 1),
                    "verified_against_chain": MEMORY.verified})


# ============================================================================ integrity

def _rpc(url: str, method: str) -> Any:
    import json as _json
    import urllib.request

    req = urllib.request.Request(url, data=_json.dumps({"jsonrpc": "2.0", "method": method, "params": [], "id": 1}).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=0.6) as r:
        return _json.loads(r.read())["result"]


@app.get("/api/integrity")
def integrity() -> dict[str, Any]:
    w = D.ws()
    nets = []
    for name, url in (("localhost", os.environ.get("FRAUDSCOPE_CHAIN_RPC", "http://127.0.0.1:8545")),):
        st: dict[str, Any] = {"network": name, "rpc": url, "online": False}
        try:
            st["block"] = int(_rpc(url, "eth_blockNumber"), 16)
            st["chain_id"] = int(_rpc(url, "eth_chainId"), 16)
            st["client"] = _rpc(url, "web3_clientVersion")
            st["online"] = True
        except Exception:
            pass
        nets.append(st)
    deployments = {}
    for f in sorted((REPO_ROOT / "contracts" / "deployments").glob("*.json")):
        d = D.read_json(f) or {}
        deployments[f.stem] = {"address": d.get("address"), "chainId": d.get("chainId"), "deployedAt": d.get("deployedAt")}
    reports = {}
    for stem in ("integrity_results", "integrity_besu_results"):
        r = D.read_json(w.results / f"{stem}.json") or D.read_json(REPO_ROOT / "reports" / "results" / f"{stem}.json")
        if r:
            reports["besu" if "besu" in stem else "hardhat"] = r
    with memory_store():
        pass
    return D.clean({"networks": nets, "deployments": deployments, "reports": reports,
                    "memory": {"verified_against_chain": MEMORY.verified, "chain": MEMORY.chain_name}})


@app.post("/api/integrity/check")
def integrity_check() -> dict[str, Any]:
    with memory_store() as mem:
        return _integrity_check(mem)


def _integrity_check(mem) -> dict[str, Any]:
    if mem is None:
        raise HTTPException(404, "No memory store yet")
    if not MEMORY.verified:
        raise HTTPException(409, "This memory store was anchored on the in-process contract mirror, which is not "
                                 "persisted. Re-run the evaluate stage with --chain web3 (Hardhat or Besu running) "
                                 "to check it against a real chain.")
    t0 = time.perf_counter()
    rep = mem.integrity_check()
    return D.clean({**rep.to_dict(), "ms": round((time.perf_counter() - t0) * 1000, 1)})


# ============================================================================ live investigation

class InvestigateRequest(BaseModel):
    txn_id: str
    setup: str = Field("D", pattern="^(B|C|D)$")


@app.post("/api/investigate")
def investigate(req: InvestigateRequest) -> dict[str, Any]:
    """Run the agents on one ranked candidate now (investigator -> reviewer -> memory)."""
    cands = D.candidates("test")
    hist = D.history()
    if cands is None or hist is None:
        raise HTTPException(404, "Run the pipeline first (no candidates yet).")
    row = cands[cands["txn_id"].astype(str) == req.txn_id]
    if row.empty:
        raise HTTPException(404, f"{req.txn_id} is not a ranked candidate")
    from src.evaluation.metrics import RetrievalLog, explanation_scores
    from src.orchestrator import LLMClient, LLMConfig, run_pipeline

    client = LLMClient(LLMConfig(log_path=D.ws().outputs / "logs" / "llm_calls_live.jsonl"))
    t0 = time.perf_counter()
    with memory_store() as mem:
        hooks: dict[str, Any] = {}
        log = None
        if req.setup == "D" and mem is not None:
            mem.register_candidates(row)
            log = RetrievalLog(mem.retrieve)
            hooks = {"memory_retriever": log}
        res = run_pipeline(row.drop(columns=["isFraud"], errors="ignore"), hist, setup=req.setup,
                           llm_client=client, out_dir=None, **hooks)
    from src.evaluation.harness import _jsonable

    rec = _jsonable(res.records[0])
    truth = int(row["isFraud"].iloc[0]) if "isFraud" in row else None
    return D.clean({"record": rec, "seconds": round(time.perf_counter() - t0, 2), "ground_truth": truth,
                    "explanation": explanation_scores(rec, log), "verified_against_chain": MEMORY.verified})


# ============================================================================ dashboard (built frontend)

DIST = REPO_ROOT / "frontend" / "dist"
if DIST.exists():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        if path.startswith("api/"):
            raise HTTPException(404)
        f = DIST / path
        if path and f.is_file() and f.resolve().is_relative_to(DIST.resolve()):
            return FileResponse(f)
        # the page itself must never be cached, or a rebuilt frontend keeps loading old bundles
        return FileResponse(DIST / "index.html", headers={"Cache-Control": "no-cache"})
