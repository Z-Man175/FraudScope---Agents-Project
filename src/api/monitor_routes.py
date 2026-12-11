"""Monitor API: upload transactions, watch them being checked live, review the flagged ones."""

from __future__ import annotations

import csv
import io
from typing import Any

from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from src.api import data as D
from src.monitor.engine import MonitorService, Stream, service_for
from src.monitor.scoring import ModelsMissing

router = APIRouter(prefix="/api/monitor", tags=["monitor"])


def svc() -> MonitorService:
    return service_for(D.ws())


def stream(sid: str) -> Stream:
    try:
        return svc().get(sid)
    except KeyError:
        raise HTTPException(404, f"No stream {sid}") from None


def _brief(e: dict[str, Any], decision: dict[str, Any] | None) -> dict[str, Any]:
    return {k: e.get(k) for k in ("case_id", "txn_id", "external_id", "verdict", "flagged_step", "flagged_at", "txn_step",
                                  "txn_time", "nameOrig", "nameDest", "amount", "type", "confidence", "claim",
                                  "pattern_types", "source", "ranking_score", "memory_hints", "truth",
                                  "reviewer_verdict")} | {
        "reason": (e.get("evidence_for") or [None])[0],
        "decision": decision.get("label") if decision else None,
    }


# ---------------------------------------------------------------- status

@router.get("/status")
def status() -> dict[str, Any]:
    s = svc()
    ok, msg = s.models_ready()
    info = s.scorer().info() if ok else None
    if ok:
        s.memory.ensure()
    w = D.ws()
    return D.clean({
        "models_ready": ok, "models_message": msg, "scoring": info, "memory": s.memory.info(),
        "paysim": {"present": w.csv.exists(), "path": str(w.csv),
                   "size_mb": round(w.csv.stat().st_size / 1e6, 1) if w.csv.exists() else None},
        "streams": [st.summary() for st in sorted(s.streams.values(), key=lambda x: x.meta.created_at, reverse=True)],
    })


# ---------------------------------------------------------------- uploads

@router.post("/uploads")
def upload(file: UploadFile = File(...)) -> dict[str, Any]:
    if not (file.filename or "").lower().endswith((".csv", ".txt")):
        raise HTTPException(415, "Upload a CSV file.")
    try:
        return D.clean(svc().save_upload(file.filename or "upload.csv", file.file))
    except Exception as exc:
        raise HTTPException(422, f"Could not read the file as CSV: {exc}") from exc


@router.post("/uploads/paysim")
def use_paysim() -> dict[str, Any]:
    w = D.ws()
    if not w.csv.exists():
        raise HTTPException(404, f"No PaySim file at {w.csv}")
    d = svc().describe_upload(w.csv)
    d["upload_id"] = "paysim"
    return D.clean(d)


# ---------------------------------------------------------------- streams

class StreamRequest(BaseModel):
    upload_id: str
    mapping: dict[str, str | None]
    name: str = ""
    start_time: str | None = None
    speed: float = Field(0.3, ge=0, le=10)
    max_cases_per_hour: int = Field(10, ge=1, le=200)


class LiveRequest(BaseModel):
    name: str = "Live feed"
    start_time: str | None = None
    max_cases_per_hour: int = Field(10, ge=1, le=200)


def _create(fn):
    try:
        return fn()
    except ModelsMissing as exc:
        raise HTTPException(409, str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(404, f"Upload not found: {exc}") from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.post("/streams")
def create_stream(req: StreamRequest) -> dict[str, Any]:
    st = _create(lambda: svc().create_replay(req.upload_id, req.mapping, req.name, req.start_time or None,
                                             req.speed, req.max_cases_per_hour))
    return D.clean(st.summary())


@router.post("/live")
def create_live(req: LiveRequest) -> dict[str, Any]:
    st = _create(lambda: svc().create_live(req.name, req.start_time or None, req.max_cases_per_hour))
    return D.clean(st.summary())


@router.get("/streams")
def list_streams() -> dict[str, Any]:
    s = svc()
    return D.clean({"streams": [st.summary() for st in sorted(s.streams.values(), key=lambda x: x.meta.created_at, reverse=True)]})


@router.get("/streams/{sid}")
def get_stream(sid: str, feed: int = Query(25, ge=0, le=200)) -> dict[str, Any]:
    st = stream(sid)
    with st.lock:
        flagged = [st.cases[c] for c in reversed(st.order) if st.cases[c]["verdict"] != "cleared"][:feed]
        series = list(st.series)
        decisions = dict(st.decisions)
    return D.clean({"stream": st.summary(), "series": series,
                    "feed": [_brief(e, decisions.get(e["case_id"])) for e in flagged]})


class Control(BaseModel):
    action: str = Field(pattern="^(pause|resume|stop)$")


@router.post("/streams/{sid}/control")
def control(sid: str, req: Control) -> dict[str, Any]:
    st = stream(sid)
    if req.action == "pause":
        st.pause()
    elif req.action == "resume":
        if st.meta.status in ("interrupted",) and st.df is None:
            raise HTTPException(409, "This stream's data is no longer loaded (the server restarted). Upload the file again.")
        st.meta.status = "running"
        st.start()
    else:
        st.stop()
    return D.clean(st.summary())


class Push(BaseModel):
    transactions: list[dict[str, Any]] = Field(min_length=1, max_length=50_000)


@router.post("/streams/{sid}/transactions")
def push(sid: str, req: Push) -> dict[str, Any]:
    st = stream(sid)
    if st.meta.status not in ("running", "ready"):
        raise HTTPException(409, f"Stream is {st.meta.status}; start a new live stream.")
    try:
        return D.clean(st.ingest(req.transactions))
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


# ---------------------------------------------------------------- alerts

def _filtered(st: Stream, verdict: str, q: str, decided: str) -> list[dict[str, Any]]:
    with st.lock:
        rows = [st.cases[c] for c in st.order]
        decisions = dict(st.decisions)
    if verdict == "flagged":
        rows = [r for r in rows if r["verdict"] != "cleared"]
    elif verdict != "all":
        rows = [r for r in rows if r["verdict"] == verdict]
    if decided == "open":
        rows = [r for r in rows if r["case_id"] not in decisions]
    elif decided == "done":
        rows = [r for r in rows if r["case_id"] in decisions]
    if q:
        ql = q.lower()
        rows = [r for r in rows if any(ql in str(r.get(k, "")).lower() for k in ("case_id", "txn_id", "external_id", "nameOrig", "nameDest", "pattern_types", "type"))]
    return [_brief(r, decisions.get(r["case_id"])) for r in rows]


@router.get("/streams/{sid}/alerts")
def alerts(sid: str, verdict: str = Query("flagged", pattern="^(flagged|alert|review|cleared|all)$"), q: str = "",
           decided: str = Query("any", pattern="^(any|open|done)$"), sort: str = Query("recent", pattern="^(recent|confidence|amount)$"),
           limit: int = Query(50, ge=1, le=1000), offset: int = Query(0, ge=0)) -> dict[str, Any]:
    st = stream(sid)
    rows = _filtered(st, verdict, q, decided)
    if sort == "recent":
        rows.reverse()
    else:
        rows.sort(key=lambda r: (r.get(sort) or 0), reverse=True)
    with st.lock:
        counts = {v: sum(1 for c in st.order if st.cases[c]["verdict"] == v) for v in ("alert", "review", "cleared")}
    return D.clean({"total": len(rows), "counts": counts, "rows": rows[offset: offset + limit], "has_labels": st.meta.has_labels})


@router.get("/streams/{sid}/alerts.csv")
def alerts_csv(sid: str, verdict: str = Query("flagged", pattern="^(flagged|alert|review|cleared|all)$")) -> StreamingResponse:
    st = stream(sid)
    with st.lock:
        rows = [st.cases[c] for c in st.order if verdict == "all" or (verdict == "flagged" and st.cases[c]["verdict"] != "cleared") or st.cases[c]["verdict"] == verdict]
        decisions = dict(st.decisions)
    cols = ["case_id", "txn_id", "external_id", "verdict", "confidence", "flagged_at", "flagged_step", "txn_time", "txn_step",
            "nameOrig", "nameDest", "type", "amount", "pattern_types", "explanation", "reviewer_reason", "analyst_decision"]
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols)
    w.writeheader()
    for r in rows:
        d = decisions.get(r["case_id"])
        w.writerow({**{k: r.get(k) for k in cols if k in r}, "explanation": " | ".join(r.get("evidence_for") or []),
                    "analyst_decision": ("fraud" if d["label"] else "legitimate") if d else ""})
    buf.seek(0)
    return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv",
                             headers={"Content-Disposition": f'attachment; filename="fraudscope_{sid}_{verdict}.csv"'})


@router.get("/streams/{sid}/cases/{case_id}")
def case(sid: str, case_id: str) -> dict[str, Any]:
    from src.evaluation.metrics import explanation_scores

    st = stream(sid)
    e = st.cases.get(case_id)
    if e is None:
        raise HTTPException(404, f"No case {case_id}")
    return D.clean({"entry": e, "decision": st.decisions.get(case_id), "explanation": explanation_scores(e["record"]),
                    "stream": {"id": st.meta.id, "name": st.meta.name, "has_labels": st.meta.has_labels}})


class Decision(BaseModel):
    label: int = Field(ge=0, le=1)
    note: str = Field("", max_length=2000)


@router.post("/streams/{sid}/cases/{case_id}/decision")
def decide(sid: str, case_id: str, req: Decision) -> dict[str, Any]:
    st = stream(sid)
    try:
        return D.clean(st.decide(case_id, req.label, req.note))
    except KeyError:
        raise HTTPException(404, f"No case {case_id}") from None


# ---------------------------------------------------------------- data entry

class Entry(BaseModel):
    amount: float = Field(ge=0)
    nameOrig: str = Field(min_length=1, max_length=64)
    nameDest: str = Field(min_length=1, max_length=64)
    type: str | None = Field(None, max_length=32)
    step: int | None = Field(None, ge=0, lt=90_000)
    timestamp: str | None = None
    stream_id: str | None = None
    exclude_txn_id: str | None = None


@router.post("/entry")
def entry(req: Entry) -> dict[str, Any]:
    from src.monitor.entry import check_transaction

    s = svc()
    ok, msg = s.models_ready()
    if not ok:
        raise HTTPException(409, msg)
    st = stream(req.stream_id) if req.stream_id else None
    if st is not None and st.df is None:
        raise HTTPException(409, "That run's data is no longer loaded; pick another run or none.")
    s.memory.ensure()
    s.memory.wait(120)
    try:
        return D.clean(check_transaction(s, req.model_dump(exclude={"stream_id", "exclude_txn_id"}), st, req.exclude_txn_id))
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.get("/entry/example")
def entry_example(stream_id: str, kind: str = Query("fraud", pattern="^(fraud|normal)$")) -> dict[str, Any]:
    from src.monitor.entry import example

    try:
        return D.clean(example(stream(stream_id), kind))
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@router.get("/memory")
def memory() -> dict[str, Any]:
    s = svc()
    s.memory.ensure()
    return D.clean(s.memory.info())
