"""Verified memory: write rule, versioning, eligibility gate, hybrid retrieval, integrity."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.chain.backend import InMemoryChain
from src.evaluation.integrity_eval import demo_episode, run_tamper_suite, run_write_checks
from src.memory import CaseEpisode, MemoryPolicy, Outcome, ScoringWeights, VerifiedMemory, episode_from_pipeline_record
from src.memory.db import MemoryCase
from src.memory.embeddings import HashingEmbedder
from src.memory.serialization import compute_commitment, opaque_record_id
from src.orchestrator.pipeline import run_pipeline

from test_investigator_and_pipeline import _sample_history_df

VERIFIER = "ground_truth_oracle"


def _mem(**kw) -> VerifiedMemory:
    policy = kw.pop("policy", MemoryPolicy(authorized_verifiers={VERIFIER, "confirmation_oracle"}))
    return VerifiedMemory("sqlite:///:memory:", chain=kw.pop("chain", InMemoryChain(verifiers={VERIFIER})),
                          embedder=HashingEmbedder(), policy=policy, **kw)


# ---------------------------------------------------------------- serialization

def test_commitment_is_stable_and_nonce_bound() -> None:
    ep = demo_episode(1, "SER")
    same = CaseEpisode.from_dict(ep.to_dict())
    assert compute_commitment(ep, "n1") == compute_commitment(same, "n1")
    assert compute_commitment(ep, "n1") != compute_commitment(ep, "n2")
    ep2 = CaseEpisode.from_dict(ep.to_dict())
    ep2.amount = ep.amount + 0.01
    assert compute_commitment(ep, "n1") != compute_commitment(ep2, "n1")
    assert len(compute_commitment(ep, "n1")) == 32  # bytes32 / SHA-256


def test_record_id_is_opaque() -> None:
    rid = opaque_record_id("CASE_T009", b"k1")
    assert rid != opaque_record_id("CASE_T009", b"k2")
    assert b"CASE" not in rid and len(rid) == 32


# ---------------------------------------------------------------- write rule

def test_only_confirmed_outcomes_enter_memory() -> None:
    mem = _mem()
    ok = mem.submit(demo_episode(1, "W"))
    assert ok.status == "eligible" and ok.tx_hash

    unconfirmed = demo_episode(2, "W")
    unconfirmed.final_outcome = None
    unconfirmed.reviewer_verdict = "approve"
    unconfirmed.confidence = 0.99
    assert mem.submit(unconfirmed).status == "rejected"

    bad_source = demo_episode(3, "W")
    bad_source.confirmation_source = "llm_self_confirmed"
    assert mem.submit(bad_source).status == "rejected"

    bad_verifier = demo_episode(4, "W")
    bad_verifier.verifier = "random_agent"
    assert mem.submit(bad_verifier).status == "rejected"
    assert mem.counts()["eligible"] == 1


def test_suspicion_verdict_and_outcome_are_separate_fields() -> None:
    ep = demo_episode(5, "SEP")
    d = ep.to_dict()
    assert {"prior_suspicion", "reviewer_verdict", "final_outcome"} <= d.keys()
    assert d["final_outcome"] in {"fraud", "legitimate"}


def test_unresolved_pipeline_record_goes_to_analyst_queue() -> None:
    mem = _mem()
    res = mem.ingest_pipeline_record({"case_id": "CASE_X", "txn_id": "X", "final_label": None, "case": {}})
    assert res.status == "queued"
    assert mem.counts()["analyst_queue"] == 1 and mem.counts()["eligible"] == 0


def test_held_out_pattern_excluded_on_write_and_read() -> None:
    mem = _mem(policy=MemoryPolicy(authorized_verifiers={VERIFIER}, excluded_patterns={"account_chain"}))
    ep = demo_episode(1, "HO")
    ep.pattern_types = ["account_chain"]
    res = mem.submit(ep)
    assert res.status == "rejected" and any("held-out" in r for r in res.reasons)


def test_frozen_memory_rejects_writes() -> None:
    mem = _mem()
    mem.frozen = True
    assert mem.submit(demo_episode(1, "FR")).status == "rejected"


# ---------------------------------------------------------------- versions

def test_correction_appends_version_and_keeps_history() -> None:
    mem = _mem()
    mem.submit(demo_episode(1, "COR"))
    res = mem.correct("CASE_COR_00001", {"amount": 5000.0}, reason="wrong amount attached", verifier=VERIFIER)
    assert res.status == "eligible" and res.version == 2
    with mem.Session() as s:
        rows = s.query(MemoryCase).filter_by(case_id="CASE_COR_00001").order_by(MemoryCase.version).all()
        assert [(r.version, r.status, r.is_latest) for r in rows] == [(1, "superseded", False), (2, "eligible", True)]
        assert rows[1].payload["prior_version"] == 1
        assert mem.verify_row(rows[0]) is True  # v1 still auditable
    entry = mem.chain.get_entry(opaque_record_id("CASE_COR_00001", None), 2)
    assert entry is not None and entry.prior_version == 1


# ---------------------------------------------------------------- retrieval

def _seed_for_retrieval(mem: VerifiedMemory) -> None:
    for i in range(12):
        mem.submit(demo_episode(i, "R", step=100 + i))


def test_retrieval_returns_explained_top_n_and_respects_cutoff() -> None:
    mem = _mem(weights=ScoringWeights(top_n=5))
    _seed_for_retrieval(mem)
    q = {"step": 200, "nameOrig": "CR00003", "amount": 50_000, "pattern_types": "burst", "txn_id": "QUERY"}
    res = mem.retrieve(q)
    assert 0 < len(res) <= 5
    top = res[0]
    for key in ("case_id", "outcome", "final_label", "event_time", "confirmation_time", "evidence_for", "score", "score_reasons", "score_breakdown"):
        assert key in top
    assert top["case_id"] == "CASE_R_00003"  # exact account link wins
    assert "0 hop" in top["score_reasons"]
    scores = [r["score"] for r in res]
    assert scores == sorted(scores, reverse=True)

    # nothing from the future: cutoff before every case -> no results
    assert mem.retrieve({**q, "step": 100}) == []
    # only cases strictly before the cutoff
    early = mem.retrieve({**q, "step": 105})
    assert all(r["case_id"] < "CASE_R_00005" for r in early)


def test_link_retrieval_finds_multi_hop_connections() -> None:
    mem = _mem()
    ep = demo_episode(1, "HOP", step=50)
    ep.accounts = [{"account_id": "A", "role": "originator"}, {"account_id": "B", "role": "recipient"}]
    ep.links = [{"src": "A", "dst": "B", "txn_id": "T1", "step": 50, "amount": 10.0}]
    mem.submit(ep)
    mem.load_history_links(__import__("pandas").DataFrame(
        [{"nameOrig": "B", "nameDest": "C", "step": 60, "amount": 5.0, "txn_id": "T2"},
         {"nameOrig": "C", "nameDest": "D", "step": 70, "amount": 5.0, "txn_id": "T3"},
         {"nameOrig": "D", "nameDest": "E", "step": 150, "amount": 5.0, "txn_id": "T4"}]  # after cutoff
    ))
    via_future = mem.retrieve({"step": 100, "nameOrig": "E", "amount": 1.0})
    assert all(r["score_breakdown"]["link"] == 0 for r in via_future)  # future edge is not followed
    res = mem.retrieve({"step": 100, "nameOrig": "D", "amount": 1.0})  # D -> C -> B (case account)
    assert res and res[0]["case_id"] == "CASE_HOP_00001"
    assert res[0]["score_breakdown"]["link"] == pytest.approx(1 / 3, abs=1e-3)  # two hops


def test_tampered_row_is_quarantined_and_never_returned() -> None:
    mem = _mem()
    _seed_for_retrieval(mem)
    with mem.Session() as s:
        row = s.query(MemoryCase).filter_by(case_id="CASE_R_00003").one()
        p = dict(row.payload)
        p["amount"] = 1.0
        row.payload = p
        s.commit()
    res = mem.retrieve({"step": 200, "nameOrig": "CR00003", "amount": 50_000})
    assert "CASE_R_00003" not in {r["case_id"] for r in res}
    with mem.Session() as s:
        assert s.query(MemoryCase).filter_by(case_id="CASE_R_00003").one().status == "quarantined"


def test_chain_unavailable_means_pending_not_trusted() -> None:
    chain = InMemoryChain(verifiers={VERIFIER})
    mem = _mem(chain=chain)
    _seed_for_retrieval(mem)
    chain.available = False
    assert mem.retrieve({"step": 200, "nameOrig": "CR00003", "amount": 1}) == []
    assert mem.integrity_check().unavailable is True
    chain.available = True
    assert mem.retrieve({"step": 200, "nameOrig": "CR00003", "amount": 1})


# ---------------------------------------------------------------- integrity suites

def test_tamper_suite_detects_everything() -> None:
    results = run_tamper_suite(lambda: InMemoryChain(verifiers={VERIFIER}), n_cases=20)
    for r in results:
        assert r["detection_rate"] == 1.0, r
        assert r["false_alarms"] == 0, r


def test_write_checks_all_pass() -> None:
    for c in run_write_checks(lambda: InMemoryChain(verifiers={VERIFIER})):
        assert c["passed"], c


# ---------------------------------------------------------------- pipeline integration

def test_setup_d_end_to_end_confirm_store_anchor_retrieve_tamper_detect() -> None:
    history = _sample_history_df()
    cands = history[history["step"] >= 480].copy()
    cands["combined_anomaly_score"] = 0.8
    cands["pattern_score"] = 0.5
    cands["pattern_types"] = "burst"
    labels = dict(zip(history["txn_id"], history["isFraud"]))
    mem = _mem()
    mem.register_candidates(cands)

    first = cands.iloc[:4].drop(columns=["isFraud"])
    run_pipeline(first, history, setup="D", confirmation_labels=labels, out_dir=None, **mem.pipeline_hooks())
    assert mem.counts()["eligible"] == 4

    later = cands[cands["txn_id"] == "T011"].drop(columns=["isFraud"])
    res = run_pipeline(later, history, setup="D", out_dir=None, **mem.pipeline_hooks())
    hints = res.records[0]["case"]["memory_hints"]
    assert hints and all(h["final_label"] in (0, 1) for h in hints)
    assert res.summary["integrity_check_passed"] is True

    with mem.Session() as s:
        row = s.query(MemoryCase).first()
        p = dict(row.payload)
        p["evidence_for"] = ["nothing suspicious"]
        row.payload = p
        s.commit()
    assert mem.integrity_check().ok is False


def test_episode_from_pipeline_record_keeps_fields_apart() -> None:
    record = {
        "case_id": "CASE_T9", "txn_id": "T9", "step": 500, "status": "APPROVED_FOR_ALERT",
        "reviewer_verdict": "approve", "final_label": 0, "label_source": "ground_truth_oracle",
        "verifier": VERIFIER, "review_history": [{"round": 1, "verdict": "approve", "reason": "r"}],
        "case": {"case_id": "CASE_T9", "transaction_ids": ["T9"], "account_ids": {"nameOrig": "A", "nameDest": "B"},
                 "detector_scores": {"pattern_types": "burst"}, "tool_summaries": {}, "claim": "c",
                 "evidence_for": ["x"], "evidence_against": [], "confidence": 0.9,
                 "prompt_version": "v1", "model_version": "m"},
    }
    ep = episode_from_pipeline_record(record)
    assert ep.final_outcome == Outcome.LEGITIMATE  # confirmed outcome, not the reviewer's approval
    assert ep.reviewer_verdict == "approve"
    assert ep.prior_suspicion["confidence"] == 0.9


# ---------------------------------------------------------------- sqlite-vec

def _vec_rows(mem: VerifiedMemory) -> dict[int, list[float]]:
    import json as _json

    from sqlalchemy import text as _text

    with mem.engine.connect() as conn:
        rows = conn.execute(_text("SELECT case_row_id, vec_to_json(embedding) FROM memory_vectors")).all()
    return {int(r[0]): _json.loads(r[1]) for r in rows}


def test_sqlite_vec_matches_numpy_top5(monkeypatch) -> None:
    pytest.importorskip("sqlite_vec")
    import numpy as np

    from src.memory.db import vec_enabled

    vec_mem = _mem()
    monkeypatch.setenv("FRAUDSCOPE_DISABLE_SQLITE_VEC", "1")
    np_mem = _mem()
    monkeypatch.delenv("FRAUDSCOPE_DISABLE_SQLITE_VEC")
    assert vec_enabled(vec_mem.engine) and not vec_enabled(np_mem.engine)

    for i in range(60):
        for m in (vec_mem, np_mem):
            assert m.submit(demo_episode(i, "VEC")).status == "eligible"

    queries = ["TRANSFER of 120,000.00. patterns: burst", "CASH_OUT of 900.00. patterns: none",
               "TRANSFER of 45,000.00. patterns: repeated_recipient"]
    for q in queries:
        qvec = vec_mem.embedder.embed([q])[0]
        with vec_mem.Session() as s1, np_mem.Session() as s2:
            a = vec_mem._semantic_candidates(s1, qvec, cutoff=1000, limit=5)
            b = np_mem._semantic_candidates(s2, qvec, cutoff=1000, limit=5)
        assert len(a) == len(b) == 5
        # same scores, in the same order (numpy is the reference implementation)
        assert np.allclose(sorted(a.values(), reverse=True), sorted(b.values(), reverse=True), atol=1e-5)
        # same cases (row ids line up: both stores got the same inserts in the same order).
        # Cases tied with the 5th score may differ, since float32 noise breaks exact ties.
        fifth = min(b.values())
        assert {r for r, v in a.items() if v > fifth + 1e-5} == {r for r, v in b.items() if v > fifth + 1e-5}
        for rid in set(a) & set(b):
            assert a[rid] == pytest.approx(b[rid], abs=1e-5)

    # the full retrieval (links + scoring + integrity gate) agrees on an account-linked query
    payload = {"txn_id": "Q1", "step": 1000, "nameOrig": "CVEC00010", "amount": 50_000.0, "pattern_types": "burst"}
    got_vec, got_np = vec_mem.retrieve(payload), np_mem.retrieve(payload)
    assert got_vec and [c["case_id"] for c in got_vec][:1] == [c["case_id"] for c in got_np][:1]
    assert [round(c["score"], 4) for c in got_vec] == [round(c["score"], 4) for c in got_np]


def test_sqlite_vec_table_stays_in_sync_after_correction_and_delete() -> None:
    pytest.importorskip("sqlite_vec")
    from src.memory.db import vec_enabled

    mem = _mem()
    assert vec_enabled(mem.engine)
    for i in range(3):
        mem.submit(demo_episode(i, "SYN"))
    assert mem.correct("CASE_SYN_00001", {"pattern_summary": "corrected summary text"}, reason="analyst fix").status == "eligible"

    with mem.Session() as s:
        rows = {r.id: r.embedding for r in s.query(MemoryCase).all()}
    vecs = _vec_rows(mem)
    assert set(vecs) == set(rows) and len(rows) == 4  # v1 kept, v2 added
    for rid, emb in rows.items():
        assert vecs[rid] == pytest.approx(emb, abs=1e-6)

    # a deleted row leaves the vector table too
    with mem.Session() as s:
        victim = s.query(MemoryCase).filter_by(case_id="CASE_SYN_00002").one()
        vid = victim.id
        s.delete(victim)
        s.commit()
    assert vid not in _vec_rows(mem)

    # the superseded v1 is never returned by the semantic search
    with mem.Session() as s:
        v1 = s.query(MemoryCase).filter_by(case_id="CASE_SYN_00001", version=1).one()
        qvec = mem.embedder.embed([v1.summary])[0]
        hits = mem._semantic_candidates(s, qvec, cutoff=1000, limit=5)
    assert v1.id not in hits
