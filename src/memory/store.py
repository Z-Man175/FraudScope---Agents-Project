"""Verified memory: store, anchor, eligibility gate, hybrid retrieval, integrity checks.

Write path (brief p.2, section 02):
    validate schema -> write rule -> stable serialization + evidence hashes + private nonce
    -> SHA-256 commitment -> store row as `pending_anchor` -> verifier submits to chain
    -> receipt checked -> row becomes `eligible`. Failed / unreachable chain = stays pending,
    retried safely with `retry_pending()`.

Read path:
    semantic candidates (pgvector / sqlite-vec / numpy cosine over summary embeddings)
    + link candidates (recursive SQL over account_links / case_accounts)
    -> merge + dedupe -> eligibility gate (incl. per-row hash re-check against the chain)
    -> score -> top N with IDs, outcome, dates, evidence and score reasons.

Corrections append a new version linked to the old one; the old one stays auditable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
import logging
from typing import Any, Callable, Iterable, Mapping

import numpy as np
import pandas as pd
from sqlalchemy import select, text
from sqlalchemy.engine import Engine

from src.chain.backend import ZERO32, ChainBackend, ChainUnavailable
from src.memory.db import (
    AccountLink,
    AnalystQueueItem,
    CaseAccount,
    IntegrityAlert,
    VEC_TABLE,
    MemoryCase,
    make_engine,
    make_session_factory,
    vec_enabled,
)
from src.memory.embeddings import EMBED_DIM, Embedder, HashingEmbedder
from src.memory.policy import (
    MemoryPolicy,
    RetrievalContext,
    ScoringWeights,
    eligibility_failures,
    importance_score,
    link_score,
    behaviour_similarity,
    pattern_overlap,
    quality_score,
    recency_score,
    write_rule_violations,
)
from src.memory.schemas import CaseEpisode, Outcome, episode_from_pipeline_record, step_to_utc, validate_episode
from src.memory.serialization import (
    commitment_from_payload,
    compute_commitment,
    new_nonce,
    opaque_record_id,
    reason_commitment,
)

log = logging.getLogger(__name__)


@dataclass
class WriteResult:
    status: str  # eligible | pending_anchor | rejected | queued
    case_id: str
    version: int | None = None
    reasons: list[str] = field(default_factory=list)
    tx_hash: str | None = None


@dataclass
class IntegrityReport:
    ok: bool
    checked: int = 0
    tampered: list[tuple[str, int]] = field(default_factory=list)
    missing_on_chain: list[tuple[str, int]] = field(default_factory=list)
    deleted_from_storage: list[str] = field(default_factory=list)  # record_ids on chain, no row
    unavailable: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "checked": self.checked,
            "tampered": self.tampered,
            "missing_on_chain": self.missing_on_chain,
            "deleted_from_storage": self.deleted_from_storage,
            "unavailable": self.unavailable,
        }


def _hex(b: bytes) -> str:
    return "0x" + bytes(b).hex()


def _unhex(s: str) -> bytes:
    return bytes.fromhex(s.removeprefix("0x"))


class VerifiedMemory:
    def __init__(
        self,
        engine: Engine | str | None = None,
        chain: ChainBackend | None = None,
        embedder: Embedder | None = None,
        policy: MemoryPolicy | None = None,
        weights: ScoringWeights | None = None,
        integrity_mode: str = "chain",
        org_key: bytes | None = None,
    ) -> None:
        """`integrity_mode='off'` skips anchoring/verification. Use it ONLY to measure
        blockchain overhead; in that mode memory is not verified memory."""
        if integrity_mode not in {"chain", "off"}:
            raise ValueError("integrity_mode must be 'chain' or 'off'")
        if integrity_mode == "chain" and chain is None:
            raise ValueError("A chain backend is required when integrity_mode='chain'")
        self.engine = engine if isinstance(engine, Engine) else make_engine(engine)
        self.Session = make_session_factory(self.engine)
        self.chain = chain
        self.embedder = embedder or HashingEmbedder()
        self.policy = policy or MemoryPolicy()
        self.weights = (weights or ScoringWeights()).normalized()
        self.integrity_mode = integrity_mode
        self.org_key = org_key
        self.frozen = False  # freeze memory for the main test
        self._last_cutoff: int | None = None
        self._candidates: dict[str, dict[str, Any]] = {}
        self.stats: dict[str, int] = {"written": 0, "rejected": 0, "queued": 0, "pending": 0, "retrievals": 0, "quarantined": 0}

    # ================================================================== writes
    def submit(self, ep: CaseEpisode) -> WriteResult:
        """Store one confirmed case version and anchor it. Never raises on policy failures."""
        if self.frozen:
            return self._reject(ep, ["memory is frozen for the main test"])
        errors = validate_episode(ep)
        if errors:
            return self._reject(ep, ["schema: " + e for e in errors])
        violations = write_rule_violations(ep, self.policy)
        if violations:
            return self._reject(ep, violations)

        record_id = opaque_record_id(ep.case_id, self.org_key)
        with self.Session() as s:
            existing = s.scalars(
                select(MemoryCase).where(MemoryCase.case_id == ep.case_id).order_by(MemoryCase.version.desc())
            ).first()
            if ep.version == 1 and existing is not None:
                return self._reject(ep, [f"duplicate: {ep.case_id} already stored (use correct())"])
            if ep.version > 1:
                if existing is None or existing.version != ep.version - 1:
                    return self._reject(ep, ["broken version link"])
                if existing.status not in {"eligible", "superseded"}:
                    return self._reject(ep, [f"prior version is {existing.status}, cannot correct yet"])

            nonce = new_nonce()
            commitment = compute_commitment(ep, nonce)
            summary = ep.summary_text()
            vec = self.embedder.embed([summary])[0]
            row = MemoryCase(
                case_id=ep.case_id,
                version=ep.version,
                prior_version=ep.prior_version,
                record_id=_hex(record_id),
                status="pending_anchor",
                is_latest=False,  # flips to True only after a successful anchor
                outcome=ep.final_outcome.value,  # type: ignore[union-attr]
                confirmation_source=str(ep.confirmation_source),
                verifier=str(ep.verifier),
                confidence=ep.confidence,
                reviewer_verdict=ep.reviewer_verdict,
                event_step=int(ep.event_step),
                confirmation_step=int(ep.confirmation_step),
                primary_txn_id=ep.primary_txn_id,
                pattern_types=",".join(ep.pattern_types),
                amount=float(ep.amount),
                summary=summary,
                payload=ep.to_dict(),
                nonce=nonce,
                commitment=_hex(commitment),
                correction_reason=ep.correction_reason,
                importance=importance_score(ep),
                quality=quality_score(ep, self.policy),
                embedding=[float(x) for x in vec],
                embedder=self.embedder.name,
            )
            s.add(row)
            s.flush()
            for acct in ep.accounts:
                s.add(CaseAccount(case_row_id=row.id, account_id=acct["account_id"], role=acct["role"]))
            for link in ep.links:
                s.add(
                    AccountLink(
                        src=link["src"], dst=link["dst"],
                        step=link.get("step") if link.get("step") is not None else ep.event_step,
                        txn_id=link.get("txn_id"), amount=link.get("amount"), source="case", case_row_id=row.id,
                    )
                )
            s.commit()
            row_id = row.id

        result = self._anchor(row_id)
        if result.status == "eligible":
            self.stats["written"] += 1
        elif result.status == "pending_anchor":
            self.stats["pending"] += 1
        return result

    def _reject(self, ep: CaseEpisode, reasons: list[str]) -> WriteResult:
        self.stats["rejected"] += 1
        return WriteResult(status="rejected", case_id=ep.case_id, version=ep.version, reasons=reasons)

    def _anchor(self, row_id: int) -> WriteResult:
        with self.Session() as s:
            row = s.get(MemoryCase, row_id)
            assert row is not None
            if self.integrity_mode == "off":
                self._mark_eligible(s, row, tx_hash=None)
                s.commit()
                return WriteResult("eligible", row.case_id, row.version)

            row.anchor_attempts += 1
            reason_c = reason_commitment(row.correction_reason) if row.correction_reason else ZERO32
            try:
                receipt = self.chain.submit_entry(  # type: ignore[union-attr]
                    _unhex(row.record_id), row.version, row.prior_version or 0,
                    _unhex(row.commitment), reason_c,
                )
            except ChainUnavailable as exc:
                row.last_anchor_error = f"chain unavailable: {exc}"
                s.commit()
                return WriteResult("pending_anchor", row.case_id, row.version, [row.last_anchor_error])

            if not receipt.ok:
                row.status = "rejected"
                row.last_anchor_error = receipt.error
                s.add(IntegrityAlert(kind="rejected_write", case_id=row.case_id, version=row.version,
                                     record_id=row.record_id, detail=str(receipt.error)))
                s.commit()
                self.stats["rejected"] += 1
                return WriteResult("rejected", row.case_id, row.version, [f"chain rejected: {receipt.error}"])

            self._mark_eligible(s, row, tx_hash=receipt.tx_hash)
            s.commit()
            return WriteResult("eligible", row.case_id, row.version, tx_hash=receipt.tx_hash)

    @staticmethod
    def _mark_eligible(s, row: MemoryCase, tx_hash: str | None) -> None:
        row.status = "eligible"
        row.tx_hash = tx_hash
        row.anchored_at = datetime.now(timezone.utc)
        row.last_anchor_error = None
        prior = s.scalars(
            select(MemoryCase).where(MemoryCase.case_id == row.case_id, MemoryCase.id != row.id, MemoryCase.is_latest.is_(True))
        ).all()
        for p in prior:
            p.is_latest = False
            p.status = "superseded"
        row.is_latest = True

    def retry_pending(self) -> list[WriteResult]:
        """Safely retry anchoring. Re-reads chain state first so a tx that actually landed
        (receipt lost) is recognized instead of double-submitted."""
        results = []
        with self.Session() as s:
            ids = s.scalars(
                select(MemoryCase.id).where(MemoryCase.status == "pending_anchor").order_by(MemoryCase.case_id, MemoryCase.version)
            ).all()
        for rid in ids:
            with self.Session() as s:
                row = s.get(MemoryCase, rid)
                try:
                    if self.chain is not None and self.chain.verify(_unhex(row.record_id), row.version, _unhex(row.commitment)):
                        self._mark_eligible(s, row, tx_hash=row.tx_hash)
                        s.commit()
                        results.append(WriteResult("eligible", row.case_id, row.version))
                        continue
                except ChainUnavailable:
                    results.append(WriteResult("pending_anchor", row.case_id, row.version, ["chain unavailable"]))
                    continue
            results.append(self._anchor(rid))
        return results

    def correct(self, case_id: str, changes: Mapping[str, Any], reason: str, verifier: str | None = None,
                confirmation_source: str | None = None) -> WriteResult:
        """Append version N+1 with `changes` applied. Version N stays stored and auditable."""
        with self.Session() as s:
            latest = s.scalars(
                select(MemoryCase).where(MemoryCase.case_id == case_id, MemoryCase.is_latest.is_(True))
            ).first()
            if latest is None:
                return WriteResult("rejected", case_id, None, ["no current version to correct"])
            payload = dict(latest.payload)
        payload.update(dict(changes))
        payload["version"] = latest.version + 1
        payload["prior_version"] = latest.version
        payload["correction_reason"] = reason
        if verifier:
            payload["verifier"] = verifier
        if confirmation_source:
            payload["confirmation_source"] = confirmation_source
        return self.submit(CaseEpisode.from_dict(payload))

    def queue_for_analyst(self, case_id: str, reason: str, payload: Mapping[str, Any], txn_id: str | None = None) -> WriteResult:
        with self.Session() as s:
            s.add(AnalystQueueItem(case_id=case_id, txn_id=txn_id, reason=reason, payload=dict(payload)))
            s.commit()
        self.stats["queued"] += 1
        return WriteResult("queued", case_id, None, [reason])

    def ingest_pipeline_record(self, record: Mapping[str, Any]) -> WriteResult:
        """`memory_writer` hook for `run_pipeline`. Unconfirmed -> analyst queue, never memory."""
        case_id = str(record.get("case_id"))
        if record.get("final_label") is None:
            return self.queue_for_analyst(case_id, "no confirmed outcome", _jsonable(record), str(record.get("txn_id")))
        cand = self._candidates.get(str(record.get("txn_id")))
        ep = episode_from_pipeline_record(record, candidate=cand)
        res = self.submit(ep)
        if res.status == "rejected" and any("held-out" in r for r in res.reasons):
            return res  # held-out cases are simply excluded
        if res.status == "rejected":
            return self.queue_for_analyst(case_id, "; ".join(res.reasons), _jsonable(record), str(record.get("txn_id")))
        return res

    def register_candidates(self, candidates_df: pd.DataFrame) -> None:
        """Let the writer see amount/type for each candidate (pipeline records lack them)."""
        cols = [c for c in ("txn_id", "amount", "type", "pattern_types", "step") if c in candidates_df.columns]
        for row in candidates_df[cols].to_dict("records"):
            self._candidates[str(row["txn_id"])] = row

    def load_history_links(self, history_df: pd.DataFrame, max_step: int | None = None) -> int:
        """Optionally add raw transaction edges (relationship table) for link retrieval."""
        df = history_df
        if max_step is not None:
            df = df[df["step"] < max_step]
        rows = [
            AccountLink(src=str(r.nameOrig), dst=str(r.nameDest), step=int(r.step), txn_id=str(getattr(r, "txn_id", "")) or None,
                        amount=float(r.amount), source="history")
            for r in df.itertuples(index=False)
        ]
        with self.Session() as s:
            s.add_all(rows)
            s.commit()
        return len(rows)

    # ================================================================== integrity
    def verify_row(self, row: MemoryCase) -> bool | None:
        """Recompute the commitment from the private record and compare with the chain.
        True = consistent, False = tampered / not anchored, None = chain unavailable."""
        if self.integrity_mode == "off":
            return True
        try:
            recomputed = commitment_from_payload(row.payload, row.nonce)
        except Exception:
            return False
        # the stored row must still describe the record it claims to be
        if _hex(opaque_record_id(row.case_id, self.org_key)) != row.record_id:
            return False
        if row.payload.get("case_id") != row.case_id or int(row.payload.get("version", -1)) != row.version:
            return False
        if row.payload.get("final_outcome") != row.outcome:
            return False
        try:
            return bool(self.chain.verify(_unhex(row.record_id), row.version, recomputed))  # type: ignore[union-attr]
        except ChainUnavailable:
            return None

    def _quarantine(self, s, row: MemoryCase, kind: str, detail: str) -> None:
        row.status = "quarantined"
        s.add(IntegrityAlert(kind=kind, case_id=row.case_id, version=row.version, record_id=row.record_id, detail=detail))
        self.stats["quarantined"] += 1

    def integrity_check(self) -> IntegrityReport:
        """Verify every stored eligible/superseded version and reconcile chain vs storage."""
        report = IntegrityReport(ok=True)
        if self.integrity_mode == "off":
            return report
        with self.Session() as s:
            rows = s.scalars(select(MemoryCase).where(MemoryCase.status.in_(["eligible", "superseded"]))).all()
            for row in rows:
                report.checked += 1
                ok = self.verify_row(row)
                if ok is None:
                    report.unavailable = True
                    report.ok = False
                    s.add(IntegrityAlert(kind="chain_unavailable", detail="integrity check could not reach chain"))
                    s.commit()
                    return report
                if not ok:
                    report.ok = False
                    if self._exists_on_chain(row):
                        report.tampered.append((row.case_id, row.version))
                        self._quarantine(s, row, "tampered", "recomputed hash does not match chain")
                    else:
                        report.missing_on_chain.append((row.case_id, row.version))
                        self._quarantine(s, row, "missing_on_chain", "eligible row has no anchored record")
            # deletions: anchored versions with no storage row
            try:
                # only records OUR verifier anchored: on a shared chain other organizations'
                # records are not ours to reconcile
                chain_ids = self.chain.record_ids(verifier=getattr(self.chain, "identity", None))  # type: ignore[union-attr]
            except ChainUnavailable:
                report.unavailable = True
                report.ok = False
                s.commit()
                return report
            stored = {}
            for rid, ver in s.execute(select(MemoryCase.record_id, MemoryCase.version)).all():
                stored.setdefault(rid, set()).add(ver)
            for rid_b in chain_ids:
                rid = _hex(rid_b)
                latest = self.chain.latest_version(rid_b)  # type: ignore[union-attr]
                missing = set(range(1, latest + 1)) - stored.get(rid, set())
                if missing:
                    report.ok = False
                    report.deleted_from_storage.append(rid)
                    s.add(IntegrityAlert(kind="deleted", record_id=rid,
                                         detail=f"anchored versions {sorted(missing)} missing from storage; restore from backup"))
            s.commit()
        return report

    def _exists_on_chain(self, row: MemoryCase) -> bool:
        try:
            return self.chain.latest_version(_unhex(row.record_id)) >= row.version  # type: ignore[union-attr]
        except ChainUnavailable:
            return False

    # ================================================================== retrieval
    def _semantic_candidates(self, s, qvec: np.ndarray, cutoff: int, limit: int = 50) -> dict[int, float]:
        base = select(MemoryCase).where(
            MemoryCase.status == "eligible", MemoryCase.is_latest.is_(True),
            MemoryCase.event_step < cutoff, MemoryCase.embedder == self.embedder.name,
        )
        if self.engine.dialect.name == "postgresql":
            dist = MemoryCase.embedding.cosine_distance([float(x) for x in qvec])  # pgvector operator <=>
            rows = s.execute(base.add_columns(dist.label("d")).order_by(dist).limit(limit)).all()
            return {r[0].id: float(max(0.0, 1.0 - r.d)) for r in rows}
        if vec_enabled(self.engine) and len(qvec) == EMBED_DIM and float(np.linalg.norm(qvec)) > 0:
            return self._semantic_candidates_vec(s, base, qvec, limit)
        rows = s.scalars(base).all()
        if not rows:
            return {}
        mat = np.asarray([r.embedding for r in rows], dtype=np.float32)
        sims = mat @ qvec / (np.linalg.norm(mat, axis=1) * (np.linalg.norm(qvec) or 1.0) + 1e-12)
        order = np.argsort(-sims)[:limit]
        return {rows[i].id: float(max(0.0, sims[i])) for i in order}

    def _semantic_candidates_vec(self, s, base, qvec: np.ndarray, limit: int) -> dict[int, float]:
        """sqlite-vec KNN over `memory_vectors` (cosine), then the same filters as the other paths.
        The filters run after the vector search, so over-fetch; widen once if too few survive."""
        k = limit * 4
        while True:
            hits = s.execute(
                text(f"SELECT case_row_id, distance FROM {VEC_TABLE} WHERE embedding MATCH :q AND k = :k ORDER BY distance"),
                {"q": json.dumps([float(x) for x in qvec]), "k": k},
            ).all()
            dist = {int(r[0]): float(r[1]) for r in hits}
            if not dist:
                return {}
            keep = s.scalars(base.with_only_columns(MemoryCase.id).where(MemoryCase.id.in_(list(dist)))).all()
            if len(keep) >= limit or len(hits) < k:
                break
            k *= 4
        ordered = sorted(keep, key=lambda i: (dist[i], i))[:limit]
        return {i: float(max(0.0, 1.0 - dist[i])) for i in ordered}

    def _link_candidates(self, s, accounts: list[str], cutoff: int, max_hops: int = 2) -> dict[int, int]:
        accounts = [a for a in dict.fromkeys(accounts) if a]
        if not accounts:
            return {}
        seed = " UNION ".join(f"SELECT CAST(:a{i} AS VARCHAR(64)) AS acct, 0 AS hops" for i in range(len(accounts)))
        sql = text(
            f"""
            WITH RECURSIVE reach(acct, hops) AS (
                {seed}
                UNION
                SELECT CASE WHEN l.src = r.acct THEN l.dst ELSE l.src END, r.hops + 1
                FROM account_links l JOIN reach r ON (l.src = r.acct OR l.dst = r.acct)
                WHERE r.hops < :max_hops AND l.step < :cutoff
            )
            SELECT ca.case_row_id, MIN(r.hops) AS hops
            FROM reach r JOIN case_accounts ca ON ca.account_id = r.acct
            GROUP BY ca.case_row_id
            """
        )
        params = {f"a{i}": a for i, a in enumerate(accounts)}
        params.update(max_hops=max_hops, cutoff=cutoff)
        return {int(r[0]): int(r[1]) for r in s.execute(sql, params).all()}

    def retrieve(self, payload: Mapping[str, Any], requester: str = "investigation_agent") -> list[dict[str, Any]]:
        """`memory_retriever` hook. Returns up to `weights.top_n` eligible, verified cases."""
        self.stats["retrievals"] += 1
        step = payload.get("step")
        if step is None:
            step = payload.get("cutoff_step", self._last_cutoff)
        if step is None:
            return []  # without a cutoff we cannot prove no future information leaks
        cutoff = int(step)
        self._last_cutoff = cutoff

        accounts = [str(payload.get(k)) for k in ("nameOrig", "nameDest", "account_id") if payload.get(k)]
        patterns = [p.strip() for p in str(payload.get("pattern_types", "") or "").replace(";", ",").split(",") if p.strip()]
        ctx = RetrievalContext(cutoff_step=cutoff, requester=requester, query_accounts=accounts,
                               query_pattern_types=patterns, query_txn_id=payload.get("txn_id"))
        amount = float(payload.get("amount", 0.0) or 0.0)
        cand = self._candidates.get(str(payload.get("txn_id")), {})
        ctx.query_type = str(payload.get("type") or cand.get("type") or "") or None
        ctx.query_amount = amount or float(cand.get("amount", 0.0) or 0.0) or None
        qtext = f"{ctx.query_type or 'TRANSFER'} of {amount:,.2f}. patterns: {', '.join(patterns) or 'none'}"
        if payload.get("query_text"):
            qtext += ". " + str(payload["query_text"])
        qvec = self.embedder.embed([qtext])[0]

        with self.Session() as s:
            sem = self._semantic_candidates(s, qvec, cutoff)
            links = self._link_candidates(s, accounts, cutoff)
            ids = list(dict.fromkeys(list(sem) + list(links)))  # merge + dedupe
            if not ids:
                return []
            rows = s.scalars(select(MemoryCase).where(MemoryCase.id.in_(ids))).all()

            # 1) every gate check except integrity (cheap, local)
            ranked: list[tuple[float, MemoryCase, dict[str, Any]]] = []
            for row in rows:
                if eligibility_failures(row, ctx, self.policy, integrity_ok=True):
                    continue
                total, item = self._score(row, ctx, sem.get(row.id, 0.0), links.get(row.id), patterns)
                if item["score_breakdown"]["relevance"] >= self.weights.min_relevance:
                    ranked.append((total, row, item))
            ranked.sort(key=lambda t: (-t[0], t[2]["case_id"]))

            # 2) integrity gate, in rank order, until top_n cases have PASSED it.
            #    Nothing is ever returned without a successful on-read hash check.
            out: list[dict[str, Any]] = []
            for _, row, item in ranked:
                if len(out) >= self.weights.top_n:
                    break
                ok = self.verify_row(row)
                if ok is True:
                    out.append(item)
                elif ok is False:
                    self._quarantine(s, row, "tampered", "failed on-read hash check")
                # ok is None: chain unavailable -> treated as pending, skipped
            s.commit()
        return out

    def _score(self, row: MemoryCase, ctx: RetrievalContext, semantic: float, hops: int | None,
               q_patterns: list[str]) -> tuple[float, dict[str, Any]]:
        w = self.weights
        # semantic match = calibrated embedding similarity + structured behaviour similarity
        floor = float(getattr(self.embedder, "similarity_floor", 0.0))
        emb = max(0.0, (semantic - floor) / (1.0 - floor)) if floor < 1 else 0.0
        struct = behaviour_similarity(ctx, row, q_patterns)
        sem = 0.5 * emb + 0.5 * struct
        lnk = link_score(hops)
        # an explicit account path is relevant on its own (it catches what text similarity misses)
        relevance = max(w.semantic_share * sem + (1 - w.semantic_share) * lnk, lnk)
        recency = recency_score(row.event_step, ctx.cutoff_step, w.recency_half_life_steps)
        total = w.relevance * relevance + w.importance * row.importance + w.recency * recency + w.quality * row.quality
        reasons = [f"semantic match {sem:.2f} (text {emb:.2f}, behaviour {struct:.2f})"]
        reasons.append(f"linked within {hops} hop(s)" if hops is not None else "no account link")
        reasons.append(f"importance {row.importance:.2f}, recency {recency:.2f}, quality {row.quality:.2f}")
        p = row.payload
        out = {
            "case_id": row.case_id,
            "version": row.version,
            "txn_id": row.primary_txn_id,
            "outcome": row.outcome,
            "final_label": 1 if row.outcome == Outcome.FRAUD.value else 0,
            "event_time": p.get("event_time"),
            "confirmation_time": p.get("confirmation_time"),
            "pattern_types": [x for x in (row.pattern_types or "").split(",") if x],
            "evidence_for": p.get("evidence_for", [])[:3],
            "evidence_against": p.get("evidence_against", [])[:3],
            "verifier": row.verifier,
            "confirmation_source": row.confirmation_source,
            "score": round(total, 4),
            "score_breakdown": {"relevance": round(relevance, 4), "semantic": round(sem, 4), "text": round(emb, 4),
                                 "behaviour": round(struct, 4), "link": round(lnk, 4),
                                 "importance": round(row.importance, 4), "recency": round(recency, 4),
                                 "quality": round(row.quality, 4)},
            "score_reasons": "; ".join(reasons),
            "integrity": {"verified": self.integrity_mode == "chain", "record_id": row.record_id, "tx_hash": row.tx_hash},
        }
        return total, out

    # ================================================================== pipeline adapters
    def pipeline_hooks(self) -> dict[str, Callable[..., Any]]:
        """kwargs for `run_pipeline(..., **memory.pipeline_hooks())` in Setup D."""
        return {
            "memory_retriever": self.retrieve,
            "memory_writer": self.ingest_pipeline_record,
            "integrity_checker": lambda: self.integrity_check().ok,
        }

    def counts(self) -> dict[str, int]:
        with self.Session() as s:
            out = {}
            for status in ("eligible", "pending_anchor", "superseded", "quarantined", "rejected"):
                out[status] = len(s.scalars(select(MemoryCase.id).where(MemoryCase.status == status)).all())
            out["analyst_queue"] = len(s.scalars(select(AnalystQueueItem.id)).all())
            out["alerts"] = len(s.scalars(select(IntegrityAlert.id)).all())
        return out


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if hasattr(obj, "item"):
        return obj.item()
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return str(obj)
