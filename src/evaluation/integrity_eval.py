"""Blockchain integrity experiments: tamper tests, write-path checks, overhead.

    python -m src.evaluation.integrity_eval --n-cases 100                 # contract-rule mirror
    python -m src.evaluation.integrity_eval --n-cases 100 --chain web3    # real contract (Hardhat/Besu)

Tampering kinds (each on a fresh store, 20% of rows tampered):
    edit_evidence_amount   change the amount inside the stored case (5,000 -> 500 example)
    edit_evidence_text     rewrite an evidence-for line
    flip_outcome           change fraud <-> legitimate (row column and payload)
    recompute_commitment   edit the case AND recompute the stored commitment (insider)
    swap_records           swap two rows' private payloads + nonces
    delete_row             delete an anchored row (detected by reconciling chain vs storage)
    insert_unanchored      insert a forged "eligible" row that was never anchored

Write-path checks: unauthorized verifier, unconfirmed outcome, duplicate version,
broken version link, correction (v2 linked to v1, v1 still auditable), and a pending
write while the chain is down followed by a safe retry.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import random
import time
from pathlib import Path
from typing import Any, Callable

from src.chain.backend import ZERO32, ChainBackend, ChainUnavailable, InMemoryChain
from src.memory.db import MemoryCase
from src.memory.embeddings import HashingEmbedder
from src.memory.policy import MemoryPolicy
from src.memory.schemas import CaseEpisode, Outcome
from src.memory.serialization import compute_commitment, new_nonce
from src.memory.store import VerifiedMemory

REPO_ROOT = Path(__file__).resolve().parents[2]
VERIFIER = "ground_truth_oracle"


def demo_episode(i: int, prefix: str, step: int | None = None) -> CaseEpisode:
    """Deterministic synthetic confirmed case for integrity experiments."""
    rnd = random.Random(f"{prefix}-{i}")
    fraud = rnd.random() < 0.5
    orig, dest = f"C{prefix}{i:05d}", f"M{prefix}{rnd.randint(0, i // 3 + 1):05d}"
    amt = round(rnd.uniform(500, 250_000), 2)
    st = step if step is not None else 10 + i
    pattern = rnd.choice(["burst", "repeated_recipient", ""])
    return CaseEpisode(
        case_id=f"CASE_{prefix}_{i:05d}",
        version=1,
        transaction_ids=[f"T{prefix}{i:06d}"],
        primary_txn_id=f"T{prefix}{i:06d}",
        accounts=[{"account_id": orig, "role": "originator"}, {"account_id": dest, "role": "recipient"}],
        links=[{"src": orig, "dst": dest, "txn_id": f"T{prefix}{i:06d}", "step": st, "amount": amt}],
        event_step=st, investigation_step=st, confirmation_step=st,
        amount=amt, txn_type=rnd.choice(["TRANSFER", "CASH_OUT"]),
        pattern_types=[pattern] if pattern else [],
        pattern_summary=f"demo case {i}",
        claim="suspected fraud" if fraud else "possible false alarm",
        evidence_for=[f"amount {amt:,.2f} is {rnd.randint(3, 30)}x the account median"],
        evidence_against=["established recipient"] if not fraud else [],
        inspections=["account_history", "recipient_history"],
        decisions=[{"actor": "investigation_agent", "decision": "suspicion", "reason": "demo", "round": 1, "time": None}],
        reviewer_verdict=rnd.choice(["approve", "reject"]),
        final_outcome=Outcome.FRAUD if fraud else Outcome.LEGITIMATE,
        confirmation_source="ground_truth_oracle",
        verifier=VERIFIER,
        confidence=round(rnd.uniform(0.3, 0.95), 4),
        model_version="local-deterministic-v1",
        prompt_version="v1",
    )


def _memory(chain: ChainBackend | None, tag: str, mode: str = "chain") -> VerifiedMemory:
    key = hashlib.sha256(f"integrity-{tag}-{time.time_ns()}".encode()).digest()
    return VerifiedMemory("sqlite:///:memory:", chain=chain, embedder=HashingEmbedder(),
                          policy=MemoryPolicy(authorized_verifiers={VERIFIER}), integrity_mode=mode, org_key=key)


def _fill(mem: VerifiedMemory, n: int, prefix: str) -> list[int]:
    for i in range(n):
        res = mem.submit(demo_episode(i, prefix))
        assert res.status == "eligible", res
    with mem.Session() as s:
        return [r.id for r in s.query(MemoryCase).order_by(MemoryCase.id).all()]


TamperFn = Callable[[VerifiedMemory, list[int], random.Random], set[str]]


def _edit_payload(field: str, fn) -> TamperFn:
    def tamper(mem, ids, rnd):
        hit = set()
        with mem.Session() as s:
            for rid in ids:
                row = s.get(MemoryCase, rid)
                p = copy.deepcopy(row.payload)
                p[field] = fn(p[field])
                row.payload = p
                hit.add(row.case_id)
            s.commit()
        return hit
    return tamper


def _flip_outcome(mem, ids, rnd):
    hit = set()
    with mem.Session() as s:
        for rid in ids:
            row = s.get(MemoryCase, rid)
            new = "legitimate" if row.outcome == "fraud" else "fraud"
            p = copy.deepcopy(row.payload)
            p["final_outcome"] = new
            row.payload, row.outcome = p, new
            hit.add(row.case_id)
        s.commit()
    return hit


def _recompute(mem, ids, rnd):
    hit = set()
    with mem.Session() as s:
        for rid in ids:
            row = s.get(MemoryCase, rid)
            p = copy.deepcopy(row.payload)
            p["amount"] = round(p["amount"] / 10, 2)
            nonce = new_nonce()
            row.payload, row.nonce = p, nonce
            row.commitment = "0x" + compute_commitment(CaseEpisode.from_dict(p), nonce).hex()
            hit.add(row.case_id)
        s.commit()
    return hit


def _swap(mem, ids, rnd):
    hit = set()
    with mem.Session() as s:
        for a, b in zip(ids[0::2], ids[1::2]):
            ra, rb = s.get(MemoryCase, a), s.get(MemoryCase, b)
            ra.payload, rb.payload = copy.deepcopy(rb.payload), copy.deepcopy(ra.payload)
            ra.nonce, rb.nonce = rb.nonce, ra.nonce
            hit |= {ra.case_id, rb.case_id}
        s.commit()
    return hit


def _delete(mem, ids, rnd):
    hit = set()
    with mem.Session() as s:
        for rid in ids:
            row = s.get(MemoryCase, rid)
            hit.add(row.record_id)
            s.delete(row)
        s.commit()
    return hit


def _insert_forged(mem, ids, rnd):
    hit = set()
    with mem.Session() as s:
        for k, rid in enumerate(ids):
            src = s.get(MemoryCase, rid)
            ep = CaseEpisode.from_dict(copy.deepcopy(src.payload))
            ep.case_id = f"{ep.case_id}_FORGED{k}"
            nonce = new_nonce()
            from src.memory.serialization import opaque_record_id
            s.add(MemoryCase(
                case_id=ep.case_id, version=1, prior_version=None,
                record_id="0x" + opaque_record_id(ep.case_id, mem.org_key).hex(), status="eligible", is_latest=True,
                outcome=src.outcome, confirmation_source=src.confirmation_source, verifier=src.verifier,
                confidence=src.confidence, event_step=src.event_step, confirmation_step=src.confirmation_step,
                primary_txn_id=src.primary_txn_id + "F", pattern_types=src.pattern_types, amount=src.amount,
                summary=src.summary, payload=ep.to_dict(), nonce=nonce,
                commitment="0x" + compute_commitment(ep, nonce).hex(), importance=src.importance,
                quality=src.quality, embedding=src.embedding, embedder=src.embedder,
            ))
            hit.add(ep.case_id)
        s.commit()
    return hit


TAMPERS: dict[str, TamperFn] = {
    "edit_evidence_amount": _edit_payload("amount", lambda a: round(float(a) / 10, 2)),
    "edit_evidence_text": _edit_payload("evidence_for", lambda ev: ["account behaviour is normal"] + list(ev)[1:]),
    "flip_outcome": _flip_outcome,
    "recompute_commitment": _recompute,
    "swap_records": _swap,
    "delete_row": _delete,
    "insert_unanchored": _insert_forged,
}


def run_tamper_suite(chain_factory: Callable[[], ChainBackend], n_cases: int, frac: float = 0.2, seed: int = 42) -> list[dict[str, Any]]:
    out = []
    for kind, fn in TAMPERS.items():
        rnd = random.Random(f"{seed}-{kind}")
        mem = _memory(chain_factory(), kind)
        ids = _fill(mem, n_cases, prefix=f"{kind[:3].upper()}{seed}")
        targets = sorted(rnd.sample(ids, max(2, int(n_cases * frac))))
        hit = fn(mem, targets, rnd)
        rep = mem.integrity_check()
        flagged = set(c for c, _ in rep.tampered) | set(c for c, _ in rep.missing_on_chain) | set(rep.deleted_from_storage)
        detected = len(hit & flagged)
        out.append({
            "kind": kind, "tampered": len(hit), "detected": detected,
            "detection_rate": detected / len(hit) if hit else float("nan"),
            "false_alarms": len(flagged - hit),
        })
    return out


def run_write_checks(chain_factory: Callable[[], ChainBackend]) -> list[dict[str, Any]]:
    checks = []

    def add(name, expected, observed, passed):
        checks.append({"check": name, "expected": expected, "observed": observed, "passed": bool(passed)})

    # unauthorized verifier at the chain level
    chain = chain_factory()
    try:
        r = chain.submit_entry(hashlib.sha256(b"unauth").digest(), 1, 0, hashlib.sha256(b"x").digest(), ZERO32,
                               sender="0x000000000000000000000000000000000000dEaD" if not isinstance(chain, InMemoryChain) else "intruder")
        add("unauthorized verifier write", "rejected", r.error or "accepted", not r.ok)
    except Exception as exc:  # web3 may refuse to send from an unknown account
        add("unauthorized verifier write", "rejected", type(exc).__name__, True)

    # unconfirmed outcome: memory write rule AND chain attestation
    mem = _memory(chain_factory(), "unconfirmed")
    ep = demo_episode(1, "UNC")
    ep.final_outcome = None
    r = mem.submit(ep)
    add("unconfirmed case into memory", "rejected", r.status, r.status == "rejected")
    rc = mem.chain.submit_entry(hashlib.sha256(b"unc").digest(), 1, 0, hashlib.sha256(b"y").digest(), ZERO32, attestation=0)
    add("chain attestation != CONFIRMED", "rejected", rc.error or "accepted", not rc.ok)

    ep2 = demo_episode(2, "REV")
    ep2.final_outcome, ep2.reviewer_verdict = None, "approve"
    r = mem.submit(ep2)
    add("reviewer approval without confirmation", "rejected", r.status, r.status == "rejected")

    # duplicate + broken link
    mem = _memory(chain_factory(), "dup")
    mem.submit(demo_episode(1, "DUP"))
    r = mem.submit(demo_episode(1, "DUP"))
    add("duplicate version", "rejected", r.status, r.status == "rejected")
    bad = demo_episode(1, "DUP")
    bad.version, bad.prior_version, bad.correction_reason = 3, 2, "skip"
    r = mem.submit(bad)
    add("broken version link (v3 after v1)", "rejected", r.status, r.status == "rejected")

    # correction
    r = mem.correct("CASE_DUP_00001", {"amount": 5000.0}, reason="analyst corrected amount", verifier=VERIFIER)
    with mem.Session() as s:
        rows = s.query(MemoryCase).filter_by(case_id="CASE_DUP_00001").order_by(MemoryCase.version).all()
        statuses = [(x.version, x.status) for x in rows]
        v1_ok = mem.verify_row(rows[0]) is True
    add("correction -> v2 linked to v1, v1 auditable", "v1 superseded+verifiable, v2 eligible",
        f"{statuses}, v1 verifies={v1_ok}", statuses == [(1, "superseded"), (2, "eligible")] and v1_ok and r.status == "eligible")
    r = mem.correct("CASE_DUP_00001", {"amount": 1.0}, reason="", verifier=VERIFIER)
    add("correction without reason", "rejected", r.status, r.status == "rejected")

    # pending while chain down, then retry
    chain = chain_factory()
    mem = _memory(chain, "pending")
    if isinstance(chain, InMemoryChain):
        chain.available = False
        r1 = mem.submit(demo_episode(1, "PEN"))
        hidden = mem.retrieve({"step": 10_000, "nameOrig": "CPEN00001", "amount": 1000})
        chain.available = True
        r2 = mem.retry_pending()
        ok = r1.status == "pending_anchor" and not hidden and r2 and r2[0].status == "eligible"
        add("chain down -> pending (not retrievable) -> retry -> eligible", "pending then eligible",
            f"{r1.status}, retrievable_while_pending={bool(hidden)}, retry={r2[0].status if r2 else None}", ok)
    return checks


def measure_overhead(chain_factory: Callable[[], ChainBackend], n_cases: int, n_queries: int = 50) -> dict[str, float]:
    def bench(mode: str) -> tuple[float, float, float]:
        mem = _memory(chain_factory() if mode == "chain" else None, f"ovh-{mode}", mode=mode)
        t0 = time.perf_counter()
        for i in range(n_cases):
            mem.submit(demo_episode(i, f"OV{mode[0].upper()}"))
        w = (time.perf_counter() - t0) * 1000 / n_cases
        t0 = time.perf_counter()
        for q in range(n_queries):
            ep = demo_episode(q % n_cases, f"OV{mode[0].upper()}")
            mem.retrieve({"step": n_cases + 100, "nameOrig": ep.accounts[0]["account_id"], "amount": ep.amount,
                          "pattern_types": ",".join(ep.pattern_types)})
        r = (time.perf_counter() - t0) * 1000 / n_queries
        t0 = time.perf_counter()
        mem.integrity_check()
        sweep = (time.perf_counter() - t0) * 1000
        return w, r, sweep

    w_off, r_off, _ = bench("off")
    w_on, r_on, sweep = bench("chain")
    return {"n_cases": n_cases, "n_queries": n_queries, "write_ms_off": w_off, "write_ms_chain": w_on,
            "read_ms_off": r_off, "read_ms_chain": r_on, "sweep_ms": sweep}


def run_integrity_eval(chain: str = "memory", n_cases: int = 100, network: str = "localhost",
                       out_dir: Path = REPO_ROOT / "reports" / "results") -> dict[str, Any]:
    if chain == "web3":
        from src.chain.client import Web3Chain

        name = Web3Chain(network=network).name
        # every store gets its own authorized verifier key, as separate organizations would
        factory: Callable[[], ChainBackend] = lambda: Web3Chain.with_fresh_verifier(network=network)
    else:
        factory = lambda: InMemoryChain(verifiers={VERIFIER})
        name = "in_memory_mirror"
    from src.memory.db import vec_enabled

    probe = _memory(None, "probe", mode="off")
    result = {
        "chain": name,
        "n_cases": n_cases,
        "vector_search": "sqlite-vec (vec0, cosine)" if vec_enabled(probe.engine) else "numpy cosine (sqlite-vec not loaded)",
        "tamper": run_tamper_suite(factory, n_cases),
        "write_checks": run_write_checks(factory),
        "overhead": measure_overhead(factory, n_cases),
    }
    from src.evaluation.report import write_integrity_report

    stem = "INTEGRITY" if chain != "web3" or network == "localhost" else f"INTEGRITY_{network}"
    result["report"] = str(write_integrity_report(out_dir, result, stem=stem))
    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--chain", choices=["memory", "web3"], default="memory")
    p.add_argument("--network", default="localhost")
    p.add_argument("--n-cases", type=int, default=100)
    p.add_argument("--out-dir", type=Path, default=REPO_ROOT / "reports" / "results")
    a = p.parse_args()
    res = run_integrity_eval(a.chain, a.n_cases, a.network, a.out_dir)
    for t in res["tamper"]:
        print(f"{t['kind']:<22} detected {t['detected']}/{t['tampered']}  false_alarms={t['false_alarms']}")
    for c in res["write_checks"]:
        print(f"{'PASS' if c['passed'] else 'FAIL'}  {c['check']}: {c['observed']}")
    print({k: round(v, 3) if isinstance(v, float) else v for k, v in res["overhead"].items()})
    print(f"Wrote {res['report']}")


if __name__ == "__main__":
    main()
