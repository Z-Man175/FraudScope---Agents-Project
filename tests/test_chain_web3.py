"""Integration tests against the deployed FraudMemoryRegistry (Hardhat node).

Skipped unless a node is reachable and contracts/deployments/localhost.json exists:
    cd contracts; npx hardhat node
    cd contracts; npx hardhat run scripts/deploy.js --network localhost
"""

from __future__ import annotations

import hashlib
from pathlib import Path
import sys
import time

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEPLOYMENT = REPO_ROOT / "contracts" / "deployments" / "localhost.json"


def _chain():
    pytest.importorskip("web3")
    if not DEPLOYMENT.exists():
        pytest.skip("no local deployment")
    from src.chain.client import Web3Chain

    c = Web3Chain(network="localhost")
    if not c.is_connected():
        pytest.skip("hardhat node not running")
    try:
        c.latest_version(b"\x01" * 32)
    except Exception:
        pytest.skip("deployment file is stale (node restarted?)")
    return c


def _h(s: str) -> bytes:
    return hashlib.sha256(s.encode()).digest()


def test_contract_rules_via_web3() -> None:
    c = _chain()
    rid = _h(f"web3-test-{time.time_ns()}")
    assert c.submit_entry(rid, 1, 0, _h("v1")).ok
    assert c.verify(rid, 1, _h("v1")) and not c.verify(rid, 1, _h("tampered"))
    assert c.submit_entry(rid, 1, 0, _h("again")).error == "DuplicateVersion"
    assert c.submit_entry(rid, 3, 2, _h("v3"), _h("r")).error == "BrokenVersionLink"
    assert c.submit_entry(rid, 2, 1, _h("v2")).error == "MissingCorrectionReason"
    assert c.submit_entry(_h(f"u{time.time_ns()}"), 1, 0, _h("x"), attestation=0).error == "UnconfirmedOutcome"
    r2 = c.submit_entry(rid, 2, 1, _h("v2"), _h("reason"))
    assert r2.ok and r2.tx_hash and r2.block_number
    e = c.get_entry(rid, 2)
    assert e.prior_version == 1 and e.prior_commitment == _h("v1")
    assert rid in c.record_ids(verifier=c.identity)


def test_memory_end_to_end_on_real_contract() -> None:
    c = _chain()
    from src.evaluation.integrity_eval import demo_episode
    from src.memory import MemoryPolicy, VerifiedMemory
    from src.memory.db import MemoryCase
    from src.memory.embeddings import HashingEmbedder

    from src.chain.client import Web3Chain

    chain = Web3Chain.with_fresh_verifier(network="localhost")
    mem = VerifiedMemory("sqlite:///:memory:", chain=chain, embedder=HashingEmbedder(),
                         policy=MemoryPolicy(authorized_verifiers={"ground_truth_oracle"}),
                         org_key=_h(f"e2e-{time.time_ns()}"))
    for i in range(5):
        assert mem.submit(demo_episode(i, "E2E")).status == "eligible"
    assert mem.integrity_check().ok
    res = mem.retrieve({"step": 10_000, "nameOrig": "CE2E00002", "amount": 1000.0})
    assert res and res[0]["integrity"]["tx_hash"]
    with mem.Session() as s:
        row = s.query(MemoryCase).filter_by(case_id="CASE_E2E_00002").one()
        p = dict(row.payload)
        p["amount"] = 1.0
        row.payload = p
        s.commit()
    rep = mem.integrity_check()
    assert not rep.ok and ("CASE_E2E_00002", 1) in rep.tampered
