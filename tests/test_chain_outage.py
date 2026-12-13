"""Opt-in: pending writes on a REAL chain when a node goes down, then a safe retry.

Uses the native Besu QBFT network (4 validators, RPC on validator1). The test stops validator1,
so the Python bridge loses its RPC endpoint while the other three keep producing blocks.

    python besu/setup_network.py
    powershell -ExecutionPolicy Bypass -File besu/start_network.ps1
    (load besu/network/accounts.env, then) cd contracts; npx hardhat run scripts/deploy.js --network besu
    $env:FRAUDSCOPE_OUTAGE_TEST = "besu"; python -m pytest -q tests/test_chain_outage.py

Skipped unless FRAUDSCOPE_OUTAGE_TEST=besu. Do not run it while another experiment uses the network.
(A Hardhat node keeps its chain in memory, so it cannot be "restarted" with its state; Besu can.)
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import subprocess
import sys
import time

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

BESU = REPO_ROOT / "besu"
NODE = "validator1"  # the RPC endpoint the bridge talks to

pytestmark = pytest.mark.skipif(os.environ.get("FRAUDSCOPE_OUTAGE_TEST") != "besu",
                                reason="opt-in: set FRAUDSCOPE_OUTAGE_TEST=besu with the native Besu network running")


def _ps(script: str, *args: str) -> None:
    # The restarted Besu node is a long-lived child: give the script no handles of ours to inherit
    # (otherwise it keeps pytest's stdout pipe open and whatever reads it never finishes).
    log = BESU / "network" / f"{Path(script).stem}.test.log"
    with open(log, "ab") as fh:
        subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(BESU / script), *args],
                       stdin=subprocess.DEVNULL, stdout=fh, stderr=subprocess.STDOUT, check=True, timeout=300,
                       close_fds=True)


def _stop() -> None:
    _ps("stop_network.ps1", "-Node", NODE)
    time.sleep(1)


def _start() -> None:
    _ps("start_network.ps1", "-Node", NODE)


@pytest.fixture()
def memory(monkeypatch):
    pytest.importorskip("web3")
    env_file = BESU / "network" / "accounts.env"
    if not env_file.exists() or not (REPO_ROOT / "contracts" / "deployments" / "besu.json").exists():
        pytest.skip("Besu network not set up / contract not deployed")
    for line in env_file.read_text().splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            monkeypatch.setenv(k.strip(), v.strip())
    monkeypatch.setenv("FRAUDSCOPE_CHAIN_RPC", "http://127.0.0.1:8545")

    from src.chain.client import Web3Chain
    from src.evaluation.integrity_eval import VERIFIER
    from src.memory import MemoryPolicy, VerifiedMemory
    from src.memory.embeddings import HashingEmbedder

    if not Web3Chain(network="besu").is_connected():
        pytest.skip("Besu RPC not reachable")
    # own verifier key per store, so integrity_check() reconciles only this test's records
    chain = Web3Chain.with_fresh_verifier(network="besu", receipt_timeout=30)
    mem = VerifiedMemory("sqlite:///:memory:", chain=chain, embedder=HashingEmbedder(),
                         policy=MemoryPolicy(authorized_verifiers={VERIFIER}),
                         org_key=hashlib.sha256(f"outage-{time.time_ns()}".encode()).digest())
    yield mem
    _start()  # never leave the network with a node down


def _episode(tag: str):
    from src.evaluation.integrity_eval import demo_episode

    return demo_episode(1, f"OUT{tag}{time.time_ns() % 10**8}")


def _query(ep) -> dict:
    return {"txn_id": "QOUT", "step": ep.event_step + 100, "nameOrig": ep.accounts[0]["account_id"],
            "amount": ep.amount, "pattern_types": ",".join(ep.pattern_types)}


def _rid(mem, ep) -> bytes:
    from src.memory.serialization import opaque_record_id

    return opaque_record_id(ep.case_id, mem.org_key)


def test_node_down_before_write_then_retry(memory) -> None:
    ep = _episode("A")
    _stop()
    try:
        r = memory.submit(ep)
        assert r.status == "pending_anchor"
        assert memory.retrieve(_query(ep)) == []  # pending is never retrieved
        assert memory.retry_pending()[0].status == "pending_anchor"  # still down: stays pending
    finally:
        _start()
    assert memory.retrieve(_query(ep)) == []  # still pending until retried
    res = memory.retry_pending()
    assert [x.status for x in res] == ["eligible"]
    assert memory.chain.latest_version(_rid(memory, ep)) == 1
    assert memory.retry_pending() == []  # nothing left, nothing resubmitted
    assert [c["case_id"] for c in memory.retrieve(_query(ep))][:1] == [ep.case_id]
    assert memory.integrity_check().ok


def test_node_dies_after_send_before_receipt(memory) -> None:
    """The transaction is sent, then the RPC node dies before the receipt arrives (lost receipt).
    The retry must re-read chain state and end with exactly one version on chain."""
    chain = memory.chain
    eth = chain.w3.eth
    original_wait = eth.wait_for_transaction_receipt
    sent: list[str] = []

    def wait_then_die(tx_hash, *a, **kw):
        sent.append(tx_hash.hex() if hasattr(tx_hash, "hex") else str(tx_hash))
        time.sleep(0.5)  # give the node a moment to gossip the tx to the other validators
        _stop()
        return original_wait(tx_hash, *a, **kw)

    submits = {"n": 0}
    real_submit = chain.submit_entry

    def counting_submit(*a, **kw):
        submits["n"] += 1
        return real_submit(*a, **kw)

    ep = _episode("B")
    eth.wait_for_transaction_receipt = wait_then_die
    chain.submit_entry = counting_submit
    try:
        r = memory.submit(ep)
    finally:
        eth.wait_for_transaction_receipt = original_wait
        _start()
    assert sent, "the transaction was never sent"
    assert r.status == "pending_anchor"

    # wait until the chain state is readable, then retry
    deadline = time.time() + 60
    while time.time() < deadline and not chain.is_connected():
        time.sleep(1)
    res = memory.retry_pending()
    assert [x.status for x in res] == ["eligible"]
    assert chain.latest_version(_rid(memory, ep)) == 1  # exactly one version, no duplicate
    assert memory.counts()["eligible"] == 1
    # whether the lost tx landed (recognized, 1 submit) or not (resubmitted, 2 submits),
    # the retry never produced a DuplicateVersion rejection
    assert submits["n"] in (1, 2)
    print(f"lost-receipt case: {'recognized on chain' if submits['n'] == 1 else 'resubmitted once'}")
