"""Blockchain integrity layer: a shared receipt for confirmed memory versions.

The chain never sees private data. It stores an opaque record ID, a version, a SHA-256
commitment, the prior-version link and the verifier's attestation.

Backends (same interface, see `backend.ChainBackend`):
    - `Web3Chain`     : the real FraudMemoryRegistry contract via web3.py (Hardhat or Besu QBFT)
    - `InMemoryChain` : a pure-Python mirror of the contract rules, for unit tests and fast
                        evaluation runs. It is NOT a blockchain and must never be reported as one.
    - `FileMirrorChain`: the same mirror persisted to a file (live monitor without a node).
"""

from src.chain.backend import (
    ATTEST_CONFIRMED_OUTCOME,
    ChainBackend,
    ChainEntry,
    ChainUnavailable,
    FileMirrorChain,
    InMemoryChain,
    SubmitReceipt,
)

__all__ = [
    "ATTEST_CONFIRMED_OUTCOME",
    "ChainBackend",
    "ChainEntry",
    "ChainUnavailable",
    "FileMirrorChain",
    "InMemoryChain",
    "SubmitReceipt",
]
