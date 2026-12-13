"""Chain backend interface plus an in-memory mirror of FraudMemoryRegistry.sol.

`InMemoryChain` enforces exactly the same rules as the Solidity contract:
    - only allow-listed verifiers can submit
    - attestation must be ATTEST_CONFIRMED_OUTCOME (1)
    - record ID and commitment must be non-zero
    - duplicate (record, version) is rejected
    - version must be latest+1 and prior_version must equal latest
    - a correction (version > 1) needs a non-zero reason commitment

Use it for unit tests and for fast evaluation sweeps. Results that claim blockchain
properties (tamper detection across parties, overhead) must come from `Web3Chain`.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import time
from typing import Protocol, runtime_checkable

ATTEST_CONFIRMED_OUTCOME = 1
ZERO32 = b"\x00" * 32


class ChainUnavailable(RuntimeError):
    """Raised when the chain cannot be reached. Callers must treat data as pending/quarantined."""


@dataclass(frozen=True)
class ChainEntry:
    record_id: bytes
    version: int
    commitment: bytes
    prior_commitment: bytes
    reason_commitment: bytes
    prior_version: int
    verifier: str
    anchored_at: int
    attestation: int


@dataclass(frozen=True)
class SubmitReceipt:
    ok: bool
    tx_hash: str | None = None
    block_number: int | None = None
    error: str | None = None
    gas_used: int | None = None


@runtime_checkable
class ChainBackend(Protocol):
    name: str

    def submit_entry(
        self,
        record_id: bytes,
        version: int,
        prior_version: int,
        commitment: bytes,
        reason_commitment: bytes = ZERO32,
        attestation: int = ATTEST_CONFIRMED_OUTCOME,
        sender: str | None = None,
    ) -> SubmitReceipt: ...

    def get_entry(self, record_id: bytes, version: int) -> ChainEntry | None: ...

    def verify(self, record_id: bytes, version: int, commitment: bytes) -> bool: ...

    def latest_version(self, record_id: bytes) -> int: ...

    def record_ids(self, verifier: str | None = None) -> list[bytes]: ...


def _check32(value: bytes, name: str) -> bytes:
    if not isinstance(value, (bytes, bytearray)) or len(value) != 32:
        raise ValueError(f"{name} must be exactly 32 bytes")
    return bytes(value)


class InMemoryChain:
    """Pure-Python mirror of FraudMemoryRegistry (tests / fast sweeps only)."""

    name = "in_memory_mirror"

    def __init__(self, verifiers: set[str] | None = None, default_sender: str = "ground_truth_oracle") -> None:
        self.verifiers: set[str] = set(verifiers or {default_sender})
        self.default_sender = default_sender
        self.identity = default_sender  # the verifier this backend submits as
        self._entries: dict[tuple[bytes, int], ChainEntry] = {}
        self._latest: dict[bytes, int] = {}
        self._order: list[bytes] = []
        self._block = 0
        self.available = True  # flip to False to simulate an unreachable chain

    def _ensure_up(self) -> None:
        if not self.available:
            raise ChainUnavailable("in-memory chain marked unavailable")

    def submit_entry(
        self,
        record_id: bytes,
        version: int,
        prior_version: int,
        commitment: bytes,
        reason_commitment: bytes = ZERO32,
        attestation: int = ATTEST_CONFIRMED_OUTCOME,
        sender: str | None = None,
    ) -> SubmitReceipt:
        self._ensure_up()
        sender = sender or self.default_sender
        record_id = _check32(record_id, "record_id")
        commitment = _check32(commitment, "commitment")
        reason_commitment = _check32(reason_commitment, "reason_commitment")

        if sender not in self.verifiers:
            return SubmitReceipt(ok=False, error="AccessControlUnauthorizedAccount")
        if attestation != ATTEST_CONFIRMED_OUTCOME:
            return SubmitReceipt(ok=False, error="UnconfirmedOutcome")
        if record_id == ZERO32 or commitment == ZERO32:
            return SubmitReceipt(ok=False, error="EmptyValue")
        if (record_id, version) in self._entries:
            return SubmitReceipt(ok=False, error="DuplicateVersion")
        latest = self._latest.get(record_id, 0)
        if version != latest + 1 or prior_version != latest:
            return SubmitReceipt(ok=False, error="BrokenVersionLink")
        if version > 1 and reason_commitment == ZERO32:
            return SubmitReceipt(ok=False, error="MissingCorrectionReason")

        prior_commitment = ZERO32 if latest == 0 else self._entries[(record_id, latest)].commitment
        self._block += 1
        self._entries[(record_id, version)] = ChainEntry(
            record_id=record_id,
            version=version,
            commitment=commitment,
            prior_commitment=prior_commitment,
            reason_commitment=reason_commitment,
            prior_version=prior_version,
            verifier=sender,
            anchored_at=int(time.time()),
            attestation=attestation,
        )
        if latest == 0:
            self._order.append(record_id)
        self._latest[record_id] = version
        tx = hashlib.sha256(record_id + version.to_bytes(4, "big") + commitment).hexdigest()
        return SubmitReceipt(ok=True, tx_hash="0x" + tx, block_number=self._block)

    def get_entry(self, record_id: bytes, version: int) -> ChainEntry | None:
        self._ensure_up()
        return self._entries.get((bytes(record_id), int(version)))

    def verify(self, record_id: bytes, version: int, commitment: bytes) -> bool:
        self._ensure_up()
        e = self._entries.get((bytes(record_id), int(version)))
        return e is not None and e.commitment == bytes(commitment)

    def latest_version(self, record_id: bytes) -> int:
        self._ensure_up()
        return self._latest.get(bytes(record_id), 0)

    def record_ids(self, verifier: str | None = None) -> list[bytes]:
        """Record IDs in anchoring order; with `verifier`, only those it anchored (v1)."""
        self._ensure_up()
        if verifier is None:
            return list(self._order)
        return [r for r in self._order if self._entries[(r, 1)].verifier == verifier]


class FileMirrorChain(InMemoryChain):
    """`InMemoryChain` whose entries are appended to a JSON-lines file and reloaded on start.

    Used by the live monitor so analyst-confirmed memory still verifies after a server restart
    when no Hardhat/Besu node is running. Same rules as the contract, but it is a local file,
    not a blockchain: anyone with file access can rewrite it.
    """

    name = "file_mirror"

    def __init__(self, path, verifiers: set[str] | None = None, default_sender: str = "ground_truth_oracle") -> None:
        import json
        from pathlib import Path

        super().__init__(verifiers=verifiers, default_sender=default_sender)
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                d = json.loads(line)
                e = ChainEntry(
                    record_id=bytes.fromhex(d["record_id"]), version=int(d["version"]),
                    commitment=bytes.fromhex(d["commitment"]), prior_commitment=bytes.fromhex(d["prior_commitment"]),
                    reason_commitment=bytes.fromhex(d["reason_commitment"]), prior_version=int(d["prior_version"]),
                    verifier=d["verifier"], anchored_at=int(d["anchored_at"]), attestation=int(d["attestation"]),
                )
                self._entries[(e.record_id, e.version)] = e
                if e.version == 1:
                    self._order.append(e.record_id)
                self._latest[e.record_id] = max(self._latest.get(e.record_id, 0), e.version)
                self._block += 1

    def submit_entry(self, record_id: bytes, version: int, prior_version: int, commitment: bytes,
                     reason_commitment: bytes = ZERO32, attestation: int = ATTEST_CONFIRMED_OUTCOME,
                     sender: str | None = None) -> SubmitReceipt:
        import json

        receipt = super().submit_entry(record_id, version, prior_version, commitment, reason_commitment, attestation, sender)
        if receipt.ok:
            e = self._entries[(bytes(record_id), int(version))]
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps({
                    "record_id": e.record_id.hex(), "version": e.version, "commitment": e.commitment.hex(),
                    "prior_commitment": e.prior_commitment.hex(), "reason_commitment": e.reason_commitment.hex(),
                    "prior_version": e.prior_version, "verifier": e.verifier, "anchored_at": e.anchored_at,
                    "attestation": e.attestation,
                }) + "\n")
        return receipt
