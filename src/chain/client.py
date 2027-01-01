"""web3.py bridge to the FraudMemoryRegistry contract (Hardhat local node or Besu QBFT).

Reads `contracts/deployments/<network>.json` (written by `contracts/scripts/deploy.js`).

Sending transactions:
    - Hardhat node: its dev accounts are unlocked, so pass `sender_address` (default: the
      first verifier listed in the deployment file) and no key.
    - Besu: pass `private_key` (or set FRAUDSCOPE_VERIFIER_KEY) and the tx is signed locally.

Never put private keys in the repository.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import time
from typing import Any

from src.chain.backend import (
    ATTEST_CONFIRMED_OUTCOME,
    ZERO32,
    ChainEntry,
    ChainUnavailable,
    SubmitReceipt,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEPLOYMENTS_DIR = REPO_ROOT / "contracts" / "deployments"


def load_deployment(network: str = "localhost", path: Path | None = None) -> dict[str, Any]:
    file = Path(path) if path else DEPLOYMENTS_DIR / f"{network}.json"
    if not file.exists():
        raise FileNotFoundError(
            f"No deployment file at {file}. Run `npm run deploy:local` in contracts/ first."
        )
    return json.loads(file.read_text(encoding="utf-8"))


class Web3Chain:
    """ChainBackend backed by the deployed Solidity contract."""

    def __init__(
        self,
        rpc_url: str | None = None,
        network: str = "localhost",
        deployment_path: Path | None = None,
        sender_address: str | None = None,
        private_key: str | None = None,
        receipt_timeout: float = 60.0,
    ) -> None:
        try:
            from web3 import Web3
        except ImportError as exc:  # pragma: no cover - environment specific
            raise ImportError("web3 is required for Web3Chain: pip install web3") from exc

        self._Web3 = Web3
        dep = load_deployment(network, deployment_path)
        self.deployment = dep
        self.name = f"web3:{dep.get('network', network)}"
        self.rpc_url = rpc_url or os.environ.get("FRAUDSCOPE_CHAIN_RPC", "http://127.0.0.1:8545")
        self.w3 = Web3(Web3.HTTPProvider(self.rpc_url, request_kwargs={"timeout": 30}))
        self.contract = self.w3.eth.contract(
            address=Web3.to_checksum_address(dep["address"]), abi=dep["abi"]
        )
        self.private_key = private_key or os.environ.get("FRAUDSCOPE_VERIFIER_KEY")
        if self.private_key:
            acct = self.w3.eth.account.from_key(self.private_key)
            self.sender = acct.address
        else:
            verifiers = dep.get("verifiers") or []
            self.sender = Web3.to_checksum_address(sender_address or verifiers[0])
        self.receipt_timeout = receipt_timeout

    # ------------------------------------------------------------------ helpers
    def _call(self, fn):
        try:
            return fn.call()
        except Exception as exc:  # connection errors and reverts
            if self._is_connection_error(exc):
                raise ChainUnavailable(str(exc)) from exc
            raise

    @staticmethod
    def _is_connection_error(exc: Exception) -> bool:
        text = f"{type(exc).__name__}: {exc}".lower()
        return any(s in text for s in ("connection", "timeout", "refused", "max retries", "unreachable"))

    def is_connected(self) -> bool:
        try:
            return bool(self.w3.is_connected())
        except Exception:
            return False

    # ------------------------------------------------------------------ interface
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
        fn = self.contract.functions.submitEntry(
            bytes(record_id), int(version), int(prior_version), bytes(commitment),
            bytes(reason_commitment), int(attestation),
        )
        from_addr = self._Web3.to_checksum_address(sender) if sender else self.sender
        try:
            # Dry-run first so reverts come back with the custom-error reason, not a mined failure
            fn.call({"from": from_addr})
            if self.private_key and from_addr == self.sender:
                tx = fn.build_transaction(
                    {
                        "from": from_addr,
                        "nonce": self.w3.eth.get_transaction_count(from_addr, "pending"),
                        "gasPrice": self.w3.eth.gas_price,
                        "chainId": self.w3.eth.chain_id,
                    }
                )
                signed = self.w3.eth.account.sign_transaction(tx, self.private_key)
                raw = getattr(signed, "raw_transaction", None) or getattr(signed, "rawTransaction")
                tx_hash = self.w3.eth.send_raw_transaction(raw)
            else:
                tx_hash = fn.transact({"from": from_addr})
            receipt = self.w3.eth.wait_for_transaction_receipt(tx_hash, timeout=self.receipt_timeout)
        except Exception as exc:
            if self._is_connection_error(exc):
                raise ChainUnavailable(str(exc)) from exc
            return SubmitReceipt(ok=False, error=self._revert_name(exc))

        if int(receipt["status"]) != 1:
            return SubmitReceipt(ok=False, tx_hash=receipt["transactionHash"].hex(), error="reverted")
        # Receipt check: the event must be present with the same commitment
        events = self.contract.events.EntrySubmitted().process_receipt(receipt)
        if not any(bytes(e["args"]["commitment"]) == bytes(commitment) for e in events):
            return SubmitReceipt(ok=False, tx_hash=receipt["transactionHash"].hex(), error="missing_event")
        return SubmitReceipt(
            ok=True,
            tx_hash="0x" + receipt["transactionHash"].hex().removeprefix("0x"),
            block_number=int(receipt["blockNumber"]),
            gas_used=int(receipt["gasUsed"]),
        )

    def _revert_name(self, exc: Exception) -> str:
        text = str(exc)
        for name in (
            "AccessControlUnauthorizedAccount", "UnconfirmedOutcome", "EmptyValue",
            "DuplicateVersion", "BrokenVersionLink", "MissingCorrectionReason",
        ):
            if name in text:
                return name
        # web3 surfaces custom errors as a 4-byte selector; map known selectors
        data = getattr(exc, "data", None) or (exc.args[1] if len(getattr(exc, "args", ())) > 1 else None)
        if isinstance(data, str) and data.startswith("0x") and len(data) >= 10:
            sel = data[:10].lower()
            for name, signature in _ERROR_SIGNATURES.items():
                if self._Web3.keccak(text=signature).hex()[:8] == sel[2:]:
                    return name
        return text[:200]

    def get_entry(self, record_id: bytes, version: int) -> ChainEntry | None:
        if not self.verify_exists(record_id, version):
            return None
        e = self._call(self.contract.functions.getEntry(bytes(record_id), int(version)))
        return ChainEntry(
            record_id=bytes(record_id),
            version=int(version),
            commitment=bytes(e[0]),
            prior_commitment=bytes(e[1]),
            reason_commitment=bytes(e[2]),
            prior_version=int(e[3]),
            verifier=str(e[4]),
            anchored_at=int(e[5]),
            attestation=int(e[6]),
        )

    def verify_exists(self, record_id: bytes, version: int) -> bool:
        return self.latest_version(record_id) >= int(version) >= 1

    def verify(self, record_id: bytes, version: int, commitment: bytes) -> bool:
        return bool(self._call(self.contract.functions.verify(bytes(record_id), int(version), bytes(commitment))))

    def latest_version(self, record_id: bytes) -> int:
        return int(self._call(self.contract.functions.latestVersion(bytes(record_id))))

    @property
    def identity(self) -> str:
        return self.sender

    def record_ids(self, verifier: str | None = None) -> list[bytes]:
        """All record IDs, or (with `verifier`) those first anchored by that verifier,
        read from EntrySubmitted events so another organization's records are not ours."""
        if verifier is None:
            n = int(self._call(self.contract.functions.recordCount()))
            return [bytes(self._call(self.contract.functions.recordIdAt(i))) for i in range(n)]
        try:
            logs = self.contract.events.EntrySubmitted.get_logs(
                from_block=0, argument_filters={"verifier": self._Web3.to_checksum_address(verifier)}
            )
        except Exception as exc:
            if self._is_connection_error(exc):
                raise ChainUnavailable(str(exc)) from exc
            raise
        seen: dict[bytes, None] = {}
        for ev in logs:
            if int(ev["args"]["version"]) == 1:
                seen.setdefault(bytes(ev["args"]["recordId"]), None)
        return list(seen)

    def _admin_send(self, fn_or_tx) -> None:
        """Send an admin transaction: signed with FRAUDSCOPE_ADMIN_KEY if set (Besu),
        otherwise from the unlocked admin account (Hardhat dev node)."""
        admin_key = os.environ.get("FRAUDSCOPE_ADMIN_KEY")
        admin = self._Web3.to_checksum_address(self.deployment["admin"])
        if admin_key:
            acct = self.w3.eth.account.from_key(admin_key)
            base = {"from": acct.address, "nonce": self.w3.eth.get_transaction_count(acct.address, "pending"),
                    "gasPrice": self.w3.eth.gas_price, "chainId": self.w3.eth.chain_id}
            tx = fn_or_tx.build_transaction(base) if hasattr(fn_or_tx, "build_transaction") else {**base, **fn_or_tx, "gas": 21000}
            signed = acct.sign_transaction(tx)
            raw = getattr(signed, "raw_transaction", None) or getattr(signed, "rawTransaction")
            h = self.w3.eth.send_raw_transaction(raw)
        elif hasattr(fn_or_tx, "transact"):
            h = fn_or_tx.transact({"from": admin})
        else:
            h = self.w3.eth.send_transaction({"from": admin, **fn_or_tx})
        self.w3.eth.wait_for_transaction_receipt(h, timeout=self.receipt_timeout)

    def grant_verifier(self, address: str) -> str:
        """Admin grants VERIFIER_ROLE to `address`."""
        role = self._call(self.contract.functions.VERIFIER_ROLE())
        self._admin_send(self.contract.functions.grantRole(role, self._Web3.to_checksum_address(address)))
        return address

    @classmethod
    def with_fresh_verifier(cls, network: str = "localhost", **kw) -> "Web3Chain":
        """A new verifier key, authorized by the admin (and funded if gas is not free).

        Used by experiments that run several independent memory stores on one contract,
        so each reconciles only its own records, as separate organizations would."""
        probe = cls(network=network, **kw)
        acct = probe.w3.eth.account.create()
        probe.grant_verifier(acct.address)
        if probe.w3.eth.gas_price > 0:
            probe._admin_send({"to": acct.address, "value": probe._Web3.to_wei(1, "ether")})
        return cls(network=network, private_key=acct.key.hex(), **kw)

    def wait_until_ready(self, timeout: float = 30.0) -> bool:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.is_connected():
                return True
            time.sleep(0.5)
        return False


_ERROR_SIGNATURES = {
    "AccessControlUnauthorizedAccount": "AccessControlUnauthorizedAccount(address,bytes32)",
    "UnconfirmedOutcome": "UnconfirmedOutcome(uint8)",
    "EmptyValue": "EmptyValue()",
    "DuplicateVersion": "DuplicateVersion(bytes32,uint32)",
    "BrokenVersionLink": "BrokenVersionLink(bytes32,uint32,uint32)",
    "MissingCorrectionReason": "MissingCorrectionReason()",
}
