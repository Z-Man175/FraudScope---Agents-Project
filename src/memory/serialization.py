"""Stable serialization and SHA-256 commitments (brief p.2, section 02 "Write").

The package that is hashed contains:
    - the full episode, with fixed field order, UTC times and fixed numeric formats
    - SHA-256 hashes of any evidence files (`evidence_refs`)
    - a private random nonce (kept off-chain), so the on-chain commitment cannot be
      brute-forced back to the case contents

The on-chain record ID is an HMAC of the case ID with an organization key, so the chain
never shows a raw case or account identifier.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import secrets
from pathlib import Path
from typing import Any

from src.memory.schemas import CaseEpisode

FLOAT_DIGITS = 6
PACKAGE_FORMAT = "fraudscope.commitment.v1"
_DEV_ORG_KEY = b"fraudscope-dev-org-key-NOT-FOR-PRODUCTION"


def _canon(value: Any) -> Any:
    """Normalize values so the same case always produces the same bytes."""
    if isinstance(value, bool) or value is None:
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            raise ValueError("NaN/inf cannot be serialized into a commitment")
        # fixed decimal string: avoids 0.1 vs 0.10000000000000001 drift
        return format(round(value, FLOAT_DIGITS), f".{FLOAT_DIGITS}f")
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        return {str(k): _canon(v) for k, v in sorted(value.items(), key=lambda kv: str(kv[0]))}
    if isinstance(value, (list, tuple)):
        return [_canon(v) for v in value]
    if hasattr(value, "item"):  # numpy scalars
        return _canon(value.item())
    if hasattr(value, "value"):  # enums
        return _canon(value.value)
    return str(value)


def canonical_bytes(obj: Any) -> bytes:
    return json.dumps(_canon(obj), sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def new_nonce() -> str:
    return secrets.token_hex(16)


def commitment_package(episode: CaseEpisode, nonce: str) -> dict[str, Any]:
    return {
        "format": PACKAGE_FORMAT,
        "episode": episode.to_dict(),
        "evidence_file_hashes": sorted(
            (str(r.get("ref")), str(r.get("sha256"))) for r in episode.evidence_refs
        ),
        "nonce": nonce,
    }


def compute_commitment(episode: CaseEpisode, nonce: str) -> bytes:
    """SHA-256 over the canonical package. Returns 32 raw bytes (bytes32 on chain)."""
    return hashlib.sha256(canonical_bytes(commitment_package(episode, nonce))).digest()


def commitment_from_payload(payload: dict[str, Any], nonce: str) -> bytes:
    """Recompute from a stored payload dict (what the read check uses)."""
    return compute_commitment(CaseEpisode.from_dict(payload), nonce)


def reason_commitment(reason: str) -> bytes:
    return hashlib.sha256(reason.encode("utf-8")).digest()


def org_key() -> bytes:
    key = os.environ.get("FRAUDSCOPE_ORG_KEY")
    return key.encode("utf-8") if key else _DEV_ORG_KEY


def opaque_record_id(case_id: str, key: bytes | None = None) -> bytes:
    """bytes32 record ID = HMAC-SHA256(org_key, case_id). Opaque to other chain participants."""
    return hmac.new(key or org_key(), case_id.encode("utf-8"), hashlib.sha256).digest()
