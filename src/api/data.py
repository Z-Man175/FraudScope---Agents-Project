"""Read-side helpers for the API: cached loaders for the pipeline's output files.

Every loader is keyed by (path, modification time), so a new pipeline run is picked up
without restarting the server, and nothing is re-read while files are unchanged.
"""

from __future__ import annotations

from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.cli import Workspace, workspace_root


def ws() -> Workspace:
    return Workspace(workspace_root())


def _mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except FileNotFoundError:
        return -1.0


@lru_cache(maxsize=64)
def _parquet(path: str, mtime: float, columns: tuple[str, ...] | None) -> pd.DataFrame:
    return pd.read_parquet(path, columns=list(columns) if columns else None)


def parquet(path: Path, columns: list[str] | None = None) -> pd.DataFrame | None:
    if not path.exists():
        return None
    if columns:
        import pyarrow.parquet as pq

        have = set(pq.ParquetFile(path).schema_arrow.names)
        columns = [c for c in columns if c in have]
    return _parquet(str(path), _mtime(path), tuple(columns) if columns else None)


@lru_cache(maxsize=64)
def _json(path: str, mtime: float) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_json(path: Path) -> Any:
    return _json(str(path), _mtime(path)) if path.exists() else None


def num_rows(path: Path) -> int | None:
    if not path.exists():
        return None
    import pyarrow.parquet as pq

    return int(pq.ParquetFile(path).metadata.num_rows)


def clean(obj: Any) -> Any:
    """JSON-safe: numpy scalars/arrays to Python, NaN/inf to None."""
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [clean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [clean(v) for v in obj.tolist()]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        f = float(obj)
        return None if math.isnan(f) or math.isinf(f) else f
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, pd.Timestamp):
        return obj.isoformat()
    return obj


def records(df: pd.DataFrame) -> list[dict[str, Any]]:
    return clean(df.to_dict("records"))


# ---------------------------------------------------------------------------- pipeline outputs

def history() -> pd.DataFrame | None:
    """All transactions the agents may look back on (train + val + test), cached."""
    paths = tuple(str(ws().processed / f"{s}_raw_clean.parquet") for s in ("train", "val", "test"))
    if not all(Path(p).exists() for p in paths):
        return None
    return _history(paths, tuple(_mtime(Path(p)) for p in paths))


HISTORY_COLS = ["txn_id", "step", "type", "amount", "nameOrig", "nameDest", "isFraud"]


@lru_cache(maxsize=2)
def _history(paths: tuple[str, ...], _mtimes: tuple[float, ...]) -> pd.DataFrame:
    return pd.concat([pd.read_parquet(p, columns=HISTORY_COLS) for p in paths], ignore_index=True)


def candidates(split: str = "test") -> pd.DataFrame | None:
    return parquet(ws().ranking / f"{split}_top_k_candidates.parquet")


def cases(setup: str) -> list[dict[str, Any]]:
    return read_json(ws().eval_results / "cases" / f"setup_{setup}.json") or []


def eval_summary() -> dict[str, Any]:
    return read_json(ws().eval_results / "evaluation_summary.json") or {}


def metrics_summary() -> pd.DataFrame | None:
    p = ws().eval_results / "metrics_summary.csv"
    if not p.exists():
        return None
    return _csv(str(p), _mtime(p))


@lru_cache(maxsize=8)
def _csv(path: str, mtime: float) -> pd.DataFrame:
    return pd.read_csv(path)


def memory_run_info(run: int = 0) -> dict[str, Any] | None:
    seeds = eval_summary().get("memory_seed") or []
    for s in seeds:
        if int(s.get("run", -1)) == run:
            return s
    return None


def org_key(run_tag: str) -> bytes:
    """Must match src/evaluation/harness.make_memory."""
    return hashlib.sha256(f"fraudscope-eval-{run_tag}".encode()).digest()
