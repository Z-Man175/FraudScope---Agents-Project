"""Detection metrics and statistical comparison helpers.

Metrics (task assignment section 6, task 12):
    precision, recall, F1, false-positive rate, precision@K, PR-AUC,
    alerts per confirmed fraud (= alerts raised / frauds caught; lower is better).
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score


def _arr(x) -> np.ndarray:
    return np.asarray(x, dtype=np.float64)


def precision_at_k(y_true: np.ndarray, scores: np.ndarray, k: int) -> float:
    if k <= 0 or len(y_true) == 0:
        return 0.0
    k = min(k, len(y_true))
    # stable tie-break so results are reproducible
    order = np.lexsort((np.arange(len(scores)), -scores))[:k]
    return float(y_true[order].sum() / k)


def detection_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    y_score: Sequence[float] | None = None,
    ks: Iterable[int] = (50, 100, 200, 500),
) -> dict[str, float]:
    yt = _arr(y_true).astype(int)
    yp = _arr(y_pred).astype(int)
    tp = int(((yt == 1) & (yp == 1)).sum())
    fp = int(((yt == 0) & (yp == 1)).sum())
    fn = int(((yt == 1) & (yp == 0)).sum())
    tn = int(((yt == 0) & (yp == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    out: dict[str, float] = {
        "n": float(len(yt)),
        "n_fraud": float(yt.sum()),
        "alerts": float(tp + fp),
        "tp": float(tp),
        "fp": float(fp),
        "fn": float(fn),
        "tn": float(tn),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": fp / (fp + tn) if fp + tn else 0.0,
        "false_alarms_per_1000_legit": 1000.0 * fp / (fp + tn) if fp + tn else 0.0,
        "alerts_per_confirmed_fraud": (tp + fp) / tp if tp else float("inf") if (tp + fp) else float("nan"),
    }
    if y_score is not None:
        ys = _arr(y_score)
        out["pr_auc"] = float(average_precision_score(yt, ys)) if 0 < yt.sum() < len(yt) else float("nan")
        for k in ks:
            out[f"precision_at_{k}"] = precision_at_k(yt, ys, int(k))
    return out


def false_alarms_at_recall(y_true: Sequence[int], y_score: Sequence[float], target_recall: float) -> dict[str, float]:
    """False alarms when the score threshold is lowered just far enough to reach `target_recall`.

    Compares setups at EQUAL recall (criterion: "false alarms at equal recall"). NaN when the setup can
    never reach that recall (e.g. fraud outside its top-K has score 0 and is never alerted).
    """
    yt = _arr(y_true).astype(int)
    ys = _arr(y_score).astype(float)
    n_pos, n_neg = int(yt.sum()), int((yt == 0).sum())
    nan = {"target_recall": float(target_recall), "false_alarms": float("nan"), "false_alarms_per_1000_legit": float("nan"), "threshold": float("nan")}
    if n_pos == 0 or target_recall <= 0:
        return nan
    order = np.argsort(-ys, kind="mergesort")
    ys_sorted, yt_sorted = ys[order], yt[order]
    tp = np.cumsum(yt_sorted == 1)
    fp = np.cumsum(yt_sorted == 0)
    # only cut between distinct scores, and never alert a score of 0 (= not alerted / not a candidate)
    last_of_tie = np.r_[ys_sorted[1:] != ys_sorted[:-1], True] & (ys_sorted > 0)
    ok = np.flatnonzero(last_of_tie & (tp / n_pos >= target_recall - 1e-12))
    if ok.size == 0:
        return nan
    i = ok[0]
    return {"target_recall": float(target_recall), "false_alarms": float(fp[i]),
            "false_alarms_per_1000_legit": 1000.0 * fp[i] / n_neg if n_neg else float("nan"), "threshold": float(ys_sorted[i])}


def compare_with_prior(current: "pd.DataFrame", prior: "pd.DataFrame", metrics: Sequence[str]) -> "pd.DataFrame":
    """Metric-by-metric change between two metrics_summary tables (same setup and subset)."""
    rows = []
    cur = current.set_index(["setup", "subset"])
    pri = prior.set_index(["setup", "subset"])
    for key in cur.index:
        if key not in pri.index:
            continue
        for m in metrics:
            c, p = cur.loc[key].get(f"{m}_mean"), pri.loc[key].get(f"{m}_mean")
            if c is None or p is None or pd.isna(c) or pd.isna(p):
                continue
            rows.append({"setup": key[0], "subset": key[1], "metric": m, "prior": float(p), "current": float(c), "change": float(c) - float(p)})
    return pd.DataFrame(rows)


def review_dismissal(records: Iterable[Mapping[str, Any]], labels: Mapping[str, int], ceiling: float = 0.05) -> dict[str, float]:
    """Fraction of reviewed, truly fraudulent candidates the reviewer rejected (criterion: <= 5%)."""
    reviewed_fraud = [r for r in records if labels.get(str(r.get("txn_id"))) == 1 and r.get("status")]
    dismissed = sum(1 for r in reviewed_fraud if str(r.get("status")).upper().startswith("REJECT"))
    n = len(reviewed_fraud)
    rate = dismissed / n if n else float("nan")
    return {"reviewed_fraud": float(n), "fraud_wrongly_dismissed": float(dismissed),
            "fraud_dismissal_rate": rate, "within_5pct_ceiling": float(rate <= ceiling) if n else float("nan")}


def summarize_runs(rows: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    """Mean / std / min / max of each metric across repeated runs."""
    df = pd.DataFrame(rows).replace([np.inf, -np.inf], np.nan)
    out = {}
    for col in df.columns:
        vals = pd.to_numeric(df[col], errors="coerce").dropna()
        if vals.empty:
            continue
        out[col] = {
            "mean": float(vals.mean()),
            "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
            "min": float(vals.min()),
            "max": float(vals.max()),
            "n_runs": int(len(vals)),
        }
    return out


def paired_bootstrap(
    y_true: Sequence[int],
    pred_a: Sequence[int],
    pred_b: Sequence[int],
    metric: str = "f1",
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired bootstrap over transactions for metric(B) - metric(A).

    Returns the observed difference, a 95% CI and a two-sided p-value estimate.
    """
    yt, pa, pb = _arr(y_true).astype(int), _arr(pred_a).astype(int), _arr(pred_b).astype(int)
    rng = np.random.default_rng(seed)
    n = len(yt)

    def m(idx: np.ndarray, p: np.ndarray) -> float:
        return detection_metrics(yt[idx], p[idx])[metric]

    full = np.arange(n)
    observed = m(full, pb) - m(full, pa)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        diffs[i] = m(idx, pb) - m(idx, pa)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return {"metric": metric, "diff": float(observed), "ci_low": float(lo), "ci_high": float(hi), "p_value": float(min(p, 1.0))}


def mcnemar(y_true: Sequence[int], pred_a: Sequence[int], pred_b: Sequence[int]) -> dict[str, float]:
    """Exact McNemar test on per-transaction correctness of A vs B."""
    from scipy.stats import binomtest

    yt = _arr(y_true).astype(int)
    ca = _arr(pred_a).astype(int) == yt
    cb = _arr(pred_b).astype(int) == yt
    b = int((ca & ~cb).sum())
    c = int((~ca & cb).sum())
    p = binomtest(min(b, c), b + c, 0.5).pvalue if b + c else 1.0
    return {"a_right_b_wrong": b, "a_wrong_b_right": c, "p_value": float(p)}


# --------------------------------------------------------------------------- explanation quality
# A simple, deterministic rubric (technical plan, evaluation slide: "explanation quality").
# Each investigated case scores 0/1 on three criteria; the harness reports the mean per setup.
#
#   grounded      every evidence item is backed by the case's own data: each number it cites
#                 matches a value in detector_scores / tool_summaries / memory_hints (at the
#                 printed precision), and any memory claim matches the hints actually attached.
#   consistent    the claim/verdict points the same way as the cited evidence: a fraud claim
#                 needs confidence >= 0.5 and at least as much evidence for as against; a
#                 legitimate claim needs confidence < 0.5 or evidence against; a "needs review"
#                 claim needs some evidence.
#   memory_ok     only for cases that cite memory or carry memory hints: every hint was really
#                 returned by the verified-memory retriever for this transaction (when a
#                 RetrievalLog is supplied), passed the on-read hash check, has a confirmed
#                 label, and every CASE_... id cited in the text is one of those hints.
#                 Not applicable (None) otherwise.
#
# It checks traceability, not truth: a grounded, consistent explanation can still be wrong.
# It runs on the deterministic stub today and needs no change for a real LLM.

import re as _re
from typing import Any, Mapping

# numbers, including ones with a unit glued on ("37x", "5%"), but not digits inside IDs ("C123", "T006")
_NUM = _re.compile(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?(?!\d)")
_MEM_CLAIM = _re.compile(r"(\d+)\s+similar\s+confirmed\s+(fraud|false[- ]alarm|legit\w*)", _re.I)
_CASE_ID = _re.compile(r"\bCASE_[A-Za-z0-9_]+")
_FRAUD_LABELS = {"1", "fraud", "true"}
_LEGIT_LABELS = {"0", "legit", "legitimate", "false_positive", "false"}


class RetrievalLog:
    """Wraps a `memory_retriever` and records which case ids it returned per transaction."""

    def __init__(self, retriever):
        self.retriever = retriever
        self.by_txn: dict[str, set[str]] = {}

    def __call__(self, payload: Mapping[str, Any]):
        out = self.retriever(payload)
        key = str(payload.get("txn_id"))
        self.by_txn.setdefault(key, set()).update(str(h.get("case_id")) for h in (out or []) if isinstance(h, Mapping))
        return out


def _numbers_in(obj: Any, out: list[float]) -> None:
    if isinstance(obj, bool) or obj is None:
        return
    if isinstance(obj, (int, float, np.integer, np.floating)):
        if np.isfinite(float(obj)):
            out.append(float(obj))
    elif isinstance(obj, Mapping):
        for v in obj.values():
            _numbers_in(v, out)
    elif isinstance(obj, (list, tuple, set)):
        out.append(float(len(obj)))
        for v in obj:
            _numbers_in(v, out)


def _label_kind(h: Mapping[str, Any]) -> str | None:
    lab = str(h.get("final_label", h.get("outcome", ""))).lower()
    return "fraud" if lab in _FRAUD_LABELS else "legit" if lab in _LEGIT_LABELS else None


def _claim_direction(claim: str) -> str:
    c = claim.lower()
    if any(w in c for w in ("legit", "false_positive", "false alarm", "benign", "not_fraud")):
        return "legit"
    if "fraud" in c:
        return "fraud"
    return "review"


def explanation_scores(record: Mapping[str, Any], retrieval_log: RetrievalLog | None = None) -> dict[str, int | None]:
    """Score one pipeline record (`run_pipeline(...).records[i]`) on the rubric above."""
    case = record.get("case") or {}
    ev_for = [str(x) for x in case.get("evidence_for") or []]
    ev_against = [str(x) for x in case.get("evidence_against") or []]
    items = ev_for + ev_against
    hints = [h for h in (case.get("memory_hints") or []) if isinstance(h, Mapping)]

    # ---- grounded
    source: list[float] = []
    _numbers_in(case.get("detector_scores") or {}, source)
    _numbers_in(case.get("tool_summaries") or {}, source)
    _numbers_in(hints, source)
    src = np.asarray(source, dtype=float) if source else np.zeros(0)
    n_fraud = sum(_label_kind(h) == "fraud" for h in hints)
    n_legit = sum(_label_kind(h) == "legit" for h in hints)

    def item_ok(text: str) -> bool:
        mem_claims = _MEM_CLAIM.findall(text)
        for n, kind in mem_claims:
            want = n_fraud if kind.lower().startswith("fraud") else n_legit
            if int(n) != want:
                return False
        if "memory" in text.lower() and not hints:
            return False
        claimed = {int(n) for n, _ in mem_claims}
        for tok in _NUM.findall(text):
            val = float(tok.replace(",", ""))
            if val.is_integer() and int(val) in claimed:
                continue
            decimals = len(tok.split(".")[1]) if "." in tok else 0
            tol = 0.5 * 10 ** (-decimals) + 1e-9
            if src.size == 0 or not np.any(np.abs(src - val) <= tol):
                return False
        return True

    grounded = int(bool(items) and all(item_ok(t) for t in items))

    # ---- consistent
    conf = float(case.get("confidence", 0.5) or 0.0)
    direction = _claim_direction(str(case.get("claim", "")))
    if direction == "fraud":
        consistent = conf >= 0.5 and len(ev_for) > 0 and len(ev_for) >= len(ev_against)
    elif direction == "legit":
        consistent = conf < 0.5 or len(ev_against) > 0
    else:
        consistent = bool(items)

    # ---- memory used correctly
    text = " ".join(items)
    cites_memory = bool(hints) or "memory" in text.lower() or bool(_CASE_ID.search(text))
    memory_ok: int | None = None
    if cites_memory:
        hint_ids = {str(h.get("case_id")) for h in hints}
        ok = bool(hints)
        if retrieval_log is not None:
            ok = ok and hint_ids <= retrieval_log.by_txn.get(str(record.get("txn_id")), set())
        for h in hints:
            integ = h.get("integrity") or {}
            ok = ok and bool(integ.get("verified")) and _label_kind(h) is not None
        cited = set(_CASE_ID.findall(text)) - {str(record.get("case_id"))}
        ok = ok and cited <= hint_ids
        memory_ok = int(ok)

    return {"grounded": grounded, "consistent": int(consistent), "memory_ok": memory_ok}


def explanation_quality(records: Iterable[Mapping[str, Any]], retrieval_log: RetrievalLog | None = None) -> dict[str, float]:
    """Mean rubric scores over investigated cases. `memory_ok` is averaged over applicable cases only."""
    rows = [explanation_scores(r, retrieval_log) for r in records if r.get("case")]
    if not rows:
        return {"expl_cases": 0, "expl_grounded": float("nan"), "expl_consistent": float("nan"),
                "expl_memory_ok": float("nan"), "expl_memory_cases": 0}
    mem = [r["memory_ok"] for r in rows if r["memory_ok"] is not None]
    return {
        "expl_cases": len(rows),
        "expl_grounded": float(np.mean([r["grounded"] for r in rows])),
        "expl_consistent": float(np.mean([r["consistent"] for r in rows])),
        "expl_memory_ok": float(np.mean(mem)) if mem else float("nan"),
        "expl_memory_cases": len(mem),
    }
