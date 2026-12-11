"""Evaluation harness: metrics, prediction mapping, and a small A-D run on synthetic data."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.harness import HarnessConfig, HarnessInputs, predictions_from_records, run_evaluation
from src.evaluation.metrics import (
    RetrievalLog,
    detection_metrics,
    explanation_scores,
    paired_bootstrap,
    precision_at_k,
    summarize_runs,
)

from test_investigator_and_pipeline import _sample_history_df


def test_detection_metrics_basic() -> None:
    m = detection_metrics([1, 1, 0, 0, 0], [1, 0, 1, 0, 0], [0.9, 0.2, 0.8, 0.1, 0.0], ks=(2,))
    assert m["precision"] == 0.5 and m["recall"] == 0.5 and m["f1"] == 0.5
    assert m["fpr"] == pytest.approx(1 / 3)
    assert m["alerts_per_confirmed_fraud"] == 2.0
    assert m["precision_at_2"] == 0.5
    assert 0 < m["pr_auc"] <= 1


def test_precision_at_k_and_summary() -> None:
    assert precision_at_k(np.array([0, 1, 1]), np.array([0.1, 0.9, 0.8]), 2) == 1.0
    s = summarize_runs([{"f1": 0.5}, {"f1": 0.7}])
    assert s["f1"]["mean"] == pytest.approx(0.6) and s["f1"]["std"] > 0


def test_paired_bootstrap_detects_better_model() -> None:
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    good = y.copy()
    bad = rng.integers(0, 2, 400)
    r = paired_bootstrap(y, bad, good, n_boot=300)
    assert r["diff"] > 0 and r["ci_low"] > 0


def test_prediction_mapping() -> None:
    cfg = HarnessConfig()
    ids = pd.Series(["T1", "T2", "T3", "T4"])
    recs = [
        {"txn_id": "T1", "status": "APPROVED_FOR_ALERT", "case": {"confidence": 0.9}},
        {"txn_id": "T2", "status": "REJECTED_FALSE_POSITIVE", "case": {"confidence": 0.9}},
        {"txn_id": "T3", "status": "ESCALATED", "case": {"confidence": 0.4}},
    ]
    p, s = predictions_from_records(recs, ids, "C", cfg)
    assert p.tolist() == [1, 0, 1, 0]
    assert s[0] > s[1] and s[3] == 0.0
    pb, _ = predictions_from_records([{"txn_id": "T2", "status": "INVESTIGATED", "case": {"confidence": 0.9}}], ids, "B", cfg)
    assert pb.tolist() == [0, 1, 0, 0]


def test_small_end_to_end_run(tmp_path: Path) -> None:
    history = _sample_history_df()
    test_part = history[history["step"] >= 480].copy()
    eval_df = test_part.assign(setup_a_gb_prob=np.linspace(0.9, 0.1, len(test_part)),
                               setup_a_pred=lambda d: (d["setup_a_gb_prob"] > 0.5).astype(int))
    cands = test_part.assign(combined_anomaly_score=0.8, pattern_score=0.5, pattern_types="burst")
    seed = history[history["step"] < 480].assign(pattern_types="", pattern_score=0.0)
    meta = pd.DataFrame({
        "txn_id": test_part["txn_id"], "isFraud": test_part["isFraud"],
        "pattern_name": ["account_chain" if t in {"T007", "T008"} else "burst_transfer" for t in test_part["txn_id"]],
        "is_lookalike": False, "held_out_candidate": [t in {"T007", "T008"} for t in test_part["txn_id"]],
    })
    cfg = HarnessConfig(n_runs=2, embedder="hashing", out_dir=tmp_path, n_bootstrap=50, ks=(2, 4))
    res = run_evaluation(cfg, HarnessInputs(eval_df=eval_df, candidates=cands, history=history,
                                            seed_candidates=seed, scenario_meta=meta))
    assert (tmp_path / "RESULTS.md").exists()
    assert (tmp_path / "metrics_summary.csv").exists()
    summary = pd.read_csv(tmp_path / "metrics_summary.csv")
    assert set(summary["setup"]) == {"A", "B", "C", "D_memory_off", "D"}
    assert {"all", "held_out_pattern_fraud", "seen_pattern_fraud"} <= set(summary["subset"])
    assert res["replay"]["replay_consistency"] == 1.0
    assert res["memory_seed"][0]["eligible"] > 0
    # explanation-quality rubric is reported per setup
    assert (tmp_path / "explanation_quality.csv").exists()
    assert set(res["explanation_quality"]) == {"B", "C", "D_memory_off", "D"}
    assert "Explanation quality" in (tmp_path / "RESULTS.md").read_text(encoding="utf-8")
    for q in res["explanation_quality"].values():
        assert q["expl_grounded"]["mean"] == 1.0 and q["expl_consistent"]["mean"] == 1.0


# ---------------------------------------------------------------- explanation quality

def _record(evidence_for, evidence_against=(), claim="likely_fraud", confidence=0.7, hints=()):
    return {
        "case_id": "CASE_T9", "txn_id": "T9",
        "case": {
            "claim": claim, "confidence": confidence,
            "evidence_for": list(evidence_for), "evidence_against": list(evidence_against),
            "detector_scores": {"combined_anomaly_score": 0.8, "pattern_score": 0.5, "pattern_types": "burst"},
            "tool_summaries": {"recipient_history": {"unique_senders": 4}, "account_history": {"prior_txn_count": 0}},
            "memory_hints": list(hints),
        },
    }


def _hint(cid, label=1, verified=True):
    return {"case_id": cid, "final_label": label, "integrity": {"verified": verified}}


def test_explanation_rubric_on_good_case() -> None:
    hints = [_hint("CASE_A"), _hint("CASE_B")]
    log = RetrievalLog(lambda payload: hints)
    log({"txn_id": "T9"})
    r = _record(["Elevated anomaly score (0.800).", "Recipient fan-in (4 unique senders).",
                 "Verified memory retrieved 2 similar confirmed fraud case(s), e.g. CASE_A."], hints=hints)
    assert explanation_scores(r, log) == {"grounded": 1, "consistent": 1, "memory_ok": 1}
    # no memory involved -> criterion not applicable
    assert explanation_scores(_record(["Elevated anomaly score (0.800)."]))["memory_ok"] is None


def test_explanation_rubric_catches_bad_cases() -> None:
    # invented number
    assert explanation_scores(_record(["Amount is 37x the median."]))["grounded"] == 0
    # memory claim does not match the hints actually attached
    hints = [_hint("CASE_A", label=0)]
    assert explanation_scores(_record(["Verified memory retrieved 3 similar confirmed fraud case(s)."], hints=hints))["grounded"] == 0
    # claims memory with no hints at all
    assert explanation_scores(_record(["Memory shows this pattern before."]))["memory_ok"] == 0
    # fraud claim with low confidence / more evidence against than for
    assert explanation_scores(_record(["Elevated anomaly score (0.800)."], confidence=0.3))["consistent"] == 0
    assert explanation_scores(_record(["x"], ["a", "b"]))["consistent"] == 0
    # hint never returned by the retriever, or failed the hash check, or cites an unknown case
    log = RetrievalLog(lambda payload: [])
    log({"txn_id": "T9"})
    assert explanation_scores(_record(["see memory"], hints=[_hint("CASE_A")]), log)["memory_ok"] == 0
    assert explanation_scores(_record(["see memory"], hints=[_hint("CASE_A", verified=False)]))["memory_ok"] == 0
    assert explanation_scores(_record(["like CASE_Z"], hints=[_hint("CASE_A")]))["memory_ok"] == 0
