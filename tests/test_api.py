"""Dashboard API: every endpoint against a small but real workspace (a tiny A-D evaluation run)."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

pytest.importorskip("fastapi")
pytest.importorskip("httpx")  # TestClient

from fastapi.testclient import TestClient

from src.cli import Workspace
from src.evaluation.harness import HarnessConfig, HarnessInputs, run_evaluation

from test_investigator_and_pipeline import _sample_history_df


@pytest.fixture(scope="module")
def workspace(tmp_path_factory: pytest.TempPathFactory) -> Workspace:
    w = Workspace(tmp_path_factory.mktemp("ws"))
    history = _sample_history_df()
    w.processed.mkdir(parents=True)
    w.ranking.mkdir(parents=True)
    for name, part in (("train", history[history["step"] < 300]), ("val", history[(history["step"] >= 300) & (history["step"] < 480)]),
                       ("test", history[history["step"] >= 480])):
        part.to_parquet(w.processed / f"{name}_raw_clean.parquet", index=False)

    test_part = history[history["step"] >= 480].copy()
    eval_df = test_part.assign(setup_a_gb_prob=np.linspace(0.9, 0.1, len(test_part)),
                               setup_a_pred=lambda d: (d["setup_a_gb_prob"] > 0.5).astype(int))
    cands = test_part.assign(combined_anomaly_score=0.8, pattern_score=0.5, pattern_types="burst",
                             setup_a_gb_prob=0.6, source="both", ranking_score=np.linspace(0.9, 0.5, len(test_part)),
                             pattern_reasons="burst of transfers")
    cands["rank"] = np.arange(1, len(cands) + 1)
    cands.to_parquet(w.ranking / "test_top_k_candidates.parquet", index=False)
    seed = history[history["step"] < 480].assign(pattern_types="", pattern_score=0.0)
    meta = pd.DataFrame({"txn_id": test_part["txn_id"], "isFraud": test_part["isFraud"], "pattern_name": "burst_transfer",
                         "is_lookalike": False, "held_out_candidate": False})
    cfg = HarnessConfig(n_runs=1, embedder="hashing", out_dir=w.results, n_bootstrap=30, ks=(2,))
    run_evaluation(cfg, HarnessInputs(eval_df=eval_df, candidates=cands, history=history, seed_candidates=seed, scenario_meta=meta))
    return w


@pytest.fixture()
def client(workspace: Workspace, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv("FRAUDSCOPE_WORKSPACE", str(workspace.root))
    from src.api.app import app

    return TestClient(app)


def test_overview_and_pipeline(client: TestClient) -> None:
    o = client.get("/api/overview").json()
    assert o["splits"]["test"]["rows"] > 0
    assert o["candidates"]["count"] > 0
    assert {s["setup"] for s in o["setups"]} == {"A", "B", "C", "D_memory_off", "D"}
    assert o["memory"]["eligible"] > 0
    assert [m["name"] for m in o["team"]] == ["Ziad", "Youssef", "Rina", "Freedy", "Jana"]
    p = client.get("/api/pipeline").json()
    assert p["running"] is False and "evaluate" in p["all_stages"]
    assert client.get("/api/pipeline/log").json()["text"] == ""


def test_metrics_candidates_cases(client: TestClient) -> None:
    m = client.get("/api/metrics").json()
    assert m["summary"] and m["explanation_quality"]
    c = client.get("/api/candidates", params={"limit": 2}).json()
    assert c["total"] > 2 and len(c["rows"]) == 2 and c["rows"][0]["rank"] == 1
    assert client.get("/api/candidates", params={"q": "no-such-thing"}).json()["total"] == 0
    cases = client.get("/api/cases", params={"setup": "D"}).json()
    assert cases["total"] > 0 and sum(cases["status_counts"].values()) == cases["total"]
    cid = cases["rows"][0]["case_id"]
    d = client.get(f"/api/cases/D/{cid}").json()
    assert d["record"]["case_id"] == cid
    assert set(d["explanation"]) == {"grounded", "consistent", "memory_ok"}
    assert set(d["across_setups"]) == {"B", "C", "D_memory_off", "D"}
    assert client.get("/api/cases/D/NOPE").status_code == 404
    assert client.get("/api/cases", params={"setup": "Z"}).status_code == 422


def test_memory_endpoints(client: TestClient) -> None:
    mem = client.get("/api/memory").json()
    assert mem["available"] and mem["counts"]["eligible"] > 0
    # the evaluation anchors on a file-backed contract mirror, so the dashboard can re-verify it later
    assert mem["verified_against_chain"] is True
    cid = mem["items"][0]["case_id"]
    v = client.get(f"/api/memory/case/{cid}").json()
    assert v["versions"][0]["commitment"]
    txn = client.get("/api/candidates", params={"limit": 1}).json()["rows"][0]["txn_id"]
    s = client.post("/api/memory/search", json={"txn_id": txn}).json()
    assert "hits" in s and s["query"]["txn_id"] == txn
    chk = client.post("/api/integrity/check")
    assert chk.status_code == 200, chk.text
    assert chk.json()["ok"] is True and chk.json()["checked"] > 0


def test_integrity_and_live_investigation(client: TestClient) -> None:
    i = client.get("/api/integrity").json()
    assert i["networks"] and "deployments" in i
    txn = client.get("/api/candidates", params={"limit": 1}).json()["rows"][0]["txn_id"]
    r = client.post("/api/investigate", json={"txn_id": txn, "setup": "D"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["record"]["txn_id"] == txn and body["record"]["status"]
    assert client.post("/api/investigate", json={"txn_id": "NOPE", "setup": "D"}).status_code == 404


def test_run_validation(client: TestClient) -> None:
    assert client.post("/api/pipeline/run", json={"stages": ["bogus"]}).status_code == 422
    assert client.post("/api/pipeline/run", json={"chain": "ipfs"}).status_code == 422
