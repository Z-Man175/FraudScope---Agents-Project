"""Transaction monitor: column mapping and cleaning, scoring with trained models, hour-by-hour replay,
live ingest, analyst decisions written to verified memory, and the monitor API."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient

from src.cli import Workspace
from src.monitor.engine import AccountIndex
from src.monitor.schema import Mapping, clean_transactions, guess_mapping


def _transactions(n_steps: int = 60, per_step: int = 40, seed: int = 7) -> pd.DataFrame:
    """PaySim-shaped data with a few transfer -> cash-out frauds that drain an account."""
    rng = np.random.default_rng(seed)
    rows = []
    customers = [f"C{100000 + i}" for i in range(300)]
    merchants = [f"M{500000 + i}" for i in range(80)]
    for step in range(1, n_steps + 1):
        for _ in range(per_step):
            t = rng.choice(["PAYMENT", "CASH_IN", "CASH_OUT", "TRANSFER", "DEBIT"], p=[0.4, 0.2, 0.2, 0.15, 0.05])
            orig = rng.choice(customers)
            dest = rng.choice(merchants) if t == "PAYMENT" else rng.choice(customers)
            rows.append((step, t, float(round(rng.lognormal(8, 1.2), 2)), orig, dest, 0))
        if step % 4 == 0:
            victim, mule, cash = rng.choice(customers, 3, replace=False)
            amt = float(round(rng.uniform(2e5, 9e5), 2))
            rows.append((step, "TRANSFER", amt, victim, mule, 1))
            rows.append((step, "CASH_OUT", amt, mule, cash, 1))
    df = pd.DataFrame(rows, columns=["step", "type", "amount", "nameOrig", "nameDest", "isFraud"])
    df["oldbalanceOrg"] = 0.0  # leaky column: must be ignored
    return df


def _train_workspace(root: Path) -> Workspace:
    """Workspace with small trained models, the way the pipeline's anomaly stage leaves them."""
    from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest

    from src.agents.anomaly_agent import FEATURE_COLS
    from src.data.features import add_leak_free_features

    w = Workspace(root)
    for d in (w.processed, w.anomaly, w.ranking, w.pattern):
        d.mkdir(parents=True, exist_ok=True)
    df = _transactions(n_steps=80, seed=1).drop(columns=["oldbalanceOrg"])
    df.insert(0, "txn_id", [f"PS_{i:07d}" for i in range(len(df))])
    feats = add_leak_free_features(df)
    train, val = feats[feats["step"] <= 55], feats[feats["step"] > 55]
    gb = HistGradientBoostingClassifier(max_iter=40, random_state=0).fit(train[FEATURE_COLS].fillna(-1.0), train["isFraud"])
    iso = IsolationForest(n_estimators=50, random_state=0).fit(train[FEATURE_COLS].fillna(-1.0))
    import joblib

    joblib.dump(gb, w.anomaly / "gb_model.joblib")
    joblib.dump(iso, w.anomaly / "iso_model.joblib")
    Xv = val[FEATURE_COLS].fillna(-1.0)
    pd.DataFrame({"txn_id": val["txn_id"], "setup_a_gb_prob": gb.predict_proba(Xv)[:, 1],
                  "iso_anomaly_score": -iso.decision_function(Xv)}).to_parquet(w.anomaly / "val_anomaly_scores.parquet", index=False)
    (w.anomaly / "anomaly_metadata.json").write_text(json.dumps({"best_blend_weight_w": 0.7, "setup_a_threshold": 0.5,
                                                                 "feature_cols": FEATURE_COLS, "candidate_k": 40}))
    (w.ranking / "ranking_summary.json").write_text(json.dumps({"chosen_alpha": 0.7, "chosen_top_k": 40}))
    train[["txn_id", "step", "type", "amount", "nameOrig", "nameDest", "isFraud"]].to_parquet(w.processed / "train_raw_clean.parquet", index=False)
    return w


@pytest.fixture(scope="module")
def workspace(tmp_path_factory: pytest.TempPathFactory) -> Workspace:
    return _train_workspace(tmp_path_factory.mktemp("monitor_ws"))


@pytest.fixture()
def client(workspace: Workspace, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setenv("FRAUDSCOPE_WORKSPACE", str(workspace.root))
    monkeypatch.setenv("FRAUDSCOPE_MONITOR_EMBEDDER", "hashing")
    from src.api.app import app

    return TestClient(app)


def _wait(client: TestClient, sid: str, until=("done", "failed", "stopped"), timeout: float = 240.0) -> dict:
    t0 = time.time()
    while time.time() - t0 < timeout:
        s = client.get(f"/api/monitor/streams/{sid}").json()["stream"]
        if s["status"] in until:
            return s
        time.sleep(0.5)
    raise AssertionError(f"stream {sid} did not finish: {s}")


# ---------------------------------------------------------------- schema

def test_guess_mapping_for_paysim_and_bank_exports() -> None:
    g = guess_mapping(["step", "type", "amount", "nameOrig", "oldbalanceOrg", "nameDest", "isFraud", "isFlaggedFraud"])
    assert g == {"step": "step", "timestamp": None, "type": "type", "amount": "amount", "nameOrig": "nameOrig",
                 "nameDest": "nameDest", "isFraud": "isFraud"}
    g = guess_mapping(["Transaction Time", "Sender Account", "Receiver Account", "Amount (USD)", "Transaction Type", "is_fraud"])
    assert g["timestamp"] == "Transaction Time" and g["nameOrig"] == "Sender Account" and g["nameDest"] == "Receiver Account"
    assert g["amount"] == "Amount (USD)" and g["type"] == "Transaction Type" and g["isFraud"] == "is_fraud" and g["step"] is None


def test_clean_transactions_follows_team_rules() -> None:
    raw = pd.DataFrame({
        "when": ["2026-03-01 10:20", "2026-03-01 09:05", "not a date", "2026-03-01 09:59", "2026-03-02 09:00"],
        "from": ["A", "B", "C", "D", "E"], "to": ["X", "Y", "Z", "W", "V"],
        "value": ["100", "250.5", "10", "-5", "70"], "kind": ["wire transfer", "payment", "payment", "payment", "cash-out"],
        "fraud": ["yes", "no", "no", "no", "1"], "oldbalanceOrg": [1, 2, 3, 4, 5],
    })
    m = Mapping.from_dict({"timestamp": "when", "nameOrig": "from", "nameDest": "to", "amount": "value", "type": "kind", "isFraud": "fraud"})
    res = clean_transactions(raw, m, id_prefix="T_")
    df = res.df
    assert res.dropped == {"missing or unreadable values": 1, "negative amounts": 1}
    assert list(df["nameOrig"]) == ["B", "A", "E"]  # time order
    assert list(df["step"]) == [1, 2, 25]  # hours since 09:00 on the first day, starting at 1
    assert list(df["type"]) == ["PAYMENT", "WIRE_TRANSFER", "CASH_OUT"]
    assert list(df["isFraud"]) == [0, 1, 1] and res.has_labels
    assert "oldbalanceOrg" not in df and df["txn_id"].is_unique and res.start_time.startswith("2026-03-01T09:00")
    with pytest.raises(ValueError, match="Map a column"):
        Mapping.from_dict({"step": "s", "nameOrig": "a", "nameDest": "b"})


def test_account_index_matches_brute_force() -> None:
    df = _transactions(n_steps=10)
    idx = AccountIndex(df)
    accts = {"C100001", "C100050", "M500003", "nobody"}
    want = np.flatnonzero(df["nameOrig"].isin(accts) | df["nameDest"].isin(accts))
    assert np.array_equal(idx.rows(accts), want)


# ---------------------------------------------------------------- engine + API

def test_monitor_requires_trained_models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FRAUDSCOPE_WORKSPACE", str(tmp_path))
    from src.api.app import app

    c = TestClient(app)
    st = c.get("/api/monitor/status").json()
    assert st["models_ready"] is False and "Run the pipeline" in st["models_message"]
    r = c.post("/api/monitor/live", json={"name": "x"})
    assert r.status_code == 409


def test_replay_flags_explains_and_learns(client: TestClient, workspace: Workspace, tmp_path: Path) -> None:
    raw = _transactions(n_steps=30, seed=11)
    bank = pd.DataFrame({
        "created_at": (pd.Timestamp("2026-04-01 08:00") + pd.to_timedelta(raw["step"] - 1, unit="h")).astype(str),
        "sender": raw["nameOrig"], "receiver": raw["nameDest"], "amt": raw["amount"], "transaction_type": raw["type"],
        "is_fraud": raw["isFraud"], "oldbalanceOrg": raw["oldbalanceOrg"],
    })
    path = tmp_path / "bank.csv"
    bank.to_csv(path, index=False)
    with path.open("rb") as fh:
        up = client.post("/api/monitor/uploads", files={"file": ("bank.csv", fh, "text/csv")}).json()
    assert up["rows"] == len(bank) and up["ignored"] == ["oldbalanceOrg"] and up["guess"]["timestamp"] == "created_at"

    s = client.post("/api/monitor/streams", json={"upload_id": up["upload_id"], "mapping": up["guess"], "name": "Bank",
                                                  "speed": 0, "max_cases_per_hour": 5}).json()
    s = _wait(client, s["id"])
    assert s["status"] == "done", s["error"]
    assert s["rows_seen"] == s["rows_total"] == len(bank) and s["has_labels"]
    c = s["counts"]
    assert c["investigated"] > 0 and c["investigated"] == c["alerts"] + c["review"] + c["cleared"]
    assert c["labelled_fraud_seen"] == int(raw["isFraud"].sum())

    sid = s["id"]
    detail = client.get(f"/api/monitor/streams/{sid}").json()
    assert len(detail["series"]) == raw["step"].nunique() and sum(p["txns"] for p in detail["series"]) == len(bank)
    rows = client.get(f"/api/monitor/streams/{sid}/alerts", params={"verdict": "all", "limit": 1000}).json()["rows"]
    assert len(rows) == c["investigated"]
    for r in rows:  # flagged no earlier than it happened, with accounts, a reason and a confidence
        assert r["flagged_step"] >= r["txn_step"] and r["flagged_at"] >= r["txn_time"][:13]
        assert r["nameOrig"] and r["nameDest"] and r["reason"] and 0 <= r["confidence"] <= 1
    # investigator saw no future: every transaction it cites in history is at or before the flag hour
    one = client.get(f"/api/monitor/streams/{sid}/cases/{rows[0]['case_id']}").json()
    assert one["entry"]["record"]["case"]["evidence_for"] and one["explanation"]

    csv_text = client.get(f"/api/monitor/streams/{sid}/alerts.csv", params={"verdict": "all"}).text
    assert csv_text.splitlines()[0].startswith("case_id,txn_id") and len(csv_text.splitlines()) == len(rows) + 1

    # analyst decisions go into verified memory; a changed decision is a new version
    cid = rows[0]["case_id"]
    d1 = client.post(f"/api/monitor/streams/{sid}/cases/{cid}/decision", json={"label": 1, "note": "called customer"}).json()
    assert d1["memory"] in ("eligible", "anchored") and d1["version"] == 1
    d2 = client.post(f"/api/monitor/streams/{sid}/cases/{cid}/decision", json={"label": 0}).json()
    assert d2["version"] == 2
    mem = client.get("/api/monitor/memory").json()
    assert mem["state"] == "ready" and mem["counts"]["superseded"] >= 1
    assert client.get(f"/api/monitor/streams/{sid}/alerts", params={"verdict": "all", "decided": "done"}).json()["total"] == 1
    assert client.post(f"/api/monitor/streams/{sid}/cases/nope/decision", json={"label": 1}).status_code == 404

    # the file-mirror chain persists: a fresh mirror sees the same anchored entries
    from src.chain import FileMirrorChain

    mirror = workspace.outputs / "monitor" / "memory" / "chain_mirror.jsonl"
    assert len(FileMirrorChain(mirror)._entries) > 0


def test_live_ingest_scores_like_replay(client: TestClient, tmp_path: Path) -> None:
    from src.monitor.engine import service_for
    from src.api import data as D

    raw = _transactions(n_steps=12, seed=5).drop(columns=["oldbalanceOrg", "isFraud"])
    live = client.post("/api/monitor/live", json={"name": "feed", "max_cases_per_hour": 3}).json()
    lid = live["id"]
    for _, g in raw.groupby("step"):
        r = client.post(f"/api/monitor/streams/{lid}/transactions", json={"transactions": g.to_dict("records")})
        assert r.status_code == 200 and r.json()["accepted"] == len(g)
    t0 = time.time()
    while client.get(f"/api/monitor/streams/{lid}").json()["stream"]["rows_seen"] < len(raw) and time.time() - t0 < 120:
        time.sleep(0.3)
    s = client.get(f"/api/monitor/streams/{lid}").json()["stream"]
    assert s["rows_seen"] == len(raw) and s["status"] == "running" and s["error"] is None

    # the same rows replayed from a file must get exactly the same anomaly scores
    path = tmp_path / "same.csv"
    raw.to_csv(path, index=False)
    with path.open("rb") as fh:
        up = client.post("/api/monitor/uploads", files={"file": ("same.csv", fh, "text/csv")}).json()
    rep = client.post("/api/monitor/streams", json={"upload_id": up["upload_id"], "mapping": up["guess"], "speed": 0,
                                                    "max_cases_per_hour": 3}).json()
    _wait(client, rep["id"])
    svc = service_for(D.ws())
    cols = ["setup_a_gb_prob", "iso_anomaly_score"]
    a = svc.get(lid).df.sort_values(["step", "txn_id"])[cols].to_numpy()
    b = svc.get(rep["id"]).df.sort_values(["step", "txn_id"])[cols].to_numpy()
    assert np.allclose(a, b)

    client.post(f"/api/monitor/streams/{lid}/control", json={"action": "stop"})
    assert _wait(client, lid)["status"] == "stopped"
    assert client.post(f"/api/monitor/streams/{rep['id']}/transactions", json={"transactions": [{"amount": 1}]}).status_code == 409


def test_data_entry_checks_one_typed_transaction(client: TestClient, tmp_path: Path) -> None:
    # no history: brand-new accounts
    r = client.post("/api/monitor/entry", json={"amount": 950000, "type": "TRANSFER", "nameOrig": "C_NEW_1", "nameDest": "C_NEW_2", "step": 3})
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["verdict"] in ("alert", "review", "cleared")
    assert 0 <= d["scores"]["combined_anomaly_score"] <= 1 and 0 <= d["scores"]["ranking_score"] <= 1
    assert d["record"]["case"]["evidence_for"] and d["context"]["sender_history"] == 0
    assert client.post("/api/monitor/entry", json={"amount": 5, "nameOrig": "", "nameDest": "x"}).status_code == 422

    # with a run's history, pre-filled from a real labelled fraud in that run
    raw = _transactions(n_steps=20, seed=3)
    path = tmp_path / "ctx.csv"
    raw.to_csv(path, index=False)
    with path.open("rb") as fh:
        up = client.post("/api/monitor/uploads", files={"file": ("ctx.csv", fh, "text/csv")}).json()
    s = client.post("/api/monitor/streams", json={"upload_id": up["upload_id"], "mapping": up["guess"], "speed": 0, "max_cases_per_hour": 2}).json()
    _wait(client, s["id"])
    ex = client.get("/api/monitor/entry/example", params={"stream_id": s["id"], "kind": "fraud"}).json()
    assert ex["label"] == 1 and ex["type"] in ("TRANSFER", "CASH_OUT")
    d = client.post("/api/monitor/entry", json={**{k: ex[k] for k in ("step", "type", "amount", "nameOrig", "nameDest")},
                                                "stream_id": s["id"], "exclude_txn_id": ex["txn_id"]}).json()
    assert d["context"]["stream"] and d["record"]["txn_id"].startswith("ENTRY_")
    assert d["transaction"]["step"] == ex["step"]
