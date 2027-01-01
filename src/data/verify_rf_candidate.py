from pathlib import Path
import tempfile
import time
import joblib
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest, RandomForestClassifier
from sklearn.metrics import average_precision_score, precision_score, recall_score, roc_auc_score

DROP_LIKE = {"isFraud", "isFlaggedFraud", "nameOrig", "nameDest"}
K_VALUES = (100, 500, 1000)


def load_split(name: str) -> tuple[np.ndarray, np.ndarray]:
    feat = pd.read_parquet(f"data/processed/{name}_features.parquet")
    raw_clean = pd.read_parquet(f"data/processed/{name}_raw_clean.parquet")
    y = raw_clean["isFraud"].astype(int).to_numpy()
    X_df = feat.drop(columns=[c for c in DROP_LIKE if c in feat.columns]).select_dtypes(include=[np.number])
    X = X_df.replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32)
    return X, y


def rank_norm(scores: np.ndarray) -> np.ndarray:
    return rankdata(scores, method="average") / len(scores)


def eval_scores(name: str, y_tr, s_tr, y_va, s_va, y_te, s_te, fit_s: float, score_te_s: float, size_mb: float) -> dict:
    row = {
        "model": name,
        "train_pr_auc": float(average_precision_score(y_tr, s_tr)),
        "val_pr_auc": float(average_precision_score(y_va, s_va)),
        "test_pr_auc": float(average_precision_score(y_te, s_te)),
        "test_roc_auc": float(roc_auc_score(y_te, s_te)),
        "fit_s": round(fit_s, 4),
        "test_score_s": round(score_te_s, 4),
        "joblib_mb": round(size_mb, 2),
    }
    for k in K_VALUES:
        top_idx = np.argsort(s_te)[::-1][: min(k, len(s_te))]
        pred_k = np.zeros_like(y_te)
        pred_k[top_idx] = 1
        row[f"test_p@{k}"] = float(precision_score(y_te, pred_k, zero_division=0))
        row[f"test_r@{k}"] = float(recall_score(y_te, pred_k, zero_division=0))
    return row


def measure_size_mb(estimator) -> float:
    with tempfile.NamedTemporaryFile(suffix=".joblib", delete=True) as tmp:
        joblib.dump(estimator, tmp.name)
        return Path(tmp.name).stat().st_size / (1024 * 1024)


def main() -> None:
    X_tr, y_tr = load_split("train")
    X_va, y_va = load_split("val")
    X_te, y_te = load_split("test")

    max_unsup_rows = 250_000
    if len(X_tr) > max_unsup_rows:
        rng = np.random.default_rng(42)
        X_tr_unsup = X_tr[rng.choice(len(X_tr), size=max_unsup_rows, replace=False)]
    else:
        X_tr_unsup = X_tr

    # 1. Random Forest candidate
    rf = RandomForestClassifier(n_estimators=150, max_depth=16, n_jobs=-1, random_state=42)
    t0 = time.perf_counter()
    rf.fit(X_tr, y_tr)
    rf_fit_s = time.perf_counter() - t0

    s_tr_rf = rf.predict_proba(X_tr)[:, 1]
    s_va_rf = rf.predict_proba(X_va)[:, 1]
    t1 = time.perf_counter()
    s_te_rf = rf.predict_proba(X_te)[:, 1]
    rf_score_s = time.perf_counter() - t1

    with tempfile.TemporaryDirectory() as td:
        rf_path = Path(td) / "rf.joblib"
        joblib.dump(rf, rf_path)
        rf_mb = rf_path.stat().st_size / (1024 * 1024)

    # 2. Current HGB baseline
    hgb = HistGradientBoostingClassifier(random_state=42)
    t0 = time.perf_counter()
    hgb.fit(X_tr, y_tr)
    hgb_fit_s = time.perf_counter() - t0

    s_tr_hgb = hgb.predict_proba(X_tr)[:, 1]
    s_va_hgb = hgb.predict_proba(X_va)[:, 1]
    t1 = time.perf_counter()
    s_te_hgb = hgb.predict_proba(X_te)[:, 1]
    hgb_score_s = time.perf_counter() - t1

    with tempfile.TemporaryDirectory() as td:
        hgb_path = Path(td) / "hgb.joblib"
        joblib.dump(hgb, hgb_path)
        hgb_mb = hgb_path.stat().st_size / (1024 * 1024)

    # 3. IsolationForest for rank blend comparison
    iso = IsolationForest(n_estimators=150, contamination="auto", n_jobs=-1, random_state=42)
    iso.fit(X_tr_unsup)
    s_va_iso = -iso.score_samples(X_va)
    s_te_iso = -iso.score_samples(X_te)

    best_w, best_pr = 1.0, -1.0
    r_va_rf, r_te_rf = rank_norm(s_va_rf), rank_norm(s_te_rf)
    r_va_iso, r_te_iso = rank_norm(s_va_iso), rank_norm(s_te_iso)
    for w in np.linspace(0.0, 1.0, 21):
        pr = average_precision_score(y_va, w * r_va_rf + (1.0 - w) * r_va_iso)
        if pr > best_pr:
            best_pr, best_w = pr, float(w)

    s_va_blend = best_w * r_va_rf + (1.0 - best_w) * r_va_iso
    s_te_blend = best_w * r_te_rf + (1.0 - best_w) * r_te_iso

    rows = [
        eval_scores("rf_supervised", y_tr, s_tr_rf, y_va, s_va_rf, y_te, s_te_rf, rf_fit_s, rf_score_s, rf_mb),
        eval_scores("hgb_supervised", y_tr, s_tr_hgb, y_va, s_va_hgb, y_te, s_te_hgb, hgb_fit_s, hgb_score_s, hgb_mb),
        eval_scores(f"rank_blend_rf_iso(w={best_w:.2f})", y_tr, s_tr_rf, y_va, s_va_blend, y_te, s_te_blend, rf_fit_s, rf_score_s, rf_mb),
    ]

    df = pd.DataFrame(rows)
    out_dir = Path("reports/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "rf_verification.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()