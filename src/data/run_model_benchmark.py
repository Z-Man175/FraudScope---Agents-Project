from pathlib import Path
import time
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_score, recall_score, roc_auc_score
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DROP_LIKE = {"isFraud", "isFlaggedFraud", "nameOrig", "nameDest"}


def load_split(name: str) -> tuple[np.ndarray, np.ndarray]:
    feat = pd.read_parquet(f"data/processed/{name}_features.parquet")
    raw_clean = pd.read_parquet(f"data/processed/{name}_raw_clean.parquet")
    y = raw_clean["isFraud"].astype(int).to_numpy()
    X_df = feat.drop(columns=[c for c in DROP_LIKE if c in feat.columns]).select_dtypes(include=[np.number])
    X = X_df.replace([np.inf, -np.inf], np.nan).fillna(0.0).to_numpy(dtype=np.float32)
    return X, y


def metrics_at_k(name: str, y_true: np.ndarray, scores: np.ndarray, prefix: str, k: int = 100, fit_s: float = 0.0, score_s: float = 0.0) -> dict:
    top_idx = np.argsort(scores)[::-1][: min(k, len(scores))]
    pred_k = np.zeros_like(y_true)
    pred_k[top_idx] = 1
    return {
        "model": name,
        f"{prefix}_pr_auc": float(average_precision_score(y_true, scores)),
        f"{prefix}_roc_auc": float(roc_auc_score(y_true, scores)),
        f"{prefix}_prec_at_{k}": float(precision_score(y_true, pred_k, zero_division=0)),
        f"{prefix}_rec_at_{k}": float(recall_score(y_true, pred_k, zero_division=0)),
        "fit_s": round(fit_s, 2),
        "score_s": round(score_s, 2),
    }


def rank_norm(scores: np.ndarray) -> np.ndarray:
    return rankdata(scores, method="average") / len(scores)


def main() -> None:
    X_tr, y_tr = load_split("train")
    X_va, y_va = load_split("val")
    X_te, y_te = load_split("test")

    # Optional: cap LOF/RF training rows if huge; set to None for full train set
    max_unsup_rows = 250_000
    if len(X_tr) > max_unsup_rows:
        rng = np.random.default_rng(42)
        sub_idx = rng.choice(len(X_tr), size=max_unsup_rows, replace=False)
        X_tr_unsup = X_tr[sub_idx]
    else:
        X_tr_unsup = X_tr

    models = {
        "hgb_supervised": HistGradientBoostingClassifier(random_state=42),
        "logreg_scaled": make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)),
        "rf_supervised": RandomForestClassifier(n_estimators=150, max_depth=16, n_jobs=-1, random_state=42),
    }

    rows_by_model: dict[str, dict] = {}
    val_scores: dict[str, np.ndarray] = {}
    test_scores: dict[str, np.ndarray] = {}

    for name, est in models.items():
        t0 = time.perf_counter()
        est.fit(X_tr, y_tr)
        fit_s = time.perf_counter() - t0

        t1 = time.perf_counter()
        va_p = est.predict_proba(X_va)[:, 1]
        te_p = est.predict_proba(X_te)[:, 1]
        score_s = time.perf_counter() - t1

        val_scores[name] = va_p
        test_scores[name] = te_p
        rows_by_model[name] = {
            "model": name,
            **metrics_at_k(name, y_va, va_p, "val", fit_s=fit_s, score_s=score_s),
            **{k: v for k, v in metrics_at_k(name, y_te, te_p, "test").items() if k != "model"},
        }

    # IsolationForest (unsupervised)
    t0 = time.perf_counter()
    iso = IsolationForest(n_estimators=150, contamination="auto", n_jobs=-1, random_state=42)
    iso.fit(X_tr_unsup)
    fit_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    va_iso = -iso.score_samples(X_va)
    te_iso = -iso.score_samples(X_te)
    score_s = time.perf_counter() - t1
    val_scores["isolation_forest"] = va_iso
    test_scores["isolation_forest"] = te_iso
    rows_by_model["isolation_forest"] = {
        **metrics_at_k("isolation_forest", y_va, va_iso, "val", fit_s=fit_s, score_s=score_s),
        **{k: v for k, v in metrics_at_k("isolation_forest", y_te, te_iso, "test").items() if k != "model"},
    }

    # LocalOutlierFactor (unsupervised novelty)
    t0 = time.perf_counter()
    lof = make_pipeline(StandardScaler(), LocalOutlierFactor(n_neighbors=20, novelty=True, n_jobs=-1))
    lof.fit(X_tr_unsup)
    fit_s = time.perf_counter() - t0
    t1 = time.perf_counter()
    va_lof = -lof.score_samples(X_va)
    te_lof = -lof.score_samples(X_te)
    score_s = time.perf_counter() - t1
    rows_by_model["lof_novelty"] = {
        **metrics_at_k("lof_novelty", y_va, va_lof, "val", fit_s=fit_s, score_s=score_s),
        **{k: v for k, v in metrics_at_k("lof_novelty", y_te, te_lof, "test").items() if k != "model"},
    }

    # Rank-averaged blend: HGB + IsolationForest (tuned on val PR-AUC)
    r_va_gb = rank_norm(val_scores["hgb_supervised"])
    r_va_iso = rank_norm(val_scores["isolation_forest"])
    r_te_gb = rank_norm(test_scores["hgb_supervised"])
    r_te_iso = rank_norm(test_scores["isolation_forest"])

    best_w, best_pr = 1.0, -1.0
    for w in np.linspace(0.0, 1.0, 21):
        blend_va = w * r_va_gb + (1.0 - w) * r_va_iso
        pr = average_precision_score(y_va, blend_va)
        if pr > best_pr:
            best_pr, best_w = pr, float(w)

    blend_va = best_w * r_va_gb + (1.0 - best_w) * r_va_iso
    blend_te = best_w * r_te_gb + (1.0 - best_w) * r_te_iso
    blend_name = f"rank_blend_hgb_iso(w={best_w:.2f})"
    rows_by_model[blend_name] = {
        **metrics_at_k(blend_name, y_va, blend_va, "val"),
        **{k: v for k, v in metrics_at_k(blend_name, y_te, blend_te, "test").items() if k != "model"},
    }

    df = pd.DataFrame(rows_by_model.values())
    out_dir = Path("reports/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "model_benchmark.csv", index=False)
    df.to_markdown(out_dir / "model_benchmark.md", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()