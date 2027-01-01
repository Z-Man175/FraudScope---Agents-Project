from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, precision_score, recall_score, roc_auc_score

BALANCE_COLS = ["oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]
FLAG_COL = ["isFlaggedFraud"]
KEY_COLS = ["step", "type", "amount", "nameOrig", "nameDest"]


def load_feature_split(name: str) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    feat = pd.read_parquet(f"data/processed/{name}_features.parquet")
    raw_clean = pd.read_parquet(f"data/processed/{name}_raw_clean.parquet")
    y = raw_clean["isFraud"].astype(int).to_numpy()
    # Keep only numeric feature columns; adjust if your pipeline drops ID/target columns explicitly
    drop_like = {"isFraud", "isFlaggedFraud", "nameOrig", "nameDest"}
    X = feat.drop(columns=[c for c in drop_like if c in feat.columns]).select_dtypes(include=[np.number])
    meta = raw_clean[[c for c in KEY_COLS if c in raw_clean.columns]].copy()
    meta["_row_in_split"] = np.arange(len(raw_clean))
    meta["_occ"] = meta.groupby(KEY_COLS, dropna=False).cumcount()
    return X, y, meta


def attach_raw_leaky_cols(X: pd.DataFrame, meta: pd.DataFrame, raw_lookup: pd.DataFrame) -> pd.DataFrame:
    merged = meta.merge(raw_lookup, on=KEY_COLS + ["_occ"], how="left")
    out = X.copy()
    for c in BALANCE_COLS + FLAG_COL:
        if c in merged.columns:
            out[c] = pd.to_numeric(merged[c], errors="coerce")
    return out


def eval_split(variant: str, X_tr, y_tr, X_va, y_va, X_te, y_te, k: int = 100) -> dict:
    clf = HistGradientBoostingClassifier(random_state=42)
    clf.fit(X_tr, y_tr)

    row = {"variant": variant, "n_features": X_tr.shape[1]}
    for split_name, X_s, y_s in [("val", X_va, y_va), ("test", X_te, y_te)]:
        probs = clf.predict_proba(X_s)[:, 1]
        top_idx = np.argsort(probs)[::-1][: min(k, len(probs))]
        pred_k = np.zeros_like(y_s)
        pred_k[top_idx] = 1
        row[f"{split_name}_pr_auc"] = float(average_precision_score(y_s, probs))
        row[f"{split_name}_roc_auc"] = float(roc_auc_score(y_s, probs))
        row[f"{split_name}_prec_at_{k}"] = float(precision_score(y_s, pred_k, zero_division=0))
        row[f"{split_name}_rec_at_{k}"] = float(recall_score(y_s, pred_k, zero_division=0))
    return row


def main() -> None:
    raw_path = Path("data/raw/paysim dataset.csv")
    usecols = list(dict.fromkeys(KEY_COLS + BALANCE_COLS + FLAG_COL + ["isFraud"]))
    raw = pd.read_csv(raw_path, usecols=usecols)
    raw = raw.dropna(subset=["isFraud"]).copy()
    raw["_occ"] = raw.groupby(KEY_COLS, dropna=False).cumcount()
    raw_lookup = raw[KEY_COLS + ["_occ"] + BALANCE_COLS + FLAG_COL]

    X_tr, y_tr, m_tr = load_feature_split("train")
    X_va, y_va, m_va = load_feature_split("val")
    X_te, y_te, m_te = load_feature_split("test")

    X_tr_all = attach_raw_leaky_cols(X_tr, m_tr, raw_lookup)
    X_va_all = attach_raw_leaky_cols(X_va, m_va, raw_lookup)
    X_te_all = attach_raw_leaky_cols(X_te, m_te, raw_lookup)

    variants = {
        "leak_free": (X_tr, X_va, X_te),
        "plus_balances": (
            X_tr_all[list(X_tr.columns) + BALANCE_COLS],
            X_va_all[list(X_va.columns) + BALANCE_COLS],
            X_te_all[list(X_te.columns) + BALANCE_COLS],
        ),
        "plus_flagged": (
            X_tr_all[list(X_tr.columns) + FLAG_COL],
            X_va_all[list(X_va.columns) + FLAG_COL],
            X_te_all[list(X_te.columns) + FLAG_COL],
        ),
        "all_dropped_cols": (X_tr_all, X_va_all, X_te_all),
    }

    rows = [eval_split(name, tr, y_tr, va, y_va, te, y_te) for name, (tr, va, te) in variants.items()]
    df = pd.DataFrame(rows)
    out_dir = Path("reports/results")
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "leakage_ablation.csv", index=False)
    (out_dir / "leakage_ablation.md").write_text(df.to_markdown(index=False), encoding="utf-8")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()