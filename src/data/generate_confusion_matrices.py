import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

OUT_DIR = Path("outputs/anomaly")
REPORT_DIR = Path("reports/results")


def cm_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, int | float]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
    return {
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "f1": round(float(f1), 4),
    }


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    meta = json.loads((OUT_DIR / "anomaly_metadata.json").read_text(encoding="utf-8"))
    thr = float(meta.get("setup_a_threshold", 0.5))

    rows = []
    for split in ("val", "test"):
        df = pd.read_parquet(OUT_DIR / f"{split}_anomaly_scores.parquet")
        y = df["isFraud"].astype(int).to_numpy()
        probs = df["setup_a_gb_prob"].to_numpy()
        scores = df["combined_anomaly_score"].to_numpy()

        pred_tuned = (probs >= thr).astype(int)
        rows.append({"split": split, "policy": f"rf_prob>=thr({thr:.4f})", **cm_metrics(y, pred_tuned)})

        pred_default = (probs >= 0.5).astype(int)
        rows.append({"split": split, "policy": "rf_prob>=0.5000", **cm_metrics(y, pred_default)})

        order = np.argsort(scores)[::-1]
        for k in (100, 500, 1000):
            pred_k = np.zeros_like(y)
            pred_k[order[: min(k, len(y))]] = 1
            rows.append({"split": split, "policy": f"combined_top_{k}", **cm_metrics(y, pred_k)})

    out_df = pd.DataFrame(rows)
    out_df.to_csv(REPORT_DIR / "confusion_matrices.csv", index=False)
    print(out_df.to_string(index=False))


if __name__ == "__main__":
    main()