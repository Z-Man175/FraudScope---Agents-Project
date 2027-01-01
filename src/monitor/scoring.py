"""Load what the team's pipeline trained and chose, and apply it exactly as the team's stages do.

Nothing is refitted or re-tuned here:
    - outputs/anomaly: gb_model / iso_model and anomaly_metadata.json (Ziad's anomaly agent): the blend
      weight w and the Setup A threshold
    - outputs/pattern/pattern_summary.json: the pattern agent's config, including the "small amount"
      cutoff learned on the training period (Youssef)
    - outputs/ranking/ranking_summary.json: alpha and top-K chosen on validation (Ziad's ranking)

The monitor treats each hour of data as one batch and runs the team's own steps on it:
combined_anomaly_score = w * to_unit_rank(gb) + (1 - w) * to_unit_rank(iso) (src/agents/anomaly_agent.py),
then rank_candidates(...) (src/agents/ranking.py).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.agents.anomaly_agent import FEATURE_COLS, to_unit_rank
from src.agents.pattern_agent import PatternConfig
from src.cli import Workspace


class ModelsMissing(RuntimeError):
    pass


@dataclass
class Scorer:
    gb: Any
    iso: Any
    w: float
    gb_threshold: float
    alpha: float
    top_k: int
    pattern_config: PatternConfig

    @classmethod
    def load(cls, ws: Workspace) -> "Scorer":
        need = [ws.anomaly / "gb_model.joblib", ws.anomaly / "iso_model.joblib", ws.anomaly / "anomaly_metadata.json"]
        missing = [str(p) for p in need if not p.exists()]
        if missing:
            raise ModelsMissing("The models are not trained yet. Run the pipeline first "
                                "(python -m src.cli run, or the Pipeline page). Missing: " + ", ".join(missing))
        meta = json.loads((ws.anomaly / "anomaly_metadata.json").read_text(encoding="utf-8"))
        rs_path = ws.ranking / "ranking_summary.json"
        rs = json.loads(rs_path.read_text(encoding="utf-8")) if rs_path.exists() else {}
        ps_path = ws.pattern / "pattern_summary.json"
        pcfg = PatternConfig()
        if ps_path.exists():
            conf = json.loads(ps_path.read_text(encoding="utf-8")).get("config", {})
            pcfg = PatternConfig(**{k: v for k, v in conf.items() if k in PatternConfig.__dataclass_fields__})
        return cls(gb=joblib.load(ws.anomaly / "gb_model.joblib"), iso=joblib.load(ws.anomaly / "iso_model.joblib"),
                   w=float(meta.get("best_blend_weight_w", 1.0)), gb_threshold=float(meta.get("setup_a_threshold", 0.5)),
                   alpha=float(rs.get("chosen_alpha", 0.7)), top_k=int(rs.get("chosen_top_k", meta.get("candidate_k", 500))),
                   pattern_config=pcfg)

    def model_scores(self, feats: pd.DataFrame) -> pd.DataFrame:
        """Per-transaction model outputs (do not depend on the other rows of the batch)."""
        X = feats[FEATURE_COLS].fillna(-1.0)
        gb = self.gb.predict_proba(X)[:, 1]
        return pd.DataFrame({"setup_a_gb_prob": gb, "setup_a_pred": (gb >= self.gb_threshold).astype(int),
                             "iso_anomaly_score": -self.iso.decision_function(X)}, index=feats.index)

    def combined(self, batch: pd.DataFrame) -> np.ndarray:
        """The anomaly agent's blended score for one batch (rank-normalised within the batch)."""
        return self.w * to_unit_rank(batch["setup_a_gb_prob"].to_numpy(float)) + \
            (1.0 - self.w) * to_unit_rank(batch["iso_anomaly_score"].to_numpy(float))

    def info(self) -> dict[str, Any]:
        return {"blend_w": self.w, "alpha": self.alpha, "top_k": self.top_k, "gb_threshold": self.gb_threshold}
