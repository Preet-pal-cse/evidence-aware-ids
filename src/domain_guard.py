"""Model applicability guard (out-of-distribution detection).

A detector trained on one network (e.g. the UNSW-NB15 lab) is not trustworthy on traffic
that looks nothing like its training data. The guard measures, in the model's own feature
space, the mean distance from a flow to its k nearest training flows. The alarm threshold is
the given percentile of the same distance for *held-out in-domain* flows, so roughly
(100 - percentile)% of genuine in-domain traffic is flagged.

Out-of-domain flows receive a critical ``MODEL_OUT_OF_DOMAIN`` evidence issue, which the
decision policy already treats as "never act automatically": such flows are routed to analysts.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence, Union

import joblib
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors

from . import get_logger
from .evidence_checker import EvidenceAssessment, EvidenceIssue
from .model import IDSModelBundle

logger = get_logger("domain_guard")

RULE_ID = "MODEL_OUT_OF_DOMAIN"
RULE_DESCRIPTION = ("The flow lies outside the traffic distribution the model was trained on, so its "
                    "attack score cannot be trusted for automated action.")


@dataclass
class DomainGuard:
    model_name: str
    nn: NearestNeighbors
    threshold: float
    percentile: float
    k: int
    penalty: float = 0.35
    reference_distances: np.ndarray = field(default_factory=lambda: np.zeros(0))

    @classmethod
    def fit(cls, bundle: IDSModelBundle, train_df: pd.DataFrame, n_fit: int = 30_000, n_calib: int = 5_000,
            k: int = 5, percentile: float = 99.0, random_seed: int = 42) -> "DomainGuard":
        rng = np.random.default_rng(random_seed)
        idx = rng.permutation(len(train_df))
        fit_idx = idx[: min(n_fit, len(idx))]
        cal_idx = idx[len(fit_idx): len(fit_idx) + n_calib]
        if len(cal_idx) < 100:  # small datasets: calibrate on a disjoint slice of the fit pool
            half = len(idx) // 2
            fit_idx, cal_idx = idx[:half], idx[half:]
        X_fit = bundle.transform(train_df.iloc[fit_idx])
        nn = NearestNeighbors(n_neighbors=k).fit(X_fit)
        cal = nn.kneighbors(bundle.transform(train_df.iloc[cal_idx]))[0].mean(axis=1)
        thr = float(np.percentile(cal, percentile))
        logger.info("Domain guard for %s: k=%d, threshold=%.4f (p%.1f of %d held-out flows).",
                    bundle.model_name, k, thr, percentile, len(cal_idx))
        return cls(bundle.model_name, nn, thr, percentile, k, reference_distances=np.sort(cal))

    def distances(self, bundle: IDSModelBundle, df: pd.DataFrame) -> np.ndarray:
        if len(df) == 0:
            return np.zeros(0)
        return self.nn.kneighbors(bundle.transform(df))[0].mean(axis=1)

    def apply(self, bundle: IDSModelBundle, df: pd.DataFrame, assessments: Sequence[EvidenceAssessment],
              high: float = 0.80, low: float = 0.55) -> np.ndarray:
        """Append MODEL_OUT_OF_DOMAIN issues in place; return the boolean out-of-domain mask."""
        dist = self.distances(bundle, df)
        mask = dist > self.threshold
        for i in np.flatnonzero(mask):
            a = assessments[i]
            ratio = dist[i] / self.threshold if self.threshold > 0 else float("inf")
            a.issues.append(EvidenceIssue(
                RULE_ID, "model", "critical", self.penalty,
                f"Flow is {ratio:.1f}x further from the training data than the in-domain p{self.percentile:g} "
                f"limit; the model has not seen traffic like this.", ()))
            a.reliability_score = round(float(np.clip(a.reliability_score - self.penalty, 0.0, 1.0)), 6)
            a.has_critical_issue = True
            a.is_reliable = False
            a.reliability_tier = "MODERATE" if a.reliability_score >= low else "LOW"
        return mask

    def in_domain_rate(self, distances: np.ndarray) -> float:
        return float((distances <= self.threshold).mean()) if len(distances) else 1.0

    def save(self, models_dir: Union[str, Path]) -> Path:
        path = Path(models_dir) / f"{self.model_name}_domain_guard.joblib"
        joblib.dump(self, path)
        return path

    @staticmethod
    def load(models_dir: Union[str, Path], model_name: str) -> Optional["DomainGuard"]:
        path = Path(models_dir) / f"{model_name}_domain_guard.joblib"
        if not path.exists():
            return None
        try:
            obj = joblib.load(path)
            return obj if isinstance(obj, DomainGuard) else None
        except Exception:
            return None
