"""Model training (Random Forest, Histogram Gradient Boosting, Logistic Regression), persistence,
inference and per-model learning of decision-policy thresholds."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from . import get_logger
from .config_loader import ModelsConfig, PolicyConfig
from .preprocess import FlowPreprocessor

logger = get_logger("model")

MODEL_DISPLAY_NAMES = {
    "random_forest": "Random Forest",
    "hist_gradient_boosting": "Gradient Boosting",
    "logistic_regression": "Logistic Regression",
}


@dataclass
class IDSModelBundle:
    """A fitted estimator together with its fitted preprocessor and provenance metadata."""

    model_name: str
    model: Any
    preprocessor: FlowPreprocessor
    metadata: Dict[str, Any] = field(default_factory=dict)
    reference: Optional[np.ndarray] = None  # typical transformed row (column medians) for occlusion

    @property
    def display_name(self) -> str:
        return MODEL_DISPLAY_NAMES.get(self.model_name, self.model_name.replace("_", " ").title())

    @property
    def transformed_feature_names(self) -> List[str]:
        return self.preprocessor.get_feature_names()

    @property
    def canonical_features(self) -> List[str]:
        return self.preprocessor.canonical_features

    @property
    def learned_thresholds(self) -> Optional[Dict[str, float]]:
        th = self.metadata.get("policy_thresholds")
        return th if isinstance(th, dict) and "prob_high" in th and "prob_low" in th else None

    def _attack_index(self) -> int:
        classes = list(getattr(self.model, "classes_", [0, 1]))
        return classes.index(1) if 1 in classes else len(classes) - 1

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        return self.preprocessor.transform(df)

    def predict_proba_matrix(self, X: np.ndarray) -> np.ndarray:
        if getattr(self.model, "n_jobs", None) not in (None, 1):
            self.model.n_jobs = 1  # thread start-up dominates for interactive batch sizes
        return np.clip(np.asarray(self.model.predict_proba(X)[:, self._attack_index()], dtype=float), 0.0, 1.0)

    def predict_attack_proba(self, df: pd.DataFrame) -> np.ndarray:
        if len(df) == 0:
            return np.zeros(0, dtype=float)
        return self.predict_proba_matrix(self.transform(df))

    def predict(self, df: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_attack_proba(df) >= threshold).astype(int)

    def save(self, models_dir: Union[str, Path]) -> Path:
        out_dir = Path(models_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{self.model_name}.joblib"
        joblib.dump(self, path)
        with (out_dir / f"{self.model_name}_metadata.json").open("w", encoding="utf-8") as fh:
            json.dump(self.metadata, fh, indent=2, default=str)
        logger.info("Saved model bundle -> %s", path)
        return path

    @classmethod
    def load(cls, path: Union[str, Path]) -> "IDSModelBundle":
        obj = joblib.load(Path(path))
        if not isinstance(obj, cls):
            raise TypeError(f"File {path} does not contain an IDSModelBundle.")
        return obj


def _build_estimator(name: str, params: Dict[str, Any], random_seed: int) -> Any:
    params = dict(params or {})
    if name == "random_forest":
        return RandomForestClassifier(random_state=random_seed, **params)
    if name == "logistic_regression":
        return LogisticRegression(random_state=random_seed, **params)
    if name == "hist_gradient_boosting":
        return HistGradientBoostingClassifier(random_state=random_seed, **params)
    raise ValueError(f"Unsupported model '{name}'.")


def learn_policy_thresholds(probs: np.ndarray, y: np.ndarray, max_benign_escalation: float,
                            max_attack_close: float) -> Dict[str, float]:
    """Choose prob_high as the lowest score whose benign exceedance rate is within budget, and
    prob_low as the highest score whose attack shortfall rate is within budget."""
    p = np.asarray(probs, dtype=float)
    y = np.asarray(y).astype(int)
    benign, attack = np.sort(p[y == 0]), np.sort(p[y == 1])
    if len(benign) == 0 or len(attack) == 0:
        raise ValueError("Threshold learning needs both benign and attack examples.")
    # Benign scores strictly above the (1 - budget) quantile -> share exceeding is <= budget.
    k = int(np.floor(max_benign_escalation * len(benign)))
    prob_high = float(np.nextafter(benign[len(benign) - k - 1], 1.0)) if k < len(benign) else 0.0
    # Attack scores strictly below the budget quantile -> share below is <= budget.
    j = int(np.floor(max_attack_close * len(attack)))
    prob_low = float(attack[j]) if j < len(attack) else 1.0
    # Round outward (high up, low down) so rounding can never break the budgets.
    prob_high = float(np.clip(np.ceil(prob_high * 1e4) / 1e4, 0.5, 0.995))
    prob_low = float(np.clip(np.floor(prob_low * 1e4) / 1e4, 0.005, 0.5))
    if prob_low >= prob_high:
        prob_low = max(0.005, prob_high - 0.05)
    return {
        "prob_high": prob_high,
        "prob_low": prob_low,
        "benign_auto_escalation_oof": round(float((p[y == 0] >= prob_high).mean()), 5),
        "attack_auto_close_oof": round(float((p[y == 1] < prob_low).mean()), 5),
        "ambiguous_share_oof": round(float(((p >= prob_low) & (p < prob_high)).mean()), 5),
        "max_benign_auto_escalation": max_benign_escalation,
        "max_attack_auto_close": max_attack_close,
        "source": "3-fold out-of-fold training predictions",
    }


def train_models(
    train_df: pd.DataFrame,
    y_train: np.ndarray,
    preprocessor: FlowPreprocessor,
    models_config: ModelsConfig,
    random_seed: int = 42,
    policy_config: Optional[PolicyConfig] = None,
) -> Dict[str, IDSModelBundle]:
    """Fit the preprocessor on training data only, then train every configured model.

    When ``policy_config.learn_thresholds`` is set, each model's decision thresholds are learned from
    3-fold out-of-fold predictions on the training data before the final fit on all training rows.
    """
    y = np.asarray(y_train).astype(int)
    preprocessor.fit(train_df)
    X = preprocessor.transform(train_df)
    feature_names = preprocessor.get_feature_names()
    learn = policy_config is not None and getattr(policy_config, "learn_thresholds", False)

    bundles: Dict[str, IDSModelBundle] = {}
    for name in models_config.train:
        params = models_config.params_for(name)
        est = _build_estimator(name, params, random_seed)
        thresholds = None
        if learn:
            cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=random_seed)
            oof = cross_val_predict(clone(est), X, y, cv=cv, method="predict_proba")[:, 1]
            thresholds = learn_policy_thresholds(oof, y, policy_config.max_benign_auto_escalation,
                                                 policy_config.max_attack_auto_close)
            logger.info("Learned thresholds for %s: prob_high=%.4f prob_low=%.4f", name,
                        thresholds["prob_high"], thresholds["prob_low"])
        est.fit(X, y)
        train_acc = float(est.score(X, y))
        metadata = {
            "model_name": name,
            "model_type": type(est).__name__,
            "trained_at_utc": datetime.now(timezone.utc).isoformat(),
            "sklearn_version": sklearn.__version__,
            "n_train_samples": int(len(y)),
            "n_features_transformed": int(X.shape[1]),
            "class_balance": {"benign": int((y == 0).sum()), "attack": int((y == 1).sum())},
            "train_accuracy": round(train_acc, 6),
            "hyperparameters": params,
            "random_seed": int(random_seed),
            "canonical_features": preprocessor.canonical_features,
            "excluded_features": list(getattr(preprocessor, "excluded_features_", [])),
            "transformed_feature_names": feature_names,
        }
        if thresholds is not None:
            metadata["policy_thresholds"] = thresholds
        bundle = IDSModelBundle(name, est, copy.deepcopy(preprocessor), metadata, reference=np.median(X, axis=0))
        if not hasattr(est, "feature_importances_") and not hasattr(est, "coef_"):
            from .explainability import occlusion_global_importance

            rng = np.random.default_rng(random_seed)
            sample = X[rng.choice(len(X), size=min(3000, len(X)), replace=False)]
            metadata["global_importance"] = occlusion_global_importance(bundle, sample)
        bundles[name] = bundle
        logger.info("Trained %s on %d rows (train acc=%.4f).", name, len(y), train_acc)
    return bundles


def policy_config_for(bundle: IDSModelBundle, base: PolicyConfig) -> PolicyConfig:
    """Return the policy configuration for a model: learned thresholds when available."""
    import dataclasses

    th = bundle.learned_thresholds
    if not th:
        return base
    return dataclasses.replace(base, prob_high=float(th["prob_high"]), prob_low=float(th["prob_low"]))
