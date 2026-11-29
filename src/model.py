"""Random Forest & Logistic Regression training, persistence and inference."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Union

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from . import get_logger
from .config_loader import ModelsConfig
from .preprocess import FlowPreprocessor

logger = get_logger("model")

MODEL_DISPLAY_NAMES = {"random_forest": "Random Forest", "logistic_regression": "Logistic Regression"}


@dataclass
class IDSModelBundle:
    """A fitted estimator together with its fitted preprocessor and provenance metadata."""

    model_name: str
    model: Any
    preprocessor: FlowPreprocessor
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def display_name(self) -> str:
        return MODEL_DISPLAY_NAMES.get(self.model_name, self.model_name.replace("_", " ").title())

    @property
    def transformed_feature_names(self) -> List[str]:
        return self.preprocessor.get_feature_names()

    @property
    def canonical_features(self) -> List[str]:
        return self.preprocessor.canonical_features

    def _attack_index(self) -> int:
        classes = list(getattr(self.model, "classes_", [0, 1]))
        return classes.index(1) if 1 in classes else len(classes) - 1

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        return self.preprocessor.transform(df)

    def predict_attack_proba(self, df: pd.DataFrame) -> np.ndarray:
        if len(df) == 0:
            return np.zeros(0, dtype=float)
        X = self.transform(df)
        if getattr(self.model, "n_jobs", None) not in (None, 1):
            self.model.n_jobs = 1  # thread start-up dominates for interactive batch sizes
        proba = self.model.predict_proba(X)[:, self._attack_index()]
        return np.clip(np.asarray(proba, dtype=float), 0.0, 1.0)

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
    raise ValueError(f"Unsupported model '{name}'.")


def train_models(
    train_df: pd.DataFrame,
    y_train: np.ndarray,
    preprocessor: FlowPreprocessor,
    models_config: ModelsConfig,
    random_seed: int = 42,
) -> Dict[str, IDSModelBundle]:
    """Fit the preprocessor on training data only, then train every configured model."""
    y = np.asarray(y_train).astype(int)
    preprocessor.fit(train_df)
    X = preprocessor.transform(train_df)
    feature_names = preprocessor.get_feature_names()

    bundles: Dict[str, IDSModelBundle] = {}
    for name, params in (("random_forest", models_config.random_forest),
                         ("logistic_regression", models_config.logistic_regression)):
        est = _build_estimator(name, params, random_seed)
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
            "hyperparameters": dict(params or {}),
            "random_seed": int(random_seed),
            "canonical_features": preprocessor.canonical_features,
            "transformed_feature_names": feature_names,
        }
        bundles[name] = IDSModelBundle(name, est, copy.deepcopy(preprocessor), metadata)
        logger.info("Trained %s on %d rows (train acc=%.4f).", name, len(y), train_acc)
    return bundles
