"""Leakage-aware dataset splitting and feature preprocessing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler

from . import get_logger
from .config_loader import DataConfig, PreprocessingConfig

logger = get_logger("preprocess")


@dataclass
class DatasetSplit:
    train_df: pd.DataFrame
    test_df: pd.DataFrame
    y_train: np.ndarray
    y_test: np.ndarray


def split_dataset(df: pd.DataFrame, data_config: DataConfig, random_seed: int = 42) -> DatasetSplit:
    """Stratified train/test split performed *before* any preprocessor is fitted."""
    target = data_config.target_column
    if target not in df.columns:
        raise ValueError(f"Target column '{target}' missing from dataset.")
    work = df[df[target].notna()].reset_index(drop=True)
    y = work[target].astype(int).to_numpy()
    if len(np.unique(y)) < 2:
        raise ValueError("Training data must contain both benign (0) and attack (1) flows.")
    stratify = y if data_config.stratify and np.min(np.bincount(y)) >= 2 else None
    train_df, test_df, y_train, y_test = train_test_split(
        work, y, test_size=data_config.test_size, random_state=random_seed, stratify=stratify
    )
    logger.info("Split dataset: %d train / %d test rows.", len(train_df), len(test_df))
    return DatasetSplit(train_df.reset_index(drop=True), test_df.reset_index(drop=True),
                        np.asarray(y_train), np.asarray(y_test))


class FlowPreprocessor:
    """Imputation + scaling + one-hot encoding for canonical flow features.

    Non-finite values (+/-Inf) are converted to NaN so they are imputed rather than
    breaking the scaler — the EvidenceChecker has already recorded them as evidence issues.
    """

    def __init__(self, data_config: DataConfig, prep_config: PreprocessingConfig) -> None:
        excluded = set(getattr(data_config, "model_excluded_features", ()) or ())
        self.excluded_features_: List[str] = sorted(excluded)
        self.numeric_features: List[str] = [f for f in data_config.numeric_features if f not in excluded]
        self.categorical_features: List[str] = [f for f in data_config.categorical_features if f not in excluded]
        self.prep_config = prep_config
        self.transformer: Optional[ColumnTransformer] = None
        self.numeric_medians_: Optional[pd.Series] = None
        self.dropped_features_: List[str] = []

    @property
    def canonical_features(self) -> List[str]:
        return self.numeric_features + self.categorical_features

    @property
    def is_fitted(self) -> bool:
        return self.transformer is not None

    def _build(self) -> ColumnTransformer:
        scaler = RobustScaler() if self.prep_config.scaler == "robust" else StandardScaler()
        num_pipe = Pipeline([
            ("impute", SimpleImputer(strategy=self.prep_config.numeric_imputation)),
            ("scale", scaler),
        ])
        cat_pipe = Pipeline([
            ("impute", SimpleImputer(strategy=self.prep_config.categorical_imputation,
                                     fill_value=self.prep_config.categorical_fill_value)),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])
        return ColumnTransformer(
            [("num", num_pipe, self.numeric_features), ("cat", cat_pipe, self.categorical_features)],
            remainder="drop",
            verbose_feature_names_out=True,
        )

    def coerce(self, df: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=range(len(df)))
        src = df.reset_index(drop=True)
        for f in self.numeric_features:
            col = pd.to_numeric(src[f], errors="coerce") if f in src else pd.Series(np.nan, index=out.index)
            vals = col.astype(float).replace([np.inf, -np.inf], np.nan).to_numpy()
            if getattr(self.prep_config, "log_transform", False):
                vals = np.sign(vals) * np.log1p(np.abs(vals))
            out[f] = vals
        for f in self.categorical_features:
            if f in src:
                col = src[f].astype(object)
                out[f] = np.array([np.nan if pd.isna(v) else str(v) for v in col], dtype=object)
            else:
                out[f] = np.array([np.nan] * len(src), dtype=object)
        return out

    def fit(self, df: pd.DataFrame) -> "FlowPreprocessor":
        X = self.coerce(df)
        # Features the source schema never provides (entirely empty) carry no signal; drop them
        # so the model is not fitted on constant imputed values.
        empty = [f for f in self.numeric_features if X[f].isna().all()]
        if empty:
            logger.info("Dropping features with no observed values: %s", empty)
            self.dropped_features_ = empty
            self.numeric_features = [f for f in self.numeric_features if f not in empty]
            X = X.drop(columns=empty)
        self.transformer = self._build()
        self.transformer.fit(X)
        self.numeric_medians_ = X[self.numeric_features].median()
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if self.transformer is None:
            raise RuntimeError("FlowPreprocessor must be fitted before transform().")
        return np.asarray(self.transformer.transform(self.coerce(df)), dtype=float)

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        return self.fit(df).transform(df)

    def get_feature_names(self) -> List[str]:
        if self.transformer is None:
            raise RuntimeError("FlowPreprocessor is not fitted.")
        return [str(n) for n in self.transformer.get_feature_names_out()]

    def transformed_to_canonical(self) -> List[str]:
        """Map each transformed column back to its canonical source feature."""
        mapping = []
        for name in self.get_feature_names():
            prefix, _, rest = name.partition("__")
            if prefix == "num":
                mapping.append(rest)
            else:
                match = next((c for c in self.categorical_features if rest == c or rest.startswith(c + "_")), rest)
                mapping.append(match)
        return mapping
