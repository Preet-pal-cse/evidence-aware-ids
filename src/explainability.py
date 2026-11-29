"""Global feature importance and local per-flow attributions.

* Logistic Regression – exact additive log-odds contributions ``coef_j * x_j``.
* Random Forest       – tree-path (Saabas) decomposition: the change in attack
  probability at each split is credited to the split feature, averaged over trees.

One-hot columns are aggregated back to their canonical source feature so analysts
see ``protocol`` rather than ``cat__protocol_TCP``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from .model import IDSModelBundle


@dataclass
class FeatureContribution:
    feature: str
    contribution: float
    direction: str  # increases_attack_risk | supports_benign | neutral
    raw_value: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class FlowExplanation:
    row_index: int
    flow_id: str
    attack_probability: float
    base_value: float
    method: str
    top_features: List[FeatureContribution] = field(default_factory=list)

    def summary(self, k: int = 3) -> str:
        risky = [f.feature for f in self.top_features if f.direction == "increases_attack_risk"][:k]
        return ", ".join(risky) if risky else "no dominant risk drivers"

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["top_features"] = [f.to_dict() for f in self.top_features]
        return d


def _aggregate_to_canonical(matrix: np.ndarray, bundle: IDSModelBundle) -> tuple[np.ndarray, List[str]]:
    mapping = bundle.preprocessor.transformed_to_canonical()
    canon = list(dict.fromkeys(mapping))
    agg = np.zeros((matrix.shape[0], len(canon)), dtype=float)
    pos = {c: i for i, c in enumerate(canon)}
    for j, c in enumerate(mapping):
        agg[:, pos[c]] += matrix[:, j]
    return agg, canon


def _occlusion_matrix(bundle: IDSModelBundle, X: np.ndarray) -> tuple[np.ndarray, List[str]]:
    """Model-agnostic attribution: change in attack probability when each canonical feature's
    columns are replaced by their typical (median) training value."""
    mapping = bundle.preprocessor.transformed_to_canonical()
    canon = list(dict.fromkeys(mapping))
    ref = bundle.reference if bundle.reference is not None else np.zeros(X.shape[1])
    base = bundle.predict_proba_matrix(X)
    out = np.zeros((X.shape[0], len(canon)), dtype=float)
    for g, feat in enumerate(canon):
        cols = [j for j, c in enumerate(mapping) if c == feat]
        Xo = X.copy()
        Xo[:, cols] = ref[cols]
        out[:, g] = base - bundle.predict_proba_matrix(Xo)
    return out, canon


def occlusion_global_importance(bundle: IDSModelBundle, X: np.ndarray) -> Dict[str, float]:
    contrib, canon = _occlusion_matrix(bundle, X)
    vals = np.abs(contrib).mean(axis=0)
    total = vals.sum()
    return {c: float(v / total) if total > 0 else 0.0 for c, v in zip(canon, vals)}


def compute_global_feature_importance(bundle: IDSModelBundle) -> pd.DataFrame:
    model = bundle.model
    stored = bundle.metadata.get("global_importance")
    if isinstance(stored, dict) and stored:
        return (pd.DataFrame({"feature": list(stored), "importance": list(stored.values())})
                .sort_values("importance", ascending=False).reset_index(drop=True))
    if hasattr(model, "feature_importances_"):
        imp = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        imp = np.abs(np.asarray(model.coef_, dtype=float).ravel())
    else:
        imp = np.zeros(len(bundle.transformed_feature_names))
    agg, canon = _aggregate_to_canonical(imp.reshape(1, -1), bundle)
    vals = agg.ravel()
    total = vals.sum()
    if total > 0:
        vals = vals / total
    return (pd.DataFrame({"feature": canon, "importance": vals})
            .sort_values("importance", ascending=False).reset_index(drop=True))


def _rf_contributions(model: Any, X: np.ndarray) -> tuple[np.ndarray, float]:
    n, d = X.shape
    contrib = np.zeros((n, d), dtype=float)
    bias_total = 0.0
    attack_idx = list(model.classes_).index(1) if 1 in model.classes_ else -1
    X32 = np.ascontiguousarray(X, dtype=np.float32)
    for est in model.estimators_:
        tree = est.tree_
        values = tree.value[:, 0, :]
        sums = values.sum(axis=1, keepdims=True)
        sums[sums == 0] = 1.0
        p_attack = (values / sums)[:, attack_idx]
        parent = np.full(tree.node_count, -1, dtype=np.int64)
        left, right = tree.children_left, tree.children_right
        internal = left >= 0
        parent[left[internal]] = np.flatnonzero(internal)
        parent[right[internal]] = np.flatnonzero(internal)

        path = tree.decision_path(X32).tocoo()
        rows, nodes = path.row, path.col
        keep = parent[nodes] >= 0
        rows, nodes = rows[keep], nodes[keep]
        par = parent[nodes]
        feats = tree.feature[par]
        np.add.at(contrib, (rows, feats), p_attack[nodes] - p_attack[par])
        bias_total += p_attack[0]
    m = len(model.estimators_)
    return contrib / m, bias_total / m


def _format_raw(v: Any) -> str:
    if v is None:
        return "missing"
    if isinstance(v, (float, np.floating)):
        if np.isnan(v):
            return "missing"
        if np.isinf(v):
            return "Inf" if v > 0 else "-Inf"
        return f"{v:,.4g}" if abs(v) < 1e6 else f"{v:.3e}"
    s = str(v)
    return "missing" if s.lower() in ("nan", "none", "") else s


def explain_batch(
    bundle: IDSModelBundle,
    df: pd.DataFrame,
    probabilities: Optional[Sequence[float]] = None,
    top_k: int = 5,
) -> List[FlowExplanation]:
    if len(df) == 0:
        return []
    X = bundle.transform(df)
    model = bundle.model
    if hasattr(model, "estimators_") and hasattr(model, "classes_"):
        raw, base = _rf_contributions(model, X)
        method = "tree_path_decomposition"
    elif hasattr(model, "coef_"):
        coef = np.asarray(model.coef_, dtype=float).ravel()
        raw = X * coef
        base = float(np.asarray(model.intercept_).ravel()[0])
        method = "linear_log_odds"
    else:
        raw = None
        base = 0.0
        method = "occlusion"

    if raw is None:
        agg, canon = _occlusion_matrix(bundle, X)
    else:
        agg, canon = _aggregate_to_canonical(raw, bundle)
    probs = np.asarray(probabilities, dtype=float) if probabilities is not None else bundle.predict_attack_proba(df)
    src = df.reset_index(drop=True)
    flow_ids = src["flow_id"].astype(str).tolist() if "flow_id" in src else [f"FLOW-{i:06d}" for i in range(len(src))]
    eps = 1e-6

    out: List[FlowExplanation] = []
    for i in range(len(src)):
        order = np.argsort(-np.abs(agg[i]))[: max(1, top_k)]
        feats = []
        for j in order:
            val = float(agg[i, j])
            direction = "increases_attack_risk" if val > eps else ("supports_benign" if val < -eps else "neutral")
            name = canon[j]
            feats.append(FeatureContribution(name, round(val, 6), direction,
                                             _format_raw(src.at[i, name] if name in src else None)))
        out.append(FlowExplanation(i, flow_ids[i], float(probs[i]), round(float(base), 6), method, feats))
    return out
