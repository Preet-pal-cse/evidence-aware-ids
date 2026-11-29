"""Clean vs. degraded benchmarking, policy-aware metrics and report/plot generation."""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score

from . import get_logger
from .corruption_engine import CorruptionResult
from .evidence_checker import EvidenceAssessment, EvidenceChecker, EvidenceSummary
from .explainability import compute_global_feature_importance, explain_batch
from .model import IDSModelBundle
from .policy import ALL_TIERS, TIER_1, TIER_4, DecisionPolicyEngine, PolicyDecision

logger = get_logger("evaluate")


@dataclass
class ClassificationMetrics:
    accuracy: float
    precision: float
    recall: float
    f1: float
    fpr: float
    roc_auc: Optional[float]
    tp: int
    fp: int
    tn: int
    fn: int

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ConditionEvaluation:
    condition: str
    model_name: str
    n_flows: int
    overall_metrics: ClassificationMetrics
    evidence_summary: EvidenceSummary
    tier_counts: Dict[str, int]
    tier_percentages: Dict[str, float]
    class_wise: List[Dict[str, Any]] = field(default_factory=list)
    corruption_detection_rate: Optional[float] = None
    auto_action_blocked_on_corrupted_rate: Optional[float] = None
    false_assurance_rate: Optional[float] = None   # attacks auto-closed as benign (Tier 4)
    unsafe_escalation_rate: Optional[float] = None  # benign flows auto-escalated (Tier 1)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "condition": self.condition,
            "model_name": self.model_name,
            "n_flows": self.n_flows,
            "overall_metrics": self.overall_metrics.to_dict(),
            "evidence_summary": self.evidence_summary.to_dict(),
            "tier_counts": self.tier_counts,
            "tier_percentages": self.tier_percentages,
            "class_wise": self.class_wise,
            "corruption_detection_rate": self.corruption_detection_rate,
            "auto_action_blocked_on_corrupted_rate": self.auto_action_blocked_on_corrupted_rate,
            "false_assurance_rate": self.false_assurance_rate,
            "unsafe_escalation_rate": self.unsafe_escalation_rate,
        }


def compute_metrics(y_true: Sequence[int], y_prob: Sequence[float], threshold: float = 0.5) -> ClassificationMetrics:
    y = np.asarray(y_true).astype(int)
    p = np.asarray(y_prob, dtype=float)
    pred = (p >= threshold).astype(int)
    if len(y) == 0:
        return ClassificationMetrics(0.0, 0.0, 0.0, 0.0, 0.0, None, 0, 0, 0, 0)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    auc = round(float(roc_auc_score(y, p)), 4) if len(np.unique(y)) == 2 else None
    return ClassificationMetrics(
        accuracy=round(float(accuracy_score(y, pred)), 4),
        precision=round(float(precision_score(y, pred, zero_division=0)), 4),
        recall=round(float(recall_score(y, pred, zero_division=0)), 4),
        f1=round(float(f1_score(y, pred, zero_division=0)), 4),
        fpr=round(float(fp / (fp + tn)) if (fp + tn) else 0.0, 4),
        roc_auc=auc,
        tp=int(tp), fp=int(fp), tn=int(tn), fn=int(fn),
    )


def _class_wise(raw_df: pd.DataFrame, y: np.ndarray, probs: np.ndarray, assessments: List[EvidenceAssessment],
                decisions: List[PolicyDecision]) -> List[Dict[str, Any]]:
    if "attack_category" not in raw_df.columns:
        return []
    cats = raw_df["attack_category"].astype(str).reset_index(drop=True)
    pred = (probs >= 0.5).astype(int)
    rel = np.array([a.reliability_score for a in assessments])
    tiers = np.array([d.tier for d in decisions])
    rows = []
    for cat in sorted(cats.unique()):
        m = (cats == cat).to_numpy()
        rows.append({
            "category": cat,
            "n_flows": int(m.sum()),
            "correct_rate": round(float((pred[m] == y[m]).mean()), 4),
            "mean_attack_probability": round(float(probs[m].mean()), 4),
            "mean_reliability": round(float(rel[m].mean()), 4),
            "auto_escalated": int((tiers[m] == TIER_1).sum()),
            "auto_closed": int((tiers[m] == TIER_4).sum()),
        })
    return rows


def evaluate_condition(
    bundle: IDSModelBundle,
    raw_df: pd.DataFrame,
    y_true: Sequence[int],
    evidence_checker: EvidenceChecker,
    policy_engine: DecisionPolicyEngine,
    condition: str,
    corruption_result: Optional[CorruptionResult] = None,
    absent_schema_features: Optional[Iterable[str]] = None,
    explain_top_k: int = 5,
    compute_explanations: bool = True,
    domain_guard: Optional[Any] = None,
) -> Tuple[ConditionEvaluation, np.ndarray, List[EvidenceAssessment], List[PolicyDecision]]:
    df = raw_df.reset_index(drop=True)
    y = np.asarray(y_true).astype(int)
    if len(y) != len(df):
        raise ValueError(f"y_true length {len(y)} does not match {len(df)} flows.")

    assessments, ev_summary = evidence_checker.assess_batch(df, absent_schema_features=absent_schema_features)
    if domain_guard is not None:
        domain_guard.apply(bundle, df, assessments, evidence_checker.t.high_reliability,
                           evidence_checker.t.low_reliability)
        ev_summary = EvidenceChecker.summarize(assessments)
    probs = bundle.predict_attack_proba(df)
    explanations = explain_batch(bundle, df, probabilities=probs, top_k=explain_top_k) if compute_explanations else None
    decisions = policy_engine.decide_batch(probs, assessments, explanations=explanations)

    metrics = compute_metrics(y, probs)
    tier_counter = Counter(d.tier for d in decisions)
    n = len(decisions)
    tier_counts = {t: int(tier_counter.get(t, 0)) for t in ALL_TIERS}
    tier_pct = {t: round(100.0 * c / n, 2) if n else 0.0 for t, c in tier_counts.items()}

    tiers = np.array([d.tier for d in decisions])
    attacks, benign = y == 1, y == 0
    false_assurance = float(((tiers == TIER_4) & attacks).sum() / attacks.sum()) if attacks.any() else None
    unsafe_escalation = float(((tiers == TIER_1) & benign).sum() / benign.sum()) if benign.any() else None

    det_rate = blocked_rate = None
    if corruption_result is not None and len(corruption_result.corrupted_mask) == n and corruption_result.n_corrupted:
        mask = corruption_result.corrupted_mask
        flagged = np.array([len(a.issues) > 0 for a in assessments])
        blocked = np.array([not d.auto_action_allowed for d in decisions])
        det_rate = round(float(flagged[mask].mean()), 4)
        blocked_rate = round(float(blocked[mask].mean()), 4)

    evaluation = ConditionEvaluation(
        condition=condition,
        model_name=bundle.model_name,
        n_flows=n,
        overall_metrics=metrics,
        evidence_summary=ev_summary,
        tier_counts=tier_counts,
        tier_percentages=tier_pct,
        class_wise=_class_wise(df, y, probs, assessments, decisions),
        corruption_detection_rate=det_rate,
        auto_action_blocked_on_corrupted_rate=blocked_rate,
        false_assurance_rate=round(false_assurance, 4) if false_assurance is not None else None,
        unsafe_escalation_rate=round(unsafe_escalation, 4) if unsafe_escalation is not None else None,
    )
    return evaluation, probs, assessments, decisions


def build_benchmark_report_dict(
    clean_evals: Dict[str, ConditionEvaluation],
    degraded_evals: Dict[str, ConditionEvaluation],
    corruption_result: Optional[CorruptionResult],
    schema_name: str,
) -> Dict[str, Any]:
    models = {}
    for name in clean_evals:
        c, d = clean_evals[name], degraded_evals.get(name)
        entry: Dict[str, Any] = {"clean": c.to_dict()}
        if d is not None:
            entry["degraded"] = d.to_dict()
            entry["delta"] = {
                k: round(getattr(d.overall_metrics, k) - getattr(c.overall_metrics, k), 4)
                for k in ("accuracy", "precision", "recall", "f1", "fpr")
            }
        models[name] = entry
    return {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "schema": schema_name,
        "corruption": corruption_result.to_dict() if corruption_result is not None else None,
        "models": models,
    }


def save_benchmark_report(report: Dict[str, Any], path: Union[str, Path]) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, default=str)
    logger.info("Saved benchmark report -> %s", out)
    return out


def generate_benchmark_plots(
    clean_evals: Dict[str, ConditionEvaluation],
    degraded_evals: Dict[str, ConditionEvaluation],
    primary_probs_degraded: np.ndarray,
    primary_assessments_degraded: List[EvidenceAssessment],
    primary_decisions_degraded: List[PolicyDecision],
    primary_bundle: IDSModelBundle,
    reports_dir: Union[str, Path],
) -> List[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = Path(reports_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": 0.25})
    navy, rose = "#1e3a8a", "#b91c1c"
    tier_colors = ["#b91c1c", "#d97706", "#ca8a04", "#15803d"]
    paths: List[Path] = []

    # 1. Clean vs degraded metrics per model
    metrics = ["accuracy", "precision", "recall", "f1", "fpr"]
    fig, axes = plt.subplots(1, len(clean_evals), figsize=(6 * len(clean_evals), 4), squeeze=False)
    for ax, name in zip(axes[0], clean_evals):
        x = np.arange(len(metrics))
        c = [getattr(clean_evals[name].overall_metrics, m) for m in metrics]
        d = [getattr(degraded_evals[name].overall_metrics, m) for m in metrics]
        ax.bar(x - 0.2, c, 0.4, label="Clean", color=navy)
        ax.bar(x + 0.2, d, 0.4, label="Degraded", color=rose)
        ax.set_xticks(x, [m.upper() if m == "fpr" else m.title() for m in metrics])
        ax.set_ylim(0, 1.05)
        ax.set_title(primary_bundle.display_name if name == primary_bundle.model_name else name.replace("_", " ").title())
        ax.legend(frameon=False)
    fig.suptitle("Clean vs. degraded detection performance", fontweight="bold")
    fig.tight_layout()
    p = out_dir / "metrics_clean_vs_degraded.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    paths.append(p)

    # 2. Reliability distribution
    rel = [a.reliability_score for a in primary_assessments_degraded]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(rel, bins=20, range=(0, 1), color=navy, edgecolor="white")
    ax.set_xlabel("Evidence reliability score")
    ax.set_ylabel("Flows")
    ax.set_title("Evidence reliability distribution (degraded stream)", fontweight="bold")
    fig.tight_layout()
    p = out_dir / "reliability_distribution.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    paths.append(p)

    # 3. Policy tier mix
    counts = Counter(d.tier for d in primary_decisions_degraded)
    labels = ["Tier 1\nAuto-escalate", "Tier 2\nManual triage", "Tier 3\nMonitor & enrich", "Tier 4\nBenign close"]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.bar(labels, [counts.get(t, 0) for t in ALL_TIERS], color=tier_colors)
    ax.set_ylabel("Flows")
    ax.set_title("Decision tier distribution (degraded stream)", fontweight="bold")
    fig.tight_layout()
    p = out_dir / "policy_tier_distribution.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    paths.append(p)

    # 4. Probability vs reliability
    color_map = dict(zip(ALL_TIERS, tier_colors))
    fig, ax = plt.subplots(figsize=(7, 5))
    for t in ALL_TIERS:
        idx = [i for i, d in enumerate(primary_decisions_degraded) if d.tier == t]
        ax.scatter(np.asarray(primary_probs_degraded)[idx], np.asarray(rel)[idx], s=14, alpha=0.75,
                   color=color_map[t], label=labels[ALL_TIERS.index(t)].replace("\n", " "))
    ax.set_xlabel("Attack probability")
    ax.set_ylabel("Evidence reliability")
    ax.set_title("Decision space (degraded stream)", fontweight="bold")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    p = out_dir / "decision_space.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    paths.append(p)

    # 5. Global feature importance
    imp = compute_global_feature_importance(primary_bundle).head(12).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(imp["feature"], imp["importance"], color=navy)
    ax.set_xlabel("Relative importance")
    ax.set_title(f"Global feature importance ({primary_bundle.display_name})", fontweight="bold")
    fig.tight_layout()
    p = out_dir / "feature_importance.png"
    fig.savefig(p, dpi=150)
    plt.close(fig)
    paths.append(p)

    logger.info("Saved %d benchmark plots -> %s", len(paths), out_dir)
    return paths
