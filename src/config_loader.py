"""Typed YAML configuration loader and validator."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class ProjectConfig:
    name: str = "Evidence-Aware Network Security IDS"
    version: str = "1.0.0"
    random_seed: int = 42
    log_level: str = "INFO"


@dataclass(frozen=True)
class PathsConfig:
    sample_data: Path
    raw_dir: Path
    models_dir: Path
    reports_dir: Path
    audit_csv: Path
    audit_json: Path
    eval_report_json: Path
    train_data: Optional[Path] = None
    test_data: Optional[Path] = None

    @property
    def has_official_split(self) -> bool:
        return bool(self.train_data and self.test_data and self.train_data.exists() and self.test_data.exists())


@dataclass(frozen=True)
class DataConfig:
    numeric_features: Tuple[str, ...]
    categorical_features: Tuple[str, ...]
    target_column: str = "label"
    category_column: str = "attack_category"
    metadata_columns: Tuple[str, ...] = ("flow_id", "src_ip", "dst_ip")
    sample_size: int = 2500
    test_size: float = 0.25
    stratify: bool = True
    model_excluded_features: Tuple[str, ...] = ()

    @property
    def canonical_features(self) -> List[str]:
        return list(self.numeric_features) + list(self.categorical_features)


@dataclass(frozen=True)
class PreprocessingConfig:
    numeric_imputation: str = "median"
    categorical_imputation: str = "constant"
    categorical_fill_value: str = "UNKNOWN"
    scaler: str = "robust"
    log_transform: bool = False


@dataclass(frozen=True)
class ModelsConfig:
    primary_model: str = "random_forest"
    random_forest: Dict[str, Any] = field(default_factory=dict)
    logistic_regression: Dict[str, Any] = field(default_factory=dict)
    hist_gradient_boosting: Dict[str, Any] = field(default_factory=dict)
    train: Tuple[str, ...] = ("random_forest", "logistic_regression")

    def params_for(self, name: str) -> Dict[str, Any]:
        return dict(getattr(self, name, {}) or {})


@dataclass(frozen=True)
class EvidenceThresholds:
    high_reliability: float = 0.80
    low_reliability: float = 0.55
    missing_warn_rate: float = 0.10
    missing_critical_rate: float = 0.30
    max_duration_sec: float = 86400.0
    max_bytes_per_sec: float = 12.5e9
    max_packets_per_sec: float = 2.0e7
    min_ip_packet_bytes: float = 20.0
    max_ip_packet_bytes: float = 65535.0
    rate_ratio_tolerance: float = 5.0
    mean_pkt_rel_tolerance: float = 0.50
    mean_pkt_abs_tolerance: float = 32.0


@dataclass(frozen=True)
class EvidencePenalties:
    missing_critical_feature: float = 0.15
    missing_optional_feature: float = 0.05
    non_finite_value: float = 0.15
    high_missing_rate: float = 0.25
    out_of_range_minor: float = 0.15
    out_of_range_critical: float = 0.30
    physics_violation: float = 0.25
    protocol_break: float = 0.35
    unknown_protocol: float = 0.15


@dataclass(frozen=True)
class EvidenceCheckerConfig:
    thresholds: EvidenceThresholds = field(default_factory=EvidenceThresholds)
    critical_features: Tuple[str, ...] = (
        "duration", "src_bytes", "dst_bytes", "src_packets", "dst_packets", "protocol",
    )
    penalties: EvidencePenalties = field(default_factory=EvidencePenalties)
    numeric_features: Tuple[str, ...] = ()
    categorical_features: Tuple[str, ...] = ()


@dataclass(frozen=True)
class PolicyConfig:
    prob_high: float = 0.75
    prob_low: float = 0.35
    reliability_high: float = 0.80
    reliability_low: float = 0.55
    critical_override_blocks_auto_escalate: bool = True
    explainability_top_k: int = 5
    learn_thresholds: bool = False
    max_benign_auto_escalation: float = 0.01
    max_attack_auto_close: float = 0.01

    def __post_init__(self) -> None:
        if not 0.0 <= self.prob_low < self.prob_high <= 1.0:
            raise ValueError("Policy requires 0 <= prob_low < prob_high <= 1.")
        if not 0.0 <= self.reliability_low < self.reliability_high <= 1.0:
            raise ValueError("Policy requires 0 <= reliability_low < reliability_high <= 1.")


@dataclass(frozen=True)
class CorruptionProfile:
    row_corruption_rate: float
    missingness_rate: float
    out_of_range_rate: float
    protocol_break_rate: float
    physics_violation_rate: float

    def __post_init__(self) -> None:
        for name in (
            "row_corruption_rate", "missingness_rate", "out_of_range_rate",
            "protocol_break_rate", "physics_violation_rate",
        ):
            val = getattr(self, name)
            if not 0.0 <= float(val) <= 1.0:
                raise ValueError(f"Corruption rate '{name}' must be in [0, 1], got {val}.")


@dataclass(frozen=True)
class CorruptionConfig:
    default_profile: str
    profiles: Dict[str, CorruptionProfile]


@dataclass(frozen=True)
class AlertsConfig:
    log_dir: Path = Path("reports/live")
    alerts_jsonl: Path = Path("reports/alerts.jsonl")
    webhook_url: str = ""
    min_tier: int = 1


@dataclass(frozen=True)
class AppConfig:
    project: ProjectConfig
    paths: PathsConfig
    data: DataConfig
    preprocessing: PreprocessingConfig
    models: ModelsConfig
    evidence_checker: EvidenceCheckerConfig
    policy: PolicyConfig
    corruption: CorruptionConfig
    alerts: AlertsConfig = field(default_factory=AlertsConfig)
    source_path: Optional[Path] = None


def _resolve(base: Path, value: str) -> Path:
    p = Path(value)
    return p if p.is_absolute() else (base / p)


def _filter_kwargs(cls: type, raw: Dict[str, Any]) -> Dict[str, Any]:
    allowed = set(getattr(cls, "__dataclass_fields__", {}).keys())
    return {k: v for k, v in (raw or {}).items() if k in allowed}


def load_config(path: Union[str, Path, None] = None) -> AppConfig:
    """Load the YAML configuration, resolving relative paths against the project root."""
    cfg_path = Path(path) if path is not None else PROJECT_ROOT / "config" / "settings.yaml"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as fh:
        raw: Dict[str, Any] = yaml.safe_load(fh) or {}

    base = cfg_path.resolve().parent.parent  # config/settings.yaml -> project root

    project = ProjectConfig(**_filter_kwargs(ProjectConfig, raw.get("project", {})))

    p = raw.get("paths", {})
    paths = PathsConfig(
        sample_data=_resolve(base, p.get("sample_data", "data/sample/sample_network_flows.csv")),
        raw_dir=_resolve(base, p.get("raw_dir", "data/raw")),
        models_dir=_resolve(base, p.get("models_dir", "models")),
        reports_dir=_resolve(base, p.get("reports_dir", "reports")),
        audit_csv=_resolve(base, p.get("audit_csv", "reports/audit_log.csv")),
        audit_json=_resolve(base, p.get("audit_json", "reports/audit_log.json")),
        eval_report_json=_resolve(base, p.get("eval_report_json", "reports/evaluation_report.json")),
        train_data=_resolve(base, p["train_data"]) if p.get("train_data") else None,
        test_data=_resolve(base, p["test_data"]) if p.get("test_data") else None,
    )

    d = raw.get("data", {})
    if not d.get("numeric_features") or not d.get("categorical_features"):
        raise ValueError("Config 'data' must define numeric_features and categorical_features.")
    data = DataConfig(
        numeric_features=tuple(d["numeric_features"]),
        categorical_features=tuple(d["categorical_features"]),
        target_column=d.get("target_column", "label"),
        category_column=d.get("category_column", "attack_category"),
        metadata_columns=tuple(d.get("metadata_columns", ("flow_id", "src_ip", "dst_ip"))),
        sample_size=int(d.get("sample_size", 2500)),
        test_size=float(d.get("test_size", 0.25)),
        stratify=bool(d.get("stratify", True)),
        model_excluded_features=tuple(d.get("model_excluded_features", ()) or ()),
    )
    if not 0.0 < data.test_size < 1.0:
        raise ValueError("data.test_size must be in (0, 1).")

    preprocessing = PreprocessingConfig(**_filter_kwargs(PreprocessingConfig, raw.get("preprocessing", {})))
    if preprocessing.scaler not in ("robust", "standard"):
        raise ValueError("preprocessing.scaler must be 'robust' or 'standard'.")

    m = raw.get("models", {})
    models = ModelsConfig(
        primary_model=m.get("primary_model", "random_forest"),
        random_forest=dict(m.get("random_forest", {}) or {}),
        logistic_regression=dict(m.get("logistic_regression", {}) or {}),
        hist_gradient_boosting=dict(m.get("hist_gradient_boosting", {}) or {}),
        train=tuple(m.get("train", ("random_forest", "logistic_regression"))),
    )
    if models.primary_model not in models.train:
        raise ValueError("models.primary_model must be listed in models.train.")

    e = raw.get("evidence_checker", {})
    evidence = EvidenceCheckerConfig(
        thresholds=EvidenceThresholds(**_filter_kwargs(EvidenceThresholds, e.get("thresholds", {}))),
        critical_features=tuple(e.get("critical_features", EvidenceCheckerConfig().critical_features)),
        penalties=EvidencePenalties(**_filter_kwargs(EvidencePenalties, e.get("penalties", {}))),
        numeric_features=data.numeric_features,
        categorical_features=data.categorical_features,
    )

    policy = PolicyConfig(**_filter_kwargs(PolicyConfig, raw.get("policy", {})))

    c = raw.get("corruption", {})
    profiles = {
        name: CorruptionProfile(**_filter_kwargs(CorruptionProfile, vals))
        for name, vals in (c.get("profiles", {}) or {}).items()
    }
    if not profiles:
        raise ValueError("Config 'corruption.profiles' must define at least one profile.")
    default_profile = c.get("default_profile", next(iter(profiles)))
    if default_profile not in profiles:
        raise ValueError(f"Default corruption profile '{default_profile}' is not defined.")
    corruption = CorruptionConfig(default_profile=default_profile, profiles=profiles)

    return AppConfig(
        project=project,
        paths=paths,
        data=data,
        preprocessing=preprocessing,
        models=models,
        evidence_checker=evidence,
        policy=policy,
        corruption=corruption,
        alerts=AlertsConfig(
            log_dir=_resolve(base, (raw.get("alerts") or {}).get("log_dir", "reports/live")),
            alerts_jsonl=_resolve(base, (raw.get("alerts") or {}).get("alerts_jsonl", "reports/alerts.jsonl")),
            webhook_url=str((raw.get("alerts") or {}).get("webhook_url", "") or ""),
            min_tier=int((raw.get("alerts") or {}).get("min_tier", 1)),
        ),
        source_path=cfg_path.resolve(),
    )
