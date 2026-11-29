"""CLI entry point for end-to-end training, evidence evaluation, and benchmarking."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd

# Ensure package imports work regardless of working directory
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import get_logger, setup_logging
from src.audit_logger import AuditLogger
from src.config_loader import AppConfig, load_config
from src.corruption_engine import CorruptionEngine
from src.domain_guard import DomainGuard
from src.evaluate import (
    ConditionEvaluation,
    build_benchmark_report_dict,
    evaluate_condition,
    generate_benchmark_plots,
    save_benchmark_report,
)
from src.evidence_checker import EvidenceChecker
from src.model import IDSModelBundle, policy_config_for, train_models
from src.policy import DecisionPolicyEngine
from src.preprocess import DatasetSplit, FlowPreprocessor, split_dataset
from src.schema_mapper import generate_synthetic_flows, map_to_canonical


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evidence-Aware Network Security: End-to-End Training & Evaluation Pipeline"
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(PROJECT_ROOT / "config" / "settings.yaml"),
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--data",
        type=str,
        default=None,
        help="Training CSV (UNSW-NB15, CICIDS2017, or canonical). Defaults to config paths.train_data, "
             "falling back to the synthetic sample.",
    )
    parser.add_argument(
        "--test-data",
        type=str,
        default=None,
        help="Held-out evaluation CSV. If omitted, a stratified split of the training data is used "
             "(or config paths.test_data when training on the configured dataset).",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Ignore configured datasets and use the synthetic sample.",
    )
    parser.add_argument(
        "--corruption-profile",
        type=str,
        default=None,
        choices=["mild", "moderate", "severe"],
        help="Synthetic corruption profile for degraded stream benchmarking.",
    )
    parser.add_argument(
        "--regenerate-sample",
        action="store_true",
        help="Force regeneration of synthetic sample dataset.",
    )
    parser.add_argument(
        "--skip-plots",
        action="store_true",
        help="Skip generating PNG plots in reports/.",
    )
    parser.add_argument(
        "--log-level",
        type=str,
        default=None,
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Override logging verbosity.",
    )
    return parser.parse_args(argv)


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Input dataset not found: {path}")
    return pd.read_csv(path, low_memory=False)


def resolve_datasets(cfg: AppConfig, args: argparse.Namespace) -> tuple[pd.DataFrame, Optional[pd.DataFrame], str]:
    """Return (train_or_full_df, optional_test_df, description)."""
    if args.data is not None:
        test = _read_csv(Path(args.test_data)) if args.test_data else None
        return _read_csv(Path(args.data)), test, Path(args.data).name
    if not args.synthetic and cfg.paths.has_official_split:
        test_path = Path(args.test_data) if args.test_data else cfg.paths.test_data
        return (_read_csv(cfg.paths.train_data), _read_csv(test_path),
                f"{cfg.paths.train_data.name} / {test_path.name}")
    return load_or_generate_dataset(cfg, None, args.regenerate_sample), None, "synthetic sample"


def load_or_generate_dataset(
    cfg: AppConfig,
    data_path: Optional[str],
    regenerate_sample: bool,
) -> pd.DataFrame:
    if data_path is not None:
        return _read_csv(Path(data_path))

    sample_path = cfg.paths.sample_data
    if regenerate_sample or not sample_path.exists():
        return generate_synthetic_flows(
            n_samples=cfg.data.sample_size,
            random_seed=cfg.project.random_seed,
            save_path=sample_path,
        )
    return pd.read_csv(sample_path)


def run_pipeline(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    logger = setup_logging(
        level=args.log_level or cfg.project.log_level,
        log_file=cfg.paths.reports_dir / "pipeline.log",
    )
    app_logger = get_logger("main")
    app_logger.info("Starting %s v%s", cfg.project.name, cfg.project.version)

    # 1. Load & canonicalize dataset
    raw_df, raw_test_df, data_desc = resolve_datasets(cfg, args)
    app_logger.info("Dataset: %s", data_desc)
    mapped = map_to_canonical(raw_df)
    app_logger.info(
        "Canonicalized %d rows (detected schema='%s', absent schema features=%s).",
        mapped.row_count,
        mapped.detected_schema,
        mapped.absent_schema_features,
    )

    if cfg.data.target_column not in mapped.dataframe.columns:
        raise ValueError(
            f"Target column '{cfg.data.target_column}' is required for training/evaluation."
        )

    # 2. Leakage-aware split BEFORE fitting any preprocessor
    if raw_test_df is not None:
        mapped_test = map_to_canonical(raw_test_df)
        if cfg.data.target_column not in mapped_test.dataframe.columns:
            raise ValueError("The test dataset must contain the target column.")
        tr = mapped.dataframe[mapped.dataframe[cfg.data.target_column].notna()].reset_index(drop=True)
        te = mapped_test.dataframe[mapped_test.dataframe[cfg.data.target_column].notna()].reset_index(drop=True)
        split = DatasetSplit(tr, te, tr[cfg.data.target_column].astype(int).to_numpy(),
                             te[cfg.data.target_column].astype(int).to_numpy())
        mapped.absent_schema_features = sorted(set(mapped.absent_schema_features)
                                               | set(mapped_test.absent_schema_features))
        app_logger.info("Using provided partitions: %d train / %d test rows.", len(tr), len(te))
    else:
        split = split_dataset(
            mapped.dataframe,
            data_config=cfg.data,
            random_seed=cfg.project.random_seed,
        )

    # 3. Train the configured models (thresholds learned out-of-fold when enabled)
    preprocessor = FlowPreprocessor(cfg.data, cfg.preprocessing)
    bundles: Dict[str, IDSModelBundle] = train_models(
        train_df=split.train_df,
        y_train=split.y_train,
        preprocessor=preprocessor,
        models_config=cfg.models,
        random_seed=cfg.project.random_seed,
        policy_config=cfg.policy,
    )
    guards: Dict[str, DomainGuard] = {}
    for bundle in bundles.values():
        bundle.metadata["training_dataset"] = data_desc
        bundle.metadata["schema"] = mapped.detected_schema
        bundle.metadata["n_test_samples"] = int(len(split.y_test))
        bundle.save(cfg.paths.models_dir)
        guard = DomainGuard.fit(bundle, split.train_df, random_seed=cfg.project.random_seed)
        guard.save(cfg.paths.models_dir)
        guards[bundle.model_name] = guard
        app_logger.info("Domain guard for %s: %.1f%% of held-out test flows are in-domain.", bundle.model_name,
                        100 * guard.in_domain_rate(guard.distances(bundle, split.test_df.head(5000))))

    # 4. Initialize Evidence Checker, Policy Engine, Corruption Engine
    evidence_checker = EvidenceChecker(cfg.evidence_checker)
    corruption_engine = CorruptionEngine(cfg.corruption, random_seed=cfg.project.random_seed)
    profile_name, _ = corruption_engine.get_profile(args.corruption_profile)

    # 5. Evaluate Clean vs. Degraded Test Streams
    degraded_result = corruption_engine.corrupt(split.test_df, profile_name=profile_name,
                                                absent_features=mapped.absent_schema_features)

    clean_evals: Dict[str, ConditionEvaluation] = {}
    degraded_evals: Dict[str, ConditionEvaluation] = {}
    primary_name = cfg.models.primary_model if cfg.models.primary_model in bundles else "random_forest"

    primary_probs_deg = None
    primary_ev_deg = None
    primary_dec_deg = None

    for name, bundle in bundles.items():
        policy_engine = DecisionPolicyEngine(policy_config_for(bundle, cfg.policy))
        c_eval, _, _, _ = evaluate_condition(
            bundle=bundle,
            raw_df=split.test_df,
            y_true=split.y_test,
            evidence_checker=evidence_checker,
            policy_engine=policy_engine,
            condition="clean",
            absent_schema_features=mapped.absent_schema_features,
            explain_top_k=cfg.policy.explainability_top_k,
            compute_explanations=(name == primary_name),
            domain_guard=guards.get(name),
        )
        d_eval, d_probs, d_ev, d_dec = evaluate_condition(
            bundle=bundle,
            raw_df=degraded_result.degraded_df,
            y_true=split.y_test,
            evidence_checker=evidence_checker,
            policy_engine=policy_engine,
            condition=f"degraded:{profile_name}",
            corruption_result=degraded_result,
            absent_schema_features=mapped.absent_schema_features,
            explain_top_k=cfg.policy.explainability_top_k,
            compute_explanations=(name == primary_name),
            domain_guard=guards.get(name),
        )
        clean_evals[name] = c_eval
        degraded_evals[name] = d_eval

        if name == primary_name:
            primary_probs_deg = d_probs
            primary_ev_deg = d_ev
            primary_dec_deg = d_dec

    # 6. Persist evaluation report, plots, and audit log
    report_dict = build_benchmark_report_dict(
        clean_evals=clean_evals,
        degraded_evals=degraded_evals,
        corruption_result=degraded_result,
        schema_name=mapped.detected_schema,
    )
    save_benchmark_report(report_dict, cfg.paths.eval_report_json)

    if not args.skip_plots and primary_probs_deg is not None and primary_ev_deg is not None and primary_dec_deg is not None:
        generate_benchmark_plots(
            clean_evals=clean_evals,
            degraded_evals=degraded_evals,
            primary_probs_degraded=primary_probs_deg,
            primary_assessments_degraded=primary_ev_deg,
            primary_decisions_degraded=primary_dec_deg,
            primary_bundle=bundles[primary_name],
            reports_dir=cfg.paths.reports_dir,
        )

    if primary_dec_deg is not None:
        audit_logger = AuditLogger(cfg.paths.audit_csv, cfg.paths.audit_json)
        # Log top-100 highest severity flows from degraded evaluation for SOC audit trail
        sorted_decs = sorted(primary_dec_deg, key=lambda d: d.severity_score, reverse=True)[:100]
        records = audit_logger.build_records(
            sorted_decs,
            model_name=primary_name,
            stream_condition=f"degraded:{profile_name}",
        )
        audit_logger.export(records, append=False)

    # 7. Console Summary
    print("\n" + "=" * 78)
    print(f" EVIDENCE-AWARE IDS BENCHMARK SUMMARY (schema={mapped.detected_schema}, profile={profile_name})")
    print("=" * 78)
    for m_name in bundles:
        c = clean_evals[m_name]
        d = degraded_evals[m_name]
        print(
            f"\n[{m_name.upper()}]\n"
            f"  Clean   -> F1={c.overall_metrics.f1:.4f} | FPR={c.overall_metrics.fpr:.4f} | "
            f"ROC-AUC={c.overall_metrics.roc_auc} | MeanRel={c.evidence_summary.mean_reliability:.3f}\n"
            f"  Degraded-> F1={d.overall_metrics.f1:.4f} | FPR={d.overall_metrics.fpr:.4f} | "
            f"ROC-AUC={d.overall_metrics.roc_auc} | MeanRel={d.evidence_summary.mean_reliability:.3f}\n"
            f"  Corruption Caught by EvidenceChecker: {d.corruption_detection_rate:.1%} | "
            f"Auto-Action Blocked on Corrupted Flows: {d.auto_action_blocked_on_corrupted_rate:.1%}"
        )
        th = bundles[m_name].learned_thresholds
        if th:
            print(f"  Learned thresholds: prob_high={th['prob_high']} prob_low={th['prob_low']}")
        print(f"  Clean policy safety -> benign auto-escalated={c.unsafe_escalation_rate:.2%} | "
              f"attacks auto-closed={c.false_assurance_rate:.2%}")
        print("  Degraded Policy Tier Mix:", d.tier_percentages)
        if c.class_wise and m_name == primary_name:
            print("  Per-category (clean): " + ", ".join(
                f"{r['category']}={r['correct_rate']:.1%}" for r in c.class_wise))
    print("=" * 78 + "\n")
    logger.info("Pipeline completed successfully.")
    return 0


def main() -> None:
    args = parse_args()
    raise SystemExit(run_pipeline(args))


if __name__ == "__main__":
    main()
