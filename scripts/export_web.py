"""Export the trained Random Forest, preprocessing, applicability guard and a replay pool to ``site/``.

The Vercel backend cannot load scikit-learn (function size limit), so it runs the *same* trained model
in plain numpy. This script converts everything it needs into portable files:

  site/model/rf_trees.npz     all 200 trees as flat arrays (children, feature, threshold, attack share)
  site/model/web_meta.json    preprocessing parameters, thresholds, guard settings, feature mappings
  site/model/guard_ref.npy    reference vectors for the applicability guard (float32)
  site/model/pool.csv.gz      stratified sample of held-out UNSW-NB15 test flows for the live replay
  site/model/settings.yaml    project configuration (evidence rules, policy, corruption profiles)
  site/src/*.py               the project modules the backend reuses (no scikit-learn dependency)

Run after ``python main.py`` has trained the models:   python scripts/export_web.py
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.config_loader import load_config  # noqa: E402
from src.domain_guard import DomainGuard  # noqa: E402
from src.model import IDSModelBundle  # noqa: E402
from src.schema_mapper import map_to_canonical  # noqa: E402

SITE = ROOT / "site"
MODEL_DIR = SITE / "model"
SRC_COPY = ["__init__.py", "config_loader.py", "schema_mapper.py", "evidence_checker.py", "policy.py",
            "corruption_engine.py"]
POOL_SIZE = 8000


def export_trees(bundle: IDSModelBundle) -> dict:
    rf = bundle.model
    attack_idx = list(rf.classes_).index(1)
    left, right, feat, thr, pat, roots = [], [], [], [], [], []
    offset = 0
    for est in rf.estimators_:
        t = est.tree_
        n = t.node_count
        leaf = t.children_left < 0
        values = t.value[:, 0, :]
        sums = values.sum(axis=1, keepdims=True)
        sums[sums == 0] = 1.0
        p = (values / sums)[:, attack_idx]
        roots.append(offset)
        # Leaves point at themselves so a vectorised walk can keep stepping safely.
        lc = np.where(leaf, np.arange(n), t.children_left) + offset
        rc = np.where(leaf, np.arange(n), t.children_right) + offset
        left.append(lc.astype(np.int32)); right.append(rc.astype(np.int32))
        feat.append(np.where(leaf, -1, t.feature).astype(np.int16))
        thr.append(np.where(leaf, 0.0, t.threshold).astype(np.float64))
        pat.append(p.astype(np.float32))
        offset += n
    arrays = dict(left=np.concatenate(left), right=np.concatenate(right), feature=np.concatenate(feat),
                  threshold=np.concatenate(thr), p_attack=np.concatenate(pat), roots=np.array(roots, dtype=np.int32))
    np.savez_compressed(MODEL_DIR / "rf_trees.npz", **arrays)
    return {"n_trees": len(roots), "n_nodes": int(offset), "max_depth": int(max(e.tree_.max_depth for e in rf.estimators_))}


def export_meta(bundle: IDSModelBundle, guard: DomainGuard, cfg, absent: list, tree_info: dict) -> None:
    pre = bundle.preprocessor
    ct = pre.transformer
    num_pipe = ct.named_transformers_["num"]
    cat_pipe = ct.named_transformers_["cat"]
    onehot = cat_pipe.named_steps["onehot"]
    th = bundle.learned_thresholds
    meta = {
        "numeric_features": list(pre.numeric_features),
        "categorical_features": list(pre.categorical_features),
        "log_transform": bool(getattr(cfg.preprocessing, "log_transform", False)),
        "num_median": [float(v) for v in num_pipe.named_steps["impute"].statistics_],
        "num_center": [float(v) for v in num_pipe.named_steps["scale"].center_],
        "num_scale": [float(v) for v in num_pipe.named_steps["scale"].scale_],
        "cat_categories": [[str(c) for c in cats] for cats in onehot.categories_],
        "cat_fill": "UNKNOWN",
        "transformed_to_canonical": pre.transformed_to_canonical(),
        "n_transformed": len(pre.get_feature_names()),
        "policy_thresholds": {"prob_high": th["prob_high"], "prob_low": th["prob_low"]},
        "learned_thresholds": th,
        "guard": {"threshold": float(guard.threshold), "k": int(guard.k), "penalty": float(guard.penalty),
                  "percentile": float(guard.percentile), "n_reference": int(guard.nn._fit_X.shape[0])},
        "absent_features": absent,
        "canonical_features": list(cfg.data.canonical_features),
        "trees": tree_info,
        "model_name": bundle.model_name,
        "training_dataset": bundle.metadata.get("training_dataset", "UNSW-NB15"),
        "n_train_samples": bundle.metadata.get("n_train_samples"),
    }
    (MODEL_DIR / "web_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")


def export_pool(cfg, absent: list) -> dict:
    raw = pd.read_csv(cfg.paths.test_data, low_memory=False)
    mapped = map_to_canonical(raw)
    df = mapped.dataframe.copy()
    df["attack_category"] = df["attack_category"].astype(str)
    rng = np.random.default_rng(42)
    idx = rng.choice(len(df), size=min(POOL_SIZE, len(df)), replace=False)
    pool = df.iloc[np.sort(idx)].reset_index(drop=True)
    pool["flow_id"] = [f"UNSW-TE-{i:06d}" for i in pool.index]
    pool = pool.drop(columns=[c for c in ("src_ip", "dst_ip") if c in pool.columns])
    pool.to_csv(MODEL_DIR / "pool.csv.gz", index=False, compression="gzip")
    return {"rows": int(len(pool)), "attack_share": float(pool["label"].mean())}


def main() -> int:
    cfg = load_config(ROOT / "config" / "settings.yaml")
    bundle = IDSModelBundle.load(cfg.paths.models_dir / "random_forest.joblib")
    guard = DomainGuard.load(cfg.paths.models_dir, "random_forest")
    if guard is None:
        raise SystemExit("Applicability guard missing; run main.py first.")
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    absent = sorted(map_to_canonical(pd.read_csv(cfg.paths.test_data, nrows=200)).absent_schema_features)
    tree_info = export_trees(bundle)
    export_meta(bundle, guard, cfg, absent, tree_info)
    np.save(MODEL_DIR / "guard_ref.npy", guard.nn._fit_X.astype(np.float32))
    pool_info = export_pool(cfg, absent)
    shutil.copy(ROOT / "config" / "settings.yaml", MODEL_DIR / "settings.yaml")

    (SITE / "src").mkdir(exist_ok=True)
    for name in SRC_COPY:
        shutil.copy(ROOT / "src" / name, SITE / "src" / name)

    sizes = {p.name: round(p.stat().st_size / 1e6, 2) for p in MODEL_DIR.iterdir()}
    print("trees:", tree_info)
    print("pool:", pool_info)
    print("files (MB):", sizes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
