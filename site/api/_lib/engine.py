"""Web inference engine: the trained Random Forest, preprocessing and applicability guard in plain numpy.

Runs the *same* model that the Streamlit console uses (exported by ``scripts/export_web.py``) without
scikit-learn, and reuses the project's own EvidenceChecker, DecisionPolicyEngine and CorruptionEngine.
"""

from __future__ import annotations

import dataclasses
import json
import math
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[2]          # .../site
MODEL_DIR = BASE / "model"
if str(BASE) not in sys.path:
    sys.path.insert(0, str(BASE))

from src.config_loader import load_config  # noqa: E402
from src.corruption_engine import CorruptionEngine  # noqa: E402
from src.evidence_checker import RULE_DESCRIPTIONS, EvidenceAssessment, EvidenceChecker, EvidenceIssue  # noqa: E402
from src.policy import ALL_TIERS, DecisionPolicyEngine, PolicyDecision  # noqa: E402
from src.schema_mapper import map_to_canonical  # noqa: E402

TIER_NUMBER = {t: i + 1 for i, t in enumerate(ALL_TIERS)}
OOD_RULE = "MODEL_OUT_OF_DOMAIN"
OOD_DESC = ("The flow lies outside the traffic distribution the model was trained on "
            "(model applicability guard).")

_LOCK = threading.Lock()
_ENGINE: Optional["Engine"] = None


def get_engine() -> "Engine":
    global _ENGINE
    if _ENGINE is None:
        with _LOCK:
            if _ENGINE is None:
                _ENGINE = Engine()
    return _ENGINE


def clean(v: Any) -> Any:
    """JSON-safe scalar: NaN -> None, +/-Inf -> 'Inf'/'-Inf', numpy types -> Python."""
    if v is None:
        return None
    if isinstance(v, (np.floating, float)):
        f = float(v)
        if math.isnan(f):
            return None
        if math.isinf(f):
            return "Inf" if f > 0 else "-Inf"
        return round(f, 6)
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    return v


class Engine:
    def __init__(self) -> None:
        self.meta: Dict[str, Any] = json.loads((MODEL_DIR / "web_meta.json").read_text(encoding="utf-8"))
        arrays = np.load(MODEL_DIR / "rf_trees.npz")
        self.left = arrays["left"]
        self.right = arrays["right"]
        self.feature = arrays["feature"].astype(np.int64)
        self.threshold = arrays["threshold"]
        self.p_attack = arrays["p_attack"].astype(np.float64)
        self.roots = arrays["roots"].astype(np.int64)
        self.max_depth = int(self.meta["trees"]["max_depth"])
        self.guard_ref = np.load(MODEL_DIR / "guard_ref.npy")
        self.guard_ref_sq = (self.guard_ref.astype(np.float64) ** 2).sum(axis=1).astype(np.float32)

        self.cfg = load_config(MODEL_DIR / "settings.yaml")
        th = self.meta["policy_thresholds"]
        self.policy_cfg = dataclasses.replace(self.cfg.policy, prob_high=float(th["prob_high"]),
                                              prob_low=float(th["prob_low"]))
        self.checker = EvidenceChecker(self.cfg.evidence_checker)
        self.policy = DecisionPolicyEngine(self.policy_cfg)
        self.absent: List[str] = list(self.meta["absent_features"])
        self.canon: List[str] = list(self.meta["canonical_features"])
        self.pool: pd.DataFrame = pd.read_csv(MODEL_DIR / "pool.csv.gz", low_memory=False)
        self.pool_attack_idx = np.flatnonzero(self.pool["label"].to_numpy() == 1)
        self.pool_benign_idx = np.flatnonzero(self.pool["label"].to_numpy() == 0)

        # Column -> canonical feature mapping for aggregating contributions.
        mapping = self.meta["transformed_to_canonical"]
        self.canon_used = list(dict.fromkeys(mapping))
        pos = {c: i for i, c in enumerate(self.canon_used)}
        self.col_group = np.array([pos[c] for c in mapping], dtype=np.int64)

    # ------------------------------------------------------------------ preprocessing
    def transform(self, df: pd.DataFrame) -> np.ndarray:
        m = self.meta
        n = len(df)
        src = df.reset_index(drop=True)
        cols: List[np.ndarray] = []
        for j, f in enumerate(m["numeric_features"]):
            v = pd.to_numeric(src[f], errors="coerce").astype(float).to_numpy() if f in src else np.full(n, np.nan)
            v = np.where(np.isinf(v), np.nan, v)
            if m["log_transform"]:
                v = np.sign(v) * np.log1p(np.abs(v))
            v = np.where(np.isnan(v), m["num_median"][j], v)
            cols.append((v - m["num_center"][j]) / m["num_scale"][j])
        for f, cats in zip(m["categorical_features"], m["cat_categories"]):
            if f in src:
                vals = [m["cat_fill"] if (x is None or (isinstance(x, float) and math.isnan(x)) or pd.isna(x)) else str(x)
                        for x in src[f].tolist()]
            else:
                vals = [m["cat_fill"]] * n
            arr = np.array(vals, dtype=object)
            for c in cats:
                cols.append((arr == c).astype(np.float64))
        return np.column_stack(cols) if cols else np.zeros((n, 0))

    # ------------------------------------------------------------------ forest
    def _walk(self, X: np.ndarray, track: bool = False) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        Xf = X.astype(np.float32).astype(np.float64)        # sklearn casts inputs to float32
        n = len(Xf)
        idx = np.repeat(self.roots[:, None], n, axis=1)
        rows = np.broadcast_to(np.arange(n)[None, :], idx.shape)
        contrib = np.zeros((n, X.shape[1])) if track else None
        for _ in range(self.max_depth + 1):
            f = self.feature[idx]
            internal = f >= 0
            if not internal.any():
                break
            x = Xf[rows, np.where(internal, f, 0)]
            nxt = np.where(x <= self.threshold[idx], self.left[idx], self.right[idx])
            if track:
                delta = self.p_attack[nxt] - self.p_attack[idx]
                np.add.at(contrib, (rows[internal], f[internal]), delta[internal])
            idx = np.where(internal, nxt, idx)
        return idx, contrib

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if len(X) == 0:
            return np.zeros(0)
        idx, _ = self._walk(X)
        return np.clip(self.p_attack[idx].mean(axis=0), 0.0, 1.0)

    def contributions(self, X: np.ndarray) -> np.ndarray:
        """Tree-path decomposition aggregated to canonical features: shape (n, len(canon_used))."""
        _, contrib = self._walk(X, track=True)
        contrib = contrib / len(self.roots)
        agg = np.zeros((X.shape[0], len(self.canon_used)))
        for j, g in enumerate(self.col_group):
            agg[:, g] += contrib[:, j]
        return agg

    # ------------------------------------------------------------------ applicability guard
    def guard_distances(self, X: np.ndarray, chunk: int = 256) -> np.ndarray:
        g = self.meta["guard"]
        k = int(g["k"])
        out = np.empty(len(X))
        X32 = X.astype(np.float32)
        for a in range(0, len(X32), chunk):
            xb = X32[a:a + chunk]
            d2 = (xb ** 2).sum(axis=1, keepdims=True) + self.guard_ref_sq[None, :] - 2.0 * (xb @ self.guard_ref.T)
            d2 = np.maximum(d2, 0.0)
            part = np.partition(d2, k - 1, axis=1)[:, :k]
            out[a:a + chunk] = np.sqrt(part).mean(axis=1)
        return out

    def apply_guard(self, assessments: Sequence[EvidenceAssessment], dist: np.ndarray) -> np.ndarray:
        g = self.meta["guard"]
        thr, pen = float(g["threshold"]), float(g["penalty"])
        low = self.cfg.evidence_checker.thresholds.low_reliability
        mask = dist > thr
        for i in np.flatnonzero(mask):
            a = assessments[i]
            ratio = dist[i] / thr if thr > 0 else float("inf")
            a.issues.append(EvidenceIssue(
                OOD_RULE, "model", "critical", pen,
                f"Flow is {ratio:.1f}x further from the training data than the in-domain p{g['percentile']:g} "
                "limit; the model has not seen traffic like this.", ()))
            a.reliability_score = round(float(np.clip(a.reliability_score - pen, 0.0, 1.0)), 6)
            a.has_critical_issue = True
            a.is_reliable = False
            a.reliability_tier = "MODERATE" if a.reliability_score >= low else "LOW"
        return mask

    # ------------------------------------------------------------------ pipeline
    def score(self, df: pd.DataFrame, absent: Optional[List[str]] = None, use_guard: bool = True,
              explain: bool = False, injected: Optional[List[List[str]]] = None,
              top_k: int = 5) -> List[Dict[str, Any]]:
        df = df.reset_index(drop=True)
        absent = self.absent if absent is None else absent
        assessments, _ = self.checker.assess_batch(df, absent_schema_features=absent)
        X = self.transform(df)
        ood = np.zeros(len(df), dtype=bool)
        if use_guard and len(df):
            ood = self.apply_guard(assessments, self.guard_distances(X))
        probs = self.predict_proba(X)
        contrib_rows = None
        explanations = None
        if explain and len(df):
            contrib_rows = self.contributions(X)
            explanations = [_Expl(self._top(contrib_rows[i], df.iloc[i], top_k)) for i in range(len(df))]
        decisions = self.policy.decide_batch(probs, assessments, explanations=explanations)
        return [self._record(i, df, decisions[i], assessments[i], bool(ood[i]),
                             injected[i] if injected else [],
                             self._top(contrib_rows[i], df.iloc[i], 8) if contrib_rows is not None else None)
                for i in range(len(df))]

    def _top(self, row: np.ndarray, raw: pd.Series, k: int) -> List[Dict[str, Any]]:
        order = np.argsort(-np.abs(row))[:k]
        out = []
        for j in order:
            val = float(row[j])
            name = self.canon_used[j]
            direction = "up" if val > 1e-6 else ("down" if val < -1e-6 else "flat")
            out.append({"feature": name, "contribution": round(val, 6), "direction": direction,
                        "value": clean(raw.get(name))})
        return out

    def _record(self, i: int, df: pd.DataFrame, dec: PolicyDecision, ev: EvidenceAssessment, ood: bool,
                injected: List[str], contributions: Optional[List[Dict[str, Any]]]) -> Dict[str, Any]:
        row = df.iloc[i]
        label = row.get("label")
        truth = None
        if label is not None and not pd.isna(label):
            truth = "Attack" if int(label) == 1 else "Benign"
        rec = {
            "id": str(row.get("flow_id", f"FLOW-{i:06d}")),
            "tier": TIER_NUMBER[dec.tier],
            "p": round(float(dec.attack_probability), 4),
            "r": round(float(dec.reliability_score), 4),
            "sev": round(float(dec.severity_score), 1),
            "crit": bool(ev.has_critical_issue),
            "ood": ood,
            "auto": bool(dec.auto_action_allowed),
            "truth": truth,
            "cat": None if "attack_category" not in df or pd.isna(row.get("attack_category")) else str(row.get("attack_category")),
            "fault": ", ".join(injected),
            "issues": [{"id": x.rule_id, "family": x.category, "sev": x.severity, "pen": x.penalty, "msg": x.message}
                       for x in ev.issues],
            "action": dec.recommended_action,
            "why": dec.rationale,
            "raw": {f: clean(row.get(f)) for f in self.canon},
        }
        if contributions is not None:
            rec["contrib"] = contributions
        return rec

    # ------------------------------------------------------------------ data helpers
    def sample_pool(self, n: int, rng: np.random.Generator, burst: bool = False) -> pd.DataFrame:
        n = max(0, int(n))
        if burst and len(self.pool_attack_idx):
            k = int(round(n * 0.8))
            idx = np.concatenate([rng.choice(self.pool_attack_idx, size=k, replace=True),
                                  rng.integers(0, len(self.pool), size=n - k)])
        else:
            idx = rng.integers(0, len(self.pool), size=n)
        return self.pool.iloc[idx].reset_index(drop=True)

    def corrupt(self, df: pd.DataFrame, profile: Optional[str], seed: int) -> Tuple[pd.DataFrame, List[List[str]]]:
        if not profile or profile == "off" or profile not in self.cfg.corruption.profiles or len(df) == 0:
            return df, [[] for _ in range(len(df))]
        res = CorruptionEngine(self.cfg.corruption, random_seed=seed).corrupt(
            df, profile_name=profile, absent_features=self.absent)
        return res.degraded_df, res.corruption_types

    def summarize(self, records: List[Dict[str, Any]]) -> Dict[str, Any]:
        n = len(records)
        tiers = {1: 0, 2: 0, 3: 0, 4: 0}
        rules: Dict[str, int] = {}
        for r in records:
            tiers[r["tier"]] += 1
            for x in r["issues"]:
                rules[x["id"]] = rules.get(x["id"], 0) + 1
        gt = [r for r in records if r["truth"]]
        agree = (sum(1 for r in gt if (r["p"] >= 0.5) == (r["truth"] == "Attack")) / len(gt)) if gt else None
        faulty = [r for r in records if r["fault"]]
        return {
            "n": n, "tiers": tiers,
            "mean_reliability": round(sum(r["r"] for r in records) / n, 4) if n else None,
            "flows_with_issues": sum(1 for r in records if r["issues"]),
            "critical_rate": round(sum(1 for r in records if r["crit"]) / n, 4) if n else None,
            "out_of_domain": sum(1 for r in records if r["ood"]),
            "agreement": None if agree is None else round(agree, 4),
            "faulty": len(faulty),
            "faulty_flagged": sum(1 for r in faulty if r["issues"]),
            "faulty_withheld": sum(1 for r in faulty if not r["auto"]),
            "rule_counts": dict(sorted(rules.items(), key=lambda kv: -kv[1])),
        }

    def describe(self) -> Dict[str, Any]:
        m = self.meta
        rules = {k: v for k, v in RULE_DESCRIPTIONS.items()}
        rules[OOD_RULE] = OOD_DESC
        pc = self.policy_cfg
        return {
            "model": {"name": "Random Forest", "trees": m["trees"]["n_trees"], "training_dataset": m["training_dataset"],
                      "n_train": m["n_train_samples"], "features": m["numeric_features"] + m["categorical_features"]},
            "policy": {"prob_high": pc.prob_high, "prob_low": pc.prob_low, "reliability_high": pc.reliability_high,
                       "reliability_low": pc.reliability_low, "learned": m["learned_thresholds"]},
            "guard": m["guard"],
            "profiles": {k: dataclasses.asdict(v) for k, v in self.cfg.corruption.profiles.items()},
            "rules": rules,
            "pool": {"rows": int(len(self.pool)), "attack_share": round(float(self.pool["label"].mean()), 4),
                     "categories": self.pool["attack_category"].value_counts().to_dict()},
            "absent": self.absent,
        }


class _Expl:
    """Minimal explanation object accepted by DecisionPolicyEngine (needs .top_features with .feature/.direction)."""

    class _F:
        def __init__(self, d: Dict[str, Any]) -> None:
            self.feature = d["feature"]
            self.direction = "increases_attack_risk" if d["direction"] == "up" else (
                "supports_benign" if d["direction"] == "down" else "neutral")

    def __init__(self, top: List[Dict[str, Any]]) -> None:
        self.top_features = [self._F(d) for d in top]


def frame_from_upload(text: str, max_rows: int) -> Tuple[pd.DataFrame, str, List[str], bool]:
    """Parse an uploaded CSV into canonical form. Returns (df, schema, absent_features, truncated)."""
    import io

    raw = pd.read_csv(io.StringIO(text), low_memory=False)
    truncated = len(raw) > max_rows
    raw = raw.head(max_rows)
    mapped = map_to_canonical(raw)
    return mapped.dataframe.reset_index(drop=True), mapped.detected_schema, list(mapped.absent_schema_features), truncated
