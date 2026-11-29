"""Tests for learned policy thresholds, model-agnostic explanations and the alert sink."""

from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.alerting import AlertSink
from src.config_loader import load_config
from src.explainability import compute_global_feature_importance, explain_batch
from src.model import learn_policy_thresholds, policy_config_for, train_models
from src.policy import TIER_1, TIER_2, TIER_4
from src.preprocess import FlowPreprocessor
from src.schema_mapper import generate_synthetic_flows, map_to_canonical


class TestLearnedThresholds(unittest.TestCase):
    def test_budgets_are_respected_on_the_fitting_data(self) -> None:
        rng = np.random.default_rng(0)
        y = np.r_[np.zeros(5000, int), np.ones(5000, int)]
        p = np.r_[rng.beta(2, 8, 5000), rng.beta(8, 2, 5000)]
        th = learn_policy_thresholds(p, y, max_benign_escalation=0.01, max_attack_close=0.02)
        self.assertLessEqual(((p >= th["prob_high"]) & (y == 0)).sum() / 5000, 0.01)
        self.assertLessEqual(((p < th["prob_low"]) & (y == 1)).sum() / 5000, 0.02)
        self.assertLess(th["prob_low"], th["prob_high"])

    def test_tighter_budget_moves_thresholds_outward(self) -> None:
        rng = np.random.default_rng(1)
        y = np.r_[np.zeros(4000, int), np.ones(4000, int)]
        p = np.r_[rng.beta(2, 6, 4000), rng.beta(6, 2, 4000)]
        loose = learn_policy_thresholds(p, y, 0.05, 0.05)
        tight = learn_policy_thresholds(p, y, 0.005, 0.005)
        self.assertGreaterEqual(tight["prob_high"], loose["prob_high"])
        self.assertLessEqual(tight["prob_low"], loose["prob_low"])

    def test_requires_both_classes(self) -> None:
        with self.assertRaises(ValueError):
            learn_policy_thresholds(np.array([0.1, 0.2]), np.array([0, 0]), 0.01, 0.01)


class TestTrainedModels(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = load_config(PROJECT_ROOT / "config" / "settings.yaml")
        df = map_to_canonical(generate_synthetic_flows(900, random_seed=11)).dataframe
        cls.df = df
        cls.bundles = train_models(df, df["label"].astype(int).to_numpy(),
                                   FlowPreprocessor(cls.cfg.data, cls.cfg.preprocessing), cls.cfg.models, 11,
                                   policy_config=cls.cfg.policy)

    def test_all_configured_models_train_with_learned_thresholds(self) -> None:
        self.assertEqual(list(self.bundles), list(self.cfg.models.train))
        for b in self.bundles.values():
            self.assertIsNotNone(b.learned_thresholds, b.model_name)
            pc = policy_config_for(b, self.cfg.policy)
            self.assertEqual(pc.prob_high, b.learned_thresholds["prob_high"])

    def test_excluded_features_are_not_used_by_models(self) -> None:
        for b in self.bundles.values():
            for f in self.cfg.data.model_excluded_features:
                self.assertNotIn(f, b.preprocessor.numeric_features)

    def test_every_model_produces_explanations_and_importance(self) -> None:
        for b in self.bundles.values():
            exps = explain_batch(b, self.df.head(5), top_k=3)
            self.assertEqual(len(exps), 5)
            self.assertNotEqual(exps[0].method, "unsupported")
            imp = compute_global_feature_importance(b)
            self.assertAlmostEqual(float(imp["importance"].sum()), 1.0, places=5)


class TestAlertSink(unittest.TestCase):
    def test_session_csv_and_alert_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            sink = AlertSink(Path(tmp) / "live", Path(tmp) / "alerts.jsonl", min_tier=1, source="test")
            recs = [
                {"ts": 1_700_000_000.0, "flow_id": "F1", "tier": TIER_1, "severity": 97, "attack_prob": 0.98},
                {"ts": 1_700_000_001.0, "flow_id": "F2", "tier": TIER_2, "severity": 70, "attack_prob": 0.80},
                {"ts": 1_700_000_002.0, "flow_id": "F3", "tier": TIER_4, "severity": 5, "attack_prob": 0.02},
            ]
            sink.write(recs)
            sink.write(recs[:1])
            sink.close()
            with sink.session_csv.open(encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual([r["flow_id"] for r in rows], ["F1", "F2", "F3", "F1"])
            events = [json.loads(line) for line in (Path(tmp) / "alerts.jsonl").read_text().splitlines()]
            self.assertEqual([e["flow_id"] for e in events], ["F1", "F1"])
            self.assertEqual(sink.alerts_written, 2)


if __name__ == "__main__":
    unittest.main()
