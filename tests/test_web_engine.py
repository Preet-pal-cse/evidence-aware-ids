"""Parity tests: the numpy web engine (site/api/_lib/engine.py) must reproduce the trained scikit-learn model.

Skipped unless the models are trained (``python main.py``) and exported (``python scripts/export_web.py``).
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config_loader import load_config

CFG = load_config(PROJECT_ROOT / "config" / "settings.yaml")
READY = ((CFG.paths.models_dir / "random_forest.joblib").exists()
         and (CFG.paths.models_dir / "random_forest_domain_guard.joblib").exists()
         and (PROJECT_ROOT / "site" / "model" / "rf_trees.npz").exists()
         and CFG.paths.has_official_split)


@unittest.skipUnless(READY, "requires trained models and `python scripts/export_web.py`")
class TestWebEngineParity(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        from src.domain_guard import DomainGuard
        from src.explainability import _aggregate_to_canonical, _rf_contributions
        from src.model import IDSModelBundle
        from src.schema_mapper import map_to_canonical

        sys.path.insert(0, str(PROJECT_ROOT / "site" / "api" / "_lib"))
        import engine  # noqa: E402

        cls.eng = engine.get_engine()
        cls.bundle = IDSModelBundle.load(CFG.paths.models_dir / "random_forest.joblib")
        cls.guard = DomainGuard.load(CFG.paths.models_dir, "random_forest")
        raw = pd.read_csv(CFG.paths.test_data, low_memory=False).sample(600, random_state=3)
        cls.df = map_to_canonical(raw).dataframe.reset_index(drop=True)
        cls.X_sk = cls.bundle.transform(cls.df)
        cls.X_web = cls.eng.transform(cls.df)
        cls._contrib = (_rf_contributions, _aggregate_to_canonical)

    def test_preprocessing_is_identical(self) -> None:
        self.assertEqual(self.X_sk.shape, self.X_web.shape)
        self.assertLess(float(np.abs(self.X_sk - self.X_web).max()), 1e-9)

    def test_probabilities_match_and_no_decision_flips(self) -> None:
        p_sk = self.bundle.predict_attack_proba(self.df)
        p_web = self.eng.predict_proba(self.X_web)
        self.assertLess(float(np.abs(p_sk - p_web).max()), 1e-6)
        self.assertEqual(int(((p_sk >= 0.5) != (p_web >= 0.5)).sum()), 0)

    def test_explanations_match(self) -> None:
        rf_contrib, aggregate = self._contrib
        c_sk, _ = rf_contrib(self.bundle.model, self.X_sk[:60])
        agg_sk, canon_sk = aggregate(c_sk, self.bundle)
        order = [canon_sk.index(c) for c in self.eng.canon_used]
        agg_web = self.eng.contributions(self.X_web[:60])
        self.assertLess(float(np.abs(agg_sk[:, order] - agg_web).max()), 1e-6)

    def test_guard_agrees_on_out_of_domain_decisions(self) -> None:
        d_sk = self.guard.distances(self.bundle, self.df)
        d_web = self.eng.guard_distances(self.X_web)
        self.assertLess(float(np.abs(d_sk - d_web).max()), 5e-3)
        flips = int(((d_sk > self.guard.threshold) != (d_web > self.guard.threshold)).sum())
        self.assertLessEqual(flips, 1)  # float32 reference vectors can flip one borderline flow

    def test_scoring_pipeline_returns_complete_records(self) -> None:
        recs = self.eng.score(self.df.head(20))
        self.assertEqual(len(recs), 20)
        for r in recs:
            self.assertIn(r["tier"], (1, 2, 3, 4))
            self.assertTrue(0.0 <= r["p"] <= 1.0 and 0.0 <= r["r"] <= 1.0)
            self.assertEqual(set(r["raw"]), set(self.eng.canon))

    def test_injected_faults_are_flagged_by_the_evidence_checker(self) -> None:
        df, injected = self.eng.corrupt(self.df.head(300), "severe", seed=5)
        recs = self.eng.score(df, injected=injected)
        faulty = [r for r in recs if r["fault"]]
        self.assertGreater(len(faulty), 50)
        self.assertGreaterEqual(sum(1 for r in faulty if r["issues"]) / len(faulty), 0.98)


if __name__ == "__main__":
    unittest.main()
