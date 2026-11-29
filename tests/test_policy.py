"""Pytest & unittest suite verifying the 4-tier DecisionPolicyEngine."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config_loader import PolicyConfig
from src.evidence_checker import EvidenceAssessment, EvidenceIssue
from src.policy import (
    TIER_1,
    TIER_2,
    TIER_3,
    TIER_4,
    DecisionPolicyEngine,
)


def _make_evidence(
    reliability: float,
    has_critical: bool = False,
    row_index: int = 0,
) -> EvidenceAssessment:
    tier = "HIGH" if (reliability >= 0.80 and not has_critical) else ("MODERATE" if reliability >= 0.55 else "LOW")
    issues = []
    if has_critical:
        issues.append(
            EvidenceIssue(
                rule_id="PROTO_TCP_FLAGS_ON_NON_TCP",
                category="protocol",
                severity="critical",
                penalty=0.35,
                message="Synthetic critical protocol break.",
                affected_features=("protocol", "syn_flag_count"),
            )
        )
    return EvidenceAssessment(
        row_index=row_index,
        flow_id=f"FLOW-{row_index:06d}",
        reliability_score=reliability,
        reliability_tier=tier,
        missing_rate=0.0,
        has_critical_issue=has_critical,
        is_reliable=(reliability >= 0.80 and not has_critical),
        issues=issues,
    )


class TestDecisionPolicy(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cfg = PolicyConfig(
            prob_high=0.75,
            prob_low=0.35,
            reliability_high=0.80,
            reliability_low=0.55,
            critical_override_blocks_auto_escalate=True,
            explainability_top_k=5,
        )
        cls.engine = DecisionPolicyEngine(cls.cfg)

    def test_tier_1_auto_escalate_high_prob_high_reliability(self) -> None:
        dec = self.engine.decide_one(0.92, _make_evidence(0.95, has_critical=False))
        self.assertEqual(dec.tier, TIER_1)
        self.assertEqual(dec.tier_number, 1)
        self.assertFalse(dec.requires_analyst_review)
        self.assertTrue(dec.auto_action_allowed)
        self.assertGreaterEqual(dec.severity_score, 85.0)

    def test_tier_2_high_prob_degraded_evidence_blocks_auto_escalate(self) -> None:
        dec = self.engine.decide_one(0.92, _make_evidence(0.65, has_critical=False))
        self.assertEqual(dec.tier, TIER_2)
        self.assertEqual(dec.tier_number, 2)
        self.assertTrue(dec.requires_analyst_review)
        self.assertFalse(dec.auto_action_allowed)

    def test_tier_2_critical_override_blocks_auto_escalate_even_if_score_high(self) -> None:
        dec = self.engine.decide_one(0.90, _make_evidence(0.85, has_critical=True))
        self.assertEqual(dec.tier, TIER_2)
        self.assertFalse(dec.auto_action_allowed)
        self.assertTrue(dec.requires_analyst_review)

    def test_tier_2_ambiguous_prob_with_high_reliability(self) -> None:
        dec = self.engine.decide_one(0.55, _make_evidence(0.90, has_critical=False))
        self.assertEqual(dec.tier, TIER_2)
        self.assertTrue(dec.requires_analyst_review)

    def test_tier_3_ambiguous_prob_with_degraded_evidence(self) -> None:
        dec = self.engine.decide_one(0.55, _make_evidence(0.60, has_critical=False))
        self.assertEqual(dec.tier, TIER_3)
        self.assertEqual(dec.tier_number, 3)
        self.assertTrue(dec.requires_analyst_review)
        self.assertFalse(dec.auto_action_allowed)

    def test_tier_3_low_prob_unreliable_evidence_cannot_auto_dismiss(self) -> None:
        dec = self.engine.decide_one(0.10, _make_evidence(0.35, has_critical=True))
        self.assertEqual(dec.tier, TIER_3)
        self.assertTrue(dec.requires_analyst_review)
        self.assertFalse(dec.auto_action_allowed)

    def test_tier_4_low_prob_acceptable_reliability_auto_closes(self) -> None:
        dec = self.engine.decide_one(0.12, _make_evidence(0.85, has_critical=False))
        self.assertEqual(dec.tier, TIER_4)
        self.assertEqual(dec.tier_number, 4)
        self.assertFalse(dec.requires_analyst_review)
        self.assertTrue(dec.auto_action_allowed)
        self.assertLess(dec.severity_score, 20.0)

    def test_severity_monotonic_tier_ordering(self) -> None:
        d1 = self.engine.decide_one(0.90, _make_evidence(0.95))
        d2 = self.engine.decide_one(0.90, _make_evidence(0.50))
        d3 = self.engine.decide_one(0.50, _make_evidence(0.50))
        d4 = self.engine.decide_one(0.10, _make_evidence(0.90))
        self.assertGreater(d1.severity_score, d2.severity_score)
        self.assertGreater(d2.severity_score, d3.severity_score)
        self.assertGreater(d3.severity_score, d4.severity_score)

    def test_invalid_inputs_raise_value_error(self) -> None:
        ev_ok = _make_evidence(0.9)
        with self.assertRaises(ValueError):
            self.engine.decide_one(1.2, ev_ok)
        with self.assertRaises(ValueError):
            self.engine.decide_one(-0.1, ev_ok)
        with self.assertRaises(ValueError):
            self.engine.decide_one(math.nan, ev_ok)

    def test_batch_length_mismatch_raises(self) -> None:
        with self.assertRaises(ValueError):
            self.engine.decide_batch([0.2, 0.8], [_make_evidence(0.9)])


if __name__ == "__main__":
    unittest.main()
