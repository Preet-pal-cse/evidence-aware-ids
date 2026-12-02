"""Four-tier SOC decision matrix combining attack probability with evidence reliability."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from .config_loader import PolicyConfig
from .evidence_checker import EvidenceAssessment

TIER_1 = "TIER_1_AUTO_ESCALATE"
TIER_2 = "TIER_2_MANUAL_TRIAGE"
TIER_3 = "TIER_3_MONITOR_ENRICH"
TIER_4 = "TIER_4_BENIGN_CLOSE"
ALL_TIERS = (TIER_1, TIER_2, TIER_3, TIER_4)

TIER_NUMBERS = {TIER_1: 1, TIER_2: 2, TIER_3: 3, TIER_4: 4}
TIER_NAMES = {
    TIER_1: "Auto-escalate",
    TIER_2: "Manual triage",
    TIER_3: "Monitor & enrich",
    TIER_4: "Benign close",
}
RECOMMENDED_ACTIONS = {
    TIER_1: "Escalate to incident response and initiate containment",
    TIER_2: "Priority analyst triage and telemetry verification",
    TIER_3: "Add to watchlist and enrich with secondary log sources",
    TIER_4: "Close as trusted benign",
}
# Severity bands per tier guarantee monotonic ordering T1 > T2 > T3 > T4.
_SEVERITY_BANDS = {TIER_1: (85.0, 100.0), TIER_2: (60.0, 84.9), TIER_3: (25.0, 59.9), TIER_4: (0.0, 19.9)}


@dataclass
class PolicyDecision:
    row_index: int
    flow_id: str
    tier: str
    tier_number: int
    tier_name: str
    attack_probability: float
    reliability_score: float
    reliability_tier: str
    has_critical_issue: bool
    severity_score: float
    requires_analyst_review: bool
    auto_action_allowed: bool
    recommended_action: str
    rationale: str
    issue_codes: List[str] = field(default_factory=list)
    top_features: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class DecisionPolicyEngine:
    def __init__(self, config: PolicyConfig) -> None:
        self.cfg = config

    def _classify(self, p: float, ev: EvidenceAssessment) -> str:
        c = self.cfg
        r = ev.reliability_score
        critical_blocks = ev.has_critical_issue and c.critical_override_blocks_auto_escalate
        trusted = r >= c.reliability_high and not critical_blocks
        acceptable = r >= c.reliability_low and not ev.has_critical_issue

        if p >= c.prob_high:
            return TIER_1 if trusted else TIER_2
        if p >= c.prob_low:
            return TIER_2 if (r >= c.reliability_high and not ev.has_critical_issue) else TIER_3
        return TIER_4 if acceptable else TIER_3

    def _severity(self, tier: str, p: float, r: float) -> float:
        lo, hi = _SEVERITY_BANDS[tier]
        c = self.cfg
        if tier == TIER_1:
            pos = 0.7 * (p - c.prob_high) / max(1e-9, 1 - c.prob_high) + 0.3 * r
        elif tier == TIER_2:
            pos = 0.8 * p + 0.2 * (1 - r)
        elif tier == TIER_3:
            pos = 0.7 * (p / max(1e-9, c.prob_high)) + 0.3 * (1 - r)
        else:
            pos = p / max(1e-9, c.prob_low)
        pos = min(max(pos, 0.0), 1.0)
        return round(lo + (hi - lo) * pos, 2)

    def _rationale(self, tier: str, p: float, ev: EvidenceAssessment, drivers: List[str]) -> str:
        c = self.cfg
        crit = [i.rule_id for i in ev.issues if i.severity == "critical"]
        rel = f"evidence reliability {ev.reliability_score:.0%} ({ev.reliability_tier.lower()})"
        drv = f" Key drivers: {', '.join(drivers)}." if drivers else ""
        if tier == TIER_1:
            return f"Attack probability {p:.0%} with {rel}; telemetry is trustworthy.{drv}"
        if tier == TIER_2:
            if p >= c.prob_high:
                why = f"critical evidence issue(s) {', '.join(crit)}" if crit else "degraded telemetry"
                return f"Attack probability {p:.0%} but {why} blocks automated escalation; {rel}.{drv}"
            return f"Ambiguous attack probability {p:.0%} on trustworthy telemetry ({rel}).{drv}"
        if tier == TIER_3:
            if p >= c.prob_low:
                return f"Ambiguous attack probability {p:.0%} on degraded telemetry ({rel}).{drv}"
            why = f" due to {', '.join(crit)}" if crit else ""
            return f"Low attack probability {p:.0%}, but {rel}{why} prevents safe auto-dismissal."
        return f"Low attack probability {p:.0%} with {rel}; safe to close."

    def decide_one(
        self,
        attack_probability: float,
        evidence: EvidenceAssessment,
        explanation: Optional[Any] = None,
    ) -> PolicyDecision:
        try:
            p = float(attack_probability)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"attack_probability must be numeric, got {attack_probability!r}") from exc
        if math.isnan(p) or not 0.0 <= p <= 1.0:
            raise ValueError(f"attack_probability must be within [0, 1], got {attack_probability!r}")
        r = float(evidence.reliability_score)
        if math.isnan(r) or not 0.0 <= r <= 1.0:
            raise ValueError(f"reliability_score must be within [0, 1], got {r!r}")

        tier = self._classify(p, evidence)
        drivers: List[str] = []
        if explanation is not None and getattr(explanation, "top_features", None):
            drivers = [f.feature for f in explanation.top_features if f.direction == "increases_attack_risk"][:3]

        return PolicyDecision(
            row_index=evidence.row_index,
            flow_id=evidence.flow_id,
            tier=tier,
            tier_number=TIER_NUMBERS[tier],
            tier_name=TIER_NAMES[tier],
            attack_probability=p,
            reliability_score=r,
            reliability_tier=evidence.reliability_tier,
            has_critical_issue=evidence.has_critical_issue,
            severity_score=self._severity(tier, p, r),
            requires_analyst_review=tier in (TIER_2, TIER_3),
            auto_action_allowed=tier in (TIER_1, TIER_4),
            recommended_action=RECOMMENDED_ACTIONS[tier],
            rationale=self._rationale(tier, p, evidence, drivers),
            issue_codes=evidence.issue_codes,
            top_features=drivers,
        )

    def decide_batch(
        self,
        probabilities: Sequence[float],
        assessments: Sequence[EvidenceAssessment],
        explanations: Optional[Sequence[Any]] = None,
    ) -> List[PolicyDecision]:
        probs = list(probabilities)
        if len(probs) != len(assessments):
            raise ValueError(f"Length mismatch: {len(probs)} probabilities vs {len(assessments)} assessments.")
        if explanations is not None and len(explanations) != len(probs):
            raise ValueError(f"Length mismatch: {len(explanations)} explanations vs {len(probs)} probabilities.")
        return [
            self.decide_one(p, ev, explanations[i] if explanations is not None else None)
            for i, (p, ev) in enumerate(zip(probs, assessments))
        ]
