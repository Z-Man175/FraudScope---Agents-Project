"""Write rule, eligibility gate and ranking score (brief p.1, sections 02 and 04).

Eligibility is checked FIRST; scoring only orders cases that already passed. A high score
can never override the gate.

Provisional score (weights are tuned on validation data only):
    0.45 relevance + 0.20 importance + 0.15 recency + 0.20 verification quality
Each component is normalized to [0, 1].
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Iterable

from src.memory.schemas import CaseEpisode, Outcome


# ---------------------------------------------------------------------------
# Policy configuration
# ---------------------------------------------------------------------------

@dataclass
class MemoryPolicy:
    approved_sources: set[str] = field(
        default_factory=lambda: {"ground_truth_oracle", "external_confirmation", "analyst_confirmation"}
    )
    authorized_verifiers: set[str] = field(default_factory=lambda: {"confirmation_oracle", "ground_truth_oracle"})
    authorized_readers: set[str] = field(default_factory=lambda: {"investigation_agent", "evaluation_harness", "analyst"})
    # Held-out pattern(s): excluded at retrieval during their test, and (optionally) never written
    excluded_patterns: set[str] = field(default_factory=set)
    excluded_txn_ids: set[str] = field(default_factory=set)
    exclude_on_write: bool = True
    # source reliability used by the quality component
    source_reliability: dict[str, float] = field(
        default_factory=lambda: {
            "ground_truth_oracle": 1.0,
            "external_confirmation": 0.95,
            "analyst_confirmation": 0.9,
        }
    )


@dataclass
class ScoringWeights:
    relevance: float = 0.45
    importance: float = 0.20
    recency: float = 0.15
    quality: float = 0.20
    semantic_share: float = 0.6  # inside relevance: semantic vs explicit links
    recency_half_life_steps: float = 24 * 7  # one simulated week
    top_n: int = 5
    # A case is only "similar" if its relevance reaches this floor. Without it, top-N always
    # returns something, and unrelated confirmed false alarms get shown to the reviewer as
    # "similar". Tune on validation data only.
    min_relevance: float = 0.30  # keeps 2-hop links (1/3); drops weak text-only matches

    def normalized(self) -> "ScoringWeights":
        s = self.relevance + self.importance + self.recency + self.quality
        return ScoringWeights(
            self.relevance / s, self.importance / s, self.recency / s, self.quality / s,
            self.semantic_share, self.recency_half_life_steps, self.top_n, self.min_relevance,
        )


# ---------------------------------------------------------------------------
# Write rule
# ---------------------------------------------------------------------------

def write_rule_violations(ep: CaseEpisode, policy: MemoryPolicy) -> list[str]:
    """Reasons a case may NOT enter reusable memory. Empty list = allowed."""
    problems: list[str] = []
    if not isinstance(ep.final_outcome, Outcome):
        problems.append("no confirmed outcome (fraud/legitimate); reviewer verdict and LLM confidence do not confirm")
    if ep.confirmation_source not in policy.approved_sources:
        problems.append(f"confirmation source '{ep.confirmation_source}' is not approved")
    if ep.verifier not in policy.authorized_verifiers:
        problems.append(f"verifier '{ep.verifier}' is not authorized")
    if ep.confirmation_step < ep.event_step:
        problems.append("confirmation cannot precede the event")
    if policy.exclude_on_write:
        held = set(ep.pattern_types) & policy.excluded_patterns
        if held:
            problems.append(f"held-out pattern(s) {sorted(held)} excluded from memory")
        if set(ep.transaction_ids) & policy.excluded_txn_ids:
            problems.append("transaction belongs to the held-out set")
    return problems


# ---------------------------------------------------------------------------
# Eligibility gate (read time)
# ---------------------------------------------------------------------------

@dataclass
class RetrievalContext:
    cutoff_step: int  # investigation time: only information available strictly before this
    requester: str = "investigation_agent"
    query_accounts: list[str] = field(default_factory=list)
    query_pattern_types: list[str] = field(default_factory=list)
    query_txn_id: str | None = None
    query_type: str | None = None
    query_amount: float | None = None


def eligibility_failures(row: Any, ctx: RetrievalContext, policy: MemoryPolicy, integrity_ok: bool | None) -> list[str]:
    """`row` is a MemoryCase. `integrity_ok` None = chain unavailable (never trusted)."""
    fails: list[str] = []
    if ctx.requester not in policy.authorized_readers:
        fails.append("requester not authorized")
    if row.outcome not in {o.value for o in Outcome}:
        fails.append("outcome not confirmed")
    if row.confirmation_source not in policy.approved_sources:
        fails.append("confirmation source not approved")
    if row.verifier not in policy.authorized_verifiers:
        fails.append("verifier not authorized")
    if row.status != "eligible" or not row.is_latest:
        fails.append(f"not the current eligible version (status={row.status})")
    if integrity_ok is None:
        fails.append("integrity unverifiable (chain unavailable) -> pending")
    elif integrity_ok is False:
        fails.append("integrity check failed -> quarantined")
    if not (row.event_step < ctx.cutoff_step and row.confirmation_step < ctx.cutoff_step):
        fails.append("not available before the investigation cutoff")
    patterns = {p for p in (row.pattern_types or "").split(",") if p}
    if patterns & policy.excluded_patterns:
        fails.append("held-out pattern")
    if row.primary_txn_id in policy.excluded_txn_ids:
        fails.append("held-out transaction")
    if ctx.query_txn_id and row.primary_txn_id == ctx.query_txn_id:
        fails.append("same transaction as the query")
    return fails


# ---------------------------------------------------------------------------
# Scoring components
# ---------------------------------------------------------------------------

def importance_score(ep: CaseEpisode) -> float:
    """Evidence impact / severity, in [0, 1]."""
    amount_part = min(math.log10(max(ep.amount, 1.0)) / 7.0, 1.0)  # 10M -> 1.0
    evidence_part = min((len(ep.evidence_for) + len(ep.evidence_against)) / 6.0, 1.0)
    outcome_part = 1.0 if ep.final_outcome == Outcome.FRAUD else 0.6  # confirmed false alarms still matter
    links_part = min(len(ep.links) / 4.0, 1.0)
    return round(0.4 * amount_part + 0.25 * evidence_part + 0.2 * outcome_part + 0.15 * links_part, 6)


def quality_score(ep: CaseEpisode, policy: MemoryPolicy) -> float:
    """Source reliability + evidence completeness, with recorded confidence as supporting input."""
    reliability = policy.source_reliability.get(str(ep.confirmation_source), 0.5)
    checks = [bool(ep.evidence_for), bool(ep.evidence_against), bool(ep.inspections), bool(ep.decisions), bool(ep.links)]
    completeness = sum(checks) / len(checks)
    conf = float(ep.confidence) if ep.confidence is not None else 0.5
    # confidence is supporting only: how decisive the recorded suspicion was
    conf_support = abs(conf - 0.5) * 2
    return round(0.5 * reliability + 0.35 * completeness + 0.15 * conf_support, 6)


def recency_score(event_step: int, cutoff_step: int, half_life: float) -> float:
    age = max(cutoff_step - event_step, 0)
    return round(math.exp(-math.log(2) * age / half_life), 6)


def link_score(hops: int | None) -> float:
    """1.0 for a direct shared account, decaying with path length; 0 if unconnected."""
    if hops is None:
        return 0.0
    return round(1.0 / (1.0 + hops), 6)


def pattern_overlap(a: Iterable[str], b: Iterable[str]) -> float:
    sa, sb = {x for x in a if x}, {x for x in b if x}
    if not sa and not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def behaviour_similarity(ctx: "RetrievalContext", row: Any, q_patterns: Iterable[str]) -> float:
    """Structured similarity of the query transaction to a stored case, in [0, 1]:
    0.4 same transaction type + 0.3 amount on a similar scale + 0.3 pattern overlap."""
    q_type = getattr(ctx, "query_type", None)
    r_type = (row.payload or {}).get("txn_type") if hasattr(row, "payload") else None
    type_part = 1.0 if q_type and r_type and q_type == r_type else 0.0
    q_amt = getattr(ctx, "query_amount", None)
    amt_part = 0.0
    if q_amt and row.amount:
        amt_part = math.exp(-abs(math.log10(max(q_amt, 1.0)) - math.log10(max(row.amount, 1.0))))
    qp = {p for p in q_patterns if p}
    rp = {p for p in (row.pattern_types or "").split(",") if p}
    pat_part = pattern_overlap(qp, rp) if (qp or rp) else 0.5  # both unflagged: neutral
    return round(0.4 * type_part + 0.3 * amt_part + 0.3 * pat_part, 6)
