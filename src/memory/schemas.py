"""Versioned case episode: what one verified-memory record contains.

Follows the implementation brief (section 01 "What one episode contains"):
case and transaction IDs; linked accounts; sender-recipient links, shared entities and
chain paths; event / investigation / confirmation timestamps; pattern summary; evidence
for and against; inspections performed; decisions and reasons; key actions with actors
and times; confirmation source, verifier, confidence, evidence references, schema/model
versions and the prior-version link.

Rule (section 02): suspicion, reviewer verdict and final outcome are SEPARATE fields.
Only `final_outcome` (fraud / legitimate, from an authorized source) makes a case
eligible for reusable memory. LLM confidence and reviewer approval never confirm a case.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Any, Mapping

SCHEMA_VERSION = "fraudscope.case_episode.v1"

# PaySim `step` = 1 simulated hour. Map steps to fixed UTC timestamps so serialization
# and recency are stable across machines. The epoch is arbitrary but fixed.
SIM_EPOCH = datetime(2026, 1, 1, tzinfo=timezone.utc)


def step_to_utc(step: int | float | None) -> str | None:
    if step is None:
        return None
    return (SIM_EPOCH + timedelta(hours=float(step))).strftime("%Y-%m-%dT%H:%M:%SZ")


class Outcome(str, Enum):
    FRAUD = "fraud"
    LEGITIMATE = "legitimate"

    @classmethod
    def from_label(cls, value: Any) -> "Outcome | None":
        if value is None:
            return None
        if isinstance(value, Outcome):
            return value
        text = str(value).strip().lower()
        if text in {"1", "fraud", "true"}:
            return cls.FRAUD
        if text in {"0", "legitimate", "legit", "false", "false_positive"}:
            return cls.LEGITIMATE
        return None


@dataclass
class CaseEpisode:
    # identity and versioning
    case_id: str
    version: int
    transaction_ids: list[str]
    primary_txn_id: str
    prior_version: int | None = None
    correction_reason: str | None = None
    schema_version: str = SCHEMA_VERSION

    # connections
    accounts: list[dict[str, str]] = field(default_factory=list)  # {account_id, role}
    links: list[dict[str, Any]] = field(default_factory=list)  # {src, dst, txn_id, step, amount}
    shared_entities: list[str] = field(default_factory=list)
    chain_paths: list[list[str]] = field(default_factory=list)

    # time (steps are the source of truth; UTC strings derived from them)
    event_step: int = 0
    investigation_step: int = 0
    confirmation_step: int = 0
    event_time: str | None = None
    investigation_time: str | None = None
    confirmation_time: str | None = None

    # content
    amount: float = 0.0
    txn_type: str = ""
    pattern_types: list[str] = field(default_factory=list)
    pattern_summary: str = ""
    claim: str = ""
    evidence_for: list[str] = field(default_factory=list)
    evidence_against: list[str] = field(default_factory=list)
    evidence_refs: list[dict[str, str]] = field(default_factory=list)  # {ref, sha256}
    inspections: list[str] = field(default_factory=list)
    decisions: list[dict[str, Any]] = field(default_factory=list)  # {actor, decision, reason, round, time}
    actions: list[dict[str, Any]] = field(default_factory=list)  # {actor, action, time}

    # kept apart on purpose
    prior_suspicion: dict[str, Any] = field(default_factory=dict)  # dated observation, never proof
    reviewer_verdict: str | None = None
    final_outcome: Outcome | None = None

    # confirmation
    confirmation_source: str | None = None
    verifier: str | None = None
    confidence: float | None = None  # recorded investigator confidence (supporting input only)

    # provenance
    model_version: str | None = None
    prompt_version: str | None = None

    def __post_init__(self) -> None:
        self.event_time = self.event_time or step_to_utc(self.event_step)
        self.investigation_time = self.investigation_time or step_to_utc(self.investigation_step)
        self.confirmation_time = self.confirmation_time or step_to_utc(self.confirmation_step)
        if isinstance(self.final_outcome, str):
            self.final_outcome = Outcome.from_label(self.final_outcome)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["final_outcome"] = self.final_outcome.value if self.final_outcome else None
        return d

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "CaseEpisode":
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        kwargs = {k: v for k, v in data.items() if k in known}
        return cls(**kwargs)

    def summary_text(self) -> str:
        """Concise, evidence-grounded text that gets embedded for semantic search.

        Deliberately excludes the final outcome so similarity is about the behaviour,
        not the label.
        """
        parts = [
            f"{self.txn_type} of {self.amount:,.2f}",
            f"patterns: {', '.join(self.pattern_types) or 'none'}",
        ]
        if self.pattern_summary:
            parts.append(self.pattern_summary)
        if self.evidence_for:
            parts.append("for: " + "; ".join(self.evidence_for[:4]))
        if self.evidence_against:
            parts.append("against: " + "; ".join(self.evidence_against[:4]))
        return ". ".join(parts)


def validate_episode(ep: CaseEpisode) -> list[str]:
    """Schema validation run before anything is hashed or stored."""
    errors: list[str] = []
    if not ep.case_id or not isinstance(ep.case_id, str):
        errors.append("case_id must be a non-empty string")
    if not isinstance(ep.version, int) or ep.version < 1:
        errors.append("version must be an int >= 1")
    if ep.version == 1 and ep.prior_version not in (None, 0):
        errors.append("version 1 cannot have a prior_version")
    if ep.version > 1:
        if ep.prior_version != ep.version - 1:
            errors.append("prior_version must equal version - 1")
        if not ep.correction_reason:
            errors.append("a correction (version > 1) needs a correction_reason")
    if not ep.transaction_ids or not all(isinstance(t, str) and t for t in ep.transaction_ids):
        errors.append("transaction_ids must be a non-empty list of strings")
    if ep.primary_txn_id not in ep.transaction_ids:
        errors.append("primary_txn_id must be one of transaction_ids")
    if ep.final_outcome is not None and not isinstance(ep.final_outcome, Outcome):
        errors.append("final_outcome must be fraud or legitimate")
    if ep.confidence is not None and not (0.0 <= float(ep.confidence) <= 1.0):
        errors.append("confidence must be in [0, 1]")
    if ep.schema_version != SCHEMA_VERSION:
        errors.append(f"unsupported schema_version {ep.schema_version}")
    for ref in ep.evidence_refs:
        if not isinstance(ref, Mapping) or "ref" not in ref or "sha256" not in ref:
            errors.append("evidence_refs entries need 'ref' and 'sha256'")
            break
    return errors


# ---------------------------------------------------------------------------
# Building an episode from Rina's pipeline record
# ---------------------------------------------------------------------------

def _chain_paths_from_linked(origin: str, linked: Mapping[str, Any] | None) -> list[list[str]]:
    if not isinstance(linked, Mapping):
        return []
    hops = linked.get("outgoing_hops")
    if not isinstance(hops, Mapping):
        return []
    path = [origin]
    for key in sorted(hops):
        accts = hops.get(key) or []
        if not accts:
            break
        path.append(str(accts[0]))
    return [path] if len(path) > 1 else []


def episode_from_pipeline_record(
    record: Mapping[str, Any],
    candidate: Mapping[str, Any] | None = None,
    confirmation_step: int | None = None,
) -> CaseEpisode:
    """Convert one `run_pipeline` record into a version-1 CaseEpisode.

    `record` is what `src/orchestrator/pipeline.py` passes to `memory_writer`.
    `candidate` (optional) is the ranked candidate row; it supplies amount and type.
    """
    case = dict(record.get("case") or {})
    accounts = case.get("account_ids") or {}
    orig = str(accounts.get("nameOrig", ""))
    dest = str(accounts.get("nameDest", ""))
    step = int(record.get("step", 0))
    txn_id = str(record.get("txn_id"))
    scores = case.get("detector_scores") or {}
    tools = case.get("tool_summaries") or {}
    cand = dict(candidate or {})

    pattern_types = [p for p in str(scores.get("pattern_types") or cand.get("pattern_types") or "").replace(";", ",").split(",") if p.strip()]
    pattern_types = sorted({p.strip() for p in pattern_types})

    amount = float(cand.get("amount", 0.0) or 0.0)
    txn_type = str(cand.get("type", "") or "")

    linked = tools.get("linked_accounts") if isinstance(tools, Mapping) else None
    chain_paths = _chain_paths_from_linked(orig, linked)
    linked_accts: list[str] = sorted({a for p in chain_paths for a in p[1:]} - {dest})

    recip = tools.get("recipient_history") if isinstance(tools, Mapping) else None
    shared: list[str] = []
    if isinstance(recip, Mapping) and int(recip.get("unique_senders", 0) or 0) >= 2:
        shared.append(dest)  # recipient shared by several senders

    acct_rows = [{"account_id": orig, "role": "originator"}, {"account_id": dest, "role": "recipient"}]
    acct_rows += [{"account_id": a, "role": "linked"} for a in linked_accts]

    links = [{"src": orig, "dst": dest, "txn_id": txn_id, "step": step, "amount": round(amount, 2)}]
    for path in chain_paths:
        for a, b in zip(path, path[1:]):
            if (a, b) != (orig, dest):
                links.append({"src": a, "dst": b, "txn_id": None, "step": None, "amount": None})

    decisions: list[dict[str, Any]] = [
        {
            "actor": "investigation_agent",
            "decision": "suspicion",
            "reason": str(case.get("claim", "")),
            "round": 1,
            "time": step_to_utc(step),
        }
    ]
    for rh in record.get("review_history") or []:
        decisions.append(
            {
                "actor": "false_positive_reviewer",
                "decision": rh.get("verdict"),
                "reason": rh.get("reason", ""),
                "round": rh.get("round"),
                "time": step_to_utc(step),
            }
        )

    conf_step = step if confirmation_step is None else int(confirmation_step)
    actions = [
        {"actor": "ranking", "action": "flagged_top_k", "time": step_to_utc(step)},
        {"actor": "investigation_agent", "action": "investigated", "time": step_to_utc(step)},
    ]
    if record.get("reviewer_verdict"):
        actions.append({"actor": "false_positive_reviewer", "action": f"verdict:{record['reviewer_verdict']}", "time": step_to_utc(step)})
    if record.get("final_label") is not None:
        actions.append({"actor": str(record.get("verifier")), "action": "confirmed_outcome", "time": step_to_utc(conf_step)})

    pattern_summary = (
        f"Flagged by {'pattern detector [' + ', '.join(pattern_types) + ']' if pattern_types else 'anomaly score'}; "
        f"anomaly={float(scores.get('combined_anomaly_score', 0.0) or 0.0):.3f}, "
        f"pattern_score={float(scores.get('pattern_score', 0.0) or 0.0):.3f}"
    )

    return CaseEpisode(
        case_id=str(record.get("case_id") or case.get("case_id")),
        version=1,
        transaction_ids=[str(t) for t in (case.get("transaction_ids") or [txn_id])],
        primary_txn_id=txn_id,
        accounts=acct_rows,
        links=links,
        shared_entities=shared,
        chain_paths=chain_paths,
        event_step=step,
        investigation_step=step,
        confirmation_step=conf_step,
        amount=amount,
        txn_type=txn_type,
        pattern_types=pattern_types,
        pattern_summary=pattern_summary,
        claim=str(case.get("claim", "")),
        evidence_for=[str(x) for x in case.get("evidence_for") or []],
        evidence_against=[str(x) for x in case.get("evidence_against") or []],
        evidence_refs=[],
        inspections=sorted(str(k) for k in (tools.keys() if isinstance(tools, Mapping) else [])),
        decisions=decisions,
        actions=actions,
        prior_suspicion={
            "confidence": case.get("confidence"),
            "claim": case.get("claim"),
            "observed_at": step_to_utc(step),
            "note": "dated observation, not proof of fraud",
        },
        reviewer_verdict=record.get("reviewer_verdict"),
        final_outcome=Outcome.from_label(record.get("final_label")),
        confirmation_source=record.get("label_source"),
        verifier=record.get("verifier"),
        confidence=float(case["confidence"]) if case.get("confidence") is not None else None,
        model_version=case.get("model_version"),
        prompt_version=case.get("prompt_version"),
    )
