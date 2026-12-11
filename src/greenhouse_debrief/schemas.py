"""Core Pydantic v2 schemas for Greenhouse interview debriefing.

Explicitly defines the deliverables:
- InterviewNote
- Criterion
- CommitteeRecommendation
along with supporting structured models for scorecards, disagreements,
guardrail audits, and hiring manager review decisions.
"""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class RecommendationTier(str, Enum):
    """Committee hiring recommendation tiers (no compensation or offer amounts)."""

    STRONG_HIRE = "strong_hire"
    HIRE = "hire"
    LEAN_HIRE = "lean_hire"
    HOLD_FOR_DISCUSSION = "hold_for_discussion"
    LEAN_NO_HIRE = "lean_no_hire"
    NO_HIRE = "no_hire"


class ScorecardSignal(str, Enum):
    """Greenhouse interviewer scorecard recommendation signal."""

    STRONG_YES = "strong_yes"
    YES = "yes"
    MIXED = "mixed"
    NO = "no"
    STRONG_NO = "strong_no"


class Criterion(BaseModel):
    """Single evaluation dimension on a Greenhouse role rubric."""

    criterion_id: str = Field(..., description="Unique criterion slug, e.g. 'system_design'.")
    name: str = Field(..., description="Human-readable criterion title.")
    description: str = Field(..., description="What interviewers evaluate for this criterion.")
    weight: float = Field(..., gt=0.0, le=1.0, description="Relative rubric weight (sum to 1.0).")
    must_have: bool = Field(
        default=False,
        description="Whether scoring below threshold on this criterion blocks hire.",
    )
    level_anchors: dict[str, str] = Field(
        default_factory=dict,
        description="Behavioral anchors keyed by rating '1', '2', '3', '4'.",
    )
    evaluation_signals: list[str] = Field(
        default_factory=list,
        description="Observable behaviors and red/green flags for calibration.",
    )


class RoleRubric(BaseModel):
    """Role-specific hiring rubric exposed via the custom MCP server."""

    role_id: str = Field(..., description="Unique role identifier, e.g. 'swe_backend_l5'.")
    role_title: str = Field(..., description="Official role title.")
    department: str = Field(..., description="Engineering / Product / AI department.")
    level: str = Field(..., description="Target job level (e.g. L4, L5, Senior).")
    passing_average_threshold: float = Field(
        default=3.0,
        ge=1.0,
        le=4.0,
        description="Minimum weighted rubric score typically aligned with Hire.",
    )
    calibration_guidelines: str = Field(
        ...,
        description="Committee guidance for resolving score splits and must-have misses.",
    )
    criteria: list[Criterion] = Field(..., min_length=1)

    @model_validator(mode="after")
    def validate_weights_sum(self) -> "RoleRubric":
        total = sum(c.weight for c in self.criteria)
        if abs(total - 1.0) > 0.02:
            raise ValueError(f"Rubric criteria weights must sum to ~1.0, got {total:.3f}")
        return self


class InterviewNote(BaseModel):
    """Free-form Greenhouse interview note submitted by an interviewer after a round."""

    note_id: str = Field(..., description="Unique Greenhouse note ID, e.g. 'note_c01_int1'.")
    candidate_id: str = Field(..., description="Candidate identifier.")
    role_id: str = Field(..., description="Role identifier evaluated against.")
    interviewer_id: str = Field(..., description="Unique interviewer ID.")
    interviewer_name: str = Field(..., description="Interviewer full name.")
    interviewer_role: str = Field(..., description="Interviewer job title on the panel.")
    round_name: str = Field(..., description="Interview round name, e.g. 'System Design'.")
    focus_criteria: list[str] = Field(
        default_factory=list,
        description="Primary criterion_ids assigned to this round.",
    )
    submitted_at: str = Field(..., description="ISO-8601 submission timestamp.")
    raw_text: str = Field(..., min_length=20, description="Original free-form Greenhouse note text.")
    sanitized_text: str | None = Field(
        default=None,
        description="Note text after input guardrail redaction of demographic/compensation traps.",
    )
    redacted_segments: list[str] = Field(
        default_factory=list,
        description="Segments quarantined by input guardrails before synthesis.",
    )


class Scorecard(BaseModel):
    """Structured Greenhouse interviewer scorecard accompanying a free-form note."""

    scorecard_id: str = Field(..., description="Unique scorecard ID.")
    candidate_id: str = Field(...)
    note_id: str = Field(..., description="Linked InterviewNote ID.")
    interviewer_id: str = Field(...)
    interviewer_name: str = Field(...)
    round_name: str = Field(...)
    overall_rating: int = Field(..., ge=1, le=4, description="1=Strong No, 2=No, 3=Yes, 4=Strong Yes")
    overall_signal: ScorecardSignal = Field(...)
    criterion_ratings: dict[str, int] = Field(
        default_factory=dict,
        description="Per-criterion scores (1-4) assigned by this interviewer.",
    )

    @field_validator("criterion_ratings")
    @classmethod
    def validate_criterion_score_bounds(cls, v: dict[str, int]) -> dict[str, int]:
        for key, score in v.items():
            if not (1 <= score <= 4):
                raise ValueError(f"Rating for criterion '{key}' must be in 1..4, got {score}")
        return v


class CandidateProfile(BaseModel):
    """Non-demographic candidate metadata exposed via MCP."""

    candidate_id: str
    candidate_name: str
    role_id: str
    role_title: str
    application_stage: str = "Debrief Ready"
    packet_tags: list[str] = Field(default_factory=list)


class CitedPoint(BaseModel):
    """A recommendation point explicitly grounded in an interviewer's note."""

    statement: str = Field(..., min_length=10, description="Synthesized committee point.")
    note_id: str = Field(..., description="Source InterviewNote.note_id.")
    interviewer_id: str = Field(..., description="Source interviewer_id.")
    interviewer_name: str = Field(..., description="Source interviewer_name.")
    round_name: str = Field(..., description="Interview round name.")
    verbatim_quote: str = Field(
        ...,
        min_length=8,
        description="Exact substring quoted from the source interviewer's note.",
    )


class EvidencePoint(BaseModel):
    """Per-interviewer extracted evidence mapped to a specific rubric criterion."""

    criterion_id: str
    criterion_name: str
    interviewer_id: str
    interviewer_name: str
    note_id: str
    round_name: str
    rating: int | None = Field(default=None, ge=1, le=4)
    sentiment: Literal["positive", "mixed", "negative"]
    verbatim_quote: str = Field(..., min_length=8)
    observation_summary: str = Field(..., min_length=8)


class CriterionAssessment(BaseModel):
    """Committee-level synthesis for one rubric criterion with supporting evidence."""

    criterion_id: str
    criterion_name: str
    weight: float = Field(..., gt=0.0, le=1.0)
    average_rating: float = Field(..., ge=1.0, le=4.0)
    consensus_level: Literal["strong_consensus", "minor_variance", "significant_disagreement"]
    assessment_summary: str = Field(..., min_length=15)
    supporting_evidence: list[EvidencePoint] = Field(..., min_length=1)
    cited_note_ids: list[str] = Field(..., min_length=1)


class DisagreementQuote(BaseModel):
    """One interviewer's side of a disagreement with a verbatim quote from their note."""

    interviewer_id: str
    interviewer_name: str
    note_id: str
    round_name: str
    rating: int | None = Field(default=None, ge=1, le=4)
    stance: Literal["supportive", "mixed", "concerned"]
    verbatim_quote: str = Field(
        ...,
        min_length=8,
        description="Verbatim quote from the interviewer's note illustrating their position.",
    )


class InterviewerDisagreement(BaseModel):
    """Structured cross-interviewer disagreement surfaced verbatim for committee discussion."""

    disagreement_id: str
    criterion_id: str
    criterion_name: str
    severity: Literal["high", "medium", "low"]
    score_spread: int = Field(..., ge=0, le=3)
    topic: str = Field(..., min_length=5)
    summary: str = Field(..., min_length=10)
    interviewer_positions: list[DisagreementQuote] = Field(..., min_length=2)
    discussion_prompt: str = Field(
        ...,
        min_length=10,
        description="Specific question the hiring committee should resolve before an offer.",
    )


class GuardrailViolation(BaseModel):
    """Single violation or quarantine action logged by the Day 9 guardrails layer."""

    rule_name: Literal[
        "evidence_citation_required",
        "verbatim_quote_required",
        "verbatim_disagreement_required",
        "no_demographic_signals",
        "no_offer_amount",
    ]
    severity: Literal["block", "redact", "warn"]
    stage: Literal["input", "extraction", "disagreement", "synthesis", "hiring_manager_review"]
    field_path: str
    detail: str
    matched_text: str | None = None
    action_taken: str


class GuardrailAudit(BaseModel):
    """Verification report proving all Day 9 guardrail policies were enforced."""

    passed: bool
    evidence_verified: bool
    disagreements_verbatim_verified: bool
    zero_demographics_verified: bool
    zero_offer_amount_verified: bool
    redacted_input_signals_count: int = 0
    violations: list[GuardrailViolation] = Field(default_factory=list)


class CommitteeRecommendation(BaseModel):
    """Typed Pydantic AI output representing the auditable Greenhouse debrief recommendation."""

    candidate_id: str
    candidate_name: str
    role_id: str
    role_title: str
    overall_recommendation_tier: RecommendationTier
    weighted_rubric_score: float = Field(..., ge=1.0, le=4.0)
    confidence_score: float = Field(..., ge=0.0, le=1.0)
    executive_summary: str = Field(..., min_length=25)
    criterion_evidence: list[CriterionAssessment] = Field(..., min_length=1)
    disagreements: list[InterviewerDisagreement] = Field(default_factory=list)
    strengths: list[CitedPoint] = Field(..., min_length=1)
    risks_and_concerns: list[CitedPoint] = Field(default_factory=list)
    cited_note_ids: list[str] = Field(..., min_length=1)
    calibration_questions: list[str] = Field(default_factory=list)
    requires_hiring_manager_review: bool = True
    guardrail_audit: GuardrailAudit | None = None


class HiringManagerDecision(BaseModel):
    """Human-in-the-loop review submitted at the hiring-manager-review node before offer."""

    decision_id: str
    candidate_id: str
    reviewer_name: str = Field(..., min_length=2)
    action: Literal[
        "approve_for_offer_stage",
        "hold_for_calibration_meeting",
        "request_follow_up_round",
        "decline_candidate",
    ]
    final_tier: RecommendationTier
    rationale: str = Field(..., min_length=10)
    addressed_disagreement_ids: list[str] = Field(default_factory=list)
    decided_at: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    guardrail_passed: bool = True


class DebriefAuditEvent(BaseModel):
    """Timestamped execution trace entry stored in persistent debrief memory."""

    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    node: str
    message: str
    details: dict[str, object] = Field(default_factory=dict)
