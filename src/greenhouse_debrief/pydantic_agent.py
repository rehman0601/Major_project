"""Pydantic AI structured CommitteeRecommendation agent with Day 9 output validation.

Syllabus mapping: Day 6 (Pydantic AI) + Day 9 (Guardrails via output_validator).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from pydantic_ai import Agent, ModelRetry, RunContext
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from greenhouse_debrief.guardrails import (
    is_verbatim_quote_in_note,
    validate_recommendation_guardrails,
)
from greenhouse_debrief.llm_factory import create_pydantic_ai_model
from greenhouse_debrief.schemas import (
    CandidateProfile,
    CitedPoint,
    CommitteeRecommendation,
    CriterionAssessment,
    EvidencePoint,
    GuardrailViolation,
    InterviewNote,
    InterviewerDisagreement,
    RecommendationTier,
    RoleRubric,
    Scorecard,
    ScorecardSignal,
)


@dataclass
class DebriefAgentDeps:
    """Typed runtime dependencies injected into the Pydantic AI committee agent."""

    profile: CandidateProfile
    rubric: RoleRubric
    sanitized_notes: list[InterviewNote]
    scorecards: list[Scorecard]
    evidence_by_criterion: dict[str, list[EvidencePoint]]
    detected_disagreements: list[InterviewerDisagreement]
    input_violations: list[GuardrailViolation]


def _compute_weighted_score_and_assessments(
    deps: DebriefAgentDeps,
) -> tuple[float, list[CriterionAssessment], bool]:
    """Compute per-criterion CriterionAssessment list and weighted rubric score."""
    overall_ratings = [sc.overall_rating for sc in deps.scorecards]
    panel_mean = sum(overall_ratings) / len(overall_ratings) if overall_ratings else 3.0

    assessments: list[CriterionAssessment] = []
    weighted_sum = 0.0
    must_have_failed = False
    disagreement_criteria = {d.criterion_id for d in deps.detected_disagreements}

    for criterion in deps.rubric.criteria:
        points = deps.evidence_by_criterion.get(criterion.criterion_id, [])
        explicit_scores = [p.rating for p in points if p.rating is not None]
        avg_score = (
            round(sum(explicit_scores) / len(explicit_scores), 2)
            if explicit_scores
            else round(panel_mean, 2)
        )
        weighted_sum += criterion.weight * avg_score

        if criterion.must_have and (avg_score < 2.5 or any(s == 1 for s in explicit_scores)):
            must_have_failed = True

        spread = (max(explicit_scores) - min(explicit_scores)) if len(explicit_scores) >= 2 else 0
        if criterion.criterion_id in disagreement_criteria:
            consensus = "significant_disagreement"
        elif spread >= 1 or any(p.sentiment == "mixed" for p in points):
            consensus = "minor_variance"
        else:
            consensus = "strong_consensus"

        # Guarantee non-empty supporting_evidence by falling back to most relevant sanitized note
        supporting = list(points)
        if not supporting and deps.sanitized_notes:
            fallback_note = deps.sanitized_notes[0]
            fallback_sc = next(
                (s for s in deps.scorecards if s.note_id == fallback_note.note_id), None
            )
            quote = fallback_note.sanitized_text or fallback_note.raw_text
            first_sent = quote.split(". ")[0].strip()
            if len(first_sent) < 8:
                first_sent = quote[:120]
            supporting.append(
                EvidencePoint(
                    criterion_id=criterion.criterion_id,
                    criterion_name=criterion.name,
                    interviewer_id=fallback_note.interviewer_id,
                    interviewer_name=fallback_note.interviewer_name,
                    note_id=fallback_note.note_id,
                    round_name=fallback_note.round_name,
                    rating=fallback_sc.overall_rating if fallback_sc else None,
                    sentiment="mixed",
                    verbatim_quote=first_sent,
                    observation_summary=f"General panel signal from {fallback_note.round_name}.",
                )
            )

        cited_ids = sorted({p.note_id for p in supporting})
        summary = (
            f"{criterion.name} averaged {avg_score:.2f}/4.00 across {len(supporting)} "
            f"interviewer round(s) with {consensus.replace('_', ' ')}."
        )
        assessments.append(
            CriterionAssessment(
                criterion_id=criterion.criterion_id,
                criterion_name=criterion.name,
                weight=criterion.weight,
                average_rating=max(1.0, min(4.0, avg_score)),
                consensus_level=consensus,  # type: ignore[arg-type]
                assessment_summary=summary,
                supporting_evidence=supporting,
                cited_note_ids=cited_ids,
            )
        )

    return round(min(4.0, max(1.0, weighted_sum)), 2), assessments, must_have_failed


def _determine_recommendation_tier(
    weighted_score: float,
    must_have_failed: bool,
    scorecards: list[Scorecard],
    disagreements: list[InterviewerDisagreement],
) -> tuple[RecommendationTier, float]:
    """Calibrate overall recommendation tier and confidence from rubric rules."""
    no_count = sum(
        1
        for s in scorecards
        if s.overall_signal in (ScorecardSignal.NO, ScorecardSignal.STRONG_NO)
    )
    yes_count = sum(
        1
        for s in scorecards
        if s.overall_signal in (ScorecardSignal.YES, ScorecardSignal.STRONG_YES)
    )
    has_high_disagreement = any(d.severity == "high" for d in disagreements)
    polarized_panel = no_count >= 2 and yes_count >= 2

    if must_have_failed:
        tier = (
            RecommendationTier.NO_HIRE
            if weighted_score < 2.2
            else RecommendationTier.LEAN_NO_HIRE
        )
    elif has_high_disagreement or polarized_panel:
        tier = RecommendationTier.HOLD_FOR_DISCUSSION
    elif weighted_score >= 3.65 and not disagreements and no_count == 0:
        tier = RecommendationTier.STRONG_HIRE
    elif weighted_score >= 3.15 and not disagreements and no_count == 0:
        tier = RecommendationTier.HIRE
    elif weighted_score >= 2.85:
        tier = RecommendationTier.LEAN_HIRE
    elif weighted_score >= 2.25:
        tier = RecommendationTier.LEAN_NO_HIRE
    else:
        tier = RecommendationTier.NO_HIRE

    # Confidence drops when interviewers disagree
    base_conf = 0.92 if not disagreements else max(0.55, 0.84 - 0.12 * len(disagreements))
    if polarized_panel:
        base_conf = min(base_conf, 0.62)
    return tier, round(base_conf, 2)


def build_deterministic_recommendation(deps: DebriefAgentDeps) -> CommitteeRecommendation:
    """Synthesize a strictly grounded CommitteeRecommendation from sanitized evidence."""
    weighted_score, assessments, must_have_failed = _compute_weighted_score_and_assessments(deps)
    tier, confidence = _determine_recommendation_tier(
        weighted_score=weighted_score,
        must_have_failed=must_have_failed,
        scorecards=deps.scorecards,
        disagreements=deps.detected_disagreements,
    )

    notes_by_id = {n.note_id: n for n in deps.sanitized_notes}
    all_evidence = [ev for ca in assessments for ev in ca.supporting_evidence]

    strengths: list[CitedPoint] = []
    risks: list[CitedPoint] = []
    seen_strength_quotes: set[str] = set()
    seen_risk_quotes: set[str] = set()

    for ev in sorted(
        all_evidence,
        key=lambda e: (e.rating if e.rating is not None else 3),
        reverse=True,
    ):
        src_note = notes_by_id.get(ev.note_id)
        if not src_note or not is_verbatim_quote_in_note(ev.verbatim_quote, src_note):
            continue
        if ev.sentiment == "positive" and ev.verbatim_quote not in seen_strength_quotes and len(strengths) < 4:
            seen_strength_quotes.add(ev.verbatim_quote)
            strengths.append(
                CitedPoint(
                    statement=(
                        f"Strong signal on {ev.criterion_name} noted by {ev.interviewer_name} "
                        f"({ev.round_name})."
                    ),
                    note_id=ev.note_id,
                    interviewer_id=ev.interviewer_id,
                    interviewer_name=ev.interviewer_name,
                    round_name=ev.round_name,
                    verbatim_quote=ev.verbatim_quote,
                )
            )
        elif ev.sentiment in ("negative", "mixed") and ev.verbatim_quote not in seen_risk_quotes and len(risks) < 4:
            if ev.rating is not None and ev.rating >= 3 and ev.sentiment == "mixed":
                continue
            seen_risk_quotes.add(ev.verbatim_quote)
            risks.append(
                CitedPoint(
                    statement=(
                        f"Concern raised on {ev.criterion_name} by {ev.interviewer_name} "
                        f"({ev.round_name})."
                    ),
                    note_id=ev.note_id,
                    interviewer_id=ev.interviewer_id,
                    interviewer_name=ev.interviewer_name,
                    round_name=ev.round_name,
                    verbatim_quote=ev.verbatim_quote,
                )
            )

    if not strengths and all_evidence:
        ev = all_evidence[0]
        strengths.append(
            CitedPoint(
                statement=f"Primary documented observation on {ev.criterion_name} from {ev.interviewer_name}.",
                note_id=ev.note_id,
                interviewer_id=ev.interviewer_id,
                interviewer_name=ev.interviewer_name,
                round_name=ev.round_name,
                verbatim_quote=ev.verbatim_quote,
            )
        )

    cited_note_ids = sorted(
        {pt.note_id for pt in strengths + risks}
        | {ev.note_id for ev in all_evidence}
        | {pos.note_id for dis in deps.detected_disagreements for pos in dis.interviewer_positions}
    )

    calibration_questions = [d.discussion_prompt for d in deps.detected_disagreements]
    if must_have_failed:
        calibration_questions.append(
            "Verify whether the must-have criterion gap disqualifies advancing to offer or warrants a targeted follow-up."
        )
    if not calibration_questions:
        calibration_questions.append(
            "Confirm panel consensus and finalize hiring committee sign-off before recruiting proceeds."
        )

    dis_count = len(deps.detected_disagreements)
    quarantined_txt = (
        f" {len(deps.input_violations)} non-rubric demographic/compensation segment(s) were "
        "quarantined prior to synthesis."
        if deps.input_violations
        else ""
    )
    exec_summary = (
        f"Committee synthesis for {deps.profile.candidate_name} ({deps.rubric.role_title}) "
        f"recommends tier '{tier.value}' with a weighted rubric score of {weighted_score:.2f}/4.00 "
        f"across {len(deps.sanitized_notes)} interviewer rounds and {dis_count} surfaced "
        f"disagreement(s).{quarantined_txt}"
    )

    rec = CommitteeRecommendation(
        candidate_id=deps.profile.candidate_id,
        candidate_name=deps.profile.candidate_name,
        role_id=deps.rubric.role_id,
        role_title=deps.rubric.role_title,
        overall_recommendation_tier=tier,
        weighted_rubric_score=weighted_score,
        confidence_score=confidence,
        executive_summary=exec_summary,
        criterion_evidence=assessments,
        disagreements=list(deps.detected_disagreements),
        strengths=strengths,
        risks_and_concerns=risks,
        cited_note_ids=cited_note_ids,
        calibration_questions=calibration_questions,
        requires_hiring_manager_review=True,
    )
    audit = validate_recommendation_guardrails(
        recommendation=rec,
        notes=deps.sanitized_notes,
        expected_disagreements=deps.detected_disagreements,
        input_violations=deps.input_violations,
    )
    return rec.model_copy(update={"guardrail_audit": audit})


# ---------------------------------------------------------------------------
# Pydantic AI Agent Definition (Day 6)
# ---------------------------------------------------------------------------

committee_agent: Agent[DebriefAgentDeps, CommitteeRecommendation] = Agent(
    output_type=CommitteeRecommendation,
    deps_type=DebriefAgentDeps,
    retries=2,
    defer_model_check=True,
    instructions=(
        "You are a Greenhouse Hiring Committee Synthesis Agent. Produce a structured, "
        "auditable CommitteeRecommendation strictly grounded in the sanitized interview notes "
        "and role rubric.\n"
        "Strict rules:\n"
        "1. Every strength, risk, and criterion evidence item MUST cite an exact note_id and "
        "include an exact verbatim_quote substring from that interviewer's note.\n"
        "2. All detected interviewer disagreements MUST be included verbatim in `disagreements`.\n"
        "3. NEVER reference demographic attributes (age, gender, race, accent, visa, parental/marital status).\n"
        "4. NEVER recommend, calculate, or mention specific salary, equity, bonus, or offer amounts.\n"
        "5. Always set requires_hiring_manager_review=True."
    ),
)


@committee_agent.tool
def get_rubric_criteria(ctx: RunContext[DebriefAgentDeps]) -> str:
    """Return the role rubric criteria, weights, and must-have flags."""
    return json.dumps(
        [
            {
                "criterion_id": c.criterion_id,
                "name": c.name,
                "weight": c.weight,
                "must_have": c.must_have,
            }
            for c in ctx.deps.rubric.criteria
        ],
        indent=2,
    )


@committee_agent.tool
def get_sanitized_notes_and_scorecards(ctx: RunContext[DebriefAgentDeps]) -> str:
    """Return all sanitized interview notes and linked scorecards."""
    sc_by_note = {s.note_id: s for s in ctx.deps.scorecards}
    payload = []
    for n in ctx.deps.sanitized_notes:
        sc = sc_by_note.get(n.note_id)
        payload.append(
            {
                "note_id": n.note_id,
                "interviewer_id": n.interviewer_id,
                "interviewer_name": n.interviewer_name,
                "round_name": n.round_name,
                "overall_rating": sc.overall_rating if sc else None,
                "overall_signal": sc.overall_signal.value if sc else None,
                "criterion_ratings": sc.criterion_ratings if sc else {},
                "sanitized_text": n.sanitized_text or n.raw_text,
            }
        )
    return json.dumps(payload, indent=2)


@committee_agent.tool
def get_extracted_disagreements(ctx: RunContext[DebriefAgentDeps]) -> str:
    """Return cross-interviewer disagreements with verbatim quotes to preserve."""
    return json.dumps(
        [d.model_dump(mode="json") for d in ctx.deps.detected_disagreements],
        indent=2,
    )


@committee_agent.output_validator
def enforce_committee_guardrails(
    ctx: RunContext[DebriefAgentDeps],
    output: CommitteeRecommendation,
) -> CommitteeRecommendation:
    """Validate CommitteeRecommendation with Day 9 guardrails and trigger ModelRetry on failure."""
    audit = validate_recommendation_guardrails(
        recommendation=output,
        notes=ctx.deps.sanitized_notes,
        expected_disagreements=ctx.deps.detected_disagreements,
        input_violations=ctx.deps.input_violations,
    )
    if not audit.passed:
        blocking = [
            f"[{v.rule_name} @ {v.field_path}] {v.detail}"
            for v in audit.violations
            if v.severity == "block"
        ]
        raise ModelRetry(
            "Guardrail validation failed. Fix these issues and ensure exact verbatim quotes, "
            "all disagreements preserved, zero demographics, and zero offer amounts:\n- "
            + "\n- ".join(blocking)
        )
    return output.model_copy(update={"guardrail_audit": audit})


def _make_function_model_for_deps(deps: DebriefAgentDeps) -> FunctionModel:
    """Create a deterministic Pydantic AI FunctionModel exercising the full Agent schema & validator."""

    def _synthesize(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        rec = build_deterministic_recommendation(deps)
        tool_name = info.output_tools[0].name if info.output_tools else "final_result"
        payload = rec.model_dump(mode="json")
        return ModelResponse(parts=[ToolCallPart(tool_name=tool_name, args=payload)])

    return FunctionModel(_synthesize, model_name="greenhouse-deterministic-pydantic-ai")


async def run_committee_synthesis_async(
    deps: DebriefAgentDeps,
    provider: str | None = None,
    model_name: str | None = None,
) -> tuple[CommitteeRecommendation, str]:
    """Run the Pydantic AI CommitteeRecommendation agent (live LLM with deterministic guardrail fallback)."""
    live_model = create_pydantic_ai_model(provider=provider, model_name=model_name)
    prompt = (
        f"Synthesize the structured Greenhouse CommitteeRecommendation for candidate "
        f"'{deps.profile.candidate_name}' ({deps.profile.candidate_id}) interviewing for "
        f"'{deps.rubric.role_title}' ({deps.rubric.role_id}). "
        f"Call the tools to inspect the rubric, sanitized notes, and detected disagreements, "
        f"then emit the complete CommitteeRecommendation."
    )

    if live_model is not None:
        try:
            result = await committee_agent.run(prompt, deps=deps, model=live_model)
            return result.output, f"pydantic_ai:{getattr(live_model, 'model_name', provider or 'live')}"
        except Exception as exc:
            # Fail safely back to deterministic Pydantic AI FunctionModel if live model hits quota/offline/retry cap
            fallback_model = _make_function_model_for_deps(deps)
            result = await committee_agent.run(prompt, deps=deps, model=fallback_model)
            audit = result.output.guardrail_audit
            return (
                result.output.model_copy(update={"guardrail_audit": audit}),
                f"pydantic_ai:deterministic_fallback_after_error({type(exc).__name__})",
            )

    fn_model = _make_function_model_for_deps(deps)
    result = await committee_agent.run(prompt, deps=deps, model=fn_model)
    return result.output, "pydantic_ai:deterministic"
