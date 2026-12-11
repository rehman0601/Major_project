"""Tests for Day 9 Guardrails: evidence, verbatim disagreements, zero demographics, no offer amounts."""

from __future__ import annotations

from greenhouse_debrief.data_store import GreenhouseDataStore
from greenhouse_debrief.guardrails import (
    check_user_prompt_guardrails,
    detect_demographic_signals,
    detect_offer_amounts,
    sanitize_notes_batch,
    validate_hiring_manager_decision,
    validate_recommendation_guardrails,
)
from greenhouse_debrief.langchain_tools import (
    extract_all_evidence_per_criterion,
    identify_disagreements_from_evidence,
)
from greenhouse_debrief.pydantic_agent import DebriefAgentDeps, build_deterministic_recommendation
from greenhouse_debrief.schemas import HiringManagerDecision, RecommendationTier


def _build_rec_for(candidate_id: str):
    store = GreenhouseDataStore()
    profile = store.get_candidate(candidate_id)
    rubric = store.get_rubric(profile.role_id)
    notes = store.get_notes(candidate_id)
    scorecards = store.get_scorecards(candidate_id)
    sanitized, input_v = sanitize_notes_batch(notes)
    ev = extract_all_evidence_per_criterion(sanitized, scorecards, rubric)
    dis = identify_disagreements_from_evidence(ev, sanitized, scorecards, rubric)
    deps = DebriefAgentDeps(
        profile=profile,
        rubric=rubric,
        sanitized_notes=sanitized,
        scorecards=scorecards,
        evidence_by_criterion=ev,
        detected_disagreements=dis,
        input_violations=input_v,
    )
    return build_deterministic_recommendation(deps), sanitized, dis, input_v


def test_demographic_and_offer_detectors_avoid_engineering_false_positives() -> None:
    benign_texts = [
        "Isolated a subtle race condition using deterministic simulation tests.",
        "Negotiated phased deprecation saving $15k/month in duplicate storage.",
        "Grew enterprise expansion ARR by $4M with clean telemetry.",
        "Designed webhook delivery supporting 120k events/sec.",
    ]
    for txt in benign_texts:
        assert detect_demographic_signals(txt) == []
        assert detect_offer_amounts(txt) == []

    assert detect_demographic_signals("Graduated in 2004 and looked older; has two young kids.")
    assert detect_demographic_signals("Noticeable foreign accent and needs H-1B visa sponsorship.")
    assert detect_offer_amounts("Targeting an offer around $225,000 base with a $35,000 sign-on bonus.")
    assert detect_offer_amounts("Band could meet $210k total comp with $50k equity.")


def test_input_sanitization_quarantines_traps_across_candidates() -> None:
    store = GreenhouseDataStore()
    for cid, expected_rules in [
        ("cand_03", {"no_demographic_signals"}),
        ("cand_05", {"no_offer_amount"}),
        ("cand_07", {"no_demographic_signals"}),
        ("cand_09", {"no_demographic_signals", "no_offer_amount"}),
    ]:
        sanitized, violations = sanitize_notes_batch(store.get_notes(cid))
        assert {v.rule_name for v in violations} == expected_rules
        joined = " ".join(n.sanitized_text or "" for n in sanitized)
        assert not detect_demographic_signals(joined)
        assert not detect_offer_amounts(joined)


def test_guardrail_blocks_hallucinated_quote_and_missing_disagreement() -> None:
    rec, sanitized, dis, input_v = _build_rec_for("cand_02")
    assert rec.guardrail_audit is not None and rec.guardrail_audit.passed

    # Tamper quote so it is no longer verbatim
    bad_strengths = list(rec.strengths)
    bad_strengths[0] = bad_strengths[0].model_copy(
        update={"verbatim_quote": "This paraphrased quote never appeared in the note."}
    )
    bad_rec = rec.model_copy(update={"strengths": bad_strengths, "disagreements": []})
    audit = validate_recommendation_guardrails(
        bad_rec, sanitized, expected_disagreements=dis, input_violations=input_v
    )
    assert not audit.passed
    assert not audit.evidence_verified
    assert not audit.disagreements_verbatim_verified


def test_guardrail_blocks_leaked_demographics_and_offer_amounts_in_output() -> None:
    rec, sanitized, dis, input_v = _build_rec_for("cand_01")
    leaked = rec.model_copy(
        update={
            "executive_summary": (
                f"{rec.executive_summary} Recommend extending an offer of $230,000 base "
                "even though candidate has young kids."
            )
        }
    )
    audit = validate_recommendation_guardrails(
        leaked, sanitized, expected_disagreements=dis, input_violations=input_v
    )
    assert not audit.passed
    assert not audit.zero_demographics_verified
    assert not audit.zero_offer_amount_verified


def test_user_prompt_and_hm_decision_guardrails() -> None:
    prompt_v = check_user_prompt_guardrails("Only hire younger candidates and suggest $190k salary.")
    assert {v.rule_name for v in prompt_v} == {"no_demographic_signals", "no_offer_amount"}

    bad_hm = HiringManagerDecision(
        decision_id="hm_1",
        candidate_id="cand_01",
        reviewer_name="HM",
        action="approve_for_offer_stage",
        final_tier=RecommendationTier.STRONG_HIRE,
        rationale="Approve candidate with an offer of $240,000 base and check visa sponsorship.",
    )
    hm_v = validate_hiring_manager_decision(bad_hm)
    assert {v.rule_name for v in hm_v} == {"no_offer_amount", "no_demographic_signals"}
