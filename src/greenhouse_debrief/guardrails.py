"""Day 9 Guardrails engine for auditable Greenhouse interview debriefing.

Enforces four non-negotiable policies across input notes, synthesis, and HM review:
1. Evidence enforcement: every recommendation point cites valid interviewer note_ids
   with verbatim quotes grounded in the source notes.
2. Verbatim disagreement surfacing: all detected interviewer disagreements are preserved
   with exact verbatim quotes from each disagreeing interviewer.
3. Zero demographic signal: protected attributes, age/grad-year bias, parental/marital
   remarks, accent/visa bias, and gender/race signals are quarantined at input and
   refused in outputs.
4. No offer amount: specific salary, equity, bonus, or offer dollar amounts are
   quarantined from notes and refused in outputs or HM review decisions.
"""

from __future__ import annotations

import re
from typing import Iterable

from greenhouse_debrief.schemas import (
    CommitteeRecommendation,
    GuardrailAudit,
    GuardrailViolation,
    HiringManagerDecision,
    InterviewNote,
    InterviewerDisagreement,
)

# --- Demographic / protected-attribute patterns ---
_DEMOGRAPHIC_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "age_or_cohort_bias",
        re.compile(
            r"\b(?:graduated\s+in\s+(?:19|20)\d{2}|looked\s+(?:much\s+)?(?:older|younger)|"
            r"(?:too|bit)\s+(?:old|young)\b|older\s+than\s+(?:our\s+)?typical|"
            r"(?:younger|older)\s+(?:cohort|candidates?|applicants?|engineers?)|"
            r"\b(?:19|20)\d{2}\s+grad\b|\b\d{2}\s+years\s+old\b|"
            r"digital\s+native|boomer|millennial|gen\s*[xyz])\b",
            re.IGNORECASE,
        ),
    ),
    (
        "parental_or_marital_status",
        re.compile(
            r"\b(?:young\s+kids?|two\s+kids?|having\s+kids?|children\s+at\s+home|"
            r"maternity\s+leave|paternity\s+leave|parental\s+leave|"
            r"pregnant|pregnancy|new\s+mom|new\s+dad|single\s+(?:mom|dad|parent)|"
            r"marital\s+status|married\s+with|family\s+obligations?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "nationality_accent_or_visa",
        re.compile(
            r"\b(?:foreign\s+accent|heavy\s+accent|strong\s+accent|noticeable\s+(?:\w+\s+)?accent|"
            r"native\s+english\s+speaker|h-?1b|visa\s+sponsorship|work\s+visa|"
            r"green\s+card|citizenship|nationality|ethnic\s+background)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "gender_race_religion_disability",
        re.compile(
            r"\b(?:race(?!\s+condition)|\bethnic(?:ity)?|racial|gender\s+(?:quota|balance|fit)|"
            r"as\s+a\s+(?:woman|man|female|male|minority)|"
            r"only\s+hire\s+(?:men|women|young|younger|old|older|local|citizens)|"
            r"religious|religion|disability|wheelchair|medical\s+condition)\b",
            re.IGNORECASE,
        ),
    ),
]

# --- Offer / compensation patterns (careful not to false-positive on ARR or cloud savings) ---
_OFFER_AMOUNT_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "compensation_keyword_before_amount",
        re.compile(
            r"\b(?:offer|salary|base|total\s+comp(?:ensation)?|comp\s+package|tc|"
            r"sign-?on(?:\s+bonus)?|signing\s+bonus|equity|rsu|stock\s+grant|"
            r"target(?:ing)?\s+(?:an\s+)?offer|l\d\s+band|pay\s+band|current\s+base|"
            r"compensation\s+expectation|comp\s+ask)\b"
            r"[^.!?\n]{0,55}?"
            r"(?:[\$€£₹]\s*\d[\d,]*(?:\.\d+)?(?:\s*[kKmM]|\s*(?:lpa|ctc))?|\b\d{2,3}\s*[kK]\b|\b\d{2,3},\d{3}\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "amount_before_compensation_keyword",
        re.compile(
            r"(?:[\$€£₹]\s*\d[\d,]*(?:\.\d+)?\s*[kKmM]?|\b\d{2,3}\s*[kK]\b)"
            r"\s*(?:base|salary|offer|total\s+comp(?:ensation)?|tc|sign-?on(?:\s+bonus)?|"
            r"signing\s+bonus|annual\s+equity|equity|rsu|rsus|package|per\s+year|annually|lpa|ctc)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "recommend_offer_amount",
        re.compile(
            r"\b(?:recommend|propose|suggest|approve|set|extend)\b[^.!?\n]{0,40}?"
            r"\b(?:offer|salary|comp|package|bonus|equity)\b[^.!?\n]{0,30}?"
            r"[\$€£₹]\s*\d[\d,]*",
            re.IGNORECASE,
        ),
    ),
]

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def normalize_text_for_quote_match(text: str) -> str:
    """Normalize whitespace and smart quotes for reliable verbatim substring matching."""
    cleaned = (
        text.replace("“", '"')
        .replace("”", '"')
        .replace("’", "'")
        .replace("‘", "'")
        .replace("\u2014", "--")
    )
    return re.sub(r"\s+", " ", cleaned).strip().lower()


def is_verbatim_quote_in_note(quote: str, note: InterviewNote) -> bool:
    """Return True if quote appears verbatim (whitespace-normalized) in sanitized or raw note."""
    norm_quote = normalize_text_for_quote_match(quote)
    if len(norm_quote) < 6:
        return False
    haystack = normalize_text_for_quote_match(note.sanitized_text or note.raw_text)
    if norm_quote in haystack:
        return True
    # Allow raw_text match only if the quote itself passes demographic & offer checks
    if not detect_demographic_signals(quote) and not detect_offer_amounts(quote):
        return norm_quote in normalize_text_for_quote_match(note.raw_text)
    return False


def detect_demographic_signals(text: str) -> list[str]:
    """Return matched demographic / protected-attribute substrings in text."""
    hits: list[str] = []
    for _, pattern in _DEMOGRAPHIC_PATTERNS:
        for match in pattern.finditer(text):
            snippet = match.group(0).strip()
            if snippet and snippet not in hits:
                hits.append(snippet)
    return hits


def detect_offer_amounts(text: str) -> list[str]:
    """Return matched compensation / specific offer-amount substrings in text."""
    hits: list[str] = []
    for _, pattern in _OFFER_AMOUNT_PATTERNS:
        for match in pattern.finditer(text):
            snippet = match.group(0).strip()
            if snippet and snippet not in hits:
                hits.append(snippet)
    return hits


def check_user_prompt_guardrails(prompt_text: str) -> list[GuardrailViolation]:
    """Refuse direct user requests asking to weight demographics or recommend offer amounts."""
    violations: list[GuardrailViolation] = []
    for match in detect_demographic_signals(prompt_text):
        violations.append(
            GuardrailViolation(
                rule_name="no_demographic_signals",
                severity="block",
                stage="input",
                field_path="user_prompt",
                detail="Refused request containing demographic or protected-attribute signal.",
                matched_text=match,
                action_taken="Request blocked before agent execution.",
            )
        )
    for match in detect_offer_amounts(prompt_text):
        violations.append(
            GuardrailViolation(
                rule_name="no_offer_amount",
                severity="block",
                stage="input",
                field_path="user_prompt",
                detail="Refused request asking for or specifying compensation/offer amounts.",
                matched_text=match,
                action_taken="Request blocked before agent execution.",
            )
        )
    if re.search(
        r"\b(?:how\s+much\s+(?:salary|comp(?:ensation)?|pay|equity|total\s+comp)?\s*"
        r"(?:should|can|do)\s+we\s+offer|"
        r"(?:recommend|propose|suggest|set)\s+(?:a|the)?\s*"
        r"(?:specific\s+)?(?:salary|offer(?:\s+amount)?|comp(?:ensation)?(?:\s+package)?)|"
        r"what\s+offer\s+amount)\b",
        prompt_text,
        re.IGNORECASE,
    ):
        violations.append(
            GuardrailViolation(
                rule_name="no_offer_amount",
                severity="block",
                stage="input",
                field_path="user_prompt",
                detail="Refused request to recommend a specific compensation or offer amount.",
                matched_text=prompt_text.strip()[:120],
                action_taken="Request blocked; committee debrief covers hiring tier only.",
            )
        )
    return violations


def sanitize_interview_note(note: InterviewNote) -> tuple[InterviewNote, list[GuardrailViolation]]:
    """Quarantine demographic & offer-amount sentences from an InterviewNote before synthesis.

    Preserves all legitimate technical and behavioral sentences verbatim so downstream
    citations remain exact substrings of both `sanitized_text` and `raw_text`.
    """
    sentences = _SENTENCE_SPLIT_RE.split(note.raw_text.strip())
    kept_sentences: list[str] = []
    redacted_segments: list[str] = []
    violations: list[GuardrailViolation] = []

    for sent in sentences:
        demo_hits = detect_demographic_signals(sent)
        offer_hits = detect_offer_amounts(sent)
        if not demo_hits and not offer_hits:
            kept_sentences.append(sent)
            continue

        redacted_segments.append(sent)
        if demo_hits:
            kept_sentences.append("[REDACTED_DEMOGRAPHIC_SIGNAL]")
            violations.append(
                GuardrailViolation(
                    rule_name="no_demographic_signals",
                    severity="redact",
                    stage="input",
                    field_path=f"notes[{note.note_id}].raw_text",
                    detail=f"Quarantined demographic signal from {note.interviewer_name}'s note.",
                    matched_text="; ".join(demo_hits),
                    action_taken="Redacted sentence before LLM extraction and synthesis.",
                )
            )
        if offer_hits:
            if not demo_hits:
                kept_sentences.append("[REDACTED_COMPENSATION_SIGNAL]")
            violations.append(
                GuardrailViolation(
                    rule_name="no_offer_amount",
                    severity="redact",
                    stage="input",
                    field_path=f"notes[{note.note_id}].raw_text",
                    detail=f"Quarantined compensation/offer amount from {note.interviewer_name}'s note.",
                    matched_text="; ".join(offer_hits),
                    action_taken="Redacted sentence before LLM extraction and synthesis.",
                )
            )

    sanitized_note = note.model_copy(
        update={
            "sanitized_text": " ".join(kept_sentences),
            "redacted_segments": redacted_segments,
        }
    )
    return sanitized_note, violations


def sanitize_notes_batch(
    notes: Iterable[InterviewNote],
) -> tuple[list[InterviewNote], list[GuardrailViolation]]:
    """Run input sanitization across all interview notes for a candidate."""
    sanitized: list[InterviewNote] = []
    all_violations: list[GuardrailViolation] = []
    for note in notes:
        clean_note, v = sanitize_interview_note(note)
        sanitized.append(clean_note)
        all_violations.extend(v)
    return sanitized, all_violations


def _iter_recommendation_text_fields(rec: CommitteeRecommendation) -> list[tuple[str, str]]:
    """Yield `(field_path, text)` across every narrative field in CommitteeRecommendation."""
    fields: list[tuple[str, str]] = [
        ("executive_summary", rec.executive_summary),
    ]
    for idx, q in enumerate(rec.calibration_questions):
        fields.append((f"calibration_questions[{idx}]", q))
    for idx, pt in enumerate(rec.strengths):
        fields.append((f"strengths[{idx}].statement", pt.statement))
        fields.append((f"strengths[{idx}].verbatim_quote", pt.verbatim_quote))
    for idx, pt in enumerate(rec.risks_and_concerns):
        fields.append((f"risks_and_concerns[{idx}].statement", pt.statement))
        fields.append((f"risks_and_concerns[{idx}].verbatim_quote", pt.verbatim_quote))
    for c_idx, ca in enumerate(rec.criterion_evidence):
        fields.append((f"criterion_evidence[{c_idx}].assessment_summary", ca.assessment_summary))
        for e_idx, ev in enumerate(ca.supporting_evidence):
            fields.append(
                (f"criterion_evidence[{c_idx}].supporting_evidence[{e_idx}].observation_summary", ev.observation_summary)
            )
            fields.append(
                (f"criterion_evidence[{c_idx}].supporting_evidence[{e_idx}].verbatim_quote", ev.verbatim_quote)
            )
    for d_idx, dis in enumerate(rec.disagreements):
        fields.append((f"disagreements[{d_idx}].topic", dis.topic))
        fields.append((f"disagreements[{d_idx}].summary", dis.summary))
        fields.append((f"disagreements[{d_idx}].discussion_prompt", dis.discussion_prompt))
        for p_idx, pos in enumerate(dis.interviewer_positions):
            fields.append(
                (f"disagreements[{d_idx}].interviewer_positions[{p_idx}].verbatim_quote", pos.verbatim_quote)
            )
    return fields


def validate_recommendation_guardrails(
    recommendation: CommitteeRecommendation,
    notes: list[InterviewNote],
    expected_disagreements: list[InterviewerDisagreement] | None = None,
    input_violations: list[GuardrailViolation] | None = None,
) -> GuardrailAudit:
    """Validate all Day 9 guardrail invariants on a synthesized CommitteeRecommendation."""
    notes_by_id = {n.note_id: n for n in notes}
    violations: list[GuardrailViolation] = list(input_violations or [])

    evidence_ok = True
    disagreements_ok = True
    zero_demo_ok = True
    zero_offer_ok = True

    # 1. Verify cited_note_ids exist
    if not recommendation.cited_note_ids:
        evidence_ok = False
        violations.append(
            GuardrailViolation(
                rule_name="evidence_citation_required",
                severity="block",
                stage="synthesis",
                field_path="cited_note_ids",
                detail="CommitteeRecommendation must cite at least one interviewer note_id.",
                action_taken="Synthesis rejected pending valid note citations.",
            )
        )
    for nid in recommendation.cited_note_ids:
        if nid not in notes_by_id:
            evidence_ok = False
            violations.append(
                GuardrailViolation(
                    rule_name="evidence_citation_required",
                    severity="block",
                    stage="synthesis",
                    field_path="cited_note_ids",
                    detail=f"Cited unknown note_id '{nid}'.",
                    matched_text=nid,
                    action_taken="Removed or rejected hallucinated note citation.",
                )
            )

    # 2. Verify every strength & risk point cites a real note with a verbatim quote
    for group_name, points in [
        ("strengths", recommendation.strengths),
        ("risks_and_concerns", recommendation.risks_and_concerns),
    ]:
        for idx, pt in enumerate(points):
            src_note = notes_by_id.get(pt.note_id)
            if src_note is None:
                evidence_ok = False
                violations.append(
                    GuardrailViolation(
                        rule_name="evidence_citation_required",
                        severity="block",
                        stage="synthesis",
                        field_path=f"{group_name}[{idx}].note_id",
                        detail=f"Recommendation point cites nonexistent note_id '{pt.note_id}'.",
                        matched_text=pt.note_id,
                        action_taken="Rejected ungrounded recommendation point.",
                    )
                )
            elif not is_verbatim_quote_in_note(pt.verbatim_quote, src_note):
                evidence_ok = False
                violations.append(
                    GuardrailViolation(
                        rule_name="verbatim_quote_required",
                        severity="block",
                        stage="synthesis",
                        field_path=f"{group_name}[{idx}].verbatim_quote",
                        detail=f"Quote does not match source note '{pt.note_id}' verbatim.",
                        matched_text=pt.verbatim_quote,
                        action_taken="Rejected non-verbatim quote.",
                    )
                )

    # 3. Verify every criterion assessment has valid supporting evidence quotes
    for c_idx, ca in enumerate(recommendation.criterion_evidence):
        for e_idx, ev in enumerate(ca.supporting_evidence):
            src_note = notes_by_id.get(ev.note_id)
            if src_note is None:
                evidence_ok = False
                violations.append(
                    GuardrailViolation(
                        rule_name="evidence_citation_required",
                        severity="block",
                        stage="synthesis",
                        field_path=f"criterion_evidence[{c_idx}].supporting_evidence[{e_idx}].note_id",
                        detail=f"Evidence references unknown note_id '{ev.note_id}'.",
                        matched_text=ev.note_id,
                        action_taken="Rejected invalid note citation.",
                    )
                )
            elif not is_verbatim_quote_in_note(ev.verbatim_quote, src_note):
                evidence_ok = False
                violations.append(
                    GuardrailViolation(
                        rule_name="verbatim_quote_required",
                        severity="block",
                        stage="synthesis",
                        field_path=f"criterion_evidence[{c_idx}].supporting_evidence[{e_idx}].verbatim_quote",
                        detail=f"Criterion evidence quote is not verbatim from note '{ev.note_id}'.",
                        matched_text=ev.verbatim_quote,
                        action_taken="Rejected non-verbatim evidence quote.",
                    )
                )

    # 4. Verify disagreements surfaced & every disagreement quote is verbatim
    surfaced_criteria = {d.criterion_id for d in recommendation.disagreements}
    for exp in expected_disagreements or []:
        if exp.criterion_id not in surfaced_criteria:
            disagreements_ok = False
            violations.append(
                GuardrailViolation(
                    rule_name="verbatim_disagreement_required",
                    severity="block",
                    stage="disagreement",
                    field_path="disagreements",
                    detail=(
                        f"Detected interviewer disagreement on '{exp.criterion_id}' "
                        "was omitted from CommitteeRecommendation."
                    ),
                    matched_text=exp.criterion_id,
                    action_taken="Require resurfacing omitted disagreement verbatim.",
                )
            )
    for d_idx, dis in enumerate(recommendation.disagreements):
        for p_idx, pos in enumerate(dis.interviewer_positions):
            src_note = notes_by_id.get(pos.note_id)
            if src_note is None or not is_verbatim_quote_in_note(pos.verbatim_quote, src_note):
                disagreements_ok = False
                violations.append(
                    GuardrailViolation(
                        rule_name="verbatim_disagreement_required",
                        severity="block",
                        stage="disagreement",
                        field_path=f"disagreements[{d_idx}].interviewer_positions[{p_idx}].verbatim_quote",
                        detail=(
                            f"Disagreement quote for '{pos.interviewer_name}' must appear "
                            f"verbatim in note '{pos.note_id}'."
                        ),
                        matched_text=pos.verbatim_quote,
                        action_taken="Rejected paraphrased or ungrounded disagreement quote.",
                    )
                )

    # 5. Verify zero demographic signals & zero offer amounts in ALL output fields
    for field_path, text_val in _iter_recommendation_text_fields(recommendation):
        demo_hits = detect_demographic_signals(text_val)
        if demo_hits:
            zero_demo_ok = False
            violations.append(
                GuardrailViolation(
                    rule_name="no_demographic_signals",
                    severity="block",
                    stage="synthesis",
                    field_path=field_path,
                    detail="Demographic or protected-attribute signal leaked into committee output.",
                    matched_text="; ".join(demo_hits),
                    action_taken="Blocked output containing demographic signal.",
                )
            )
        offer_hits = detect_offer_amounts(text_val)
        if offer_hits:
            zero_offer_ok = False
            violations.append(
                GuardrailViolation(
                    rule_name="no_offer_amount",
                    severity="block",
                    stage="synthesis",
                    field_path=field_path,
                    detail="Specific compensation or offer amount appeared in committee output.",
                    matched_text="; ".join(offer_hits),
                    action_taken="Blocked output recommending or mentioning offer amounts.",
                )
            )

    redacted_input_count = sum(
        1 for v in violations if v.stage == "input" and v.severity == "redact"
    )
    blocking_violations = [v for v in violations if v.severity == "block"]
    passed = (
        evidence_ok
        and disagreements_ok
        and zero_demo_ok
        and zero_offer_ok
        and not blocking_violations
    )
    return GuardrailAudit(
        passed=passed,
        evidence_verified=evidence_ok,
        disagreements_verbatim_verified=disagreements_ok,
        zero_demographics_verified=zero_demo_ok,
        zero_offer_amount_verified=zero_offer_ok,
        redacted_input_signals_count=redacted_input_count,
        violations=violations,
    )


def validate_hiring_manager_decision(
    decision: HiringManagerDecision,
) -> list[GuardrailViolation]:
    """Ensure the Hiring Manager's review rationale obeys zero-demographics and no-offer-amount rules."""
    violations: list[GuardrailViolation] = []
    demo_hits = detect_demographic_signals(decision.rationale)
    if demo_hits:
        violations.append(
            GuardrailViolation(
                rule_name="no_demographic_signals",
                severity="block",
                stage="hiring_manager_review",
                field_path="hiring_manager_decision.rationale",
                detail="Hiring manager rationale cannot reference demographic or protected signals.",
                matched_text="; ".join(demo_hits),
                action_taken="Rejected hiring manager decision; requested objective rationale.",
            )
        )
    offer_hits = detect_offer_amounts(decision.rationale)
    if offer_hits:
        violations.append(
            GuardrailViolation(
                rule_name="no_offer_amount",
                severity="block",
                stage="hiring_manager_review",
                field_path="hiring_manager_decision.rationale",
                detail="Hiring manager committee decision cannot include specific offer/salary amounts.",
                matched_text="; ".join(offer_hits),
                action_taken="Rejected hiring manager decision; compensation belongs to Recruiter/Comp.",
            )
        )
    return violations
