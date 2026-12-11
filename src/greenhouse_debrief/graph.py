"""LangGraph 5-stage Structured Interview Debrief State Machine.

Exact state machine stages required by the specification:
  load-notes -> extract-per-criterion-evidence -> identify-interviewer-disagreements
  -> synthesize-recommendation -> hiring-manager-review (before offer decision)

Syllabus mapping: Days 6 (Pydantic AI), 7 (Memory), 8 (LangGraph + MCP), 9 (Guardrails).
"""

from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any, Literal, TypedDict
from uuid import uuid4

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from greenhouse_debrief.data_store import get_data_store
from greenhouse_debrief.guardrails import (
    check_user_prompt_guardrails,
    sanitize_notes_batch,
    validate_hiring_manager_decision,
)
from greenhouse_debrief.langchain_tools import (
    extract_all_evidence_per_criterion,
    identify_disagreements_from_evidence,
)
from greenhouse_debrief.loaders import (
    GreenhouseNoteDocumentLoader,
    RoleRubricDocumentLoader,
)
from greenhouse_debrief.mcp_client import fetch_debrief_packet_via_mcp
from greenhouse_debrief.memory import DebriefMemoryStore
from greenhouse_debrief.pydantic_agent import (
    DebriefAgentDeps,
    run_committee_synthesis_async,
)
from greenhouse_debrief.schemas import (
    CandidateProfile,
    CommitteeRecommendation,
    DebriefAuditEvent,
    EvidencePoint,
    GuardrailViolation,
    HiringManagerDecision,
    InterviewNote,
    InterviewerDisagreement,
    RecommendationTier,
    RoleRubric,
    Scorecard,
)


def _run_async(coro: Any) -> Any:
    """Safely execute an async coroutine from a synchronous LangGraph node."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


class DebriefGraphState(TypedDict, total=False):
    """Serializable state carried across all 5 LangGraph debrief nodes."""

    candidate_id: str
    thread_id: str
    provider: str
    model_name: str | None
    use_mcp: bool
    user_instruction: str

    status: str
    current_node: str
    offer_gate_cleared: bool

    profile: dict[str, Any]
    rubric: dict[str, Any]
    raw_notes: list[dict[str, Any]]
    sanitized_notes: list[dict[str, Any]]
    scorecards: list[dict[str, Any]]
    note_chunks: list[dict[str, Any]]
    rubric_docs: list[dict[str, Any]]

    input_violations: list[dict[str, Any]]
    evidence_by_criterion: dict[str, list[dict[str, Any]]]
    disagreements: list[dict[str, Any]]
    recommendation: dict[str, Any]
    synthesis_backend: str

    hiring_manager_decision: dict[str, Any] | None
    hm_violations: list[dict[str, Any]]
    audit_trail: list[dict[str, Any]]


def _append_audit(
    state: DebriefGraphState,
    node: str,
    message: str,
    details: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    trail = list(state.get("audit_trail") or [])
    event = DebriefAuditEvent(node=node, message=message, details=details or {})
    trail.append(event.model_dump(mode="json"))
    return trail


# ---------------------------------------------------------------------------
# Node 1: load-notes
# ---------------------------------------------------------------------------


def load_notes_node(state: DebriefGraphState) -> dict[str, Any]:
    """Load interview notes, scorecards, and rubric via MCP, run input guardrails, and chunk docs."""
    candidate_id = state["candidate_id"]
    user_instruction = (state.get("user_instruction") or "").strip()

    if user_instruction:
        prompt_violations = check_user_prompt_guardrails(user_instruction)
        if prompt_violations:
            return {
                "current_node": "load-notes",
                "status": "blocked_by_guardrail",
                "offer_gate_cleared": False,
                "input_violations": [v.model_dump(mode="json") for v in prompt_violations],
                "audit_trail": _append_audit(
                    state,
                    "load-notes",
                    "Blocked unsafe user instruction violating demographic or offer-amount guardrails.",
                    {"violations": len(prompt_violations)},
                ),
            }

    use_mcp = state.get("use_mcp", True)
    if use_mcp:
        profile, rubric, raw_notes, scorecards = fetch_debrief_packet_via_mcp(candidate_id)
        source_label = "mcp_stdio_server"
    else:
        store = get_data_store()
        profile = store.get_candidate(candidate_id)
        rubric = store.get_rubric(profile.role_id)
        raw_notes = store.get_notes(candidate_id)
        scorecards = store.get_scorecards(candidate_id)
        source_label = "local_data_store"

    sanitized_notes, input_violations = sanitize_notes_batch(raw_notes)

    note_loader = GreenhouseNoteDocumentLoader(
        notes=sanitized_notes,
        scorecards=scorecards,
        use_sanitized=True,
    )
    note_chunks = note_loader.load_and_split_notes()
    rubric_docs = RoleRubricDocumentLoader(rubric).load()

    return {
        "current_node": "load-notes",
        "status": "notes_loaded",
        "offer_gate_cleared": False,
        "profile": profile.model_dump(mode="json"),
        "rubric": rubric.model_dump(mode="json"),
        "raw_notes": [n.model_dump(mode="json") for n in raw_notes],
        "sanitized_notes": [n.model_dump(mode="json") for n in sanitized_notes],
        "scorecards": [s.model_dump(mode="json") for s in scorecards],
        "note_chunks": [
            {"page_content": d.page_content, "metadata": d.metadata} for d in note_chunks
        ],
        "rubric_docs": [
            {"page_content": d.page_content, "metadata": d.metadata} for d in rubric_docs
        ],
        "input_violations": [v.model_dump(mode="json") for v in input_violations],
        "audit_trail": _append_audit(
            state,
            "load-notes",
            f"Loaded {len(raw_notes)} interview notes and {len(scorecards)} scorecards via {source_label}; "
            f"quarantined {len(input_violations)} non-rubric segment(s) and created {len(note_chunks)} LangChain doc chunks.",
            {
                "source": source_label,
                "notes_count": len(raw_notes),
                "chunks_count": len(note_chunks),
                "redacted_count": len(input_violations),
            },
        ),
    }


def _route_after_load(state: DebriefGraphState) -> Literal["extract-per-criterion-evidence", "__end__"]:
    if state.get("status") == "blocked_by_guardrail":
        return "__end__"
    return "extract-per-criterion-evidence"


# ---------------------------------------------------------------------------
# Node 2: extract-per-criterion-evidence
# ---------------------------------------------------------------------------


def extract_per_criterion_evidence_node(state: DebriefGraphState) -> dict[str, Any]:
    """Extract per-interviewer verbatim evidence mapped to every rubric criterion."""
    rubric = RoleRubric(**state["rubric"])
    sanitized_notes = [InterviewNote(**n) for n in state["sanitized_notes"]]
    scorecards = [Scorecard(**s) for s in state["scorecards"]]

    evidence_map = extract_all_evidence_per_criterion(
        notes=sanitized_notes,
        scorecards=scorecards,
        rubric=rubric,
    )
    serialized = {
        cid: [ev.model_dump(mode="json") for ev in pts]
        for cid, pts in evidence_map.items()
    }
    total_points = sum(len(pts) for pts in evidence_map.values())

    return {
        "current_node": "extract-per-criterion-evidence",
        "status": "evidence_extracted",
        "evidence_by_criterion": serialized,
        "audit_trail": _append_audit(
            state,
            "extract-per-criterion-evidence",
            f"Extracted {total_points} verbatim-grounded evidence points across {len(rubric.criteria)} rubric criteria.",
            {"evidence_points": total_points, "criteria_count": len(rubric.criteria)},
        ),
    }


# ---------------------------------------------------------------------------
# Node 3: identify-interviewer-disagreements
# ---------------------------------------------------------------------------


def identify_interviewer_disagreements_node(state: DebriefGraphState) -> dict[str, Any]:
    """Compare interviewers per criterion and surface score or polarity splits verbatim."""
    rubric = RoleRubric(**state["rubric"])
    sanitized_notes = [InterviewNote(**n) for n in state["sanitized_notes"]]
    scorecards = [Scorecard(**s) for s in state["scorecards"]]
    evidence_map = {
        cid: [EvidencePoint(**ev) for ev in pts]
        for cid, pts in state["evidence_by_criterion"].items()
    }

    disagreements = identify_disagreements_from_evidence(
        evidence_by_criterion=evidence_map,
        notes=sanitized_notes,
        scorecards=scorecards,
        rubric=rubric,
    )

    return {
        "current_node": "identify-interviewer-disagreements",
        "status": "disagreements_identified",
        "disagreements": [d.model_dump(mode="json") for d in disagreements],
        "audit_trail": _append_audit(
            state,
            "identify-interviewer-disagreements",
            f"Surfaced {len(disagreements)} cross-interviewer disagreement(s) with verbatim quotes.",
            {"disagreement_criteria": [d.criterion_id for d in disagreements]},
        ),
    }


# ---------------------------------------------------------------------------
# Node 4: synthesize-recommendation
# ---------------------------------------------------------------------------


def synthesize_recommendation_node(state: DebriefGraphState) -> dict[str, Any]:
    """Synthesize typed Pydantic AI CommitteeRecommendation and run Day 9 guardrail audit."""
    profile = CandidateProfile(**state["profile"])
    rubric = RoleRubric(**state["rubric"])
    sanitized_notes = [InterviewNote(**n) for n in state["sanitized_notes"]]
    scorecards = [Scorecard(**s) for s in state["scorecards"]]
    evidence_map = {
        cid: [EvidencePoint(**ev) for ev in pts]
        for cid, pts in state["evidence_by_criterion"].items()
    }
    disagreements = [InterviewerDisagreement(**d) for d in state["disagreements"]]
    input_violations = [GuardrailViolation(**v) for v in state.get("input_violations", [])]

    deps = DebriefAgentDeps(
        profile=profile,
        rubric=rubric,
        sanitized_notes=sanitized_notes,
        scorecards=scorecards,
        evidence_by_criterion=evidence_map,
        detected_disagreements=disagreements,
        input_violations=input_violations,
    )
    rec, backend = _run_async(
        run_committee_synthesis_async(
            deps=deps,
            provider=state.get("provider", "auto"),
            model_name=state.get("model_name"),
        )
    )

    audit = rec.guardrail_audit
    return {
        "current_node": "synthesize-recommendation",
        "status": "awaiting_hiring_manager_review",
        "recommendation": rec.model_dump(mode="json"),
        "synthesis_backend": backend,
        "audit_trail": _append_audit(
            state,
            "synthesize-recommendation",
            f"Synthesized CommitteeRecommendation tier='{rec.overall_recommendation_tier.value}' "
            f"(score={rec.weighted_rubric_score:.2f}/4.00) via {backend}; guardrail_passed={bool(audit and audit.passed)}.",
            {
                "tier": rec.overall_recommendation_tier.value,
                "weighted_score": rec.weighted_rubric_score,
                "backend": backend,
                "guardrail_passed": bool(audit and audit.passed),
            },
        ),
    }


# ---------------------------------------------------------------------------
# Node 5: hiring-manager-review (Human-in-the-loop before offer decision)
# ---------------------------------------------------------------------------


def hiring_manager_review_node(state: DebriefGraphState) -> dict[str, Any]:
    """Pause via LangGraph interrupt() for Hiring Manager review before offer decision."""
    rec = CommitteeRecommendation(**state["recommendation"])

    review_request = {
        "candidate_id": rec.candidate_id,
        "candidate_name": rec.candidate_name,
        "role_title": rec.role_title,
        "recommended_tier": rec.overall_recommendation_tier.value,
        "weighted_rubric_score": rec.weighted_rubric_score,
        "disagreements_count": len(rec.disagreements),
        "calibration_questions": rec.calibration_questions,
        "previous_violations": state.get("hm_violations") or [],
        "message": (
            "Hiring Manager review required before advancing to offer stage. "
            "Review all verbatim disagreements and submit an objective decision without "
            "demographic signals or specific offer amounts."
        ),
    }
    hm_payload = interrupt(review_request)

    decision = HiringManagerDecision(
        decision_id=f"hm_{uuid4().hex[:10]}",
        candidate_id=rec.candidate_id,
        reviewer_name=str(hm_payload.get("reviewer_name", "Hiring Manager")).strip() or "Hiring Manager",
        action=hm_payload.get("action", "hold_for_calibration_meeting"),
        final_tier=RecommendationTier(
            hm_payload.get("final_tier", rec.overall_recommendation_tier.value)
        ),
        rationale=str(hm_payload.get("rationale", "")).strip(),
        addressed_disagreement_ids=list(
            hm_payload.get("addressed_disagreement_ids")
            or [d.disagreement_id for d in rec.disagreements]
        ),
        decided_at=datetime.now(timezone.utc).isoformat(),
    )

    hm_violations = validate_hiring_manager_decision(decision)
    if hm_violations:
        decision = decision.model_copy(update={"guardrail_passed": False})
        return {
            "current_node": "hiring-manager-review",
            "status": "review_blocked_by_guardrail",
            "offer_gate_cleared": False,
            "hiring_manager_decision": decision.model_dump(mode="json"),
            "hm_violations": [v.model_dump(mode="json") for v in hm_violations],
            "audit_trail": _append_audit(
                state,
                "hiring-manager-review",
                "Blocked Hiring Manager decision violating no-demographics or no-offer-amount guardrails.",
                {"violations": [v.rule_name for v in hm_violations]},
            ),
        }

    offer_cleared = (
        decision.action == "approve_for_offer_stage"
        and bool(rec.guardrail_audit and rec.guardrail_audit.passed)
    )
    return {
        "current_node": "hiring-manager-review",
        "status": "completed",
        "offer_gate_cleared": offer_cleared,
        "hiring_manager_decision": decision.model_dump(mode="json"),
        "hm_violations": [],
        "audit_trail": _append_audit(
            state,
            "hiring-manager-review",
            f"Hiring Manager '{decision.reviewer_name}' recorded '{decision.action}' "
            f"(final_tier={decision.final_tier.value}, offer_gate_cleared={offer_cleared}).",
            {
                "action": decision.action,
                "final_tier": decision.final_tier.value,
                "offer_gate_cleared": offer_cleared,
            },
        ),
    }


def _route_after_hm_review(
    state: DebriefGraphState,
) -> Literal["hiring-manager-review", "__end__"]:
    if state.get("status") == "review_blocked_by_guardrail":
        return "hiring-manager-review"
    return "__end__"


def build_debrief_graph(checkpointer: Any | None = None) -> Any:
    """Compile the 5-stage Greenhouse Interview Debrief LangGraph state machine."""
    builder = StateGraph(DebriefGraphState)
    builder.add_node("load-notes", load_notes_node)
    builder.add_node("extract-per-criterion-evidence", extract_per_criterion_evidence_node)
    builder.add_node("identify-interviewer-disagreements", identify_interviewer_disagreements_node)
    builder.add_node("synthesize-recommendation", synthesize_recommendation_node)
    builder.add_node("hiring-manager-review", hiring_manager_review_node)

    builder.add_edge(START, "load-notes")
    builder.add_conditional_edges(
        "load-notes",
        _route_after_load,
        {
            "extract-per-criterion-evidence": "extract-per-criterion-evidence",
            "__end__": END,
        },
    )
    builder.add_edge("extract-per-criterion-evidence", "identify-interviewer-disagreements")
    builder.add_edge("identify-interviewer-disagreements", "synthesize-recommendation")
    builder.add_edge("synthesize-recommendation", "hiring-manager-review")
    builder.add_conditional_edges(
        "hiring-manager-review",
        _route_after_hm_review,
        {
            "hiring-manager-review": "hiring-manager-review",
            "__end__": END,
        },
    )

    return builder.compile(checkpointer=checkpointer)


# ---------------------------------------------------------------------------
# High-level Service Helpers (for CLI, Streamlit UI, and Evaluation)
# ---------------------------------------------------------------------------


def _sync_session_memory(memory: DebriefMemoryStore | None, state: dict[str, Any]) -> None:
    if memory is None:
        return
    rec = state.get("recommendation") or {}
    profile = state.get("profile") or {}
    hm = state.get("hiring_manager_decision") or {}
    audit = rec.get("guardrail_audit") or {}
    memory.record_session(
        thread_id=state["thread_id"],
        candidate_id=state["candidate_id"],
        candidate_name=profile.get("candidate_name", state["candidate_id"]),
        role_title=profile.get("role_title", "Unknown Role"),
        provider=state.get("provider", "auto"),
        status=state.get("status", "unknown"),
        recommended_tier=rec.get("overall_recommendation_tier"),
        final_tier=hm.get("final_tier") or rec.get("overall_recommendation_tier"),
        disagreements_count=len(state.get("disagreements") or []),
        redacted_signals_count=len(state.get("input_violations") or []),
        offer_gate_cleared=bool(state.get("offer_gate_cleared", False)),
        audit_summary=audit,
    )


def start_debrief_session(
    candidate_id: str,
    *,
    thread_id: str | None = None,
    provider: str = "auto",
    model_name: str | None = None,
    use_mcp: bool = True,
    user_instruction: str = "",
    memory: DebriefMemoryStore | None = None,
) -> dict[str, Any]:
    """Run nodes 1-4 and pause at `hiring-manager-review` (unless blocked by input guardrail)."""
    tid = thread_id or f"debrief-{candidate_id}-{uuid4().hex[:8]}"
    checkpointer = memory.checkpointer if memory is not None else None
    if checkpointer is None:
        from langgraph.checkpoint.memory import MemorySaver

        checkpointer = MemorySaver()

    graph = build_debrief_graph(checkpointer=checkpointer)
    config = {"configurable": {"thread_id": tid}}
    initial_state: DebriefGraphState = {
        "candidate_id": candidate_id,
        "thread_id": tid,
        "provider": provider,
        "model_name": model_name,
        "use_mcp": use_mcp,
        "user_instruction": user_instruction,
        "audit_trail": [],
    }
    result = graph.invoke(initial_state, config=config)
    snap = graph.get_state(config)
    merged = dict(snap.values or result)
    merged["thread_id"] = tid
    merged["is_interrupted"] = bool(snap.tasks and any(t.interrupts for t in snap.tasks))
    _sync_session_memory(memory, merged)
    return merged


def submit_hiring_manager_review(
    thread_id: str,
    *,
    reviewer_name: str,
    action: Literal[
        "approve_for_offer_stage",
        "hold_for_calibration_meeting",
        "request_follow_up_round",
        "decline_candidate",
    ],
    final_tier: str,
    rationale: str,
    addressed_disagreement_ids: list[str] | None = None,
    memory: DebriefMemoryStore,
) -> dict[str, Any]:
    """Resume an interrupted debrief thread at `hiring-manager-review` with HM's decision."""
    graph = build_debrief_graph(checkpointer=memory.checkpointer)
    config = {"configurable": {"thread_id": thread_id}}
    payload = {
        "reviewer_name": reviewer_name,
        "action": action,
        "final_tier": final_tier,
        "rationale": rationale,
        "addressed_disagreement_ids": addressed_disagreement_ids,
    }
    result = graph.invoke(Command(resume=payload), config=config)
    snap = graph.get_state(config)
    merged = dict(snap.values or result)
    merged["thread_id"] = thread_id
    merged["is_interrupted"] = bool(snap.tasks and any(t.interrupts for t in snap.tasks))
    _sync_session_memory(memory, merged)
    return merged


def load_debrief_thread_state(
    thread_id: str,
    memory: DebriefMemoryStore,
) -> dict[str, Any] | None:
    """Restore a saved debrief state snapshot from persistent SQLite memory."""
    graph = build_debrief_graph(checkpointer=memory.checkpointer)
    config = {"configurable": {"thread_id": thread_id}}
    snap = graph.get_state(config)
    if not snap or not snap.values:
        return None
    merged = dict(snap.values)
    merged["thread_id"] = thread_id
    merged["is_interrupted"] = bool(snap.tasks and any(t.interrupts for t in snap.tasks))
    return merged
