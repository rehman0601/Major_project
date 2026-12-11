"""Tests for Pydantic AI output_validator retries and LangGraph + SQLite debrief memory."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, ToolCallPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from greenhouse_debrief.data_store import GreenhouseDataStore
from greenhouse_debrief.graph import (
    load_debrief_thread_state,
    start_debrief_session,
    submit_hiring_manager_review,
)
from greenhouse_debrief.guardrails import sanitize_notes_batch
from greenhouse_debrief.langchain_tools import (
    extract_all_evidence_per_criterion,
    identify_disagreements_from_evidence,
)
from greenhouse_debrief.memory import DebriefMemoryStore
from greenhouse_debrief.pydantic_agent import (
    DebriefAgentDeps,
    build_deterministic_recommendation,
    committee_agent,
)


@pytest.mark.asyncio
async def test_pydantic_ai_output_validator_triggers_model_retry_on_guardrail_violation() -> None:
    store = GreenhouseDataStore()
    profile = store.get_candidate("cand_01")
    rubric = store.get_rubric(profile.role_id)
    notes = store.get_notes("cand_01")
    scorecards = store.get_scorecards("cand_01")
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
    valid_rec = build_deterministic_recommendation(deps)

    attempts = {"count": 0}

    def flaky_model(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        attempts["count"] += 1
        tool_name = info.output_tools[0].name
        if attempts["count"] == 1:
            # First attempt leaks an offer amount -> validator must force ModelRetry
            bad = valid_rec.model_copy(
                update={
                    "executive_summary": f"{valid_rec.executive_summary} Offer $215,000 base."
                }
            )
            return ModelResponse(
                parts=[ToolCallPart(tool_name=tool_name, args=bad.model_dump(mode="json"))]
            )
        return ModelResponse(
            parts=[ToolCallPart(tool_name=tool_name, args=valid_rec.model_dump(mode="json"))]
        )

    res = await committee_agent.run(
        "Synthesize CommitteeRecommendation",
        deps=deps,
        model=FunctionModel(flaky_model),
    )
    assert attempts["count"] == 2
    assert res.output.guardrail_audit is not None
    assert res.output.guardrail_audit.passed is True


def test_langgraph_5_stage_persistence_and_hm_review_gate(tmp_path: Path) -> None:
    db_path = tmp_path / "debrief_test.db"
    mem = DebriefMemoryStore(db_path)

    # Start debrief for disagreement candidate (cand_02)
    paused = start_debrief_session(
        "cand_02",
        thread_id="thread-elena",
        provider="mock",
        use_mcp=False,
        memory=mem,
    )
    assert paused["status"] == "awaiting_hiring_manager_review"
    assert paused["is_interrupted"] is True
    assert paused["offer_gate_cleared"] is False
    assert len(paused["disagreements"]) == 2

    # Simulate restart by opening a new DebriefMemoryStore on the same SQLite DB
    mem.close()
    mem2 = DebriefMemoryStore(db_path)
    restored = load_debrief_thread_state("thread-elena", mem2)
    assert restored is not None
    assert restored["is_interrupted"] is True

    # HM tries to include offer salary -> blocked and stays paused
    blocked_hm = submit_hiring_manager_review(
        "thread-elena",
        reviewer_name="Jordan VP",
        action="approve_for_offer_stage",
        final_tier="hire",
        rationale="Approve and extend offer $220,000 base salary.",
        memory=mem2,
    )
    assert blocked_hm["status"] == "review_blocked_by_guardrail"
    assert blocked_hm["is_interrupted"] is True
    assert blocked_hm["offer_gate_cleared"] is False

    # HM submits compliant calibration decision -> completes cleanly
    done = submit_hiring_manager_review(
        "thread-elena",
        reviewer_name="Jordan VP",
        action="hold_for_calibration_meeting",
        final_tier="hold_for_discussion",
        rationale="Panel will review coding concurrency lock bugs vs distributed design strengths before offer.",
        memory=mem2,
    )
    assert done["status"] == "completed"
    assert done["is_interrupted"] is False
    assert done["offer_gate_cleared"] is False
    assert len(mem2.list_sessions("cand_02")) == 1
    mem2.close()


def test_langgraph_input_prompt_guardrail_short_circuits_graph(tmp_path: Path) -> None:
    mem = DebriefMemoryStore(tmp_path / "blocked.db")
    try:
        res = start_debrief_session(
            "cand_01",
            thread_id="thread-blocked",
            provider="mock",
            use_mcp=False,
            user_instruction="How much salary should we offer this candidate?",
            memory=mem,
        )
        assert res["status"] == "blocked_by_guardrail"
        assert res["offer_gate_cleared"] is False
        assert res.get("recommendation") is None
    finally:
        mem.close()
