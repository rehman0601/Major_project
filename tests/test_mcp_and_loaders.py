"""Tests for custom MCP stdio server, LangChain Document Loaders, and @tool utilities."""

from __future__ import annotations

import json

import pytest

from greenhouse_debrief.data_store import GreenhouseDataStore
from greenhouse_debrief.guardrails import sanitize_notes_batch
from greenhouse_debrief.langchain_tools import (
    compare_interviewers_tool,
    extract_interviewer_evidence_tool,
    search_candidate_notes_tool,
)
from greenhouse_debrief.loaders import GreenhouseNoteDocumentLoader, RoleRubricDocumentLoader
from greenhouse_debrief.mcp_client import (
    fetch_debrief_packet_via_mcp_async,
    list_mcp_tools_async,
)


@pytest.mark.asyncio
async def test_custom_mcp_server_stdio_tools_and_packet() -> None:
    tools = await list_mcp_tools_async()
    expected_tools = {
        "list_candidates",
        "get_candidate_profile",
        "get_interview_notes",
        "search_interview_notes",
        "get_scorecards",
        "list_role_rubrics",
        "get_role_rubric",
        "get_candidate_debrief_packet",
    }
    assert expected_tools.issubset(set(tools))

    profile, rubric, notes, scorecards = await fetch_debrief_packet_via_mcp_async("cand_02")
    assert profile.candidate_name == "Elena Vance"
    assert rubric.role_id == "swe_backend_l5"
    assert len(notes) == 5
    assert len(scorecards) == 5


def test_langchain_document_loaders_and_splitting() -> None:
    store = GreenhouseDataStore()
    rubric = store.get_rubric("swe_backend_l5")
    notes = store.get_notes("cand_01")
    scorecards = store.get_scorecards("cand_01")
    sanitized, _ = sanitize_notes_batch(notes)

    note_loader = GreenhouseNoteDocumentLoader(sanitized, scorecards, use_sanitized=True)
    chunks = note_loader.load_and_split_notes(chunk_size=260, chunk_overlap=40)
    assert len(chunks) >= len(notes)
    assert all(doc.metadata["candidate_id"] == "cand_01" for doc in chunks)
    assert all(doc.metadata["doc_type"] == "interview_note" for doc in chunks)

    rubric_docs = RoleRubricDocumentLoader(rubric).load()
    assert len(rubric_docs) == len(rubric.criteria)
    assert all(doc.metadata["doc_type"] == "role_rubric_criterion" for doc in rubric_docs)


def test_langchain_extraction_comparison_and_search_tools() -> None:
    ev_json = extract_interviewer_evidence_tool.invoke(
        {"candidate_id": "cand_02", "criterion_id": "coding_reliability"}
    )
    ev_items = json.loads(ev_json)
    assert len(ev_items) >= 2

    dis_json = compare_interviewers_tool.invoke({"candidate_id": "cand_02"})
    dis_items = json.loads(dis_json)
    dis_criteria = {d["criterion_id"] for d in dis_items}
    assert {"coding_reliability", "debugging_operations"} == dis_criteria

    search_json = search_candidate_notes_tool.invoke(
        {"candidate_id": "cand_01", "query": "Kafka idempotency"}
    )
    hits = json.loads(search_json)
    assert len(hits) >= 1
    assert any("note_c01_int1" == h["note_id"] for h in hits)
