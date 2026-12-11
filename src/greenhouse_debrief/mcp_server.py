"""Custom MCP Server exposing Greenhouse interview notes, scorecards, and role rubrics.

Built with the official `mcp` v2 SDK (`MCPServer` over stdio/HTTP).
Syllabus mapping: Day 8 (LangGraph + MCP).
"""

from __future__ import annotations

import argparse
import json
from typing import Any

from mcp.server.mcpserver import MCPServer

from greenhouse_debrief.data_store import get_data_store

mcp = MCPServer(
    name="greenhouse-interview-server",
    instructions=(
        "Exposes Greenhouse interview notes, interviewer scorecards, and role rubrics "
        "for structured, auditable hiring committee debrief synthesis."
    ),
)


@mcp.tool()
def list_candidates(role_id: str | None = None) -> list[dict[str, Any]]:
    """List candidates ready for debrief, optionally filtered by role_id."""
    store = get_data_store()
    return [c.model_dump(mode="json") for c in store.list_candidates(role_id=role_id)]


@mcp.tool()
def get_candidate_profile(candidate_id: str) -> dict[str, Any]:
    """Fetch non-demographic candidate metadata for a candidate_id."""
    return get_data_store().get_candidate(candidate_id).model_dump(mode="json")


@mcp.tool()
def get_interview_notes(candidate_id: str) -> list[dict[str, Any]]:
    """Fetch all free-form interviewer notes for a candidate."""
    return [n.model_dump(mode="json") for n in get_data_store().get_notes(candidate_id)]


@mcp.tool()
def search_interview_notes(candidate_id: str, query: str) -> list[dict[str, Any]]:
    """Search a candidate's interviewer notes by keyword and return matching notes."""
    terms = [t.strip().lower() for t in query.split() if t.strip()]
    notes = get_data_store().get_notes(candidate_id)
    matches: list[dict[str, Any]] = []
    for note in notes:
        haystack = f"{note.round_name} {note.interviewer_name} {note.raw_text}".lower()
        if not terms or any(term in haystack for term in terms):
            matches.append(note.model_dump(mode="json"))
    return matches


@mcp.tool()
def get_scorecards(candidate_id: str) -> list[dict[str, Any]]:
    """Fetch all interviewer scorecards for a candidate."""
    return [s.model_dump(mode="json") for s in get_data_store().get_scorecards(candidate_id)]


@mcp.tool()
def list_role_rubrics() -> list[dict[str, Any]]:
    """List all Greenhouse role rubrics with their criteria and weights."""
    return [r.model_dump(mode="json") for r in get_data_store().list_rubrics()]


@mcp.tool()
def get_role_rubric(role_id: str) -> dict[str, Any]:
    """Fetch the complete rubric for a specific role_id."""
    return get_data_store().get_rubric(role_id).model_dump(mode="json")


@mcp.tool()
def get_candidate_debrief_packet(candidate_id: str) -> dict[str, Any]:
    """Fetch profile, role rubric, all 5 interviewer notes, and scorecards for a candidate."""
    return get_data_store().get_debrief_packet(candidate_id)


@mcp.resource("greenhouse://candidates")
def resource_candidates() -> str:
    """MCP resource listing all debrief-ready candidates."""
    return json.dumps(list_candidates(), indent=2)


@mcp.resource("greenhouse://rubrics")
def resource_rubrics() -> str:
    """MCP resource listing all role rubrics."""
    return json.dumps(list_role_rubrics(), indent=2)


@mcp.resource("greenhouse://rubric/{role_id}")
def resource_rubric(role_id: str) -> str:
    """MCP resource returning a specific role rubric JSON."""
    return json.dumps(get_role_rubric(role_id), indent=2)


@mcp.resource("greenhouse://candidate/{candidate_id}/notes")
def resource_candidate_notes(candidate_id: str) -> str:
    """MCP resource returning all interview notes for a candidate."""
    return json.dumps(get_interview_notes(candidate_id), indent=2)


@mcp.resource("greenhouse://candidate/{candidate_id}/scorecards")
def resource_candidate_scorecards(candidate_id: str) -> str:
    """MCP resource returning all scorecards for a candidate."""
    return json.dumps(get_scorecards(candidate_id), indent=2)


def main() -> None:
    """CLI entrypoint to run the Greenhouse MCP server."""
    parser = argparse.ArgumentParser(description="Greenhouse Interview Data MCP Server")
    parser.add_argument(
        "--transport",
        choices=["stdio", "sse", "streamable-http"],
        default="stdio",
        help="MCP transport protocol (default: stdio)",
    )
    args = parser.parse_args()
    mcp.run(transport=args.transport)


if __name__ == "__main__":
    main()
