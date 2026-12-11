"""MCP stdio client helper to retrieve Greenhouse interview packets from the MCP server."""

from __future__ import annotations

import asyncio
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Coroutine, TypeVar

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from greenhouse_debrief.config import PROJECT_ROOT
from greenhouse_debrief.schemas import (
    CandidateProfile,
    InterviewNote,
    RoleRubric,
    Scorecard,
)

T = TypeVar("T")


def _run_coro_sync(coro: Coroutine[Any, Any, T]) -> T:
    """Run an async coroutine safely whether or not an event loop is already running."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


def _server_params() -> StdioServerParameters:
    env = dict(os.environ)
    src_path = str(PROJECT_ROOT / "src")
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{src_path}{os.pathsep}{existing_pp}" if existing_pp else src_path
    return StdioServerParameters(
        command=sys.executable,
        args=["-m", "greenhouse_debrief.mcp_server", "--transport", "stdio"],
        env=env,
        cwd=str(Path(PROJECT_ROOT)),
    )


def _extract_tool_json(result: Any) -> Any:
    """Parse structuredContent or JSON text blocks returned by MCP call_tool."""
    structured = getattr(result, "structuredContent", None)
    if structured is not None:
        if isinstance(structured, dict) and "result" in structured and len(structured) == 1:
            return structured["result"]
        return structured

    texts: list[str] = []
    for block in getattr(result, "content", []) or []:
        text = getattr(block, "text", None)
        if text:
            texts.append(text)
    if not texts:
        return {}
    if len(texts) == 1:
        return json.loads(texts[0])
    return [json.loads(t) for t in texts]


async def _fetch_packet_via_mcp_async(candidate_id: str) -> dict[str, Any]:
    """Spawn the custom MCP server over stdio and invoke `get_candidate_debrief_packet`."""
    async with stdio_client(_server_params()) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            result = await session.call_tool(
                "get_candidate_debrief_packet",
                arguments={"candidate_id": candidate_id},
            )
            if getattr(result, "isError", False):
                raise RuntimeError(f"MCP server returned an error for {candidate_id}: {result}")
            return _extract_tool_json(result)


async def list_mcp_tools_async() -> list[str]:
    """Connect to the custom MCP server via stdio and return registered tool names."""
    async with stdio_client(_server_params()) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools_res = await session.list_tools()
            return [t.name for t in tools_res.tools]


async def fetch_debrief_packet_via_mcp_async(
    candidate_id: str,
) -> tuple[CandidateProfile, RoleRubric, list[InterviewNote], list[Scorecard]]:
    """Asynchronously fetch typed candidate packet from the custom MCP server over stdio."""
    raw_packet = await _fetch_packet_via_mcp_async(candidate_id)
    profile = CandidateProfile(**raw_packet["profile"])
    rubric = RoleRubric(**raw_packet["rubric"])
    notes = [InterviewNote(**n) for n in raw_packet["notes"]]
    scorecards = [Scorecard(**s) for s in raw_packet["scorecards"]]
    return profile, rubric, notes, scorecards


def fetch_debrief_packet_via_mcp(
    candidate_id: str,
) -> tuple[CandidateProfile, RoleRubric, list[InterviewNote], list[Scorecard]]:
    """Synchronously fetch typed candidate packet from the custom MCP server over stdio."""
    return _run_coro_sync(fetch_debrief_packet_via_mcp_async(candidate_id))
