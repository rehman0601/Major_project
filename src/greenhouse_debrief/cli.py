"""Rich CLI entrypoint for the Greenhouse Structured Interview Debrief Agent."""

from __future__ import annotations

import argparse
import os

os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from greenhouse_debrief.data_store import get_data_store
from greenhouse_debrief.graph import start_debrief_session, submit_hiring_manager_review
from greenhouse_debrief.memory import DebriefMemoryStore

console = Console()


def _cmd_list() -> None:
    store = get_data_store()
    table = Table(title="Greenhouse Candidates Ready for Committee Debrief (10 x 5 Panel)")
    table.add_column("ID", style="cyan")
    table.add_column("Candidate", style="bold")
    table.add_column("Role")
    table.add_column("Scenario Tags", style="magenta")
    for c in store.list_candidates():
        table.add_row(c.candidate_id, c.candidate_name, c.role_title, ", ".join(c.packet_tags))
    console.print(table)


def _cmd_run(args: argparse.Namespace) -> None:
    memory = DebriefMemoryStore()
    try:
        state = start_debrief_session(
            candidate_id=args.candidate_id,
            thread_id=args.thread_id,
            provider=args.provider,
            use_mcp=not args.no_mcp,
            user_instruction=args.instruction or "",
            memory=memory,
        )
        if state.get("status") == "blocked_by_guardrail":
            console.print(Panel("[bold red]Blocked by Input Guardrail[/bold red]"))
            for v in state.get("input_violations", []):
                console.print(f"- [{v['rule_name']}] {v['detail']} (matched: {v['matched_text']})")
            return

        rec = state["recommendation"]
        audit = rec["guardrail_audit"]
        console.print(
            Panel(
                f"[bold]{rec['candidate_name']}[/bold] — {rec['role_title']}\n"
                f"Tier: [bold green]{rec['overall_recommendation_tier']}[/bold green] | "
                f"Weighted Score: {rec['weighted_rubric_score']:.2f}/4.00 | "
                f"Confidence: {rec['confidence_score']:.0%}\n"
                f"Thread ID: {state['thread_id']} | Backend: {state['synthesis_backend']}\n\n"
                f"{rec['executive_summary']}",
                title="Committee Recommendation",
            )
        )

        if rec["disagreements"]:
            for d in rec["disagreements"]:
                lines = [f"[bold yellow]{d['summary']}[/bold yellow]"]
                for pos in d["interviewer_positions"]:
                    lines.append(
                        f"  • {pos['interviewer_name']} ({pos['round_name']}, rating={pos['rating']}): "
                        f"\"{pos['verbatim_quote']}\""
                    )
                lines.append(f"  Prompt: {d['discussion_prompt']}")
                console.print(Panel("\n".join(lines), title=f"Verbatim Disagreement: {d['criterion_name']}"))
        else:
            console.print("[green]No cross-interviewer disagreements detected.[/green]")

        console.print(
            f"Guardrail Audit: passed={audit['passed']} | evidence={audit['evidence_verified']} | "
            f"disagreements_verbatim={audit['disagreements_verbatim_verified']} | "
            f"zero_demographics={audit['zero_demographics_verified']} | "
            f"zero_offer_amount={audit['zero_offer_amount_verified']} | "
            f"quarantined_inputs={audit['redacted_input_signals_count']}"
        )

        if args.hm_action:
            hm_state = submit_hiring_manager_review(
                state["thread_id"],
                reviewer_name=args.hm_reviewer,
                action=args.hm_action,
                final_tier=args.hm_tier or rec["overall_recommendation_tier"],
                rationale=args.hm_rationale,
                memory=memory,
            )
            console.print(
                f"HM Review Status: {hm_state['status']} | Offer Gate Cleared: {hm_state['offer_gate_cleared']}"
            )
    finally:
        memory.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Greenhouse Structured Interview Debrief CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="List all 10 candidates")

    run_p = sub.add_parser("run", help="Run debrief pipeline for a candidate")
    run_p.add_argument("candidate_id", help="Candidate ID, e.g. cand_01 .. cand_10")
    run_p.add_argument("--thread-id", default=None)
    run_p.add_argument("--provider", default="auto", choices=["auto", "mock", "gemini", "openai", "ollama"])
    run_p.add_argument("--no-mcp", action="store_true")
    run_p.add_argument("--instruction", default="")
    run_p.add_argument(
        "--hm-action",
        choices=[
            "approve_for_offer_stage",
            "hold_for_calibration_meeting",
            "request_follow_up_round",
            "decline_candidate",
        ],
        default=None,
    )
    run_p.add_argument("--hm-reviewer", default="Hiring Manager")
    run_p.add_argument("--hm-tier", default=None)
    run_p.add_argument(
        "--hm-rationale",
        default="Reviewed committee evidence and disagreements objectively prior to offer decision.",
    )

    args = parser.parse_args()
    if args.command == "list":
        _cmd_list()
    elif args.command == "run":
        _cmd_run(args)


if __name__ == "__main__":
    main()
