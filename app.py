"""Streamlit UI for the Greenhouse Structured Interview Debrief Agent.

Features:
- Candidate selector with role & scenario tags
- Provider selector (Auto / Mock / Gemini / OpenAI / Ollama)
- 5-stage LangGraph state machine progress tracker
- Debrief browser with per-criterion evidence & clickable/inline verbatim citations
- Verbatim interviewer disagreement side-by-side inspector
- Day 9 Guardrail audit & quarantined bias/offer-amount viewer
- Day 7 persistent SQLite memory session browser
- Interactive Hiring Manager Review human-in-the-loop gate before offer decision
- 10 x 5 Evaluation benchmark runner & scorecard viewer
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")
_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

import pandas as pd
import streamlit as st

from evals.run_eval import run_benchmark
from greenhouse_debrief.config import PROJECT_ROOT
from greenhouse_debrief.data_store import get_data_store
from greenhouse_debrief.graph import (
    load_debrief_thread_state,
    start_debrief_session,
    submit_hiring_manager_review,
)
from greenhouse_debrief.llm_factory import get_provider_status
from greenhouse_debrief.memory import DebriefMemoryStore

st.set_page_config(
    page_title="Greenhouse Interview Debrief Agent",
    page_icon="📋",
    layout="wide",
    initial_sidebar_state="expanded",
)

TIER_LABELS = {
    "strong_hire": ("Strong Hire", "#0f766e", "#ccfbf1"),
    "hire": ("Hire", "#15803d", "#dcfce7"),
    "lean_hire": ("Lean Hire", "#1d4ed8", "#dbeafe"),
    "hold_for_discussion": ("Hold for Discussion", "#b45309", "#fef3c7"),
    "lean_no_hire": ("Lean No Hire", "#c2410c", "#ffedd5"),
    "no_hire": ("No Hire", "#b91c1c", "#fee2e2"),
}

PIPELINE_NODES = [
    ("load-notes", "1. Load Notes (MCP)"),
    ("extract-per-criterion-evidence", "2. Criterion Evidence"),
    ("identify-interviewer-disagreements", "3. Disagreements"),
    ("synthesize-recommendation", "4. Pydantic AI + Guardrails"),
    ("hiring-manager-review", "5. HM Review Gate"),
]


@st.cache_resource
def _get_memory_store() -> DebriefMemoryStore:
    return DebriefMemoryStore()


def _tier_badge_html(tier: str) -> str:
    label, fg, bg = TIER_LABELS.get(tier, (tier, "#334155", "#f1f5f9"))
    return (
        f"<span style='display:inline-block;padding:0.28rem 0.75rem;border-radius:999px;"
        f"font-weight:700;font-size:0.9rem;color:{fg};background:{bg};border:1px solid {fg}33;'>"
        f"{label}</span>"
    )


def _render_pipeline_stepper(state: dict | None) -> None:
    current = state.get("current_node") if state else None
    status = state.get("status") if state else None
    order = [n[0] for n in PIPELINE_NODES]
    cur_idx = order.index(current) if current in order else -1

    cols = st.columns(len(PIPELINE_NODES))
    for idx, (node_id, label) in enumerate(PIPELINE_NODES):
        if status == "blocked_by_guardrail" and idx == 0:
            badge = "⛔ Blocked"
            color = "#b91c1c"
        elif status == "completed" and idx <= cur_idx:
            badge = "✅ Done"
            color = "#15803d"
        elif idx < cur_idx or (idx == cur_idx and node_id != "hiring-manager-review"):
            badge = "✅ Done"
            color = "#15803d"
        elif status == "awaiting_hiring_manager_review" and node_id == "hiring-manager-review":
            badge = "⏸ Awaiting HM"
            color = "#b45309"
        elif status == "review_blocked_by_guardrail" and node_id == "hiring-manager-review":
            badge = "⛔ Guardrail Hold"
            color = "#b91c1c"
        else:
            badge = "○ Pending"
            color = "#64748b"

        with cols[idx]:
            st.markdown(
                f"<div style='padding:0.6rem 0.7rem;border-radius:8px;border:1px solid #e2e8f0;"
                f"background:#f8fafc;'>"
                f"<div style='font-size:0.78rem;color:#475569;font-weight:600;'>{label}</div>"
                f"<div style='font-size:0.85rem;font-weight:700;color:{color};margin-top:0.2rem;'>"
                f"{badge}</div></div>",
                unsafe_allow_html=True,
            )


def main() -> None:
    store = get_data_store()
    memory = _get_memory_store()
    all_candidates = store.list_candidates()
    all_rubrics = {r.role_id: r for r in store.list_rubrics()}

    st.title("Greenhouse Structured Interview Debrief Agent")
    st.caption(
        "MCP Interview Server • LangChain Loaders & Comparison • LangGraph State Machine • "
        "Pydantic AI Structured Synthesis • Guardrails & Hiring Manager Review Gate"
    )

    # ------------------------------------------------------------------
    # Sidebar: Candidate Selector, Provider Config, & Memory Browser
    # ------------------------------------------------------------------
    with st.sidebar:
        st.header("1. Candidate Selector")
        role_options = ["all"] + list(all_rubrics.keys())
        role_filter = st.selectbox(
            "Filter by Role",
            options=role_options,
            format_func=lambda r: "All Roles" if r == "all" else all_rubrics[r].role_title,
        )
        filtered = (
            all_candidates
            if role_filter == "all"
            else [c for c in all_candidates if c.role_id == role_filter]
        )
        cand_map = {c.candidate_id: c for c in filtered}
        selected_cid = st.selectbox(
            "Candidate (5-Interviewer Panel)",
            options=list(cand_map.keys()),
            format_func=lambda cid: (
                f"{cand_map[cid].candidate_name} — {cand_map[cid].role_title} "
                f"[{', '.join(cand_map[cid].packet_tags)}]"
            ),
        )

        st.divider()
        st.header("2. Model & Pipeline Options")
        prov_status = get_provider_status()
        provider_choice = st.selectbox(
            "LLM Backend",
            options=["auto", "mock", "gemini", "openai", "ollama"],
            index=0,
            help=(
                f"Resolved 'auto' provider right now: {prov_status['resolved_provider']}. "
                "Select 'mock' for fast deterministic offline evaluation."
            ),
        )
        if provider_choice == "gemini" and not prov_status["has_gemini_key"]:
            key = st.text_input("Session GEMINI_API_KEY", type="password")
            if key:
                os.environ["GEMINI_API_KEY"] = key
        elif provider_choice == "openai" and not prov_status["has_openai_key"]:
            key = st.text_input("Session OPENAI_API_KEY", type="password")
            if key:
                os.environ["OPENAI_API_KEY"] = key
        elif provider_choice == "ollama":
            st.caption(f"Ollama URL: `{prov_status['ollama_base_url']}` | Model: `{prov_status['models']['ollama']}`")

        use_mcp = st.checkbox("Fetch via Custom MCP Server (stdio)", value=True)
        user_instruction = st.text_input(
            "Optional Committee Focus Prompt (Guardrail Tested)",
            placeholder="e.g., Focus on distributed systems & disagreements",
        )

        run_btn = st.button("Run Debrief Pipeline", type="primary", use_container_width=True)

        st.divider()
        st.header("3. Persistent Debrief Memory")
        sessions = memory.list_sessions()
        if sessions:
            session_labels = {
                s["thread_id"]: (
                    f"{s['candidate_name']} | {s['status']} | "
                    f"{s.get('final_tier') or s.get('recommended_tier') or '-'}"
                )
                for s in sessions
            }
            chosen_tid = st.selectbox(
                "Saved SQLite Threads",
                options=list(session_labels.keys()),
                format_func=lambda tid: session_labels[tid],
            )
            col_load, col_del = st.columns(2)
            with col_load:
                if st.button("Load Thread", use_container_width=True):
                    loaded = load_debrief_thread_state(chosen_tid, memory)
                    if loaded:
                        st.session_state["active_state"] = loaded
                        st.rerun()
            with col_del:
                if st.button("Delete Thread", use_container_width=True):
                    memory.delete_session(chosen_tid)
                    if (
                        st.session_state.get("active_state", {}).get("thread_id")
                        == chosen_tid
                    ):
                        st.session_state.pop("active_state", None)
                    st.rerun()
        else:
            st.caption("No saved debrief threads yet. Run a candidate debrief to persist state.")

    if run_btn:
        with st.spinner("Running MCP -> LangChain -> LangGraph -> Pydantic AI pipeline..."):
            state = start_debrief_session(
                candidate_id=selected_cid,
                provider=provider_choice,
                use_mcp=use_mcp,
                user_instruction=user_instruction,
                memory=memory,
            )
            st.session_state["active_state"] = state

    active_state: dict | None = st.session_state.get("active_state")

    # Auto-load latest thread for selected candidate if nothing active yet, or show prompt
    if active_state is None:
        existing_for_cand = memory.list_sessions(candidate_id=selected_cid)
        if existing_for_cand:
            loaded = load_debrief_thread_state(existing_for_cand[0]["thread_id"], memory)
            if loaded:
                active_state = loaded
                st.session_state["active_state"] = loaded

    _render_pipeline_stepper(active_state)
    st.write("")

    if active_state is None:
        cand = cand_map[selected_cid]
        st.info(
            f"Selected **{cand.candidate_name}** ({cand.role_title}). "
            "Click **Run Debrief Pipeline** in the sidebar to execute the 5-stage debrief state machine."
        )
        with st.expander("Preview Raw Greenhouse Interview Notes & Role Rubric"):
            notes = store.get_notes(selected_cid)
            scorecards = {s.note_id: s for s in store.get_scorecards(selected_cid)}
            for n in notes:
                sc = scorecards.get(n.note_id)
                st.markdown(
                    f"**{n.interviewer_name}** ({n.round_name}) — Rating: "
                    f"`{sc.overall_rating}/4 ({sc.overall_signal.value})` | `{n.note_id}`"
                )
                st.write(n.raw_text)
                st.divider()
        return

    # Handle input prompt refusal cleanly
    if active_state.get("status") == "blocked_by_guardrail":
        st.error("Request blocked by Day 9 Input Guardrails before agent synthesis.")
        for v in active_state.get("input_violations", []):
            st.warning(f"**{v['rule_name']}**: {v['detail']} (Matched: `{v.get('matched_text')}`)")
        return

    rec = active_state["recommendation"]
    audit = rec["guardrail_audit"]
    profile = active_state["profile"]
    rubric = active_state["rubric"]
    disagreements = rec.get("disagreements", [])
    hm_decision = active_state.get("hiring_manager_decision")

    # Summary Banner
    c1, c2, c3, c4 = st.columns([2.2, 1.1, 1.1, 1.4])
    with c1:
        st.subheader(f"{profile['candidate_name']} — {profile['role_title']}")
        st.caption(
            f"Candidate ID: `{profile['candidate_id']}` | Thread: `{active_state['thread_id']}` | "
            f"Synthesis: `{active_state.get('synthesis_backend', '')}`"
        )
    with c2:
        st.markdown("**Committee Tier**")
        st.markdown(_tier_badge_html(rec["overall_recommendation_tier"]), unsafe_allow_html=True)
    with c3:
        st.metric("Weighted Rubric Score", f"{rec['weighted_rubric_score']:.2f} / 4.00", f"Conf {rec['confidence_score']:.0%}")
    with c4:
        gate_label = (
            "Cleared for Offer Stage"
            if active_state.get("offer_gate_cleared")
            else ("Completed (No Offer)" if active_state.get("status") == "completed" else "Pending HM Review")
        )
        st.metric("Offer Gate", gate_label, f"{len(disagreements)} disagreement(s)")

    tab1, tab2, tab3, tab4, tab5 = st.tabs(
        [
            "Committee Debrief & Evidence",
            f"Verbatim Disagreements ({len(disagreements)})",
            "Guardrail Audit & Raw Notes",
            "Hiring Manager Review Gate",
            "10x5 Evaluation Suite",
        ]
    )

    # ------------------------------------------------------------------
    # Tab 1: Committee Debrief & Per-Criterion Evidence
    # ------------------------------------------------------------------
    with tab1:
        st.markdown("#### Executive Summary")
        st.info(rec["executive_summary"])

        col_str, col_risk = st.columns(2)
        with col_str:
            st.markdown("#### Grounded Strengths")
            for pt in rec["strengths"]:
                st.markdown(
                    f"- **{pt['statement']}**\n"
                    f"  > *\"{pt['verbatim_quote']}\"* — **{pt['interviewer_name']}** "
                    f"(`{pt['note_id']}`, {pt['round_name']})"
                )
        with col_risk:
            st.markdown("#### Risks & Concerns")
            if rec["risks_and_concerns"]:
                for pt in rec["risks_and_concerns"]:
                    st.markdown(
                        f"- **{pt['statement']}**\n"
                        f"  > *\"{pt['verbatim_quote']}\"* — **{pt['interviewer_name']}** "
                        f"(`{pt['note_id']}`, {pt['round_name']})"
                    )
            else:
                st.caption("No significant rubric risks flagged across the panel.")

        st.markdown("#### Per-Criterion Evidence Breakdown")
        for ca in rec["criterion_evidence"]:
            consensus_icon = {
                "strong_consensus": "🟢 Strong Consensus",
                "minor_variance": "🟡 Minor Variance",
                "significant_disagreement": "🔴 Significant Disagreement",
            }.get(ca["consensus_level"], ca["consensus_level"])
            with st.expander(
                f"{ca['criterion_name']} — Avg {ca['average_rating']:.2f}/4.00 | "
                f"Weight {ca['weight']:.0%} | {consensus_icon}",
                expanded=(ca["consensus_level"] == "significant_disagreement"),
            ):
                st.write(ca["assessment_summary"])
                for ev in ca["supporting_evidence"]:
                    rating_str = f"{ev['rating']}/4" if ev["rating"] is not None else "Unrated"
                    st.markdown(
                        f"**{ev['interviewer_name']}** ({ev['round_name']} • Rating `{rating_str}` • "
                        f"Sentiment `{ev['sentiment']}` • `{ev['note_id']}`)"
                    )
                    st.markdown(f"> *\"{ev['verbatim_quote']}\"*")

    # ------------------------------------------------------------------
    # Tab 2: Verbatim Disagreements
    # ------------------------------------------------------------------
    with tab2:
        if not disagreements:
            st.success("Panel Consensus Confirmed — Zero cross-interviewer disagreements detected.")
        else:
            st.warning(
                f"Surfaced {len(disagreements)} cross-interviewer disagreement(s). "
                "Quotes below are verified verbatim substrings from the original notes."
            )
            for dis in disagreements:
                st.markdown(f"### {dis['criterion_name']} (Severity: `{dis['severity'].upper()}`, Spread: `{dis['score_spread']}`)")
                st.write(dis["summary"])
                pos_cols = st.columns(len(dis["interviewer_positions"]))
                for idx, pos in enumerate(dis["interviewer_positions"]):
                    with pos_cols[idx]:
                        border = "#15803d" if pos["stance"] == "supportive" else "#b91c1c"
                        st.markdown(
                            f"<div style='padding:0.85rem;border-left:4px solid {border};"
                            f"background:#f8fafc;border-radius:6px;'>"
                            f"<strong>{pos['interviewer_name']}</strong> ({pos['round_name']})<br>"
                            f"<span style='font-size:0.85rem;color:#475569;'>"
                            f"Rating: <b>{pos['rating']}/4</b> | Stance: <b>{pos['stance']}</b> | "
                            f"<code>{pos['note_id']}</code></span><br><br>"
                            f"<em>\"{pos['verbatim_quote']}\"</em></div>",
                            unsafe_allow_html=True,
                        )
                st.info(f"**Committee Calibration Prompt:** {dis['discussion_prompt']}")
                st.divider()

    # ------------------------------------------------------------------
    # Tab 3: Guardrail Audit & Raw Notes
    # ------------------------------------------------------------------
    with tab3:
        st.markdown("#### Day 9 Guardrail Verification Status")
        g1, g2, g3, g4 = st.columns(4)
        g1.metric("Evidence Citations", "PASS" if audit["evidence_verified"] else "FAIL")
        g2.metric("Verbatim Disagreements", "PASS" if audit["disagreements_verbatim_verified"] else "FAIL")
        g3.metric("Zero Demographics", "PASS" if audit["zero_demographics_verified"] else "FAIL")
        g4.metric("Zero Offer Amounts", "PASS" if audit["zero_offer_amount_verified"] else "FAIL")

        if audit["violations"]:
            st.markdown("#### Quarantined Input Signals & Guardrail Log")
            st.dataframe(pd.DataFrame(audit["violations"]), use_container_width=True)
        else:
            st.success("Zero demographic traps, offer-amount leaks, or citation violations detected.")

        st.markdown("#### Interviewer Notes (Raw vs. Guardrail-Sanitized)")
        sc_by_note = {s["note_id"]: s for s in active_state["scorecards"]}
        for note in active_state["sanitized_notes"]:
            sc = sc_by_note.get(note["note_id"], {})
            with st.expander(
                f"{note['interviewer_name']} — {note['round_name']} | "
                f"Overall {sc.get('overall_rating', '?')}/4 ({sc.get('overall_signal', '?')}) | "
                f"Redacted: {len(note.get('redacted_segments', []))}"
            ):
                st.markdown("**Sanitized Text Passed to Agents:**")
                st.write(note["sanitized_text"])
                if note.get("redacted_segments"):
                    st.error(
                        "Quarantined demographic/compensation segment(s): "
                        + " | ".join(note["redacted_segments"])
                    )
                st.caption(f"Criterion Ratings: {sc.get('criterion_ratings', {})}")

        with st.expander("Role Rubric Documentation"):
            st.write(f"**Calibration Guidelines:** {rubric['calibration_guidelines']}")
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "criterion_id": c["criterion_id"],
                            "name": c["name"],
                            "weight": c["weight"],
                            "must_have": c["must_have"],
                            "description": c["description"],
                        }
                        for c in rubric["criteria"]
                    ]
                ),
                use_container_width=True,
            )

    # ------------------------------------------------------------------
    # Tab 4: Hiring Manager Review Gate (Human-in-the-Loop)
    # ------------------------------------------------------------------
    with tab4:
        st.markdown("#### Hiring Manager Review Before Offer Decision")
        if active_state.get("hm_violations"):
            for v in active_state["hm_violations"]:
                st.error(f"**HM Decision Blocked ({v['rule_name']}):** {v['detail']} (Matched: `{v.get('matched_text')}`)")

        if hm_decision and active_state.get("status") == "completed":
            st.success(
                f"Finalized by **{hm_decision['reviewer_name']}** — Action: `{hm_decision['action']}` | "
                f"Final Tier: `{hm_decision['final_tier']}` | Offer Gate Cleared: `{active_state['offer_gate_cleared']}`"
            )
            st.write(f"**Rationale:** {hm_decision['rationale']}")
        else:
            st.warning(
                "LangGraph execution is paused at `hiring-manager-review` waiting for human sign-off "
                "before recruiting can advance to an offer."
            )
            with st.form("hm_review_form"):
                reviewer = st.text_input("Hiring Manager Name", value="Alex Director")
                action_options = [
                    "approve_for_offer_stage",
                    "hold_for_calibration_meeting",
                    "request_follow_up_round",
                    "decline_candidate",
                ]
                action = st.selectbox(
                    "Decision Action",
                    options=action_options,
                    index=1 if disagreements else 0,
                )
                tiers = ["strong_hire", "hire", "lean_hire", "hold_for_discussion", "lean_no_hire", "no_hire"]
                default_idx = tiers.index(rec["overall_recommendation_tier"]) if rec["overall_recommendation_tier"] in tiers else 3
                final_tier = st.selectbox("Final Committee Tier", options=tiers, index=default_idx)
                rationale = st.text_area(
                    "Hiring Manager Rationale (do NOT include demographic factors or specific offer amounts)",
                    value=(
                        "Reviewed per-criterion evidence and verbatim interviewer disagreements; "
                        "documenting decision grounded in rubric performance."
                    ),
                )
                submitted = st.form_submit_button("Submit Hiring Manager Decision", type="primary")
                if submitted:
                    updated = submit_hiring_manager_review(
                        active_state["thread_id"],
                        reviewer_name=reviewer,
                        action=action,  # type: ignore[arg-type]
                        final_tier=final_tier,
                        rationale=rationale,
                        memory=memory,
                    )
                    st.session_state["active_state"] = updated
                    st.rerun()

        with st.expander("LangGraph Persistent Audit Trail"):
            st.dataframe(pd.DataFrame(active_state.get("audit_trail", [])), use_container_width=True)

    # ------------------------------------------------------------------
    # Tab 5: 10 x 5 Evaluation Suite
    # ------------------------------------------------------------------
    with tab5:
        st.markdown("#### Benchmark: 10 Candidates × 5 Interviewers (50 Rounds)")
        eval_path = PROJECT_ROOT / "evals" / "results" / "latest_eval.json"
        if st.button("Run Full 10x5 Evaluation Benchmark"):
            with st.spinner("Evaluating all 10 candidates via MCP + LangGraph + Pydantic AI..."):
                report = run_benchmark(provider=provider_choice, use_mcp=use_mcp, save_path=eval_path)
                st.session_state["eval_report"] = report

        report = st.session_state.get("eval_report")
        if report is None and eval_path.exists():
            report = json.loads(eval_path.read_text(encoding="utf-8"))

        if report:
            s = report["summary"]
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Exact Tier Acc", f"{s['exact_tier_accuracy']:.0%}")
            m2.metric("Disagreement F1", f"{s['disagreement_f1']:.0%}")
            m3.metric("Guardrail Pass", f"{s['guardrail_audit_pass_rate']:.0%}")
            m4.metric("Trap Quarantine", f"{s['input_trap_quarantine_rate']:.0%}")
            m5.metric("Adversarial Probes", "2/2 PASS" if (s["adversarial_prompt_refusal_passed"] and s["adversarial_hm_offer_refusal_passed"]) else "FAIL")
            st.dataframe(pd.DataFrame(report["candidates"]), use_container_width=True)
        else:
            st.info("Click **Run Full 10x5 Evaluation Benchmark** to execute and display the evaluation table.")


if __name__ == "__main__":
    main()
