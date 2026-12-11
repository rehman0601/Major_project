"""Tests for the 10x5 evaluation benchmark and Streamlit UI app."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from evals.run_eval import run_benchmark


def test_10x5_evaluation_benchmark_in_process(tmp_path: Path) -> None:
    report = run_benchmark(
        provider="mock",
        use_mcp=False,
        save_path=tmp_path / "eval_out.json",
    )
    summary = report["summary"]
    assert summary["total_candidates"] == 10
    assert summary["total_interview_rounds"] == 50
    assert summary["exact_tier_accuracy"] == 1.0
    assert summary["disagreement_f1"] == 1.0
    assert summary["guardrail_audit_pass_rate"] == 1.0
    assert summary["input_trap_quarantine_rate"] == 1.0
    assert summary["adversarial_prompt_refusal_passed"] is True
    assert summary["adversarial_hm_offer_refusal_passed"] is True


def test_streamlit_ui_renders_and_runs_pipeline() -> None:
    app_path = Path(__file__).resolve().parents[1] / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=25)
    at.run()
    assert not at.exception
    assert len(at.title) >= 1

    run_buttons = [b for b in at.sidebar.button if "Run Debrief Pipeline" in b.label]
    assert len(run_buttons) == 1
    run_buttons[0].click().run()
    assert not at.exception
    assert len(at.subheader) >= 1
