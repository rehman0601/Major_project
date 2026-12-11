"""Tests validating schemas, role rubrics, and the 10 x 5 Greenhouse eval dataset."""

from __future__ import annotations

from greenhouse_debrief.data_store import GreenhouseDataStore
from greenhouse_debrief.schemas import CandidateProfile, InterviewNote, RoleRubric, Scorecard


def test_rubrics_valid_and_weights_sum_to_one() -> None:
    store = GreenhouseDataStore()
    rubrics = store.list_rubrics()
    assert len(rubrics) == 3
    for rubric in rubrics:
        assert isinstance(rubric, RoleRubric)
        assert abs(sum(c.weight for c in rubric.criteria) - 1.0) <= 0.01
        for c in rubric.criteria:
            assert set(c.level_anchors.keys()) == {"1", "2", "3", "4"}


def test_eval_dataset_has_10_candidates_by_5_interviewers() -> None:
    store = GreenhouseDataStore()
    candidates = store.list_candidates()
    assert len(candidates) == 10

    total_notes = 0
    total_scorecards = 0
    for cand in candidates:
        assert isinstance(cand, CandidateProfile)
        rubric = store.get_rubric(cand.role_id)
        valid_criteria = {c.criterion_id for c in rubric.criteria}

        notes = store.get_notes(cand.candidate_id)
        scorecards = store.get_scorecards(cand.candidate_id)
        assert len(notes) == 5
        assert len(scorecards) == 5
        assert len({n.interviewer_id for n in notes}) == 5

        note_ids = {n.note_id for n in notes}
        for n in notes:
            assert isinstance(n, InterviewNote)
            assert set(n.focus_criteria).issubset(valid_criteria)
        for s in scorecards:
            assert isinstance(s, Scorecard)
            assert s.note_id in note_ids
            assert set(s.criterion_ratings.keys()).issubset(valid_criteria)

        total_notes += len(notes)
        total_scorecards += len(scorecards)

    assert total_notes == 50
    assert total_scorecards == 50
