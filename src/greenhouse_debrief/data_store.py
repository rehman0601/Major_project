"""Local Greenhouse data store backing the custom MCP server and evaluation suite."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from greenhouse_debrief.config import get_settings
from greenhouse_debrief.schemas import (
    CandidateProfile,
    InterviewNote,
    RoleRubric,
    Scorecard,
)


class GreenhouseDataStore:
    """Loads and serves Greenhouse rubrics, candidate profiles, notes, and scorecards."""

    def __init__(
        self,
        rubrics_path: Path | None = None,
        dataset_path: Path | None = None,
    ) -> None:
        settings = get_settings()
        self.rubrics_path = rubrics_path or settings.rubrics_path
        self.dataset_path = dataset_path or settings.dataset_path
        self._rubrics: dict[str, RoleRubric] = {}
        self._candidates: dict[str, CandidateProfile] = {}
        self._notes: dict[str, list[InterviewNote]] = {}
        self._scorecards: dict[str, list[Scorecard]] = {}
        self._ground_truths: dict[str, dict[str, object]] = {}
        self._load()

    def _load(self) -> None:
        raw_rubrics = json.loads(self.rubrics_path.read_text(encoding="utf-8"))
        for r in raw_rubrics:
            rubric = RoleRubric(**r)
            self._rubrics[rubric.role_id] = rubric

        raw_ds = json.loads(self.dataset_path.read_text(encoding="utf-8"))
        for entry in raw_ds["candidates"]:
            profile = CandidateProfile(**entry["profile"])
            cid = profile.candidate_id
            self._candidates[cid] = profile
            self._notes[cid] = [InterviewNote(**n) for n in entry["notes"]]
            self._scorecards[cid] = [Scorecard(**s) for s in entry["scorecards"]]
            self._ground_truths[cid] = entry["ground_truth"]

    def list_candidates(self, role_id: str | None = None) -> list[CandidateProfile]:
        """List all candidates, optionally filtered by role_id."""
        profiles = list(self._candidates.values())
        if role_id:
            profiles = [p for p in profiles if p.role_id == role_id]
        return profiles

    def get_candidate(self, candidate_id: str) -> CandidateProfile:
        """Return a candidate profile or raise KeyError."""
        if candidate_id not in self._candidates:
            raise KeyError(f"Unknown candidate_id: {candidate_id}")
        return self._candidates[candidate_id]

    def get_notes(self, candidate_id: str) -> list[InterviewNote]:
        """Return all InterviewNote items for a candidate."""
        if candidate_id not in self._notes:
            raise KeyError(f"Unknown candidate_id: {candidate_id}")
        return [n.model_copy(deep=True) for n in self._notes[candidate_id]]

    def get_scorecards(self, candidate_id: str) -> list[Scorecard]:
        """Return all Scorecard items for a candidate."""
        if candidate_id not in self._scorecards:
            raise KeyError(f"Unknown candidate_id: {candidate_id}")
        return [s.model_copy(deep=True) for s in self._scorecards[candidate_id]]

    def list_rubrics(self) -> list[RoleRubric]:
        """List all role rubrics."""
        return [r.model_copy(deep=True) for r in self._rubrics.values()]

    def get_rubric(self, role_id: str) -> RoleRubric:
        """Return a role rubric by role_id."""
        if role_id not in self._rubrics:
            raise KeyError(f"Unknown role_id: {role_id}")
        return self._rubrics[role_id].model_copy(deep=True)

    def get_ground_truth(self, candidate_id: str) -> dict[str, object]:
        """Return evaluation ground truth metadata for a candidate."""
        if candidate_id not in self._ground_truths:
            raise KeyError(f"Unknown candidate_id: {candidate_id}")
        return dict(self._ground_truths[candidate_id])

    def get_debrief_packet(self, candidate_id: str) -> dict[str, object]:
        """Return the complete candidate debrief packet (profile, rubric, notes, scorecards)."""
        profile = self.get_candidate(candidate_id)
        rubric = self.get_rubric(profile.role_id)
        notes = self.get_notes(candidate_id)
        scorecards = self.get_scorecards(candidate_id)
        return {
            "profile": profile.model_dump(mode="json"),
            "rubric": rubric.model_dump(mode="json"),
            "notes": [n.model_dump(mode="json") for n in notes],
            "scorecards": [s.model_dump(mode="json") for s in scorecards],
        }


@lru_cache(maxsize=1)
def get_data_store() -> GreenhouseDataStore:
    """Return cached default GreenhouseDataStore."""
    return GreenhouseDataStore()
