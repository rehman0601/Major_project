"""LangChain Document Loaders for Greenhouse interview notes and role rubrics.

Syllabus mapping: Day 8 (LangChain document loaders + text splitters).
"""

from __future__ import annotations

from typing import Iterator

from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from greenhouse_debrief.schemas import InterviewNote, RoleRubric, Scorecard


class GreenhouseNoteDocumentLoader(BaseLoader):
    """Loads sanitized Greenhouse InterviewNotes + Scorecards into LangChain Documents."""

    def __init__(
        self,
        notes: list[InterviewNote],
        scorecards: list[Scorecard] | None = None,
        use_sanitized: bool = True,
    ) -> None:
        self.notes = notes
        self.scorecards_by_note = {sc.note_id: sc for sc in (scorecards or [])}
        self.use_sanitized = use_sanitized

    def lazy_load(self) -> Iterator[Document]:
        for note in self.notes:
            text = (
                note.sanitized_text
                if (self.use_sanitized and note.sanitized_text is not None)
                else note.raw_text
            )
            sc = self.scorecards_by_note.get(note.note_id)
            metadata = {
                "source": f"greenhouse://candidate/{note.candidate_id}/notes/{note.note_id}",
                "doc_type": "interview_note",
                "note_id": note.note_id,
                "candidate_id": note.candidate_id,
                "role_id": note.role_id,
                "interviewer_id": note.interviewer_id,
                "interviewer_name": note.interviewer_name,
                "interviewer_role": note.interviewer_role,
                "round_name": note.round_name,
                "focus_criteria": list(note.focus_criteria),
                "submitted_at": note.submitted_at,
                "overall_rating": sc.overall_rating if sc else None,
                "overall_signal": sc.overall_signal.value if sc else None,
                "criterion_ratings": dict(sc.criterion_ratings) if sc else {},
                "redacted_count": len(note.redacted_segments),
            }
            yield Document(page_content=text, metadata=metadata)

    def load_and_split_notes(
        self,
        chunk_size: int = 450,
        chunk_overlap: int = 60,
    ) -> list[Document]:
        """Load interview notes and split long transcripts into overlapping chunks."""
        docs = self.load()
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", ". ", "; ", " ", ""],
        )
        chunks = splitter.split_documents(docs)
        for idx, chunk in enumerate(chunks):
            chunk.metadata["chunk_index"] = idx
        return chunks


class RoleRubricDocumentLoader(BaseLoader):
    """Loads a Greenhouse RoleRubric into per-criterion LangChain Documents."""

    def __init__(self, rubric: RoleRubric) -> None:
        self.rubric = rubric

    def lazy_load(self) -> Iterator[Document]:
        for criterion in self.rubric.criteria:
            anchors_text = "\n".join(
                f"  Rating {k}: {v}" for k, v in sorted(criterion.level_anchors.items())
            )
            signals_text = "; ".join(criterion.evaluation_signals)
            content = (
                f"Role: {self.rubric.role_title} ({self.rubric.level})\n"
                f"Criterion: {criterion.name} [{criterion.criterion_id}]\n"
                f"Weight: {criterion.weight:.2f} | Must-Have: {criterion.must_have}\n"
                f"Description: {criterion.description}\n"
                f"Evaluation Signals: {signals_text}\n"
                f"Level Anchors:\n{anchors_text}"
            )
            yield Document(
                page_content=content,
                metadata={
                    "source": f"greenhouse://rubric/{self.rubric.role_id}/{criterion.criterion_id}",
                    "doc_type": "role_rubric_criterion",
                    "role_id": self.rubric.role_id,
                    "criterion_id": criterion.criterion_id,
                    "criterion_name": criterion.name,
                    "weight": criterion.weight,
                    "must_have": criterion.must_have,
                },
            )
