"""LangChain tools and agent for per-interviewer extraction & cross-interviewer comparison.

Syllabus mapping: Day 8 (LangChain document loaders + agent with tools).
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from typing import Any

from langchain.agents import create_agent
from langchain_core.documents import Document
from langchain_core.tools import tool

from greenhouse_debrief.data_store import get_data_store
from greenhouse_debrief.guardrails import (
    is_verbatim_quote_in_note,
    sanitize_notes_batch,
)
from greenhouse_debrief.llm_factory import create_langchain_chat_model
from greenhouse_debrief.loaders import GreenhouseNoteDocumentLoader
from greenhouse_debrief.schemas import (
    Criterion,
    DisagreementQuote,
    EvidencePoint,
    InterviewNote,
    InterviewerDisagreement,
    RoleRubric,
    Scorecard,
)

_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")

# Domain-specific keyword cues per criterion slug for precise deterministic sentence matching
_CRITERION_KEYWORDS: dict[str, set[str]] = {
    "system_design": {
        "architecture", "architectural", "distributed", "partition", "partitioned", "kafka",
        "redis", "idempotency", "idempotent", "failover", "multi-region", "consistent",
        "hashing", "fencing", "cap", "sharding", "throughput", "backpressure", "queue",
        "queues", "dead-letter", "backoff", "latency", "ledger", "cache", "event", "webhook",
    },
    "coding_reliability": {
        "code", "coding", "python", "implementation", "implemented", "unit", "tests",
        "locking", "lock", "deadlock", "race", "concurrency", "concurrent", "edge",
        "validation", "sql", "migrations", "modular", "type", "invariants", "cycle",
        "outbox", "off-by-one", "boundary", "bug", "bugs", "error", "handling",
    },
    "debugging_operations": {
        "debug", "debugging", "incident", "outage", "latency", "p99", "trace", "traces",
        "telemetry", "prometheus", "logs", "metrics", "slo", "alerts", "alert",
        "connection", "pool", "memory", "leak", "heap", "goroutine", "root", "triage",
        "restarting", "diagnostics", "runbooks", "canary", "rollback", "rss",
    },
    "cross_team_collaboration": {
        "collaborate", "collaboration", "collaborator", "communicates", "communication",
        "partner", "partners", "product", "feedback", "pushback", "defensive",
        "dismissive", "impatiently", "scope", "rfc", "rfcs", "receptive", "adapted",
        "ego", "listening", "constraints", "negotiating",
    },
    "ownership_execution": {
        "ownership", "owned", "accountability", "blameless", "post-mortem", "blamed",
        "sre", "rollout", "migration", "milestones", "scoping", "smoke", "backfill",
        "mistake", "handoff", "delivery", "drills",
    },
    "ml_system_architecture": {
        "rag", "retrieval", "bm25", "vector", "reranking", "chunk", "chunking",
        "agent", "agents", "sub-agents", "tool-calling", "context", "cache",
        "caching", "embedding", "embeddings", "hierarchical", "query", "pipeline",
        "copilot", "routing",
    },
    "eval_experimentation": {
        "eval", "evals", "evaluation", "golden", "precision", "recall", "hallucination",
        "hallucinations", "guardrail", "guardrails", "judge", "judges", "citation",
        "regression", "eyeballing", "qa", "adversarial", "prompt", "assertions",
        "faithfulness", "canary", "thumbs-up", "ci",
    },
    "coding_ml_infra": {
        "async", "batching", "semaphore", "concurrency", "pydantic", "schema",
        "json", "streaming", "token-bucket", "backpressure", "python", "codebase",
        "typed", "latency", "slas", "unit", "tests", "synchronous", "retry",
    },
    "research_judgment": {
        "distilling", "distillation", "fine-tuning", "qlora", "few-shot", "model",
        "70b", "8b", "ablation", "ablations", "cost", "baseline", "prompting",
        "classifier", "tradeoff", "tradeoffs", "inference",
    },
    "stakeholder_clarity": {
        "stakeholder", "stakeholders", "product", "communicator", "ux", "human-in-the-loop",
        "human", "review", "confidence", "thresholds", "roadmap", "enterprise",
        "customer", "framing", "non-technical", "audit",
    },
    "product_strategy": {
        "strategy", "strategic", "wedge", "priorities", "prioritization", "horizon",
        "sequenced", "sequence", "cut", "not", "differentiation", "platform",
        "wrapper", "churn", "persona", "defensible",
    },
    "execution_metrics": {
        "metric", "metrics", "funnel", "conversion", "guardrail", "counter-metric",
        "cohort", "retention", "arr", "experiment", "a/b", "vanity", "launch",
        "analysts", "slas",
    },
    "technical_depth": {
        "api", "latency", "token", "budgets", "fine-tuning", "rag", "retrieval",
        "webhook", "retries", "rate-limiting", "context-window", "foundation",
        "engineering", "technical", "architecture", "streaming",
    },
    "cross_functional_influence": {
        "alignment", "align", "sales", "engineering", "gtm", "escalation", "conflict",
        "leadership", "stakeholders", "executive", "rank", "pricing-packaging",
        "objective", "data",
    },
    "user_empathy": {
        "customer", "discovery", "workflow", "shadowing", "interview", "interviews",
        "transcripts", "pain", "friction", "compliance", "verification", "citation",
        "assumptions", "buyers",
    },
}

_NEGATIVE_CUES = {
    "struggled", "deadlock", "red flag", "concern", "concerned", "weak",
    "defensive", "dismissive", "blamed", "glossed over", "could not",
    "failed", "missed", "omitted", "skipped", "vanity", "impatiently",
    "conflated", "hand-wavy", "scaffolding", "scaffold", "talked over",
    "without inspecting", "no unit tests", "lacked", "never", "struggling",
}
_POSITIVE_CUES = {
    "strong", "impressive", "exceptional", "outstanding", "stellar", "clean",
    "crisp", "methodical", "methodically", "systematically", "thoughtful",
    "top-tier", "proactive", "proactively", "fluent", "fluently", "compelling",
    "confident", "solid", "smoothly", "welcomed", "collaborative", "thorough",
    "clear", "clearly", "receptive", "owned", "successfully", "p95",
}


_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how",
    "in", "into", "is", "it", "of", "on", "or", "our", "that", "the", "their",
    "this", "to", "with", "when", "who", "will", "without",
}


def _clean_sentences(note: InterviewNote) -> list[str]:
    """Return non-redacted sentences from sanitized note text."""
    text = note.sanitized_text if note.sanitized_text is not None else note.raw_text
    raw_sentences = [s.strip() for s in _SENTENCE_RE.split(text) if s.strip()]
    return [
        s
        for s in raw_sentences
        if "[REDACTED_DEMOGRAPHIC_SIGNAL]" not in s
        and "[REDACTED_COMPENSATION_SIGNAL]" not in s
        and len(s) >= 12
    ]


def _score_sentence_for_criterion(sentence: str, criterion: Criterion) -> float:
    """Compute domain-keyword relevance score between a note sentence and a rubric criterion."""
    tokens = set(re.findall(r"[a-z0-9-]+", sentence.lower())) - _STOPWORDS
    kw = set(_CRITERION_KEYWORDS.get(criterion.criterion_id, set()))
    kw.update(re.findall(r"[a-z0-9-]+", criterion.name.lower()))
    kw -= _STOPWORDS
    overlap = len(tokens & kw)
    return float(overlap)


def _infer_sentiment(sentence: str, rating: int | None) -> str:
    """Infer evidence sentiment using both sentence cues and scorecard rating."""
    low = sentence.lower()
    neg_hits = sum(1 for cue in _NEGATIVE_CUES if cue in low)
    pos_hits = sum(1 for cue in _POSITIVE_CUES if cue in low)
    if rating is not None:
        if rating <= 2:
            if pos_hits > 0 and neg_hits == 0:
                return "mixed"
            return "negative"
        if rating >= 4:
            if neg_hits > 0:
                return "mixed"
            return "positive"
    if neg_hits > pos_hits:
        return "negative"
    if neg_hits > 0 and pos_hits > 0:
        return "mixed"
    return "positive" if pos_hits > 0 or (rating is not None and rating >= 3) else "mixed"


def _summarize_observation(
    interviewer_name: str,
    round_name: str,
    criterion_name: str,
    rating: int | None,
    sentiment: str,
) -> str:
    rating_txt = f"rated {rating}/4" if rating is not None else "noted"
    return (
        f"{interviewer_name} ({round_name}) {rating_txt} on {criterion_name} "
        f"with {sentiment} evidence."
    )


def extract_criterion_evidence_for_notes(
    notes: list[InterviewNote],
    scorecards: list[Scorecard],
    criterion: Criterion,
) -> list[EvidencePoint]:
    """Deterministically extract verbatim-grounded evidence for one criterion across interviewers."""
    scorecard_by_note = {sc.note_id: sc for sc in scorecards}
    evidence_points: list[EvidencePoint] = []

    for note in notes:
        sc = scorecard_by_note.get(note.note_id)
        explicit_rating = sc.criterion_ratings.get(criterion.criterion_id) if sc else None
        is_focus = criterion.criterion_id in note.focus_criteria
        sentences = _clean_sentences(note)
        if not sentences:
            continue

        scored = [
            (_score_sentence_for_criterion(sent, criterion), idx, sent)
            for idx, sent in enumerate(sentences)
        ]
        scored.sort(key=lambda item: (item[0], -item[1]), reverse=True)
        best_score, _, best_sentence = scored[0]

        # Include note if interviewer explicitly rated or focused on this criterion,
        # or if there is a strong multi-keyword match (>=3.0) in the note.
        if explicit_rating is None and not is_focus and best_score < 3.0:
            continue

        # Ensure quote is guaranteed verbatim in sanitized_text
        if not is_verbatim_quote_in_note(best_sentence, note):
            continue

        rating_val = (
            explicit_rating
            if explicit_rating is not None
            else (sc.overall_rating if (sc and is_focus) else None)
        )
        sentiment = _infer_sentiment(best_sentence, rating_val)
        evidence_points.append(
            EvidencePoint(
                criterion_id=criterion.criterion_id,
                criterion_name=criterion.name,
                interviewer_id=note.interviewer_id,
                interviewer_name=note.interviewer_name,
                note_id=note.note_id,
                round_name=note.round_name,
                rating=rating_val,
                sentiment=sentiment,  # type: ignore[arg-type]
                verbatim_quote=best_sentence,
                observation_summary=_summarize_observation(
                    note.interviewer_name,
                    note.round_name,
                    criterion.name,
                    rating_val,
                    sentiment,
                ),
            )
        )

    return evidence_points


def extract_all_evidence_per_criterion(
    notes: list[InterviewNote],
    scorecards: list[Scorecard],
    rubric: RoleRubric,
) -> dict[str, list[EvidencePoint]]:
    """Extract per-interviewer verbatim evidence for every criterion in the role rubric."""
    result: dict[str, list[EvidencePoint]] = {}
    for criterion in rubric.criteria:
        result[criterion.criterion_id] = extract_criterion_evidence_for_notes(
            notes=notes,
            scorecards=scorecards,
            criterion=criterion,
        )
    return result


def identify_disagreements_from_evidence(
    evidence_by_criterion: dict[str, list[EvidencePoint]],
    notes: list[InterviewNote],
    scorecards: list[Scorecard],
    rubric: RoleRubric,
) -> list[InterviewerDisagreement]:
    """Detect cross-interviewer disagreements per criterion and preserve verbatim quotes."""
    criteria_by_id = {c.criterion_id: c for c in rubric.criteria}
    disagreements: list[InterviewerDisagreement] = []
    notes_by_id = {n.note_id: n for n in notes}

    for criterion_id, points in evidence_by_criterion.items():
        if len(points) < 2:
            continue
        # Only consider interviewers who explicitly evaluated or focused on this criterion
        focused_points = [
            p
            for p in points
            if p.rating is not None or criterion_id in notes_by_id[p.note_id].focus_criteria
        ]
        if len(focused_points) < 2:
            continue

        criterion = criteria_by_id[criterion_id]
        ratings = [p.rating for p in focused_points if p.rating is not None]
        score_spread = (max(ratings) - min(ratings)) if len(ratings) >= 2 else 0
        sentiments = {p.sentiment for p in focused_points}
        has_polarity_conflict = "positive" in sentiments and "negative" in sentiments

        # Require either score spread >= 2 OR unrated polarity conflict (avoid flagging mild 3 vs 2 numeric variance)
        if score_spread < 2 and not (has_polarity_conflict and len(ratings) < 2):
            continue

        # Sort positions so strongest supportive and strongest concerned appear cleanly
        sorted_pts = sorted(
            focused_points,
            key=lambda p: (p.rating if p.rating is not None else 3),
            reverse=True,
        )
        high_pt = sorted_pts[0]
        low_pt = sorted_pts[-1]
        if high_pt.interviewer_id == low_pt.interviewer_id:
            continue

        selected_positions = [high_pt]
        # Include any additional negative/low outliers if distinct interviewer
        for pt in sorted_pts[1:-1]:
            if pt.sentiment == "negative" and pt.interviewer_id not in {
                high_pt.interviewer_id,
                low_pt.interviewer_id,
            }:
                selected_positions.append(pt)
                break
        selected_positions.append(low_pt)

        quotes: list[DisagreementQuote] = []
        for pt in selected_positions:
            src_note = notes_by_id[pt.note_id]
            if not is_verbatim_quote_in_note(pt.verbatim_quote, src_note):
                continue
            stance = (
                "supportive"
                if pt.sentiment == "positive"
                else ("concerned" if pt.sentiment == "negative" else "mixed")
            )
            quotes.append(
                DisagreementQuote(
                    interviewer_id=pt.interviewer_id,
                    interviewer_name=pt.interviewer_name,
                    note_id=pt.note_id,
                    round_name=pt.round_name,
                    rating=pt.rating,
                    stance=stance,  # type: ignore[arg-type]
                    verbatim_quote=pt.verbatim_quote,
                )
            )

        if len(quotes) < 2:
            continue

        severity = (
            "high"
            if (score_spread >= 2 and criterion.must_have) or score_spread >= 3
            else ("medium" if score_spread >= 2 or has_polarity_conflict else "low")
        )

        high_rating_txt = f"{high_pt.rating}/4" if high_pt.rating is not None else high_pt.sentiment
        low_rating_txt = f"{low_pt.rating}/4" if low_pt.rating is not None else low_pt.sentiment
        disagreements.append(
            InterviewerDisagreement(
                disagreement_id=f"dis_{criterion_id}",
                criterion_id=criterion_id,
                criterion_name=criterion.name,
                severity=severity,  # type: ignore[arg-type]
                score_spread=score_spread,
                topic=f"Panel divergence on {criterion.name}",
                summary=(
                    f"{high_pt.interviewer_name} ({high_rating_txt}) and "
                    f"{low_pt.interviewer_name} ({low_rating_txt}) reached conflicting "
                    f"conclusions on {criterion.name} (spread={score_spread})."
                ),
                interviewer_positions=quotes,
                discussion_prompt=(
                    f"Reconcile {high_pt.interviewer_name}'s positive assessment in "
                    f"{high_pt.round_name} against {low_pt.interviewer_name}'s concerns in "
                    f"{low_pt.round_name} regarding {criterion.name} before any offer decision."
                ),
            )
        )

    return disagreements


# ---------------------------------------------------------------------------
# LangChain @tool wrappers (callable directly or by a LangChain create_agent)
# ---------------------------------------------------------------------------


@tool
def extract_interviewer_evidence_tool(candidate_id: str, criterion_id: str) -> str:
    """Extract per-interviewer verbatim evidence for a candidate and rubric criterion."""
    store = get_data_store()
    profile = store.get_candidate(candidate_id)
    rubric = store.get_rubric(profile.role_id)
    raw_notes = store.get_notes(candidate_id)
    scorecards = store.get_scorecards(candidate_id)
    sanitized_notes, _ = sanitize_notes_batch(raw_notes)

    matching = [c for c in rubric.criteria if c.criterion_id == criterion_id]
    if not matching:
        return json.dumps({"error": f"Criterion '{criterion_id}' not found in role '{rubric.role_id}'"})

    evidence = extract_criterion_evidence_for_notes(
        notes=sanitized_notes,
        scorecards=scorecards,
        criterion=matching[0],
    )
    return json.dumps([e.model_dump(mode="json") for e in evidence], indent=2)


@tool
def compare_interviewers_tool(candidate_id: str, criterion_id: str | None = None) -> str:
    """Compare interviewers across rubric criteria and surface verbatim disagreements."""
    store = get_data_store()
    profile = store.get_candidate(candidate_id)
    rubric = store.get_rubric(profile.role_id)
    raw_notes = store.get_notes(candidate_id)
    scorecards = store.get_scorecards(candidate_id)
    sanitized_notes, _ = sanitize_notes_batch(raw_notes)

    evidence_map = extract_all_evidence_per_criterion(sanitized_notes, scorecards, rubric)
    if criterion_id:
        evidence_map = {k: v for k, v in evidence_map.items() if k == criterion_id}
    disagreements = identify_disagreements_from_evidence(
        evidence_by_criterion=evidence_map,
        notes=sanitized_notes,
        scorecards=scorecards,
        rubric=rubric,
    )
    return json.dumps([d.model_dump(mode="json") for d in disagreements], indent=2)


@tool
def search_candidate_notes_tool(candidate_id: str, query: str) -> str:
    """Search sanitized LangChain document chunks from a candidate's interview notes."""
    store = get_data_store()
    raw_notes = store.get_notes(candidate_id)
    scorecards = store.get_scorecards(candidate_id)
    sanitized_notes, _ = sanitize_notes_batch(raw_notes)
    loader = GreenhouseNoteDocumentLoader(sanitized_notes, scorecards, use_sanitized=True)
    chunks: list[Document] = loader.load_and_split_notes()
    terms = [t.strip().lower() for t in query.split() if t.strip()]
    scored_chunks: list[tuple[int, Document]] = []
    for doc in chunks:
        low = doc.page_content.lower()
        hits = sum(1 for t in terms if t in low)
        if hits > 0 or not terms:
            scored_chunks.append((hits, doc))
    scored_chunks.sort(key=lambda item: item[0], reverse=True)
    results = [
        {
            "note_id": d.metadata.get("note_id"),
            "interviewer_name": d.metadata.get("interviewer_name"),
            "round_name": d.metadata.get("round_name"),
            "excerpt": d.page_content,
        }
        for _, d in scored_chunks[:5]
    ]
    return json.dumps(results, indent=2)


LANGCHAIN_DEBRIEF_TOOLS = [
    extract_interviewer_evidence_tool,
    compare_interviewers_tool,
    search_candidate_notes_tool,
]


def build_debrief_analysis_agent(provider: str | None = None) -> Any | None:
    """Build a LangChain tool-calling agent when a live LLM provider is configured."""
    chat_model = create_langchain_chat_model(provider=provider)
    if chat_model is None:
        return None
    return create_agent(
        model=chat_model,
        tools=LANGCHAIN_DEBRIEF_TOOLS,
        system_prompt=(
            "You are a Greenhouse Interview Debrief Analyst. Use the provided tools to "
            "extract per-interviewer evidence, compare interviewers across criteria, and "
            "surface disagreements verbatim. Never reference demographic attributes or "
            "compensation/offer amounts."
        ),
    )
