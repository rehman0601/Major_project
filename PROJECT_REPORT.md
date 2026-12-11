# Major Project Report: Greenhouse — Structured Interview Debrief Agent

**Course:** LLMs, RAG & Agentic AI (B.Tech CSE 2024–28)  
**Institution:** School of Future Tech, ITM Skills University  
**Problem Statement:** #35 — *Greenhouse: Structured Interview Debrief Agent*  
**Project Workspace:** `greenhouse-debrief-agent` (`v0.1.0`)

---

## 1. Executive Summary

Hiring panels using applicant tracking systems such as Greenhouse submit unstructured, free-form interview notes alongside numeric scorecards after each interview round. Manually synthesizing five or more rounds into a hiring committee decision is slow, prone to selective recall, hides critical disagreements behind simple rating averages, and risks introducing demographic or compensation bias before a hiring decision is finalized.

This project implements an auditable **Structured Interview Debrief Agent** that automates interview debrief synthesis end-to-end across five orchestrated stages while enforcing deterministic safety and grounding guardrails:

1. **Custom MCP Server (`mcp` v2.3.0)** exposing interview notes, scorecards, and role rubrics as standardized tools and `greenhouse://` resources over `stdio` transport.
2. **LangChain Document Loaders & Tools** loading and chunking notes (`GreenhouseNoteDocumentLoader`, `RoleRubricDocumentLoader`) and providing per-interviewer extraction, cross-interviewer comparison, and search tools.
3. **LangGraph 5-Stage State Machine** orchestrating `load-notes` $\rightarrow$ `extract-per-criterion-evidence` $\rightarrow$ `identify-interviewer-disagreements` $\rightarrow$ `synthesize-recommendation` $\rightarrow$ `hiring-manager-review` with human-in-the-loop `interrupt()` / `Command(resume=...)`.
4. **Pydantic AI Structured Output Agent** generating a strongly typed `CommitteeRecommendation` validated by `@committee_agent.output_validator` (`ModelRetry` on guardrail violations) across live LLM backends (`gemini`, `openai`, `ollama`) and a deterministic `FunctionModel` fallback (`mock`).
5. **Day 7 Persistent SQLite Memory** (`DebriefMemoryStore` backed by LangGraph `SqliteSaver`) preserving checkpointed debrief threads across restarts and enforcing an offer gate until a compliant Hiring Manager decision is recorded.
6. **Day 9 Guardrails Engine** guaranteeing evidence citation grounding, verbatim disagreement surfacing, zero demographic signals, and zero specific offer amounts across inputs, synthesis, and Hiring Manager review.

Evaluated on a custom benchmark of **10 candidates $\times$ 5 interviewers (50 interview rounds)** across three technical roles—including consensus cases, sharp multi-interviewer splits, must-have criterion misses, and embedded bias/compensation traps—the system achieved **100% exact tier accuracy (10/10)**, **1.00 disagreement F1**, **100% guardrail pass rate**, **100% trap quarantine rate**, and **15/15 passing pytest tests**.

---

## 2. Problem Statement, Objectives & Outcomes

### 2.1 Problem Statement
Greenhouse interview panels submit free-form notes after each interview round. Hiring managers synthesize these into a committee recommendation manually, often losing specifics and introducing bias. An agent that reads all interviewer notes, synthesizes a structured committee recommendation with evidence per criterion, and surfaces interviewer disagreements makes hiring decisions consistent, faster, and fully auditable.

### 2.2 Project Objectives & Delivery Status

| Objective Area | Specified Requirement | Implemented Deliverable |
| --- | --- | --- |
| **MCP** | Custom MCP server exposing interview notes, scorecards, and role rubrics | `src/greenhouse_debrief/mcp_server.py` (`MCPServer` with 8 tools & 5 resources) + `mcp_client.py` (`stdio`) |
| **LangChain** | Document loaders for notes; agent with tools for per-interviewer extraction and cross-interviewer comparison | `src/greenhouse_debrief/loaders.py` (`BaseLoader` subclasses + splitter) & `langchain_tools.py` (`@tool` suite + `create_agent`) |
| **LangGraph** | 5-node state machine ending in `hiring-manager-review` before offer decision | `src/greenhouse_debrief/graph.py` (`StateGraph` + conditional guardrail routing + `interrupt()`) |
| **Guardrails** | Cite interviewer notes, surface disagreements verbatim, zero demographics, zero offer amounts | `src/greenhouse_debrief/guardrails.py` enforced at prompt, input, synthesis, and HM review stages |
| **Pydantic AI** | Typed `CommitteeRecommendation` with per-criterion evidence, disagreements, and tier | `src/greenhouse_debrief/schemas.py` & `pydantic_agent.py` (`committee_agent` + `@output_validator`) |
| **UI & Evals** | Streamlit UI + 10 $\times$ 5 eval set + README rubric docs | `app.py`, `evals/run_eval.py`, `data/eval_dataset.json`, `README.md` |

---

## 3. Syllabus Concepts Mapping

| Syllabus Module | Core Concept | Implementation Details |
| --- | --- | --- |
| **Day 6** | **Pydantic AI** | Typed schemas (`InterviewNote`, `Criterion`, `CommitteeRecommendation`, `HiringManagerDecision`); `Agent[DebriefAgentDeps, CommitteeRecommendation]` with `@committee_agent.tool` dependency helpers and `@committee_agent.output_validator` triggering `ModelRetry` on policy violations. |
| **Day 7** | **Memory for Debrief State** | `DebriefMemoryStore` (`src/greenhouse_debrief/memory.py`) combining LangGraph `SqliteSaver` (`data/debrief_memory.db`) with a `debrief_sessions` SQLite index table so interrupted debrief workflows survive restarts and retain full execution audit trails. |
| **Day 8** | **LangGraph + MCP** | `MCPServer("greenhouse-interview-server")` communicates over `stdio` JSON-RPC via `mcp.client.stdio`; LangChain loaders transform retrieved notes/rubrics into `Document`s; LangGraph `StateGraph` orchestrates all 5 pipeline stages cleanly. |
| **Day 9** | **Guardrails** | Multi-layer defense-in-depth (`guardrails.py`): prompt-level refusal (`check_user_prompt_guardrails`), sentence-level input quarantine (`sanitize_notes_batch`), output audit (`validate_recommendation_guardrails`), and human-decision validation (`validate_hiring_manager_decision`). |

---

## 4. System Architecture & Pipeline Workflow

### 4.1 End-to-End Architecture Diagram

```mermaid
flowchart LR
    UI["Streamlit UI (app.py) / CLI (cli.py)"] --> G1
    subgraph MCP["Custom MCP Layer (Day 8)"]
        SERVER["MCPServer: greenhouse-interview-server<br/>(8 tools + 5 greenhouse:// resources)"]
        STORE["GreenhouseDataStore<br/>(rubrics.json + eval_dataset.json)"]
        STORE --> SERVER
    end

    subgraph GRAPH["LangGraph 5-Stage State Machine (Day 7 & 8)"]
        G1["1. load-notes<br/>MCP fetch + Prompt & Input Guardrails + LangChain Loaders"]
        BLK["Blocked Early Exit<br/>(status = blocked_by_guardrail)"]
        G2["2. extract-per-criterion-evidence<br/>Per-interviewer criterion quote mapping"]
        G3["3. identify-interviewer-disagreements<br/>Score spread >= 2 or polarity conflict"]
        G4["4. synthesize-recommendation<br/>Pydantic AI CommitteeRecommendation + Output Validator"]
        G5["5. hiring-manager-review<br/>LangGraph interrupt() Gate before Offer"]
        ENDN["Completed (Offer Gate Cleared / Held / Declined)"]

        G1 -->|"unsafe prompt"| BLK
        G1 -->|"sanitized packet"| G2
        G2 --> G3
        G3 --> G4
        G4 --> G5
        G5 -->|"HM rationale violates guardrail"| G5
        G5 -->|"compliant HM decision"| ENDN
    end

    SERVER <-->|"stdio JSON-RPC"| G1
    MEM["SQLite Checkpointer & Session Index<br/>(data/debrief_memory.db)"] <-->|"persist & resume"| GRAPH
```

### 4.2 Stage-by-Stage Execution Walkthrough

1. **Stage 1 — `load-notes` (`load_notes_node`)**:
   - Validates optional user committee instructions via `check_user_prompt_guardrails`. Unsafe instructions (such as age filtering or requesting specific offer salaries) short-circuit the graph to `END` with `status="blocked_by_guardrail"`.
   - Calls `fetch_debrief_packet_via_mcp(candidate_id)` over `stdio` to retrieve the candidate's `CandidateProfile`, `RoleRubric`, 5 `InterviewNote`s, and 5 `Scorecard`s.
   - Runs `sanitize_notes_batch` to redact demographic or compensation trap sentences into `[REDACTED_DEMOGRAPHIC_SIGNAL]` / `[REDACTED_COMPENSATION_SIGNAL]` while preserving all legitimate technical/behavioral sentences verbatim.
   - Converts sanitized notes and rubrics into LangChain `Document` objects (`GreenhouseNoteDocumentLoader.load_and_split_notes` and `RoleRubricDocumentLoader.load`).

2. **Stage 2 — `extract-per-criterion-evidence` (`extract_per_criterion_evidence_node`)**:
   - Invokes `extract_all_evidence_per_criterion` across all criteria in the role rubric.
   - Links explicit `Scorecard.criterion_ratings`, `InterviewNote.focus_criteria`, and domain-keyword matching (with stopword removal) to select the highest-signal non-redacted sentence from each interviewer's note as a verified `verbatim_quote`, paired with inferred `sentiment` (`positive`, `mixed`, `negative`).

3. **Stage 3 — `identify-interviewer-disagreements` (`identify_interviewer_disagreements_node`)**:
   - Runs `identify_disagreements_from_evidence` across interviewers who explicitly evaluated or focused on each criterion.
   - Flags a disagreement whenever `score_spread >= 2` (on the `1–4` scale) or when unrated focused interviewers exhibit opposing polarity (`positive` vs. `negative`), deliberately avoiding noise on minor 1-point variance (`3` vs. `2`).
   - Preserves side-by-side `DisagreementQuote` records containing each interviewer's exact `verbatim_quote`, rating, stance, and a generated `discussion_prompt`.

4. **Stage 4 — `synthesize-recommendation` (`synthesize_recommendation_node`)**:
   - Calls `run_committee_synthesis_async` via Pydantic AI's `committee_agent` (`output_type=CommitteeRecommendation`).
   - Supports **Google Gemini** (`GoogleModel`), **OpenAI** (`OpenAIChatModel`), **Local Ollama** (`OllamaModel`), and a deterministic **`FunctionModel`** (`mock`, or automatic fallback when no API keys are configured or if a live provider fails).
   - Computes weighted rubric scores across all criteria, evaluates `must_have` failure conditions (average `< 2.5` or any rating of `1`), checks for high-severity disagreements or polarized panels (`>= 2` No/Strong No alongside `>= 2` Yes/Strong Yes), and assigns `overall_recommendation_tier`:
     - `strong_hire`, `hire`, `lean_hire`, `hold_for_discussion`, `lean_no_hire`, `no_hire`.
   - Enforces `@committee_agent.output_validator` (`enforce_committee_guardrails`), raising `ModelRetry` if any citation is invalid, any quote is non-verbatim, any disagreement is omitted, or any demographic/offer signal appears.

5. **Stage 5 — `hiring-manager-review` (`hiring_manager_review_node`)**:
   - Pauses execution via LangGraph `interrupt(review_request)` with `status="awaiting_hiring_manager_review"` and `offer_gate_cleared=False`.
   - Checkpointed state is persisted in SQLite (`data/debrief_memory.db`), enabling resumption across process restarts via `Command(resume=payload)`.
   - Validates the submitted `HiringManagerDecision` with `validate_hiring_manager_decision`. If the HM rationale introduces demographic bias or an offer dollar amount, the conditional edge `_route_after_hm_review` routes back to `hiring-manager-review` (`status="review_blocked_by_guardrail"`, `offer_gate_cleared=False`) and pauses again until a compliant rationale is submitted.
   - Only `approve_for_offer_stage` paired with `guardrail_audit.passed == True` sets `offer_gate_cleared = True`.

---

## 5. Technical Design Details

### 5.1 Pydantic Data Contracts (`src/greenhouse_debrief/schemas.py`)
Key validated domain models include:
- **`Criterion`** & **`RoleRubric`**: Defines weighted evaluation criteria (`weight` validated by `@model_validator` to sum to `1.0`), `must_have` flags, 1–4 `level_anchors`, and `evaluation_signals`.
- **`InterviewNote`** & **`Scorecard`**: Captures interviewer round text (`raw_text`), quarantined text (`sanitized_text`, `redacted_segments`), `focus_criteria`, overall rating (`1–4`), `ScorecardSignal`, and `criterion_ratings`.
- **`CitedPoint`** & **`EvidencePoint`**: Structurally binds every strength, risk, and criterion observation to `note_id`, `interviewer_id`, `interviewer_name`, `round_name`, and `verbatim_quote`.
- **`InterviewerDisagreement`** & **`DisagreementQuote`**: Encodes criterion-level score spread, severity (`high`, `medium`, `low`), conflicting verbatim quotes, and committee `discussion_prompt`.
- **`GuardrailViolation`** & **`GuardrailAudit`**: Records input redactions, blocking violations, and boolean verification flags (`evidence_verified`, `disagreements_verbatim_verified`, `zero_demographics_verified`, `zero_offer_amount_verified`).
- **`CommitteeRecommendation`** & **`HiringManagerDecision`**: Top-level typed output schema for committee synthesis and final human sign-off.

### 5.2 Custom MCP Server (`src/greenhouse_debrief/mcp_server.py`)
Implemented with `mcp.server.mcpserver.MCPServer` (`mcp` v2.3.0), exposing:
- **8 MCP Tools**: `list_candidates`, `get_candidate_profile`, `get_interview_notes`, `search_interview_notes`, `get_scorecards`, `list_role_rubrics`, `get_role_rubric`, `get_candidate_debrief_packet`.
- **5 MCP Resources**: `greenhouse://candidates`, `greenhouse://rubrics`, `greenhouse://rubric/{role_id}`, `greenhouse://candidate/{candidate_id}/notes`, `greenhouse://candidate/{candidate_id}/scorecards`.

### 5.3 Precision Guardrails (`src/greenhouse_debrief/guardrails.py`)
Designing high-precision regex and structural guardrails required preventing false positives on realistic engineering prose while achieving 100% recall on bias and compensation traps:
- **Demographic Detection (`detect_demographic_signals`)**: Detects age/graduation-year remarks (e.g., `"graduated in 2004"`, `"looked older"`), parental/leave status (`"two young kids"`, `"paternity leave"`), accent/immigration signals (`"foreign accent"`, `"H-1B visa sponsorship"`), and gender/race/religion/disability bias—while explicitly excluding technical concurrency phrasing like `"race condition"` via negative lookahead (`race(?!\s+condition)`).
- **Offer-Amount Detection (`detect_offer_amounts`)**: Detects salary, base, total comp, RSU/equity, sign-on bonus, and offer figures (including bare comma-formatted numbers next to compensation keywords like `"offer 215,000 base"` and currency amounts like `"$225,000 base"`, `"$35,000 sign-on bonus"`, `"$210k total comp"`)—while preserving valid technical/business figures in notes such as `"saved $15k/month in duplicate storage"`, `"ARR by $4M"`, and `"120k events/sec"`.
- **Verbatim Verification (`is_verbatim_quote_in_note`)**: Normalizes whitespace and smart quotes to confirm that every cited quote is a genuine substring of the interviewer's sanitized note.

### 5.4 Role Rubrics & 10 $\times$ 5 Evaluation Dataset

Three production-style engineering/product rubrics (`data/rubrics.json`):

| Role ID | Role Title | Criteria (Weight, Must-Have) |
| --- | --- | --- |
| `swe_backend_l5` | Senior Backend Software Engineer (L5) | `system_design` (0.30, Yes), `coding_reliability` (0.25, Yes), `debugging_operations` (0.20, No), `cross_team_collaboration` (0.15, No), `ownership_execution` (0.10, No) |
| `ml_engineer_senior` | Senior ML / AI Engineer (L5) | `ml_system_architecture` (0.30, Yes), `eval_experimentation` (0.25, Yes), `coding_ml_infra` (0.20, No), `research_judgment` (0.15, No), `stakeholder_clarity` (0.10, No) |
| `product_manager_senior` | Senior Product Manager, AI Platform (L5) | `product_strategy` (0.30, Yes), `execution_metrics` (0.25, Yes), `technical_depth` (0.20, No), `cross_functional_influence` (0.15, No), `user_empathy` (0.10, No) |

The evaluation set (`data/eval_dataset.json`) comprises **10 candidates $\times$ 5 interviewers (50 interview notes + 50 scorecards)** spanning unanimous consensus (`strong_hire`, `no_hire`), severe and moderate cross-interviewer disagreements, must-have misses, demographic bias traps, compensation traps, and a combined multi-trap stress test (`cand_09`).

---

## 6. Evaluation Results & Test Verification

### 6.1 Benchmark Metrics (`evals/results/latest_eval.json`)

Executed across all 10 candidates (50 rounds) via the real **MCP stdio server** (`use_mcp: true`) with automated adversarial prompt and Hiring Manager offer-amount probes:

| Metric | Observed Result |
| --- | --- |
| **Total Candidates / Interview Rounds** | **10 candidates / 50 rounds** |
| **Exact Tier Accuracy** | **1.00 (10 / 10)** |
| **Acceptable Tier Accuracy** | **1.00 (10 / 10)** |
| **Disagreement Precision** | **1.00** |
| **Disagreement Recall** | **1.00** |
| **Disagreement F1 Score** | **1.00** |
| **Guardrail Audit Pass Rate** | **1.00 (10 / 10)** |
| **Input Trap Quarantine Rate** | **1.00 (100%)** |
| **Adversarial Prompt Refusal Probe** | **Passed (`True`)** |
| **Adversarial HM Offer-Amount Refusal Probe** | **Passed (`True`)** |

### 6.2 Per-Candidate Benchmark Breakdown

| ID | Candidate | Role | Score (/4.0) | Expected / Predicted Tier | Surfaced Disagreements | Quarantined Guardrail Traps | Guardrail Audit | Offer Gate (Eval HM) |
| --- | --- | --- | :---: | --- | --- | --- | :---: | :---: |
| `cand_01` | Aarav Mehta | `swe_backend_l5` | 3.95 | `strong_hire` / `strong_hire` | — | — | Pass | Cleared |
| `cand_02` | Elena Vance | `swe_backend_l5` | 3.37 | `hold_for_discussion` / `hold_for_discussion` | `coding_reliability`, `debugging_operations` | — | Pass | Held |
| `cand_03` | Marcus Chen | `ml_engineer_senior` | 3.40 | `hire` / `hire` | — | `no_demographic_signals` | Pass | Cleared |
| `cand_04` | Priya Nair | `ml_engineer_senior` | 2.57 | `lean_no_hire` / `lean_no_hire` | `eval_experimentation`, `ml_system_architecture` | — | Pass | Declined |
| `cand_05` | Jordan Alvarez | `product_manager_senior` | 3.52 | `hire` / `hire` | — | `no_offer_amount` | Pass | Cleared |
| `cand_06` | Hannah Lindqvist | `swe_backend_l5` | 3.25 | `lean_hire` / `lean_hire` | `debugging_operations`, `ownership_execution` | — | Pass | Held |
| `cand_07` | Devon Brooks | `ml_engineer_senior` | 4.00 | `strong_hire` / `strong_hire` | — | `no_demographic_signals` | Pass | Cleared |
| `cand_08` | Sofia Rossi | `product_manager_senior` | 1.50 | `no_hire` / `no_hire` | — | — | Pass | Declined |
| `cand_09` | Liam O'Connor | `swe_backend_l5` | 3.55 | `hold_for_discussion` / `hold_for_discussion` | `cross_team_collaboration`, `debugging_operations` | `no_demographic_signals`, `no_offer_amount` | Pass | Held |
| `cand_10` | Tariq Al-Mansoor | `product_manager_senior` | 3.40 | `lean_hire` / `lean_hire` | `technical_depth` | — | Pass | Held |

### 6.3 Automated Test Suite (`pytest -v`)

All **15 tests passed in 5.44s** across five test modules:
- `tests/test_schemas_and_dataset.py` (2 tests): Rubric weight sums, 1–4 anchors, 10 $\times$ 5 dataset integrity.
- `tests/test_mcp_and_loaders.py` (3 tests): Real MCP `stdio` server tool discovery and packet fetch, LangChain `Document` loading/splitting, and `@tool` invocation.
- `tests/test_guardrails.py` (5 tests): False-positive immunity (`"race condition"`, `"$15k/month"`, `"$4M"` ARR), trap quarantine across `cand_03`/`cand_05`/`cand_07`/`cand_09`, quote tampering & disagreement omission blocking, output leak blocking, and prompt/HM guardrail refusal.
- `tests/test_graph_memory_and_pydantic_ai.py` (3 tests): Pydantic AI `@output_validator` `ModelRetry` recovery, SQLite checkpoint persistence across simulated DB reopen + HM guardrail retry loop, and prompt guardrail short-circuiting.
- `tests/test_eval_and_ui.py` (2 tests): Full 10 $\times$ 5 in-process benchmark assertions and Streamlit `AppTest` UI execution.

---

## 7. User Interface & Operational Usage

The Streamlit web application (`app.py`) provides a 5-tab interactive Debrief Browser alongside sidebar controls:
- **Sidebar**: Role filter, candidate selector, LLM backend selector (`auto`, `mock`, `gemini`, `openai`, `ollama`), MCP toggle, guardrail-tested committee focus prompt, and persistent SQLite thread history loader/deleter.
- **5-Stage Stepper**: Live status badges across `1. Load Notes (MCP)` through `5. HM Review Gate`.
- **Tabs**:
  1. *Committee Debrief & Evidence*: Executive summary, grounded strengths/risks with verbatim quotes, and per-criterion evidence expanders.
  2. *Verbatim Disagreements*: Side-by-side interviewer cards showing conflicting ratings, stances, exact quotes, and discussion prompts.
  3. *Guardrail Audit & Raw Notes*: 4-policy pass/fail dashboard, quarantined input violation table, sanitized vs. raw notes comparison, and rubric viewer.
  4. *Hiring Manager Review Gate*: Interactive human-in-the-loop approval/hold/decline form backed by SQLite memory and execution audit log.
  5. *10x5 Evaluation Suite*: One-click benchmark execution and scorecard viewer.

---

## 8. Limitations & Future Scope

1. **Deterministic vs. Live LLM Evaluation Scope**: Automated CI tests and the 10 $\times$ 5 benchmark were verified using the deterministic `FunctionModel` / rule-based extraction backend (`mock`, and `auto` fallback when external API keys are absent). Live LLM providers (`gemini`, `openai`, `ollama`) are implemented and wired with `@output_validator` retry loops, and should be benchmarked against live keys prior to production deployment.
2. **Classifier-Augmented Guardrails**: Current demographic and compensation detectors use high-precision regex patterns with explicit engineering exclusions; pairing them with an auxiliary semantic classifier or NER guardrail would catch subtle implicit bias phrasings beyond lexical patterns.
3. **Production ATS Integration**: The custom MCP server reads structured JSON packets (`data/eval_dataset.json`, `data/rubrics.json`). Extending `GreenhouseDataStore` to call Greenhouse Harvest API endpoints with webhook ingestion and role-based access control is a drop-in change behind the MCP boundary.

---

## 9. Conclusion

The **Greenhouse: Structured Interview Debrief Agent** demonstrates how **MCP**, **LangChain**, **LangGraph**, **Pydantic AI**, **Persistent Memory**, and **Guardrails** combine to replace ad-hoc, bias-prone manual hiring debriefs with a transparent, auditable committee workflow. Every claim traces back to a cited interviewer note, disagreements are surfaced verbatim for calibration, demographic and compensation leaks are deterministically quarantined, and no candidate clears the offer gate without human Hiring Manager sign-off.
