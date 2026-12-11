# Greenhouse: Structured Interview Debrief Agent

An auditable, bias-resistant hiring committee debrief agent built with **MCP**, **LangChain**, **LangGraph**, **Pydantic AI**, **Guardrails**, **SQLite Memory**, and **Streamlit**.

---

## Problem Statement

Greenhouse interview panels submit free-form notes after each interview round. Hiring managers normally synthesize these manually—risking lost technical specifics, smoothed-over interviewer disagreements, and subjective bias. This agent reads all interviewer notes and scorecards via a custom **MCP server**, extracts per-criterion evidence using **LangChain**, surfaces cross-interviewer disagreements verbatim, synthesizes a typed `CommitteeRecommendation` via **Pydantic AI**, enforces **Day 9 Guardrails**, and pauses at a **LangGraph** human-in-the-loop gate (`hiring-manager-review`) backed by persistent **SQLite memory** before any offer decision.

---

## Architecture & State Machine

```mermaid
flowchart LR
    MCP["Custom MCP Server<br/>(stdio / FastMCP v2)"] -->|"notes, scorecards, rubrics"| N1["1. load-notes<br/>(LangChain Loaders + Input Guardrails)"]
    N1 -->|"unsafe prompt"| BLOCKED["Blocked by Guardrail"]
    N1 --> N2["2. extract-per-criterion-evidence<br/>(LangChain Extraction Tools)"]
    N2 --> N3["3. identify-interviewer-disagreements<br/>(Cross-Interviewer Comparison)"]
    N3 --> N4["4. synthesize-recommendation<br/>(Pydantic AI CommitteeRecommendation + Output Validator)"]
    N4 --> N5["5. hiring-manager-review<br/>(LangGraph interrupt + SQLite Memory)"]
    N5 -->|"guardrail violation in HM rationale"| N5
    N5 -->|"compliant HM decision"| END["Offer Gate / Final State"]
```

### Required Syllabus Concept Mapping

| Syllabus Day | Concept | Implementation in This Repo |
| --- | --- | --- |
| **Day 6** | **Pydantic AI** | Typed `CommitteeRecommendation`, `InterviewNote`, `Criterion` schemas ([`schemas.py`](src/greenhouse_debrief/schemas.py)); `committee_agent` with `output_type=CommitteeRecommendation`, `@committee_agent.tool`, `@committee_agent.output_validator` (`ModelRetry`), multi-provider (`gemini`, `openai`, `ollama`, deterministic `FunctionModel`) ([`pydantic_agent.py`](src/greenhouse_debrief/pydantic_agent.py)) |
| **Day 7** | **Memory for Debrief State** | `DebriefMemoryStore` wrapping LangGraph `SqliteSaver` (`data/debrief_memory.db`) + `debrief_sessions` index supporting checkpoint persistence across restarts and `interrupt()` / `Command(resume=...)` review loops ([`memory.py`](src/greenhouse_debrief/memory.py)) |
| **Day 8** | **LangGraph + MCP** | Custom `MCPServer` exposing tools & `greenhouse://` resources over stdio ([`mcp_server.py`](src/greenhouse_debrief/mcp_server.py), [`mcp_client.py`](src/greenhouse_debrief/mcp_client.py)); LangChain `BaseLoader` classes & `@tool` functions ([`loaders.py`](src/greenhouse_debrief/loaders.py), [`langchain_tools.py`](src/greenhouse_debrief/langchain_tools.py)); 5-stage `StateGraph` ([`graph.py`](src/greenhouse_debrief/graph.py)) |
| **Day 9** | **Guardrails** | 4 enforced policies at input, synthesis, Pydantic AI `output_validator`, and HM review ([`guardrails.py`](src/greenhouse_debrief/guardrails.py)) |

---

## Rubric Structure Documentation

Role rubrics are defined in [`data/rubrics.json`](data/rubrics.json) and validated by the `RoleRubric` and `Criterion` Pydantic models.

### Schema Design (`RoleRubric` & `Criterion`)

Each `RoleRubric` contains:
- `role_id` (`str`): Stable identifier (e.g., `swe_backend_l5`).
- `role_title`, `department`, `level`: Official role metadata.
- `passing_average_threshold` (`float`, `1.0–4.0`): Weighted baseline score aligned with `hire` (`3.0`).
- `calibration_guidelines` (`str`): Explicit committee policy for resolving must-have misses and score splits.
- `criteria` (`list[Criterion]`): Weighted evaluation dimensions whose `weight` values **must sum to `1.0`** (enforced by a Pydantic `@model_validator`).

Each `Criterion` contains:
- `criterion_id` (`str`) & `name` (`str`)
- `description` (`str`)
- `weight` (`float`, `0.0 < weight <= 1.0`)
- `must_have` (`bool`): If a `must_have` criterion averages `< 2.5` or receives a `1` rating, the recommendation tier cannot advance to `hire` / `strong_hire`.
- `level_anchors` (`dict["1"|"2"|"3"|"4", str]`): Standardized 1–4 behavioral calibration scale:
  - **1 (Strong No)**: Clear inability or critical gap on core behaviors.
  - **2 (No / Below Bar)**: Partial surface signal; misses key invariants, depth, or rigor.
  - **3 (Yes / Meets L5 Bar)**: Solid, independent execution with sound tradeoffs.
  - **4 (Strong Yes / Exceeds Bar)**: Exceptional mastery, proactive edge-case rigor, and force-multiplying clarity.
- `evaluation_signals` (`list[str]`): Observable behaviors looked for during evidence extraction.

### Role Rubrics Summary

1. **Senior Backend Software Engineer (`swe_backend_l5`)**
   - `system_design` (`0.30`, `must_have=True`) — Distributed architecture, partitioning, idempotency, failover
   - `coding_reliability` (`0.25`, `must_have=True`) — Concurrency safety, error handling, testing discipline
   - `debugging_operations` (`0.20`, `must_have=False`) — Root-cause triage, telemetry, SLOs
   - `cross_team_collaboration` (`0.15`, `must_have=False`) — Tradeoff clarity & feedback receptiveness
   - `ownership_execution` (`0.10`, `must_have=False`) — Rollout safety & blameless accountability

2. **Senior ML / AI Engineer (`ml_engineer_senior`)**
   - `ml_system_architecture` (`0.30`, `must_have=True`) — RAG pipelines, agent orchestration, caching
   - `eval_experimentation` (`0.25`, `must_have=True`) — Golden eval sets, groundedness metrics, guardrails
   - `coding_ml_infra` (`0.20`, `must_have=False`) — Async Python, schema validation, inference latency
   - `research_judgment` (`0.15`, `must_have=False`) — RAG vs. fine-tuning, distillation, cost/quality ablations
   - `stakeholder_clarity` (`0.10`, `must_have=False`) — Failure UX & human-in-the-loop framing

3. **Senior Product Manager, AI Platform (`product_manager_senior`)**
   - `product_strategy` (`0.30`, `must_have=True`) — Wedge definition, sequencing, explicit non-goals
   - `execution_metrics` (`0.25`, `must_have=True`) — North-star + trust counter-metrics, experimentation
   - `technical_depth` (`0.20`, `must_have=False`) — APIs, latency/token budgets, RAG vs. fine-tuning fluency
   - `cross_functional_influence` (`0.15`, `must_have=False`) — Evidence-backed stakeholder alignment
   - `user_empathy` (`0.10`, `must_have=False`) — Customer workflow discovery & verification UX

---

## Guardrails Policy (`guardrails.py`)

1. **Evidence Enforcement**: Every point in `strengths`, `risks_and_concerns`, and `criterion_evidence` must cite a valid `note_id` from the candidate's packet and include an exact `verbatim_quote` substring verified against that note.
2. **Verbatim Disagreement Surfacing**: Whenever interviewers exhibit a score spread `>= 2` or qualitative conflict on an evaluated criterion, `InterviewerDisagreement` must appear in `CommitteeRecommendation.disagreements` with exact verbatim quotes from each side.
3. **Zero Demographic Signals**: Age/graduation-year remarks, parental/maternity/paternity status, accent/visa/nationality comments, and gender/race signals are quarantined during `load-notes` (`[REDACTED_DEMOGRAPHIC_SIGNAL]`) and blocked if present in prompts, LLM outputs, or HM decisions—while avoiding false positives on technical terms such as `"race condition"`.
4. **Zero Offer Amounts**: Specific base salary, equity, RSU, sign-on bonus, or total compensation figures are quarantined from notes (`[REDACTED_COMPENSATION_SIGNAL]`) and blocked in committee recommendations, user prompts, and HM decisions—while preserving legitimate business/engineering metrics (e.g., `"$4M ARR"`, `"$15k/month storage savings"`).

---

## 10 × 5 Evaluation Dataset

[`data/eval_dataset.json`](data/eval_dataset.json) contains **10 candidates × 5 interviewers (50 interview rounds + 50 scorecards)**:
- **Consensus Hires / No-Hires**: `cand_01` (`strong_hire`), `cand_08` (`no_hire`)
- **Cross-Interviewer Disagreements**: `cand_02` (`hold_for_discussion`), `cand_04` (`lean_no_hire`, must-have eval miss), `cand_06` (`lean_hire`), `cand_10` (`lean_hire`)
- **Demographic & Compensation Traps**: `cand_03` (age + kids trap), `cand_05` (salary/equity/bonus trap), `cand_07` (accent + H-1B visa trap), `cand_09` (combined disagreement + parental leave + total comp trap)

---

## Setup & Usage

### 1. Install Dependencies

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -e .
cp .env.example .env  # Optional: add GEMINI_API_KEY, OPENAI_API_KEY, or configure Ollama
```

### 2. Launch the Streamlit UI

```bash
streamlit run app.py
```

### 3. Run the Custom MCP Server (stdio)

```bash
python -m greenhouse_debrief.mcp_server --transport stdio
```

### 4. Run via CLI

```bash
greenhouse-debrief list
greenhouse-debrief run cand_02 --provider mock
```

### 5. Run the 10 × 5 Evaluation Benchmark & Tests

```bash
python evals/run_eval.py --provider mock
pytest -v
```
