# Agent Service Architecture & Module Boundary Charter

## 1. Purpose

This document defines the architectural boundaries, module responsibilities, and dependency rules for `services/agent/`. Every module in the agent service has a single, well-defined scope. Cross-package imports and functional responsibilities are strictly governed by this charter and enforced in automated CI tests (`tests/agent/test_layer_separation.py`).

---

## 2. Request Execution Pipeline

Every user turn—whether invoked via a deterministic slash command (`/labs`, `/ehr`, `/meds`, `/pubmed`) or the free-text reasoning loop—flows through a single linear pipeline orchestrated by `services/agent/turn.py`:

1. **Ingress (`ingress/`):** Authenticates the caller, validates the incoming wire payload (`contracts.py`), enforces Client-to-Agent prompt-safety inspection via local delimiter guards and optional Google Cloud Model Armor (`safety.py`, returning HTTP 400 + `turn.refused` span before opening SSE), and streams status stages, provisional prose deltas (`answer_delta` with `"provisional": True`), and reconciled terminal frames (`verify` → `prose_settled` → `answer` / `error`) (`http.py`).
2. **Routing (`routing/`):** Resolves slash commands, evaluates routing predicates, maintains canonical tool registries, classifies encounter type explicitly via pure `hydrate_with_encounter` (returning `(context, encounter_type)` without mutating ambient `ContextVar` state), and constructs the admission context header.
3. **Engine (`engine/`):** Executes the LangGraph reasoning loop (`graph.py`) or deterministic command workflow (`deterministic.py`), centralizes model-egress timeouts and retries in `EgressBudgets` (`gateway.py`, `model.py`), enforces default-deny runtime `allowed_tools` checks before MCP dispatch (`tool_executor.py`, `mcp_client.py`), runs benchmark comparator extraction (`comparators.py`), and returns raw unsettled model responses alongside recorded tool payloads while preserving captured `langfuse_trace_id`. **The engine never calls `settle_answer`, never mutates final citation prose, and never strips citations.**
4. **Orchestration & Settlement (`turn.py`):** Owns explicit turn state (`is_outpatient`, `admission_context`), settles citations once at the orchestrator boundary (`settle_state` → `postprocess.answer.settle_answer`), invokes clinical guardrails, composes UI presentation, validates the wire contract, and records root trace I/O.
5. **Post-Processing (`postprocess/`):** Applies deterministic clinical guardrails (`guardrail.py`), enforces canonical citation numbering and bounds (`citations.py`), manages session evidence ledgers (`evidence_state.py`), parses discharge note headings (`discharge_section.py`), resolves settled prose and fixed fallback/abstention prose (`answer.py`), and generates contextual follow-up suggestions (`followups.py`).
6. **Presentation (`presentation/`):** Transforms the settled, post-processed answer and tool payloads into UI artefacts (resolved source cards, A2UI surfaces, and clinical risk canvases). **Presentation never alters citation indices, mutates agent state, or reads ambient `ContextVar` state.**
7. **Telemetry (`telemetry/`):** Records the final, post-processed served answer on the root Langfuse trace (`set_trace_io`), emits trace spans, logs runtime metrics (`observability.py`), and builds SSE stage progress payloads (`stages.py`).

---

## 3. Subpackage Charter (Owns vs. Forbidden)

| Subpackage | Primary Modules | Owns (Single Responsibility) | Forbidden (Hard Red Lines) |
| :--- | :--- | :--- | :--- |
| **Root Orchestrator** | `turn.py` | End-to-end turn orchestration (`engine` → `settle_state` → `postprocess` → `presentation` → `telemetry`), explicit `is_outpatient` turn state threading, and single root trace I/O settlement. | Implementing domain regexes, prompt templates, or direct MCP tool rendering. |
| **`ingress/`** | `http.py`, `contracts.py`, `run.py`, `safety.py` | HTTP/SSE transport, authentication, wire schemas (`AgentSuccess`, `ResolvedSource`), Client-to-Agent prompt safety / Model Armor inspection (`safety.py`), and SSE stream reconciliation (`_prose_settled`). | Importing `engine/`, `postprocess/`, or `presentation/`; clinical domain logic, prompt templates, citation math, or guardrail evaluation. |
| **`routing/`** | `routing.py`, `admission_context.py`, `encounter.py` | Slash-command dispatch table, routing predicates, canonical tool wire-name registries (`PASSAGE_TOOLS`, `LITERATURE_TOOLS`, `TOOL_WIRE_NAMES`), pure admission hydration (`hydrate_with_encounter`), and encounter classification. | LLM system/formatting prompt instructions (`*_FORMATTING`), user-facing fallback prose, or response post-processing. |
| **`engine/`** | `graph.py`, `deterministic.py`, `gateway.py`, `model.py`, `mcp_client.py`, `tool_executor.py`, `comparators.py`, `prompts.py` | LangGraph state orchestration (`graph.py`), command execution (`deterministic.py`), single Vertex provider gateway + `EgressBudgets` (`gateway.py`), bounded LLM streaming (`model.py`), pooled MCP transport (`mcp_client.py`), default-deny runtime `allowed_tools` adjudication (`tool_executor.py`), benchmark extraction (`comparators.py`), and **all** prompts (`prompts.py`). | Calling `settle_answer` or defining `_settle`; mutating final citation prose; authoring user-facing fallback strings outside `postprocess/`; importing `presentation/` or `ingress/`; importing `langchain_google_genai` outside `gateway.py`. |
| **`postprocess/`** | `guardrail.py`, `citations.py`, `answer.py`, `evidence_state.py`, `discharge_section.py`, `followups.py` | **All** prose validation and settlement: canonical citation numbering, slot counting, and range enforcement (`citations.py`); clinical safety verification (`guardrail.py`); prose settlement (`settle_answer`), deterministic narratives, and fallback/abstention prose (`answer.py`); session evidence ledger (`evidence_state.py`); section heading normalization (`discharge_section.py`); follow-up chips (`followups.py`). | Importing `presentation/`, `engine/`, or `ingress/`. |
| **`presentation/`** | `a2ui.py`, `canvas.py`, `domain.py` | Packaging settled prose and tool payloads into UI structures: source card resolution (`a2ui.py`), clinical risk/comparison canvases (`canvas.py`), and display formatting (`domain.py`). | Mutating answer prose or shifting citation numbers; importing `engine/` or `ingress/`; reading hidden process-global `ContextVar` state from `routing/encounter.py`. |
| **`telemetry/`** | `observability.py`, `stages.py` | Langfuse client lifecycle, span/trace I/O recording (`observability.py`), and SSE stage progress emission (`stages.py`, including provisional `answer_delta` markers). | Importing `engine/`, `postprocess/`, or `presentation/`; defining duplicate tool-name registries. |

---

## 4. Non-Negotiable Architectural Laws

### Law 1: Single Owner for Citations (`postprocess/citations.py`)
`postprocess/citations.py` is the sole module permitted to define what constitutes a citable unit (`citable_passages`, `passage_total`, `citation_bound`), stamp positional `^[n]` markers onto tool payloads (`render_numbered`), or parse, expand, and strip `^[...]` markers from model prose (`enforce_citations`). No other module may define a citation-marker regular expression or maintain a separate slot counter.

### Law 2: Single Owner for Answer Prose Mutation, Settlement & Fallbacks (`postprocess/` at the `turn.py` Boundary)
`engine/` orchestrates state and returns raw model outputs; it never calls `settle_answer` and never regex-edits or renumbers final prose. Citation settlement (`settle_state` → `postprocess.answer.settle_answer`) executes exclusively at the `turn.py` orchestrator boundary. All prose sanitization, deterministic narrative assembly (`medication_narrative`), and fixed fallback/abstention sentences (`SILENT_TURN_SENTENCE`, `OUTPATIENT_SILENT_TURN_SENTENCE`, `OUTPATIENT_EHR_NOTICE`, `GUARDED_ABSTENTION`, `no_evidence_answer`) reside exclusively in `postprocess/answer.py` and `postprocess/guardrail.py`.

### Law 3: Single Owner for Prompt Instructions (`engine/prompts.py`)
All instructions that govern LLM generation—including `SYSTEM_PROMPT`, per-command formatting prompts (`LABS_FORMATTING`, `EHR_FORMATTING`, `MEDS_FORMATTING`, `LITERATURE_FORMATTING`), `FORMATTER_PREAMBLE`, `RETRIEVAL_DEMAND`, and `EHR_RECORD_QUERY`—reside exclusively in `engine/prompts.py`. `routing/` decides *what* to execute; `engine/prompts.py` defines *how* the model writes.

### Law 4: Single Owner for Tool Registries (`routing/`)
Canonical tool wire names, tool capability groupings (`PASSAGE_TOOLS`, `LITERATURE_TOOLS`), and human-readable tool stage labels are declared once in `routing/` and imported by `engine/`, `postprocess/`, and `telemetry/`. Hardcoding duplicate tool-name tuples across modules is prohibited. Default-deny runtime `allowed_tools` enforcement in `engine/tool_executor.py` guarantees the engine never dispatches tools outside the turn's authorized subset.

### Law 5: Honest Trace Attribution (`turn.py` → `telemetry/observability.py`)
Langfuse root trace output (`observability.set_trace_io`) must record the exact final prose served to the caller. Trace output is recorded once in `turn.py` **after** `postprocess` (`settle_state` and `guard_answer`) completes—never inside `engine/graph.py` on intermediate pre-postprocess state—and `graph.ask()` never clobbers a captured root `langfuse_trace_id` after closing inner spans.

---

## 5. Dependency Direction & Allowed Import DAG

Packages must respect a strict top-down dependency graph. Lower layers may never import higher layers, and sibling leaf packages may only import across explicitly declared edges:

* **`ingress/`** → may import `turn.py`, `routing/`, and `telemetry/`. **May not** import `engine/`, `postprocess/`, or `presentation/`.
* **`turn.py`** → may import `routing/`, `engine/`, `postprocess/`, `presentation/`, `telemetry/`, and `ingress/contracts.py` (response schema validation).
* **`presentation/`** → may import `postprocess/citations.py` (read-only source resolution), `postprocess/evidence_state.py` (read-only session evidence state), and shared domain/label utilities. **May not** import `engine/`, `ingress/`, or `routing/encounter.py`.
* **`engine/`** → may import `routing/`, `postprocess/citations.py` (tool-result numbering and citation bounds), `postprocess/answer.py` (read/state helpers `foreign_admission_refusal`, `no_evidence_answer`, `apply_model_reply`, `reject_model_reply`, `outpatient_ehr_notice`, and `medication_narrative`—**never** `settle_answer`), `postprocess/evidence_state.py` (the session's evidence record), and `telemetry/`. **May not** import `presentation/` or `ingress/`.
* **`postprocess/`** → may import `routing/` and `telemetry/`. **May not** import `engine/`, `presentation/`, or `ingress/`.
* **`telemetry/`** → may import `routing/` (for tool label registries). **May not** import `ingress/`, `engine/`, `postprocess/`, or `presentation/`.
* **`routing/`** → leaf foundation package. **May not** import `ingress/`, `engine/`, `postprocess/`, `presentation/`, or `telemetry/`.
