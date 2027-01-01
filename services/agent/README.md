# `services/agent` — Clinical Copilot Reasoning Service

The stateless orchestration service behind `POST /ask` and `POST /ask/stream`. It is organized as **four subpackages in the execution chain** (`ingress/`, `engine/`, `postprocess/`, `presentation/`), **coordinated by `turn.py`**, plus **two leaf packages** (`routing/`, `telemetry/`) that never import upward.

Import direction and module ownership rules are specified in [`docs/architecture/13-agent_module_boundaries.md`](../../docs/architecture/13-agent_module_boundaries.md) and enforced offline by `tests/agent/test_layer_separation.py`.

![services/agent architecture showing Django BFF entering ingress/, turn.py orchestrating engine/, postprocess/, and presentation/ to produce a guardrail-checked answer, with leaf packages routing/ and telemetry/ and downstreams Vertex AI Gemini, MCP Tool Server, and Langfuse](../../assets/diagrams/agent_service.png)

*Diagram shows package roles and main boundaries (editable Mermaid source in [`assets/diagrams/src/agent_service.mmd`](../../assets/diagrams/src/agent_service.mmd)); full module inventory below.*

## Invariants (Each Enforced by a Test)

- **Acyclic import graph:** Upper packages only import downward and leaf packages never import upward (`test_subpackage_import_dag_is_acyclic`).
- **Single citation owner:** Only `postprocess/citations.py` defines citation-marker regexes, and `presentation/` never transforms markers (`test_law1_only_citations_defines_a_marker_regex`, `test_law1_presentation_never_transforms_a_citation_marker`).
- **Single settlement and fallback boundary:** `engine/` never calls `settle_answer` or selects user-facing fallback prose (`test_law2_the_engine_never_calls_settle_answer`, `test_law2_fallback_sentences_live_in_postprocess`).
- **Single model gateway:** Only `engine/gateway.py` imports the Vertex AI provider SDK (`test_only_gateway_imports_vertex_provider_sdk`).
- **Post-guardrail trace recording:** Root Langfuse trace output is written once in `turn.py` after guardrails run (`test_law5_the_trace_is_written_once_in_turn`).

## Modules

Every non-`__init__.py` module under `services/agent/` is listed below (enforced by `test_agent_readme_mentions_every_module`).

### Root orchestrator
Shared turn coordinator invoked by both HTTP routes so `/ask` and `/ask/stream` enforce identical checks.

- **`turn.py`** — Coordinates one turn end to end: deadline, tool session, hydration, settlement, guardrails, presentation, and trace output.

### `ingress/`
HTTP/SSE transport, caller authentication, wire schemas, and prompt-safety checks before any model runs.

- **`ingress/http.py`** — Starlette routes (`/ask`, `/ask/stream`, health check) handling IAM, SSE keepalives, streaming, and final responses.
- **`ingress/contracts.py`** — Pydantic request/response contracts rejecting malformed payloads before and after model execution.
- **`ingress/safety.py`** — Local delimiter/override rules always run first; Google Cloud Model Armor is off by default unless `MODEL_ARMOR_TEMPLATE` is set.
- **`ingress/run.py`** — Developer CLI for invoking the agent directly over stdio or HTTP (off the request path).

### `routing/`
Leaf package owning slash-command dispatch, canonical tool registries, and upfront admission context.

- **`routing/routing.py`** — Slash-command table (`/ehr`, `/labs`, `/meds`, `/pubmed`), routing predicates, and canonical tool wire-name registries.
- **`routing/admission_context.py`** — Fetches structured admission features once upfront and frames them as grounded context.
- **`routing/encounter.py`** — Classifies records as inpatient admissions versus outpatient visits outside readmission scope.

### `engine/`
Model execution, fixed command paths, MCP tool dispatch, and prompts. Never settles final citation prose.

- **`engine/graph.py`** — Bounded LangGraph ReAct loop for open-ended clinical questions.
- **`engine/deterministic.py`** — Fixed-tool command workflows (`/ehr`, `/labs`, `/meds`, `/pubmed`) with no open tool loop.
- **`engine/gateway.py`** — Vertex AI gateway pinning `gemini-4-hydrogen` (`global`) for free-text/`/pubmed` and `gemini-2.5-flash` (`us-east1`) for `/ehr`/`/labs`/`/meds` and stall failover.
- **`engine/model.py`** — Streaming model client capturing tokens, served model ID, safety flags, and finish reason.
- **`engine/tool_executor.py`** — Default-deny `allowed_tools` checks, per-turn call/repeat budgets, session isolation, and payload projection before MCP calls.
- **`engine/mcp_client.py`** — Pooled HTTP client for `services/mcp` with cached tool schemas and session recovery.
- **`engine/comparators.py`** — Benchmark comparator extraction and abstract verification helpers.
- **`engine/prompts.py`** — Single owner of the system prompt and per-command formatting instructions.

### `postprocess/`
Deterministic verification, prose settlement, and follow-up generation applied after model output.

- **`postprocess/answer.py`** — Settles prose once in `turn.py`, repairs formatting, and owns fixed abstention and safety-filter fallbacks.
- **`postprocess/guardrail.py`** — Verifies risk numbers, ages, medications, dispositions, labs, and dates against retrieved evidence.
- **`postprocess/citations.py`** — Sole owner of `^[n]` citation parsing, renumbering, bounds checking, and note-section resolution.
- **`postprocess/evidence_state.py`** — Structured session evidence record tracking retrieved facts across multi-turn chats.
- **`postprocess/discharge_section.py`** — Restricts `/ehr` discharge summaries to note sections that state a discharge plan.
- **`postprocess/followups.py`** — Zero-LLM follow-up chip generator built strictly from facts already in the record.

### `presentation/`
Read-only UI payload composition. Never alters citation indices or mutates agent state.

- **`presentation/a2ui.py`** — Composes A2UI v0.9 surface messages and resolved citation metadata.
- **`presentation/canvas.py`** — Builds risk bands, cohort tables, medication grids, lab trajectories, and unavailable states.
- **`presentation/domain.py`** — Shared display labels for features, note sections, and article fields.

### `telemetry/`
Off-path observability sink; the service runs unchanged when tracing is disabled.

- **`telemetry/observability.py`** — Langfuse client lifecycle, spans, and post-guardrail root trace I/O.
- **`telemetry/stages.py`** — Builds SSE progress stage events emitted while a turn is in flight.

## Run & Test

```bash
.venv/bin/pytest tests/agent/test_layer_separation.py -q   # boundary invariants & README module coverage
make check                                                  # full offline CI suite (zero cloud credentials)
```

End-to-end Tier 1 / Tier 2 evaluation harness and scorecard: [`evaluation/`](../../evaluation/) and [`docs/EVALUATION.md`](../../docs/EVALUATION.md).
