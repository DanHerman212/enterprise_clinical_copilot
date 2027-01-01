# Enterprise Clinical Copilot — Architecture Index

This repository keeps the high-level system overview (`00`) and the three **CI-enforced module-boundary charters** (`13`–`15`) verified in CI by `tests/agent/test_layer_separation.py`.

## System Overview & CI-Enforced Charters (`00`, `13`–`15`)

| File | Scope | 1-Line Summary |
| :--- | :--- | :--- |
| [`00-reference_architecture_for_agent_system.md`](./00-reference_architecture_for_agent_system.md) | System Overview | End-to-end 12-layer architecture topology, planes, and governing design principles. |
| [`13-agent_module_boundaries.md`](./13-agent_module_boundaries.md) | **Charter (CI-Enforced)** — `services/agent/` | Enforces single-responsibility packages and import direction inside the agent service (`test_layer_separation.py`). |
| [`14-mcp_service_architecture.md`](./14-mcp_service_architecture.md) | **Charter (CI-Enforced)** — `services/mcp/` | Enforces stateless MCP serving boundaries and strict separation from offline ingestion pipelines (`test_layer_separation.py`). |
| [`15-evaluation_harness_architecture.md`](./15-evaluation_harness_architecture.md) | **Charter (CI-Enforced)** — `evaluation/` | Enforces self-contained evaluation harness boundaries and parity with production contracts (`test_layer_separation.py`). |

> **Automated Boundary Verification:** Run `.venv/bin/pytest tests/agent/test_layer_separation.py -q` to verify compliance with charters `13`–`15` and module README coverage.

## Repository Map

| Path | Responsibility |
| :--- | :--- |
| `services/agent/` | Stateless LangGraph + Gemini orchestrator, routing, guardrails, citations, Agent-to-UI (A2UI) presentation, and telemetry. |
| `services/mcp/` | FastMCP clinical tool server (`predict_readmission`, `rag_search`, lab/med tools, PubMed) and Kubeflow Pipelines (KFP) RAG ingest jobs. |
| `shared/` | Cross-service contracts, A2UI schemas, structured error taxonomy, and shared configuration helpers. |
| `evaluation/` | Stratified dev/holdout evaluation suites, frozen rubric, trace capture, and independent LLM-as-a-Judge harness. |
| `mlops/` | XGBoost readmission model training, feature encoding contract, calibration/evaluation, and custom prediction routine (CPR) serving. |
| `definitions/` | Dataform SQLX ELT pipeline building cohorts, splits, features, and serving marts in BigQuery. |
| `infra/` | Infrastructure manifests for the self-hosted observability stack (`infra/langfuse/`). |
| `scripts/` | Operational utilities for endpoint launch/teardown, RAG recall-gated deploys, Cloud Run scaling, retention, and fixture sync. |
| `tests/` | Domain-organized offline unit, contract, guardrail, boundary, and evaluation harness test suites. |
| `docs/architecture/` | System overview (`00`) and CI-enforced module-boundary charters (`13`–`15`). |
