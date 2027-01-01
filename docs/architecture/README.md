# Enterprise Clinical Copilot — Architecture Index

This directory documents the system's 12-layer reference architecture on Google Cloud across the **Online Serving** (Layers 1–8), **Offline Data & MLOps** (feeding Layers 6–7), and **Cross-Cutting Governance** (Layers 9–12) planes. Documents `13`–`15` define **enforceable module-boundary charters** whose package and dependency rules are continuously verified in CI by `tests/agent/test_layer_separation.py`.

## Reference Architecture & Module-Boundary Charters

| File | Layer / Scope | 1-Line Summary |
| :--- | :--- | :--- |
| [`00-reference_architecture_for_agent_system.md`](./00-reference_architecture_for_agent_system.md) | System Overview | End-to-end 12-layer architecture topology, planes, and governing design principles. |
| [`01-client.md`](./01-client.md) | Layer 1 — Client & BFF | Untrusted clinician browser workspace mediated by the Django Backend-for-Frontend. |
| [`02-edge.md`](./02-edge.md) | Layer 2 — Edge & Front Door | Perimeter TLS termination, ingress controls, abuse protection, and global trace stamping. |
| [`03-orchestrator.md`](./03-orchestrator.md) | Layer 3 — Orchestrator | Stateless turn execution engine governing routing, fast paths, ReAct loops, guardrails, and presentation. |
| [`04-model_runtime.md`](./04-model_runtime.md) | Layer 4 — Model Runtime | Centralized LLM gateway enforcing pinned revisions, deadlines, retries, safety thresholds, and token accounting. |
| [`05-tools.md`](./05-tools.md) | Layer 5 — Tools & Grounding | Typed MCP evidence boundary enforcing patient isolation, schema validation, and untrusted-output framing. |
| [`06-custom_ml_models.md`](./06-custom_ml_models.md) | Layer 6 — Custom ML Models | Reproducible training, SHA-256 serving bundles, TreeSHAP attributions, and blue/green promotion for the readmission classifier. |
| [`07-data_and_indexes.md`](./07-data_and_indexes.md) | Layer 7 — Data & Indexes | Read-only serving substrate (BigQuery features, note corpus, Vector Search indexes) and fingerprinted recall-gated ingestion. |
| [`08-memory_session_state.md`](./08-memory_session_state.md) | Layer 8 — Memory & Session State | Admission-pinned multi-turn persistence, passage-ID replay without note duplication, and automated retention sweeps. |
| [`09-evaluation.md`](./09-evaluation.md) | Layer 9 — Evaluation | Stratified offline/live harnesses pairing deterministic checks with an independent LLM-as-a-Judge over frozen rubrics. |
| [`10-observability.md`](./10-observability.md) | Layer 10 — Observability | Split durable PII-free Cloud Logging archive and self-hosted Langfuse tracing with non-blocking telemetry sinks. |
| [`11-security.md`](./11-security.md) | Layer 11 — Security & Identity | Enforced trust boundaries, dedicated IAM workload identities, OIDC auth, prompt-injection framing, and supply-chain checks. |
| [`12-delivery_ci_cd.md`](./12-delivery_ci_cd.md) | Layer 12 — Delivery (CI/CD) | Digest-pinned Cloud Build pipelines, least-privilege deployers, and measure-before-promote release gates. |
| [`13-agent_module_boundaries.md`](./13-agent_module_boundaries.md) | **Charter (CI-Enforced)** — `services/agent/` | Enforces single-responsibility packages and import direction inside the agent service (`test_layer_separation.py`). |
| [`14-mcp_service_architecture.md`](./14-mcp_service_architecture.md) | **Charter (CI-Enforced)** — `services/mcp/` | Enforces stateless MCP serving boundaries and strict separation from offline ingestion pipelines (`test_layer_separation.py`). |
| [`15-evaluation_harness_architecture.md`](./15-evaluation_harness_architecture.md) | **Charter (CI-Enforced)** — `evaluation/` | Enforces self-contained evaluation harness boundaries and parity with production contracts (`test_layer_separation.py`). |

> **Automated Boundary Verification:** Run `.venv/bin/pytest tests/agent/test_layer_separation.py` to verify compliance with charters `13`–`15`.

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
| `docs/architecture/` | System overview (`00`), 12-layer reference architecture (`01`–`12`), and CI-enforced module-boundary charters (`13`–`15`). |
