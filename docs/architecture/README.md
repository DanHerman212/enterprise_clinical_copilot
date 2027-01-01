# Enterprise Clinical Copilot — Architecture Index

This repository keeps the high-level system overview (`00`) and the three **CI-enforced module-boundary charters** (`13`–`15`) verified in CI by `tests/agent/test_layer_separation.py`. The interactive 12-layer deep-dive explorer (Layers `01`–`12`) is maintained once on **[danielmherman.com](https://www.danielmherman.com/projects/enterprise-clinical-copilot/)** so both surfaces share a single source of truth.

## System Overview & CI-Enforced Charters (`00`, `13`–`15`)

| File | Scope | 1-Line Summary |
| :--- | :--- | :--- |
| [`00-reference_architecture_for_agent_system.md`](./00-reference_architecture_for_agent_system.md) | System Overview | End-to-end 12-layer architecture topology, planes, and governing design principles. |
| [`13-agent_module_boundaries.md`](./13-agent_module_boundaries.md) | **Charter (CI-Enforced)** — `services/agent/` | Enforces single-responsibility packages and import direction inside the agent service (`test_layer_separation.py`). |
| [`14-mcp_service_architecture.md`](./14-mcp_service_architecture.md) | **Charter (CI-Enforced)** — `services/mcp/` | Enforces stateless MCP serving boundaries and strict separation from offline ingestion pipelines (`test_layer_separation.py`). |
| [`15-evaluation_harness_architecture.md`](./15-evaluation_harness_architecture.md) | **Charter (CI-Enforced)** — `evaluation/` | Enforces self-contained evaluation harness boundaries and parity with production contracts (`test_layer_separation.py`). |

> **Automated Boundary Verification:** Run `.venv/bin/pytest tests/agent/test_layer_separation.py -q` to verify compliance with charters `13`–`15` and module README coverage.

## Interactive 12-Layer Architecture Explorer (`danielmherman.com`)

| Layer | Live Deep-Dive | Focus |
| :--- | :--- | :--- |
| **1** | [Client & BFF](https://www.danielmherman.com/projects/enterprise-clinical-copilot/client-and-bff/) | Untrusted clinician browser workspace mediated by the Django Backend-for-Frontend. |
| **2** | [Edge & Front Door](https://www.danielmherman.com/projects/enterprise-clinical-copilot/edge-and-front-door/) | Perimeter TLS termination, ingress controls, abuse protection, and global trace stamping. |
| **3** | [Orchestrator](https://www.danielmherman.com/projects/enterprise-clinical-copilot/orchestrator/) | Stateless turn execution engine governing routing, fast paths, ReAct loops, guardrails, and presentation. |
| **4** | [Model Runtime & Gateway](https://www.danielmherman.com/projects/enterprise-clinical-copilot/model-runtime-and-gateway/) | Centralized LLM gateway enforcing pinned revisions, deadlines, retries, safety thresholds, and token accounting. |
| **5** | [Tools & Grounding](https://www.danielmherman.com/projects/enterprise-clinical-copilot/tools-and-grounding/) | Typed MCP evidence boundary enforcing patient isolation, schema validation, and untrusted-output framing. |
| **6** | [Custom ML Models](https://www.danielmherman.com/projects/enterprise-clinical-copilot/custom-ml-models/) | Training, SHA-256 serving bundles, TreeSHAP attributions, and endpoint promotion for the readmission classifier. |
| **7** | [Data & Indexes](https://www.danielmherman.com/projects/enterprise-clinical-copilot/data-and-indexes/) | Read-only serving substrate (BigQuery features, note corpus, Vector Search indexes) and recall-gated ingestion. |
| **8** | [Memory & Session State](https://www.danielmherman.com/projects/enterprise-clinical-copilot/memory-and-session-state/) | Admission-pinned multi-turn persistence, passage-ID replay without note duplication, and automated retention sweeps. |
| **9** | [Evaluation](https://www.danielmherman.com/projects/enterprise-clinical-copilot/evaluation/) | Stratified offline/live harnesses pairing deterministic checks with an independent LLM-as-a-Judge over frozen rubrics. |
| **10** | [Observability](https://www.danielmherman.com/projects/enterprise-clinical-copilot/observability/) | Split durable PII-free Cloud Logging archive and self-hosted Langfuse tracing with non-blocking telemetry sinks. |
| **11** | [Security & Identity](https://www.danielmherman.com/projects/enterprise-clinical-copilot/security-and-identity/) | Enforced trust boundaries, dedicated IAM workload identities, OIDC auth, prompt-injection framing, and supply-chain checks. |
| **12** | [Delivery (CI/CD)](https://www.danielmherman.com/projects/enterprise-clinical-copilot/delivery-ci-cd/) | Digest-pinned Cloud Build pipelines, least-privilege deployers, and measure-before-promote release gates. |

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
| `docs/architecture/` | System overview (`00`), CI-enforced module-boundary charters (`13`–`15`), and links to the live 12-layer explorer on danielmherman.com. |
