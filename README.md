# Enterprise Clinical Copilot (Backend)

Enterprise Clinical Copilot (ECC) is a full-stack clinical decision-support system built on Google Cloud to help clinicians evaluate 30-day unplanned hospital readmission risk at discharge. This repository houses the backend AI services: the stateless LangGraph/Gemini agent orchestrator, the Model Context Protocol (MCP) tool server, the custom ML readmission training and serving pipelines, and the automated evaluation harness.

The clinician-facing browser workspace, Django Backend-for-Frontend (BFF), and Edge/Terraform perimeter live in the companion repository: [DanHerman212/danielmherman](https://github.com/DanHerman212/danielmherman).

## System Topology

```mermaid
flowchart LR
    EDGE["Edge / WAF<br/>(Cloud Armor + LB)"] --> BFF["Django BFF<br/>(danielmherman)"]
    BFF --> AGENT["Agent Orchestrator<br/>(services/agent)"]
    AGENT --> MCP["MCP Tool Server<br/>(services/mcp)"]
    MCP --> VERTEX["Vertex AI<br/>(Readmission Endpoint)"]
    MCP --> DATA["BigQuery + Vector Search<br/>(Features & Clinical Notes)"]
    MCP --> PUBMED["PubMed E-utilities<br/>(Biomedical Literature)"]
    ELT["Dataform ELT + MLOps<br/>(definitions/, mlops/)"] -.-> DATA
    ELT -.-> VERTEX
```

- **Online Serving:** Inbound requests traverse Edge/WAF (`danielmherman`) for TLS/perimeter enforcement and Django BFF for authentication, cohort authorization, quotas, and session state before reaching `services/agent` over IAM/OIDC.
- **Evidence Boundary:** `services/agent` accesses patient features, discharge notes, risk predictions, and PubMed records exclusively through typed MCP tools in `services/mcp` with patient-level isolation and deterministic guardrails.
- **Offline Planes:** Dataform SQL pipelines (`definitions/`) and Vertex AI MLOps workflows (`mlops/`) materialize read-only analytical tables, SHA-256 verified XGBoost/TreeSHAP serving bundles, and recall-gated Vector Search indexes.

## 60-Second Local Quickstart (Zero Cloud Credentials)

Requires Python 3.12 and `make`. No GCP credentials, live endpoints, or `.env` configuration are required for local verification.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r services/agent/requirements.txt -r services/mcp/requirements.txt pytest ruff bandit jsonschema kfp numpy openai
make check
```

*(Exact pinned CI package versions are declared in [`.github/workflows/ci.yml`](.github/workflows/ci.yml).)*

| Target | What It Runs |
| :--- | :--- |
| `make lint` | Ruff lint & complexity (`C901 <= 15`) + Bandit SAST (`-ll --skip B104,B608`) on `services/` and `shared/`. |
| `make boundaries` | CI-enforced architecture layer-separation tests (`tests/agent/test_layer_separation.py`). |
| `make test` | Full offline `pytest` suite (`-m "not live"`), excluding the live-ADC stdio test. |
| `make check` | Runs `lint`, `boundaries`, and `test` sequentially (mirrors [`.github/workflows/ci.yml`](.github/workflows/ci.yml)). |

## Repository Map

| Path | Responsibility |
| :--- | :--- |
| `services/agent/` | Stateless LangGraph + Gemini orchestrator, routing, guardrails, citations, A2UI presentation, and telemetry. |
| `services/mcp/` | FastMCP clinical tool server (`predict_readmission`, `rag_search`, lab/med tools, PubMed) and KFP RAG ingest pipelines. |
| `shared/` | Cross-service contracts, A2UI schemas, structured error taxonomy, and shared configuration helpers. |
| `evaluation/` | Stratified dev/holdout evaluation suites, frozen rubric, trace capture, and independent LLM-as-a-Judge harness. |
| `mlops/` | XGBoost readmission model training, feature encoding contract, calibration/evaluation, and custom prediction routine (CPR) serving. |
| `definitions/` | Dataform SQLX ELT pipeline building cohorts, splits, features, and serving marts in BigQuery. |
| `infra/` | Infrastructure manifests for the self-hosted observability stack (`infra/langfuse/`). |
| `scripts/` | Active operational utilities for endpoint launch/teardown, RAG recall-gated deploys, Cloud Run scaling, retention, and fixture sync. |
| `tests/` | Domain-organized offline unit, contract, guardrail, boundary, and evaluation harness test suites. |
| `docs/architecture/` | 12-layer reference architecture specification (`00`–`12`) and CI-enforced module-boundary charters (`13`–`15`). |

## Architecture & Deep-Dive Documentation

- **Architecture Index:** [`docs/architecture/README.md`](docs/architecture/README.md) — index of the 12-layer reference architecture (`00`–`12`) and the three **CI-enforced module-boundary charters** verified by `make boundaries`:
  - [`13-agent_module_boundaries.md`](docs/architecture/13-agent_module_boundaries.md) (`services/agent/`)
  - [`14-mcp_service_architecture.md`](docs/architecture/14-mcp_service_architecture.md) (`services/mcp/`)
  - [`15-evaluation_harness_architecture.md`](docs/architecture/15-evaluation_harness_architecture.md) (`evaluation/`)
- **Service & Pipeline Guides:**
  - Agent Service: [`services/agent/README.md`](services/agent/README.md)
  - MCP Tool Server & RAG Pipelines: [`services/mcp/README.md`](services/mcp/README.md)
  - MLOps Training & Serving: [`mlops/README.md`](mlops/README.md)
  - Dataform ELT Pipeline: [`definitions/README.md`](definitions/README.md)
  - Evaluation Benchmark Scorecard: [`docs/EVALUATION.md`](docs/EVALUATION.md)
  - Evaluation Rubric (Full v9 Judge Spec): [`evaluation/rubric.md`](evaluation/rubric.md)
