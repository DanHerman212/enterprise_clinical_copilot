# `services/mcp` — Clinical Copilot Tool Server

Stateless Model Context Protocol (MCP) server exposing **7 registered tools** (`tools.__all__`) over HTTP or stdio.

- The readmission model and original vector index were trained and evaluated offline on credentialed MIMIC-IV data ([`mlops/README.md`](../../mlops/README.md)). Because MIMIC-IV cannot be redistributed, the live demo serves no MIMIC-IV records and runs on MTSamples.com discharge notes paired with synthetic patient records.
- Literature search calls NCBI PubMed E-utilities directly via `httpx` and `defusedxml` (no patient identifiers sent).
- Boundaries and ownership rules are specified in [`docs/architecture/14-mcp_service_architecture.md`](../../docs/architecture/14-mcp_service_architecture.md) and enforced offline by `tests/agent/test_layer_separation.py`.

![services/mcp architecture showing Agent Orchestrator entering Online Serving (server.py, tools/, dependencies/, retrieval/, and Config & Contracts) backed by PubMed E-utilities, Vertex AI, and BigQuery, separated from the Offline Build Path (pipelines/)](../../assets/diagrams/mcp_service.png)

*Diagram shows package roles and serving-vs-pipeline isolation (editable Mermaid source in [`assets/diagrams/src/mcp_service.mmd`](../../assets/diagrams/src/mcp_service.mmd)); full module inventory below.*

## Registered Tools (7)

| Tool | Module | Scope & Data Source |
| :--- | :--- | :--- |
| `predict_readmission` | `tools/prediction.py` | Single `hadm_id` · Vertex AI readmission endpoint + BigQuery features |
| `rag_search` | `tools/retrieval.py` | Single `hadm_id` · Vertex AI Vector Search + BigQuery note passages |
| `rag_search_sections` | `tools/retrieval.py` | Single `hadm_id` · One cited passage per major discharge-note section |
| `discharge_medications` | `tools/retrieval.py` | Single `hadm_id` · Full discharge-medication section chunks |
| `get_lab_trends` | `tools/labs.py` | Single `hadm_id` · Feature-anchored synthetic lab series (`source: "synthetic"`) |
| `get_admission_profile` | `tools/admission_profile.py` | Single `hadm_id` · Decoded demographics and utilization features |
| `search_literature` | `tools/literature.py` | De-identified query only (no `hadm_id`) · NCBI PubMed E-utilities (`httpx` + `defusedxml`) |

## Invariants (Each Enforced by a Test)

- **Serving/pipeline isolation:** Online serving modules never import `pipelines/` (`test_the_online_mcp_tree_never_imports_the_ingest_pipelines`).
- **Zero upward imports to the agent:** `services/mcp/` never imports `services/agent/` (`test_the_mcp_service_never_imports_the_agent`).
- **Top-down subpackage DAG:** `server`, `tools`, `dependencies`, `retrieval`, and `pipelines` only import allowed targets (`test_the_mcp_subpackages_import_only_downwards`).
- **No training or harness coupling:** Shipped services never import `mlops/` or `evaluation/` (`test_no_shipped_module_imports_the_training_package`, `test_no_shipped_module_imports_the_evaluation_harness`).

## Modules

Every non-`__init__.py` module under `services/mcp/` is listed below (enforced by `test_mcp_readme_mentions_every_module`).

### Root server & contracts
Server entrypoint, runtime auth/timeouts, shared configuration, and typed tool contracts.

- **`server.py`** — FastMCP server registering `tools.__all__`, exposing `/health`, and enforcing Bearer auth over HTTP.
- **`config.py`** — Single place for project, region, tables, model pins, and index constants.
- **`contracts.py`** — Typed validators for tool results so malformed outputs surface as errors.
- **`runtime.py`** — Shared authentication and timeout settings agreed between agent and MCP services.

### `tools/`
Stateless MCP tool handlers validating arguments and calling `dependencies/` and `retrieval/`.

- **`tools/prediction.py`** — Scores one admission and returns TreeSHAP risk drivers.
- **`tools/retrieval.py`** — Runs `rag_search`, `rag_search_sections`, and `discharge_medications` scoped to one `hadm_id`.
- **`tools/labs.py`** — Serves `get_lab_trends` with explicit top-level synthetic provenance.
- **`tools/admission_profile.py`** — Returns pre-flight demographic and utilization fields for one admission.
- **`tools/literature.py`** — Queries PubMed E-utilities directly via `httpx` and `defusedxml` without patient IDs.
- **`tools/_validation.py`** — Shared admission-ID validation applied across patient-scoped tools.

### `dependencies/`
External data readers, Vertex AI endpoint handles, and synthetic lab trajectory generators.

- **`dependencies/features/base.py`** — Interface seam decoupling tools from the underlying feature store.
- **`dependencies/features/bigquery_source.py`** — BigQuery feature reader with bounded, thread-safe in-memory row caching.
- **`dependencies/features/manifest.py`** — Resolves the active serving bundle and caches feature column ordering.
- **`dependencies/features/profile.py`** — Decodes human-readable admission profiles from model feature rows.
- **`dependencies/labs/synthetic.py`** — Generates seeded synthetic lab series anchored to each admission's features.
- **`dependencies/model_endpoint.py`** — Thread-safe cached Vertex AI prediction endpoint handle with retries.

### `retrieval/`
Leaf domain package for note parsing, chunking, embeddings, and RAG gate evaluation.

- **`retrieval/sections.py`** — Parses discharge notes into canonical named clinical sections.
- **`retrieval/chunking.py`** — Splits parsed sections into citable passages for indexing and search.
- **`retrieval/embed.py`** — Batch embedding helper targeting `gemini-embedding-001` (`768` dimensions).
- **`retrieval/index_config.py`** — Corpus, chunking, index, evaluation, and deployment settings as code.
- **`retrieval/notes.py`** — Local cache of discharge notes to avoid repeated probe reads.
- **`retrieval/concepts.py`** — Clinical concept tagging with assertion handling (runs in its own environment).
- **`retrieval/source_fingerprint.py`** — Source-table digest tying artifacts to the exact data snapshot.
- **`retrieval/gate.py`** — Pure pass/fail helpers turning recall reports into promotion verdicts.
- **`retrieval/eval_report.py`** — Builds the RAG recall evaluation report artifact.

### `pipelines/` (offline only)
Batch Vertex AI / KFP ingest and recall evaluation jobs. Never imported by online serving.

- **`pipelines/rag_ingest_pipeline.py`** — Offline KFP ingest DAG turning discharge notes into a deployed index.
- **`pipelines/recall_k.py`** — Measures approximate-vs-exact `recall@10` agreement across the full corpus.
- **`pipelines/components/chunk_notes.py`** — Reads discharge notes from BigQuery and chunks them for indexing.
- **`pipelines/components/embed_chunks.py`** — Embeds chunked passages with `gemini-embedding-001` at `768` dimensions.
- **`pipelines/components/eval_ingest.py`** — Offline integrity gate checking the ingest artifact before index creation.
- **`pipelines/components/build_index.py`** — Creates and deploys the Vertex AI Vector Search index.
- **`pipelines/components/_image.py`** — Container image URI shared by RAG ingest pipeline components.

## Run & Test

```bash
.venv/bin/pytest tests/agent/test_layer_separation.py -q   # boundary invariants & README module coverage
make check                                                  # full offline CI suite (zero cloud credentials)
```

Training and model evaluation live in [`mlops/README.md`](../../mlops/README.md); end-to-end metrics live in [`docs/EVALUATION.md`](../../docs/EVALUATION.md).
