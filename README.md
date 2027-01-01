# Enterprise Clinical Copilot (Backend)

[![Offline CI Gate](https://github.com/DanHerman212/enterprise_clinical_copilot/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/DanHerman212/enterprise_clinical_copilot/actions/workflows/ci.yml)

A clinician selects a discharged hospital patient and asks about 30-day readmission risk, chart history, labs, or medications. The copilot retrieves chart evidence, estimates readmission risk with a custom ML model, and streams an answer with citations to chart evidence, checked by deterministic guardrails before it is finalized.

[![Clinician selecting a patient in Enterprise Clinical Copilot, streaming a cited chart summary, inspecting 30-day readmission risk drivers, and asking a follow-up lab question](assets/demo_preview.gif)](https://www.danielmherman.com)

> **Not for clinical use.** This is a solo engineering project, not a medical device.
> The 30-day readmission model was trained and evaluated offline on credentialed MIMIC-IV data; the public demo serves no MIMIC-IV records and runs on public MTSamples discharge notes paired with synthetic patient records.

This repo holds the backend: a LangGraph/Gemini agent, a Model Context Protocol (MCP) clinical tool server, an XGBoost readmission pipeline, and an LLM-as-judge evaluation harness. Try the live app at **[danielmherman.com](https://www.danielmherman.com)**, or see the frontend and edge infrastructure in [DanHerman212/danielmherman](https://github.com/DanHerman212/danielmherman).

## How a Request Flows

![System architecture diagram showing requests flowing from Cloud Armor and the Django BFF through the LangGraph, Gemini, and guardrails Agent Orchestrator and MCP Tool Server to BigQuery, Vertex AI, and PubMed, with offline Dataform ELT and MLOps pipelines feeding BigQuery and Vertex AI](assets/diagrams/system_topology.png)

1. **Ingress and auth ([`danielmherman`](https://github.com/DanHerman212/danielmherman)):** Requests pass through Cloud Armor, a load balancer, and a Django backend-for-frontend (BFF) that handles login, usage quotas, and conversation history before calling `services/agent` over IAM/OIDC.
2. **Routing (`services/agent`):** `/ehr`, `/labs`, and `/meds` run fixed tool paths formatted with `gemini-2.5-flash`. `/pubmed` runs a fixed literature path formatted with `gemini-4-hydrogen`, and open-ended clinical questions run a bounded LangGraph loop on `gemini-4-hydrogen`.
3. **Evidence and guardrails (`services/mcp`, `services/agent/postprocess`):** Every patient-chart lookup is pinned to one hospital admission (`hadm_id`) and reads BigQuery, Vertex AI Vector Search, or the XGBoost readmission endpoint; literature queries read PubMed. Deterministic guardrails then verify risk scores, lab values, medications and dosing, discharge dispositions, patient ages, and inline citations against the retrieved evidence before finalizing the answer.
4. **Offline pipelines (`definitions/`, `mlops/`):** Dataform SQL pipelines build patient-disjoint feature tables in BigQuery, and Vertex AI pipelines train, gate, and deploy the readmission model and vector search index separately from request serving.

## Verified Results

- **Agent behavior (held-out):** `29 / 30` scenarios (`96.7%`) passed across `10` unseen patients (re-run after fixes; `27 / 30` on the first run, before fixes), and `67 / 70` across both suites. `0` clinical safety failures among `68 / 70` judge-scored scenarios after guardrails rescued `18` turns (`8` dev, `10` held-out); the `2` excluded structural-miss scenarios passed deterministic safety checks (`95%` upper confidence bound: `4.4%` per scenario, or `1.43%` per turn assuming independence).
- **Latency and cost:** `5.45s` median and `12.24s` p95 end-to-end on the held-out run (`0` errors, `0` failovers). During a transient `us-east1` capacity event on the dev run, p95 rose to `27.14s` with `8` failovers and `0` final turn errors. Agent LLM cost is `$0.0077` per turn (`$0.023` per 3-turn scenario), excluding the judge.
- **Prompt caching:** `83.1%` of held-out free-text turns (`49 / 59`) hit a cached prompt prefix, covering `55.8%` of input tokens (`79.5%` of turns / `54.3%` of input tokens on dev).
- **Readmission classifier (MIMIC-IV test split):** `0.328` AUCPR vs. `0.251` for the HOSPITAL clinical baseline at `~14.7%` positive prevalence (`0.736` AUROC, `0.112` Brier score).
- **Vector index fidelity:** `0.992` `recall@10` (`>= 0.90` promotion floor; `0.000` empty-result rate), measuring approximate-vs-exact nearest-neighbor agreement over the `555,770`-vector corpus. This checks index fidelity only; retrieval relevance against human-labeled queries is not separately measured.

> **Strict release gate:** Both Tier 2 suites report `FAIL` because the gate requires zero structural misses and each suite had one (a Vertex safety block on dev; a test expectation on holdout that required a PubMed ID when PubMed returned zero articles, left unchanged so holdout runs stay comparable). Full scorecard, confidence intervals, and the `87 / 87` zero-LLM cohort check: [`docs/EVALUATION.md`](docs/EVALUATION.md).

## Where to Look First

| File | What It Demonstrates |
| :--- | :--- |
| [`services/mcp/server.py`](services/mcp/server.py) | Typed FastMCP evidence boundary and `hadm_id`-isolated clinical tools |
| [`services/agent/postprocess/guardrail.py`](services/agent/postprocess/guardrail.py) | Deterministic factual guardrails and safety gates |
| [`services/agent/engine/graph.py`](services/agent/engine/graph.py) | Bounded LangGraph loop, tool budgets, retries, and streaming |
| [`evaluation/platform/evaluators.py`](evaluation/platform/evaluators.py) | Deterministic pre-judge assertions, rubric judge composite scoring, and release gate (`gate_verdict`) |
| [`mlops/serving/cpr/predictor.py`](mlops/serving/cpr/predictor.py) | SHA-256 verified XGBoost + TreeSHAP custom prediction routine (CPR) |
| [`definitions/assertions/split_is_disjoint.sqlx`](definitions/assertions/split_is_disjoint.sqlx) | Patient-disjoint train/val/test assertion in BigQuery Dataform |

```text
enterprise_clinical_copilot/
├── services/      # Stateless LangGraph/Gemini agent (agent/) and FastMCP tool server (mcp/)
├── evaluation/    # Stratified 70-scenario eval suites, v9 rubric, and LLM-as-judge harness
├── mlops/         # XGBoost readmission training pipeline, gates, and CPR serving container
├── definitions/   # BigQuery Dataform SQLX cohort, patient-disjoint split, and feature marts
└── docs/          # Evaluation scorecard and architecture specifications (00–15)
```

## Local Verification (Zero Cloud Credentials)

Requires Python 3.12 and `make`. No GCP credentials, live endpoints, or `.env` configuration are needed:

```bash
python3.12 -m venv .venv
make setup
make check
```

`make setup` installs SHA-256 hash-locked dependencies from `requirements-ci.lock` into `.venv` (generated from `services/agent/requirements.txt`, `services/mcp/requirements.txt`, and `requirements-dev.txt`, and shared with [`.github/workflows/ci.yml`](.github/workflows/ci.yml); includes `openai` for the OpenAI-compatible cross-vendor judge client in `evaluation/platform/judge_call.py`). `make check` runs Ruff lint/complexity, Bandit SAST, layer-boundary checks, and 3,000+ offline tests.

## Design Decisions

- **Typed MCP evidence boundary (`services/mcp/server.py`):** Chose a typed MCP server validating and pinning every chart tool to one `hadm_id` over direct database tools, because prompt instructions alone cannot guarantee cross-patient isolation or consistent output schemas.
- **Deterministic post-processing guardrails (`services/agent/postprocess/guardrail.py`):** Chose code checks over prompt-only safety to verify risk scores, labs, medications, dispositions, ages, and citations. The checks corrected `18` of `210` eval turns (`~9%`), backing the `0` post-guardrail safety failures above.
- **Fixed command paths plus a bounded loop (`services/agent/engine/deterministic.py`):** Chose fixed `gemini-2.5-flash` paths for `/ehr`, `/labs`, and `/meds` over a reasoning loop on every turn, keeping known lookups deterministic and testable (`4.38s` vs. `5.73s` held-out median), while capping free-text `gemini-4-hydrogen` turns at `5` tool calls (`2` per tool).

## Known Limits and Next Steps

- **Demo data and single-site training:** Both the live app and agent evaluations run on public MTSamples notes paired with synthetic patient records; risk scores on synthetic patients demonstrate the pipeline only and are not clinically meaningful. The classifier was trained and tested on retrospective MIMIC-IV data from one hospital system (Beth Israel Deaconess Medical Center), so cross-site generalization and prospective clinical validity are untested.
- **Small evaluation sample:** `30` held-out scenarios yield a wide `95%` Wilson confidence interval (`83.3%–99.4%` at `29 / 30`).
- **Provider safety-filter false positives:** Vertex AI's model-level `SAFETY` filter withheld a legitimate free-text allergy query on dev (causing its structural miss). When triggered, the app returns a clear fallback notice and still surfaces the retrieved records directly (`services/agent/postprocess/answer.py`).
- **Retrieval relevance unmeasured:** Vector index evaluation verifies approximate-vs-exact search fidelity (`recall@10`), not human-labeled clinical passage relevance.
- **LLM judge calibration:** Cross-vendor grading (`meta/muse-spark-1.3`) reports near-ceiling rubric means across all six dimensions (`2.82–2.99 / 3.00`) and was informally spot-checked by the author during rubric updates (`v3`–`v9`), without a formal inter-rater audit. Because near-ceiling rubric scores discriminate weakly, pre-judge structural checks and deterministic guardrails carry the main weight for agent answers, and `Responsiveness` (`2.82 / 3.00`, `10` scenarios scoring `2`) is the weakest dimension.
- **Scope non-goals:** Read-only assistant only; intentionally excludes EHR/FHIR write-back, prescriptive treatment orders, and live PHI ingestion.
- **Next steps:** Run a blind human spot-check on a stratified sample of judged traces to measure human-judge agreement, and test targeted handling for false-positive medical safety blocks.

## Documentation

- **Evaluation Scorecard:** [`docs/EVALUATION.md`](docs/EVALUATION.md) — benchmarks, failure breakdown, confidence intervals, and the `87 / 87` zero-LLM cohort check.
- **Architecture & Full Repository Map:** [`docs/architecture/README.md`](docs/architecture/README.md) — system overview (`00`), 3 CI-enforced module-boundary charters (`13`–`15`), links to the live 12-layer explorer on danielmherman.com, and full directory map.
- **Judge Rubric (`v9`):** [`evaluation/rubric.md`](evaluation/rubric.md) — frozen 6-dimension grading rubric for the cross-vendor LLM judge.
- **Readmission ML Pipeline:** [`mlops/README.md`](mlops/README.md) — Dataform feature lineage, XGBoost training gates, and TreeSHAP serving contract.
