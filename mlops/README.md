# MLOps — Readmission Risk

Offline cohort construction, feature engineering, gated XGBoost training, and Vertex AI Custom Prediction Routine (CPR) serving for 30-day unplanned readmission risk with TreeSHAP attributions.

- **Data boundary:** Trained and evaluated offline on single-site retrospective **MIMIC-IV** data from Beth Israel Deaconess Medical Center (cross-hospital generalization untested). The live demo serves **no MIMIC-IV records**; scores shown for synthetic patients validate pipeline wiring only.

## Architecture

![MLOps pipeline diagram showing Stage 1 Dataform ELT and patient-disjoint split in BigQuery, Stage 2 Vertex AI Pipelines (load_data, validate_data, benchmark_xgboost, benchmark_gate, optuna_hpo, train_final, calibrate_threshold, evaluate_test, shap_explain, fairness_audit, register_model), and Stage 3 Vertex AI CPR serving bundle and post-deploy smoke gate](../assets/diagrams/mlops_pipeline.png)

*Editable Mermaid source: [`assets/diagrams/src/mlops_pipeline.mmd`](../assets/diagrams/src/mlops_pipeline.mmd).*

## The Prediction Task

Predict at discharge whether an inpatient stay results in a 30-day unplanned readmission. Every feature must be knowable at discharge (no post-discharge leakage). Because the cohort is imbalanced (`~14.7%` positive), **AUCPR** is the primary ranking metric.

## Results (MIMIC-IV Patient-Disjoint Test Split)

| Metric | Value | Notes |
| :--- | :---: | :--- |
| Test AUCPR | **0.328** | Point estimate (no bootstrap CI); `~14.7%` positive prevalence |
| HOSPITAL baseline AUCPR | 0.251 | Point estimate |
| Test AUROC | 0.736 | Point estimate |
| Brier score | 0.112 | Mean squared error of predicted probabilities |
| Decision threshold | 0.11 | Selected via 5-fold patient-grouped out-of-fold CV on train ($F_\beta$, $\beta = 2$) |
| Features | 49 | Across 23 parent groups |

See [`docs/EVALUATION.md`](../docs/EVALUATION.md) §4.3 for consolidated metrics and limitations, and [Layer 6 — Custom ML Models](https://www.danielmherman.com/projects/enterprise-clinical-copilot/custom-ml-models/) for architecture notes.

## Invariants (Each Enforced by Tests)

- **Zero serving-to-training coupling:** `services/` never imports `mlops/` (`tests/agent/test_layer_separation.py::test_no_shipped_module_imports_the_training_package`).
- **Bundle digest integrity:** Every file in the serving bundle is covered by its digest manifest (`mlops/training/tests/test_bundle_integrity.py`).
- **Digest-pinned serving image:** The CPR container image is referenced by SHA-256 digest, not a mutable tag (`mlops/training/tests/test_image_identity.py`).
- **Gate & registration lineage:** Promotion gates and registry entries record source data and code revision (`mlops/training/tests/test_gate_integrity.py`, `mlops/training/tests/test_registration_lineage.py`).
- **Post-deploy smoke verification:** Deployment is incomplete until `deploy_check.py` verifies live responses match the promoted bundle (`mlops/training/tests/test_deploy_verification.py`).

## Approach

- **Data representation:** Dataform runs the ELT DAG (`sources → staging → features → marts`) in BigQuery over inpatient discharges using deterministic patient-level splits (`FARM_FINGERPRINT(subject_id)`), guarded by `split_is_disjoint.sqlx` ([`definitions/README.md`](../definitions/README.md)). `validate_data` runs Evidently AI quality and drift gates before training.
- **Training & gating:** `benchmark_xgboost` runs a default baseline gated against HOSPITAL (`benchmark_gate`) before `optuna_hpo` tunes against AUCPR. `train_final` fits the booster while `calibrate_threshold` selects the $F_2$ operating threshold via 5-fold patient-grouped out-of-fold CV on the training split.
- **Audits & registration:** `register_model` waits on `evaluate_test`, `shap_explain`, and `fairness_audit` so no model is registered without evaluation and audit artifacts.
- **Serving:** The registered bundle ships `model.bst`, `manifest.json`, and `threshold.json`. The CPR computes **TreeSHAP** attributions at inference aggregated to parent groups:

```json
{
  "probability": 0.1314,
  "decision": 1,
  "threshold": 0.11,
  "top_factors": [
    {"feature": "prior_inpatient_days", "contribution": -0.114},
    {"feature": "age",                  "contribution": -0.086},
    {"feature": "rdw_max",              "contribution": -0.065}
  ]
}
```

This payload is consumed by [`services/mcp`](../services/mcp/README.md) (`predict_readmission`).

## Layout

```text
mlops/
├── data/          # Feature schema, encoding, thresholds, and BigQuery helpers
├── training/      # Vertex AI / KFP pipeline, components, and unit tests
├── evaluation/    # HOSPITAL baseline, validation, and feature selection
├── serving/       # CPR explainer, digest-pinned deploy scripts, and smoke check
└── notebooks/     # Exploration (gitignored)
```

## Run & Test

```bash
.venv/bin/python -m pytest mlops/training/tests -q   # offline pipeline, gate, and integrity unit tests
make check                                           # full offline CI suite (zero cloud credentials)
```

Consolidated scorecard: [`docs/EVALUATION.md`](../docs/EVALUATION.md). Dataform ELT semantic layer: [`definitions/README.md`](../definitions/README.md).
