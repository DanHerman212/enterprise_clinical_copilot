# Definitions — Dataform ELT

The offline semantic layer: **22 Dataform `.sqlx` files** across 6 directories turning raw BigQuery MIMIC-IV tables into the analysis-ready, patient-disjoint dataset consumed by [`mlops/`](../mlops/README.md).

- **Data boundary:** Offline BigQuery ELT only over credentialed MIMIC-IV tables (Beth Israel Deaconess Medical Center). No MIMIC-IV data is committed to this repository or served by the live demo.

## DAG

![Dataform ELT DAG showing sources (7 MIMIC-IV tables), staging (cohort and FARM_FINGERPRINT split), features (7 families into features.sqlx and features_clean.sqlx), marts (analytics_dataset and analytics_dataset_encoded), baselines/hospital_score.sqlx, and blocking assertion split_is_disjoint.sqlx](../assets/diagrams/dataform_dag.png)

*Editable Mermaid source: [`assets/diagrams/src/dataform_dag.mmd`](../assets/diagrams/src/dataform_dag.mmd).*

## Structure (`22` `.sqlx` files)

| Directory | Files | Purpose |
| :--- | :---: | :--- |
| `sources/` | `7` | Declarations for mirrored MIMIC-IV tables (`admissions`, `patients`, `labevents`, `diagnoses_icd`, `procedures_icd`, `prescriptions`, `edstays`) |
| `staging/` | `2` | `cohort.sqlx` (inpatient inclusion/exclusion) and `cohort_split.sqlx` (deterministic patient-level split) |
| `features/` | `9` | `7` feature families (`feat_codes`, `feat_demographics`, `feat_labs`, `feat_medications`, `feat_oncology`, `feat_target`, `feat_utilization`) joined into `features.sqlx` and `features_clean.sqlx` |
| `marts/` | `2` | `analytics_dataset.sqlx` (contract mart with inline assertions) and `analytics_dataset_encoded.sqlx` (one-hot encoded training input) |
| `assertions/` | `1` | `split_is_disjoint.sqlx` — blocking data-contract check confirming zero `subject_id` leakage across split buckets |
| `baselines/` | `1` | `hospital_score.sqlx` — 7-variable HOSPITAL clinical baseline (computed separately; not joined into `analytics_dataset`) |

## Data Contracts & Guarantees

- **Cohort:** Inpatient-only stays (observation, same-day, and elective stays excluded), discharged alive, length of stay `>= 1` day.
- **Patient-disjoint split:** Deterministic `FARM_FINGERPRINT(subject_id)` assignment so no patient spans train/validation/test — enforced by blocking assertion `assertions/split_is_disjoint.sqlx`.
- **Inline mart assertions:** `marts/analytics_dataset.sqlx` asserts non-null `subject_id`, `hadm_id`, `split_name`, and `readmission_30d`, plus valid split and binary target domains.

## Running

Requires GCP credentials and access to the BigQuery MIMIC-IV project:

```bash
npx --yes @dataform/cli@3.0.0 install
npx --yes @dataform/cli@3.0.0 run
```

See [`mlops/README.md`](../mlops/README.md) for downstream training and [Layer 7 — Data & Indexes](https://www.danielmherman.com/projects/enterprise-clinical-copilot/data-and-indexes/) for the data architecture.
