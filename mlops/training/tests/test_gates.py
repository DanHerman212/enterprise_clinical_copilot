"""Tests for the benchmark_gate and evaluate_test gates (pipeline module 6).

Pins:
  * both gates fail closed on an implausible baseline and require a minimum
    margin over it (ECC-65);
  * benchmark_gate hard-fails when the benchmark does not beat the baseline;
  * evaluate_test scores the hold-out test set, hard-fails below the baseline,
    and hard-fails on val→test instability (ECC-66).

The gate functions below take `hospital_aucpr` as an argument on purpose: that is
what lets each comparison be tested against a chosen baseline. Nothing in the
pipeline passes one — the wrappers read the artifact themselves
(`_baselines.hospital_aucpr`), and `test_pipeline.py` asserts the compiled IR
declares no such parameter.
"""

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

from mlops.training.components._artifact_integrity import dump as dump_model
from mlops.training.components._artifact_integrity import load as load_model
from mlops.training.components.benchmark_gate import run_benchmark_gate
from mlops.training.components.evaluate_test import run_evaluate_test

# ---------------------------------------------------------------------------
# benchmark_gate
# ---------------------------------------------------------------------------

def test_benchmark_gate_passes_when_beats():
    assert run_benchmark_gate(benchmark_aucpr=0.50, hospital_aucpr=0.3325) is True


def test_benchmark_gate_hard_fails_when_below():
    with pytest.raises(ValueError):
        run_benchmark_gate(benchmark_aucpr=0.30, hospital_aucpr=0.3325)


def test_benchmark_gate_uses_passed_baseline():
    # A high passed baseline must cause failure, proving no hardcoded 0.3325.
    with pytest.raises(ValueError):
        run_benchmark_gate(benchmark_aucpr=0.50, hospital_aucpr=0.90)


def test_benchmark_gate_requires_a_margin():
    """A 0.0001 "improvement" must not pass (ECC-65)."""
    with pytest.raises(ValueError):
        run_benchmark_gate(benchmark_aucpr=0.3326, hospital_aucpr=0.3325)


def test_gates_fail_closed_on_an_implausible_baseline():
    """The guard that used to catch a neutralizing override now guards the artifact.

    A baseline of 0.0 made every candidate look better than it was, and it arrived
    as a parameter, so nothing could tell a hostile value from a careless one
    (ECC-65). The parameter is gone; a value like this can now only come from a
    corrupt artifact, and the gate still refuses to run on it.
    """
    with pytest.raises(ValueError):
        run_benchmark_gate(benchmark_aucpr=0.50, hospital_aucpr=0.0)
    with pytest.raises(ValueError):
        run_benchmark_gate(benchmark_aucpr=0.50, hospital_aucpr=-1.0)
    with pytest.raises(ValueError):
        run_benchmark_gate(benchmark_aucpr=0.50, hospital_aucpr=1.0)


# ---------------------------------------------------------------------------
# evaluate_test
# ---------------------------------------------------------------------------

def _trained_model(tmp_path):
    rng = np.random.RandomState(0)
    n = 300
    X = pd.DataFrame(
        {
            "age": rng.normal(60, 10, n),
            "glucose_last": rng.normal(100, 15, n),
        }
    )
    # Signal so AUCPR is meaningfully above prevalence.
    y = pd.Series((X["glucose_last"] + rng.normal(0, 5, n) > 100).astype(int))
    model = XGBClassifier(n_estimators=20, max_depth=3, random_state=42)
    model.fit(X, y)
    model_path = tmp_path / "model.joblib"
    dump_model(model, str(model_path))  # writes the ECC-31 .sha256 sidecar

    x_path = tmp_path / "x_test.parquet"
    y_path = tmp_path / "y_test.parquet"
    X.to_parquet(x_path, index=False)
    y.to_frame("readmission_30d").to_parquet(y_path, index=False)

    test_aucpr = float(average_precision_score(y, model.predict_proba(X)[:, 1]))
    return str(model_path), str(x_path), str(y_path), test_aucpr


def test_evaluate_beats_baseline_and_stable(tmp_path):
    model_path, x_path, y_path, test_aucpr = _trained_model(tmp_path)
    result = run_evaluate_test(
        x_test_path=x_path, y_test_path=y_path,
        model_artifact_path=model_path,
        tuned_threshold=0.5,
        hpo_val_aucpr=test_aucpr,          # equal -> stable
        benchmark_aucpr=0.40,
        hospital_aucpr=0.10,               # low -> beaten
        beta=2.0,
    )
    assert result["beat_hospital"] is True
    assert result["stable"] is True
    assert abs(result["test_aucpr"] - test_aucpr) < 1e-9
    # ECC-67: the shipped threshold is verified on the final model.
    assert result["fbeta_at_threshold"] == result["point_metrics"]["fbeta"]
    assert result["test_optimal_fbeta"] >= result["fbeta_at_threshold"]
    assert result["threshold_fbeta_shortfall"] >= 0.0
    # Threshold-free extras for experiment tracking.
    assert 0.0 <= result["test_auroc"] <= 1.0
    assert 0.0 <= result["brier_score"] <= 1.0
    assert len(result["roc"]["fpr"]) == len(result["roc"]["tpr"]) == len(result["roc"]["thresholds"])
    assert all(np.isfinite(t) for t in result["roc"]["thresholds"])
    # Threshold-dependent diagnostics.
    pm = result["point_metrics"]
    assert pm["tp"] + pm["fp"] + pm["tn"] + pm["fn"] == 300
    assert 0.0 <= pm["precision"] <= 1.0 and 0.0 <= pm["recall"] <= 1.0
    assert result["tuned_threshold"] == 0.5
    assert len(result["pr"]["precision"]) == len(result["pr"]["recall"])
    assert len(result["calibration"]["prob_true"]) == len(result["calibration"]["prob_pred"])
    assert result["dca"][0]["treat_none"] == 0.0
    assert all("model" in r and "treat_all" in r for r in result["dca"])


def test_evaluate_hard_fails_below_baseline(tmp_path):
    model_path, x_path, y_path, test_aucpr = _trained_model(tmp_path)
    with pytest.raises(ValueError):
        run_evaluate_test(
            x_test_path=x_path, y_test_path=y_path,
            model_artifact_path=model_path,
            tuned_threshold=0.5,
            hpo_val_aucpr=test_aucpr,
            benchmark_aucpr=0.40,
            hospital_aucpr=0.999,          # impossibly high -> must fail
        )


def test_evaluate_hard_fails_on_instability(tmp_path):
    """The val→test stability check is a HARD gate (ECC-66), not a warning."""
    model_path, x_path, y_path, test_aucpr = _trained_model(tmp_path)
    with pytest.raises(ValueError, match="degradation"):
        run_evaluate_test(
            x_test_path=x_path, y_test_path=y_path,
            model_artifact_path=model_path,
            tuned_threshold=0.5,
            hpo_val_aucpr=test_aucpr + 0.30,   # big val->test drop
            benchmark_aucpr=0.40,
            hospital_aucpr=0.10,
        )


# ---------------------------------------------------------------------------
# ECC-31 — hash-verified artifact I/O
# ---------------------------------------------------------------------------

def test_model_artifact_round_trips_with_sidecar(tmp_path):
    model = XGBClassifier(n_estimators=3, random_state=0)
    X = np.random.RandomState(0).normal(size=(20, 2))
    y = (X[:, 0] > 0).astype(int)
    model.fit(X, y)
    path = str(tmp_path / "m.joblib")
    dump_model(model, path)
    assert load_model(path) is not None


def test_model_artifact_refuses_tampering(tmp_path):
    model = XGBClassifier(n_estimators=3, random_state=0)
    X = np.random.RandomState(0).normal(size=(20, 2))
    y = (X[:, 0] > 0).astype(int)
    model.fit(X, y)
    path = str(tmp_path / "m.joblib")
    dump_model(model, path)
    with open(path, "wb") as fh:
        fh.write(b"tampered")
    with pytest.raises(RuntimeError, match="checksum mismatch"):
        load_model(path)


def test_model_artifact_refuses_missing_sidecar(tmp_path):
    path = str(tmp_path / "orphan.joblib")
    with open(path, "wb") as fh:
        fh.write(b"no sidecar")
    with pytest.raises(RuntimeError, match="missing"):
        load_model(path)
