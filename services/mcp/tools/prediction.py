"""The predict_readmission MCP tool returning calibrated risk and TreeSHAP drivers."""

import asyncio
import logging
from typing import Any

from ..config import FEATURE_SOURCE
from ..contracts import (
    PredictionResult,
    ToolContractError,
    ToolError,
    tool_error,
    validate_prediction_result,
)
from ..dependencies.features import FeatureSource, get_feature_source, to_instance
from ..dependencies.features.manifest import feature_order
from ..dependencies.model_endpoint import predict_one
from ._validation import valid_hadm_id

MAX_FACTORS = 5
_FEATURE_VALUE_DECIMALS = 2
_LOG = logging.getLogger(__name__)


def _source() -> FeatureSource:
    return get_feature_source()


def _error(
    hadm_id: int, code: str, message: str, *, detail: str | None = None
) -> dict[str, Any]:
    if detail:
        _LOG.warning("%s refused for hadm %s: %s", code, hadm_id, detail)
    return tool_error(code, message, hadm_id=hadm_id, feature_source=FEATURE_SOURCE)


def _model_identity(pred: dict[str, Any], deployed_model_id: str) -> str:
    named = pred.get("model_version")
    if isinstance(named, str) and named:
        return named
    return deployed_model_id or "unknown"


def _predict(hadm_id: int) -> dict[str, Any]:
    if not valid_hadm_id(hadm_id):
        return _error(hadm_id, "bad_request", "hadm_id must be a positive integer")
    try:
        order = feature_order()
    except Exception as exc:
        _LOG.error("predict: feature manifest unavailable for hadm %s", hadm_id, exc_info=exc)
        return _error(
            hadm_id, "manifest_unavailable",
            "The model feature manifest could not be loaded. Try again shortly.",
        )

    try:
        row = _source().fetch(hadm_id)
    except KeyError:
        return _error(
            hadm_id, "unknown_patient",
            f"No admission {hadm_id} in the feature source ({FEATURE_SOURCE}).",
        )
    except Exception as exc:
        _LOG.error("predict: feature fetch failed for hadm %s", hadm_id, exc_info=exc)
        return _error(
            hadm_id, "feature_fetch_failed",
            "The feature source could not be read. Try again shortly.",
        )

    missing = [col for col in order if col not in row]
    if missing:
        return _error(
            hadm_id, "incomplete_features",
            "The feature source returned an incomplete row for this admission.",
            detail=(
                f"{FEATURE_SOURCE} returned {len(order) - len(missing)}/{len(order)} "
                f"columns; missing {missing}"
            ),
        )

    try:
        pred, deployed_model_id = predict_one(to_instance(row, order))
    except Exception as exc:
        _LOG.error("predict: prediction failed for hadm %s", hadm_id, exc_info=exc)
        return _error(
            hadm_id, "prediction_failed",
            "The prediction service could not be reached. Try again shortly.",
        )

    _LOG.info(
        "predict: hadm %s served by %s (deployed model %s)",
        hadm_id, _model_identity(pred, deployed_model_id), deployed_model_id or "unknown",
    )
    try:
        factors = [_scored_factor(f, row) for f in pred.get("top_factors", [])[:MAX_FACTORS]]
        return {
            "hadm_id": hadm_id,
            "probability": round(float(pred["probability"]), 6),
            "threshold": float(pred["threshold"]),
            "decision": int(pred["prediction"]),
            "base_value": round(float(pred["base_value"]), 6),
            "top_factors": factors,
            "model_version": _model_identity(pred, deployed_model_id),
            "feature_source": FEATURE_SOURCE,
        }
    except (KeyError, TypeError, ValueError) as exc:
        _LOG.error("predict: malformed model prediction payload for hadm %s", hadm_id, exc_info=exc)
        return _error(
            hadm_id, "invalid_tool_response",
            "Prediction response was malformed.",
        )


def _row_value(row: dict, feature: str) -> float | None:
    raw = row.get(feature)
    if isinstance(raw, bool) or raw is None:
        return None
    if isinstance(raw, (int, float)):
        return float(raw)
    try:
        return float(str(raw).strip())
    except (TypeError, ValueError):
        return None


def _clinical_value(value: float) -> float | int:
    rounded = round(float(value), _FEATURE_VALUE_DECIMALS)
    return int(rounded) if rounded == int(rounded) else rounded


def _scored_factor(factor: dict, row: dict) -> dict:
    entry: dict[str, Any] = {
        "feature": factor["feature"],
        "contribution": round(float(factor["attribution"]), 4),
        "direction": "increases" if float(factor["attribution"]) > 0 else "decreases",
    }
    feature = str(factor["feature"])
    if feature not in row:
        return entry
    value = _row_value(row, feature)
    if value is None:
        entry["value"] = None
        return entry
    entry["value"] = _clinical_value(value)
    return entry


async def predict_readmission(hadm_id: int) -> PredictionResult | ToolError:
    """Predict 30-day unplanned readmission risk and TreeSHAP attributions for one admission."""
    payload = await asyncio.to_thread(_predict, hadm_id)
    try:
        return validate_prediction_result(payload)
    except ToolContractError:
        _LOG.error("predict: produced payload outside its tool contract")
        return _error(hadm_id, "invalid_tool_response", "Prediction response was malformed.")
