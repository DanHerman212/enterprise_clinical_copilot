"""Pre-flight admission profile tool decoding demographic and utilization fields."""

import asyncio
import logging
from typing import Any

from ..config import FEATURE_SOURCE
from ..contracts import (
    AdmissionProfileResult,
    ToolContractError,
    ToolError,
    tool_error,
    validate_admission_profile_result,
)
from ..dependencies.features import FeatureSource, get_feature_source
from ._validation import valid_hadm_id

_LOG = logging.getLogger(__name__)


def _source() -> FeatureSource:
    return get_feature_source()


STAY_ONLY_PROFILE_FIELDS: tuple[str, ...] = ("index_los_days", "discharge_location")
OUTPATIENT_PREFIX = "outpatient"


def _is_outpatient(profile: dict[str, Any]) -> bool:
    return str(profile.get("encounter_type") or "").strip().lower().startswith(
        OUTPATIENT_PREFIX
    )


def _error(hadm_id: int, code: str, message: str) -> dict[str, Any]:
    return tool_error(code, message, hadm_id=hadm_id, feature_source=FEATURE_SOURCE)


def _profile(hadm_id: int) -> dict[str, Any]:
    if not valid_hadm_id(hadm_id):
        return _error(hadm_id, "bad_request", "hadm_id must be a positive integer")
    try:
        fields = _source().fetch_profile(hadm_id)
    except KeyError:
        return _error(
            hadm_id, "unknown_patient",
            f"No admission {hadm_id} in the feature source ({FEATURE_SOURCE}).",
        )
    except Exception:
        _LOG.error("profile: read failed for hadm %s", hadm_id, exc_info=True)
        return _error(
            hadm_id, "feature_fetch_failed",
            "The feature source could not be read. Try again shortly.",
        )
    if not fields:
        return _error(
            hadm_id, "incomplete_features",
            "The feature source returned no profile for this admission.",
        )
    if _is_outpatient(fields):
        fields = {
            key: value for key, value in fields.items()
            if key not in STAY_ONLY_PROFILE_FIELDS
        }
    return {
        "hadm_id": hadm_id,
        "profile": fields,
        "feature_source": FEATURE_SOURCE,
    }


async def get_admission_profile(hadm_id: int) -> AdmissionProfileResult | ToolError:
    """Return decoded administrative and utilization context for one admission."""
    payload = await asyncio.to_thread(_profile, hadm_id)
    try:
        return validate_admission_profile_result(payload)
    except ToolContractError:
        _LOG.error("profile: produced payload outside its tool contract for hadm %s", hadm_id)
        return _error(
            hadm_id,
            "invalid_tool_response",
            "Admission profile response was malformed.",
        )
