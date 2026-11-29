"""The get_lab_trends MCP tool generating feature-anchored synthetic lab series."""

import asyncio
import logging
from typing import Any

from services.mcp.config import FEATURE_SOURCE
from services.mcp.contracts import (
    LabTrendResult,
    ToolContractError,
    ToolError,
    tool_error,
    validate_lab_trend_result,
)
from services.mcp.dependencies.features import get_feature_source
from services.mcp.dependencies.labs.synthetic import SOURCE, lab_trends
from services.mcp.tools._validation import valid_hadm_id

_LOG = logging.getLogger(__name__)


def known_analytes() -> list[str]:
    """Return ordered list of supported analyte keys."""
    from services.mcp.dependencies.labs.synthetic import PANEL

    return [analyte.key for analyte in PANEL]


def _log_and_error(
    code: str, message: str, hadm_id: int, *, exc: BaseException | None = None
) -> ToolError:
    if exc is not None:
        _LOG.error("labs %s for hadm %s", code, hadm_id, exc_info=exc)
    else:
        _LOG.warning("labs %s for hadm %s: %s", code, hadm_id, message)
    return tool_error(code, message, hadm_id=hadm_id, feature_source=FEATURE_SOURCE)


def _note_text_for_labs(hadm_id: int, analyte: str) -> str:
    """Read cached note text (or fetch for explicit nt_probnp), failing open."""
    try:
        from services.mcp.tools.retrieval import cached_note_text

        return cached_note_text(hadm_id, fetch_if_missing=(analyte == "nt_probnp"))
    except Exception:
        return ""


def _generate_trends_sync(
    hadm_id: int, wanted: list[str] | None, analyte: str
) -> dict[str, Any]:
    """Resolve features off the event loop with one cached lookup and draw series."""
    try:
        source = get_feature_source()
        if hasattr(source, "fetch"):
            features = source.fetch(hadm_id)
        else:
            if not source.exists(hadm_id):
                return _log_and_error(
                    "unknown_patient",
                    f"No admission {hadm_id} in the feature source ({FEATURE_SOURCE}).",
                    hadm_id,
                )
            features = None
    except KeyError:
        return _log_and_error(
            "unknown_patient",
            f"No admission {hadm_id} in the feature source ({FEATURE_SOURCE}).",
            hadm_id,
        )
    except Exception as exc:
        return _log_and_error(
            "feature_fetch_failed",
            "The feature source could not be read. Try again shortly.",
            hadm_id,
            exc=exc,
        )

    note_text = _note_text_for_labs(hadm_id, analyte)
    try:
        trends = lab_trends(hadm_id, wanted, features, note_text)
    except KeyError:
        return _log_and_error(
            "unknown_patient",
            f"No admission {hadm_id} in the feature source ({FEATURE_SOURCE}).",
            hadm_id,
        )
    except Exception as exc:
        return _log_and_error(
            "lab_trends_failed",
            "The lab trajectories could not be generated for this admission.",
            hadm_id,
            exc=exc,
        )

    return {
        "hadm_id": hadm_id,
        "returned": len(trends),
        "trends": trends,
        "synthetic": True,
        "source": SOURCE,
        "note": (
            "Generated from this admission's features, not read from a laboratory "
            "record. Values the model scored are reproduced exactly."
        ),
    }


async def get_lab_trends(hadm_id: int, analyte: str = "") -> LabTrendResult | ToolError:
    """Return admission-to-discharge feature-anchored lab trajectories."""
    if not valid_hadm_id(hadm_id):
        return _log_and_error(
            "bad_request", "hadm_id must be a positive integer", hadm_id,
        )

    wanted = [analyte] if analyte else None
    if wanted is not None and analyte not in known_analytes():
        return _log_and_error(
            "unknown_analyte",
            f"{analyte!r} is not an analyte this tool draws ({', '.join(known_analytes())}).",
            hadm_id,
        )

    payload = await asyncio.to_thread(_generate_trends_sync, hadm_id, wanted, analyte)
    if payload.get("error"):
        return payload
    try:
        return validate_lab_trend_result(payload)
    except ToolContractError as exc:
        return _log_and_error(
            "invalid_tool_response",
            "The lab trajectories payload was malformed.",
            hadm_id,
            exc=exc,
        )
