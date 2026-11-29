"""The admission's structured features, stated before the model runs."""

from __future__ import annotations

import asyncio
import collections
import copy
import json
import logging
import re
import time
from typing import Any, Mapping

from services.agent.routing import encounter
from shared.labels import humanize

_LOG = logging.getLogger(__name__)

PROFILE_TOOL = "get_admission_profile"

PREFLIGHT_TOOLS = frozenset({PROFILE_TOOL})

_FIELDS: tuple[tuple[str, str], ...] = (
    ("age", "age"),
    ("gender", "gender"),
    ("admission_type", "admission_type"),
    ("discharge_location", "discharge_location"),
    ("insurance", "insurance"),
    ("race", "race"),
    ("prior_admission_count", "prior_admissions"),
    ("prior_inpatient_days", "prior_inpatient_days"),
    ("recent_ed_visits", "recent_ed_visits"),
    ("index_los_days", "length_of_stay_days"),
)


def _display(value: Any, feature: str = "") -> str:
    """A number at the clinical precision the rest of the turn uses, else as it stands."""
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (int, float)):
        return _clinical_number(float(value), feature)
    return _clinical_number_text(str(value).strip(), feature)


COUNT_FEATURES: frozenset[str] = frozenset({
    "procedure_count",
    "medication_count",
    "medication_order_count",
    "prior_admission_count",
    "recent_ed_visits",
})


def clinical_value(feature: str, value: float) -> int | float:
    """A feature's value at the precision a clinician would write it."""
    number = float(value)
    if number.is_integer():
        return int(number)
    return round(number, 2)


def _clinical_number(value: float, feature: str = "") -> str:
    """A count whole, everything else two decimals at most."""
    number = clinical_value(feature, value)
    if isinstance(number, int):
        return str(number)
    return f"{number:.2f}".rstrip("0").rstrip(".")


def _clinical_number_text(text: str, feature: str = "") -> str:
    """The same rule for a value that arrived as a string, as this row's columns do."""
    try:
        number = float(text)
    except (TypeError, ValueError):
        return text
    if number != number or number in (float("inf"), float("-inf")):
        return text
    return _clinical_number(number, feature)


ANCHOR_SUFFIXES: tuple[str, ...] = (
    "_min", "_max", "_last", "_first", "_mean", "_median", "_avg",
)

_ANALYTE_UNITS: dict[str, str] = {
    "rdw": "%",
    "hemoglobin": "g/dL",
    "sodium": "mmol/L",
    "potassium": "mmol/L",
    "creatinine": "mg/dL",
    "rbc": "×10⁶/µL",
    "wbc": "×10³/µL",
    "monocytes": "×10³/µL",
    "egfr": "mL/min/1.73m2",
    "nt_probnp": "pg/mL",
}

_DURATION_UNITS: dict[str, tuple[str, str]] = {
    "age": ("year", "years"),
    "index_los_days": ("day", "days"),
}

PANEL_ANALYTES: frozenset[str] = frozenset(_ANALYTE_UNITS)


def unit_for(feature: str) -> str:
    """The unit a scored feature is measured in, or "" when it is a bare number."""
    name = str(feature or "")
    if name in _DURATION_UNITS:
        return _DURATION_UNITS[name][1]
    stem = name
    for suffix in ANCHOR_SUFFIXES:
        if stem.endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    return _ANALYTE_UNITS.get(stem, "")


def clinical_measure(feature: str, value: float) -> str:
    """A feature's value with the unit it is measured in, as a clinician writes it."""
    text = _clinical_number(float(value), str(feature or ""))
    unit = unit_for(feature)
    if not unit:
        return text
    if unit == "%":
        return f"{text}%"
    forms = _DURATION_UNITS.get(str(feature or ""))
    if forms is not None:
        return f"{text} {forms[0] if text == '1' else forms[1]}"
    return f"{text} {unit}"


_WAREHOUSE_CODE = re.compile(r"\s*\([A-Z0-9][A-Z0-9 .\-/&']*\)$")


def _without_warehouse_code(text: str) -> str:
    """The value with any number of trailing uppercase parentheticals removed."""
    stripped = text
    while True:
        trimmed = _WAREHOUSE_CODE.sub("", stripped).strip()
        if trimmed == stripped or not trimmed:
            return stripped
        stripped = trimmed


def _clean(value: Any, feature: str = "") -> str:
    """One line, no markup. The values are ours, and this keeps them ours."""
    text = " ".join(_display(value, feature).split())
    text = text.replace("<", "(").replace(">", ")")
    if feature in ADMINISTRATIVE_FEATURES:
        text = _without_warehouse_code(text)
    return text


STAY_ONLY_FIELDS: frozenset[str] = frozenset({
    "admission_type", "discharge_location", "index_los_days",
})

ADMINISTRATIVE_FEATURES: frozenset[str] = frozenset({
    "gender", "admission_type", "discharge_location", "insurance", "race",
})

_NOT_RECORDED = "Not recorded"


def administrative_values(block: str) -> dict[str, str]:
    """The administrative values a rendered block states, keyed by FEATURE name."""
    by_label = {label: key for key, label in _FIELDS}
    values: dict[str, str] = {}
    for line in str(block or "").splitlines():
        stripped = line.strip()
        if not stripped.startswith("- ") or ": " not in stripped:
            continue
        label, _, stated = stripped[2:].partition(": ")
        key = by_label.get(label.strip())
        if key not in ADMINISTRATIVE_FEATURES:
            continue
        stated = stated.strip()
        if not stated or stated == _NOT_RECORDED:
            continue
        values[key] = stated
        values[humanize(key)] = stated
    return values

OUTPATIENT_LINE = (
    "encounter_type: outpatient encounter — this record is a visit, not an inpatient "
    "stay, so it has no admission type, no discharge destination and no length of stay"
)


def render(hadm_id: int, profile: dict[str, Any]) -> str:
    """The `<admission_metadata>` block for one admission, or "" if unusable."""
    if not isinstance(profile, dict) or not profile:
        return ""
    outpatient = encounter.is_outpatient(encounter.classify(profile)) is True
    lines = [
        f'<admission_metadata source="feature store row '
        f'scored by the readmission model">'
    ]
    if outpatient:
        lines.append(f"- {OUTPATIENT_LINE}")
    for key, label in _FIELDS:
        if outpatient and key in STAY_ONLY_FIELDS:
            continue
        value = profile.get(key)
        if value in (None, ""):
            continue
        lines.append(f"- {label}: {_clean(value, key)}")
    lines.append("</admission_metadata>")
    return "\n".join(lines) if len(lines) > 2 else ""


async def hydrate_with_encounter(box: Any, hadm_id: int | None) -> tuple[str, Any]:
    """Fetch and render the profile, returning `(rendered_block, encounter_classification)`."""
    rendered = await hydrate(box, hadm_id)
    return rendered, encounter.current()


async def hydrate(box: Any, hadm_id: int | None) -> str:
    """Fetch and render the profile, and record the turn's encounter type."""
    encounter.set_current(None)
    if not hadm_id or box is None:
        return ""
    try:
        payload = await cached_read(
            box, PROFILE_TOOL, {"hadm_id": int(hadm_id)}, hadm_id=hadm_id)
    except Exception:  # noqa: BLE001 — a missing profile may not fail the turn
        _LOG.warning("admission profile pre-flight failed for hadm %s", hadm_id,
                     exc_info=True)
        return ""
    if not isinstance(payload, dict) or payload.get("error"):
        _LOG.info(
            "admission profile unavailable for hadm %s: %s",
            hadm_id, payload.get("error") if isinstance(payload, dict) else "no payload",
        )
        return ""
    profile = payload.get("profile") or {}
    encounter.set_current(encounter.classify(profile))
    return render(hadm_id, profile)


READ_CACHE_TTL_SECONDS = 300.0

READ_CACHE_MAX_ENTRIES = 128

CACHEABLE_READS: frozenset[str] = frozenset({
    PROFILE_TOOL, "rag_search", "rag_search_sections", "discharge_medications",
    "get_lab_trends", "predict_readmission",
})

_CACHE_KEY = tuple  # (tool, hadm_id, canonical arguments)

_READ_CACHE: "collections.OrderedDict[tuple, tuple[float, Any]]" = collections.OrderedDict()
_IN_FLIGHT: dict[tuple[Any, ...], asyncio.Future[Any]] = {}

_clock = time.monotonic


def _canonical(arguments: Mapping[str, Any] | None) -> str:
    return json.dumps(dict(arguments or {}), sort_keys=True, default=str)


def clear_read_cache() -> None:
    """Forget cached admission reads and in-flight entries (called between tests)."""
    _READ_CACHE.clear()
    _IN_FLIGHT.clear()


def read_cache_size() -> int:
    """Return the number of entries held in `_READ_CACHE`."""
    return len(_READ_CACHE)


def _served(box: Any) -> bool:
    if getattr(box, "session", None) is None:
        return False
    return "call" not in getattr(box, "__dict__", {})


async def cached_read(box: Any, name: str, arguments: Mapping[str, Any],
                      *, hadm_id: int | None) -> Any:
    """Read one deterministic admission tool result with TTL caching and in-flight deduplication."""
    if name not in CACHEABLE_READS or not _served(box):
        return await box.call(name, dict(arguments or {}))
    key = (str(name), None if hadm_id is None else int(hadm_id), _canonical(arguments))
    now = _clock()
    held = _READ_CACHE.get(key)
    if held is not None:
        expiry, snapshot = held
        if now < expiry:
            _READ_CACHE.move_to_end(key)
            _LOG.debug("read cache hit: %s for hadm %s (%d held)",
                       name, hadm_id, len(_READ_CACHE))
            return copy.deepcopy(snapshot)
        _READ_CACHE.pop(key, None)

    inflight = _IN_FLIGHT.get(key)
    if inflight is not None and not inflight.done():
        payload = await asyncio.shield(inflight)
        return copy.deepcopy(payload) if isinstance(payload, (dict, list)) else payload

    loop = asyncio.get_running_loop()
    future: asyncio.Future[Any] = loop.create_future()
    _IN_FLIGHT[key] = future
    try:
        payload = await box.call(name, dict(arguments or {}))
        if not (isinstance(payload, dict) and payload.get("error")):
            _READ_CACHE[key] = (_clock() + READ_CACHE_TTL_SECONDS, copy.deepcopy(payload))
            while len(_READ_CACHE) > READ_CACHE_MAX_ENTRIES:
                _READ_CACHE.popitem(last=False)
        if not future.done():
            future.set_result(payload)
        return payload
    except BaseException as exc:
        if not future.done():
            future.set_exception(exc)
        raise
    finally:
        if _IN_FLIGHT.get(key) is future:
            _IN_FLIGHT.pop(key, None)
