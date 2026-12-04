"""The admission's structured features, formatted synchronously from pre-fetched profiles."""

from __future__ import annotations

import re
from typing import Any

from services.agent.routing import encounter
from shared.labels import (
    ANCHOR_SUFFIXES,
    PANEL_ANALYTES,
    _clinical_number,
    clinical_measure,
    clinical_value,
    humanize,
    unit_for,
)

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


def _clinical_number_text(text: str, feature: str = "") -> str:
    """The same rule for a value that arrived as a string, as this row's columns do."""
    try:
        number = float(text)
    except (TypeError, ValueError):
        return text
    if number != number or number in (float("inf"), float("-inf")):
        return text
    return _clinical_number(number, feature)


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
    del hadm_id
    if not isinstance(profile, dict) or not profile:
        return ""
    outpatient = encounter.is_outpatient(encounter.classify(profile)) is True
    lines = [
        '<admission_metadata source="feature store row '
        'scored by the readmission model">'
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


SERVED_HADM_IDS: frozenset[int] = frozenset({
    90000001, 90000002, 90000003, 90000004, 90000005, 90000009, 90000010, 90000011,
    90000012, 90000013, 90000014, 90000015, 90000016, 90000017, 90000018, 90000019,
    90000020, 90000022, 90000023, 90000024, 90000025, 90000026, 90000027, 90000028,
    90000029, 90000030, 90000031, 90000033, 90000034, 90000035, 90000036, 90000037,
    90000040, 90000041, 90000043, 90000044, 90000045, 90000046, 90000047, 90000048,
    90000049, 90000050, 90000051, 90000052, 90000053, 90000054, 90000055, 90000056,
    90000057, 90000058, 90000059, 90000060, 90000063, 90000064, 90000065, 90000067,
    90000068, 90000069, 90000070, 90000071, 90000073, 90000074, 90000076, 90000077,
    90000078, 90000079, 90000081, 90000082, 90000084, 90000086, 90000087, 90000088,
    90000090, 90000091, 90000092, 90000094, 90000095, 90000097, 90000099, 90000100,
    90000101, 90000102, 90000103, 90000104, 90000105, 90000106, 90000108,
})


def is_served(hadm_id: object) -> bool:
    """Whether this admission may be answered for."""
    return isinstance(hadm_id, int) and not isinstance(hadm_id, bool) \
        and hadm_id in SERVED_HADM_IDS


__all__ = [
    "ADMINISTRATIVE_FEATURES",
    "ANCHOR_SUFFIXES",
    "OUTPATIENT_LINE",
    "PANEL_ANALYTES",
    "PREFLIGHT_TOOLS",
    "PROFILE_TOOL",
    "SERVED_HADM_IDS",
    "STAY_ONLY_FIELDS",
    "administrative_values",
    "clinical_measure",
    "clinical_value",
    "is_served",
    "render",
    "unit_for",
]
