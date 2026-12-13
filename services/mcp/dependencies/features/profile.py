"""The human-readable profile of one admission, decoded from its model row."""

from __future__ import annotations

import math
from typing import Any

LEVEL_LABELS: dict[str, dict[str, str]] = {
    "admission_type": {
        "admission_type_ew_emer": "Emergency (EW EMER.)",
        "admission_type_eu_obs": "Observation (EU OBSERVATION)",
        "admission_type_obs_admit": "Observation admit (OBSERVATION ADMIT)",
        "admission_type_urgent": "Urgent (URGENT)",
        "admission_type_direct_emer": "Emergency, direct admission (DIRECT EMER.)",
        "admission_type_ambulatory_obs": (
            "Ambulatory observation (AMBULATORY OBSERVATION)"
        ),
        "admission_type_direct_obs": "Direct observation (DIRECT OBSERVATION)",
    },
    "discharge_location": {
        "discharge_location_home": "Home",
        "discharge_location_home_health": "Home with home health",
        "discharge_location_snf": "Skilled nursing facility",
        "discharge_location_rehab": "Inpatient rehabilitation",
        "discharge_location_ltac": "Long-term acute care",
        "discharge_location_hospice": "Hospice",
        "discharge_location_ama": "Left against medical advice",
        "discharge_location_psych": "Psychiatric facility",
        "discharge_location_assisted_living": "Assisted living",
    },
    "insurance": {
        "insurance_medicare": "Medicare",
        "insurance_medicaid": "Medicaid",
        "insurance_private": "Private",
        "insurance_other": "Other",
    },
    "race": {
        "race_white": "White",
        "race_black": "Black",
        "race_asian": "Asian",
        "race_hispanic": "Hispanic",
        "race_amind": "American Indian or Alaska Native",
        "race_nhpi": "Native Hawaiian or Pacific Islander",
    },
}

COUNT_FIELDS: tuple[tuple[str, str], ...] = (
    ("age", "Age (years)"),
    ("prior_admission_count", "Prior admissions"),
    ("prior_inpatient_days", "Prior inpatient days"),
    ("recent_ed_visits", "Recent ED visits"),
    ("index_los_days", "Length of stay (days)"),
)

FIELD_ORDER: tuple[str, ...] = (
    "encounter_type",
    "age", "gender", "admission_type", "discharge_location", "insurance", "race",
    "prior_admission_count", "prior_inpatient_days", "recent_ed_visits",
    "index_los_days",
)

ENCOUNTER_FIELD = "encounter_type"
ENCOUNTER_LABELS: dict[str, str] = {
    "inpatient": "inpatient admission",
    "outpatient": "outpatient encounter (no inpatient stay)",
}

ABSENT = "Not recorded"


def _is_level(value: Any) -> bool:
    """True only for a genuine one-hot hit. None and 0 are both "no"."""
    try:
        return math.isclose(float(value), 1.0, rel_tol=0.0, abs_tol=1e-9)
    except (TypeError, ValueError):
        return False


def _decode_group(row: dict[str, Any], columns: dict[str, str]) -> str:
    hits = [label for column, label in columns.items() if _is_level(row.get(column))]
    return hits[0] if len(hits) == 1 else ABSENT


def _decode_count(value: Any) -> str:
    if value is None:
        return ABSENT
    try:
        number = float(value)
    except (TypeError, ValueError):
        return ABSENT
    return str(int(number)) if number.is_integer() else f"{number:g}"


def _decode_encounter(value: Any) -> str:
    """The encounter type as the row states it, or `ABSENT`."""
    text = str(value or "").strip().lower()
    return ENCOUNTER_LABELS.get(text, ABSENT)


def decode_profile(row: dict[str, Any]) -> dict[str, str]:
    """The readable profile of one feature row, keyed by `FIELD_ORDER`."""
    if not row:
        return {}

    profile: dict[str, str] = {
        ENCOUNTER_FIELD: _decode_encounter(row.get(ENCOUNTER_FIELD)),
    }
    for field, label in COUNT_FIELDS:
        profile[field] = _decode_count(row.get(field))

    gender = row.get("gender")
    if _is_level(gender):
        profile["gender"] = "Male"
    elif gender is not None and str(gender).strip() not in ("", "None"):
        try:
            profile["gender"] = (
                "Female"
                if math.isclose(float(gender), 0.0, rel_tol=0.0, abs_tol=1e-9)
                else ABSENT
            )
        except (TypeError, ValueError):
            profile["gender"] = ABSENT
    else:
        profile["gender"] = ABSENT

    for group, columns in LEVEL_LABELS.items():
        profile[group] = _decode_group(row, columns)

    return {field: profile.get(field, ABSENT) for field in FIELD_ORDER}
