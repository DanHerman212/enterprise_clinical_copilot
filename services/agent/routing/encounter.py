"""Is this record a hospital admission, or a visit that was never a stay?"""

from __future__ import annotations

from typing import Any

OUTPATIENT = "outpatient"
INPATIENT = "inpatient"


def classify(profile: Any) -> str | None:
    """The encounter type a decoded profile states, or None when it states neither."""
    if not isinstance(profile, dict):
        return None
    text = str(profile.get("encounter_type") or "").strip().lower()
    if text.startswith(OUTPATIENT):
        return OUTPATIENT
    if text.startswith(INPATIENT):
        return INPATIENT
    return None


def is_outpatient(value: str | None) -> bool | None:
    """Whether an encounter type is an outpatient visit. None means it was not stated."""
    if value == OUTPATIENT:
        return True
    if value == INPATIENT:
        return False
    return None


def from_context(admission_context: str | None) -> str | None:
    """Infer encounter type from a rendered `<admission_metadata>` block, or None."""
    for line in str(admission_context or "").splitlines():
        stripped = line.strip().lower()
        if not stripped.startswith("- "):
            continue
        body = stripped[2:]
        for prefix in ("encounter_type:", "encounter:"):
            if body.startswith(prefix):
                stated = body[len(prefix):].strip()
                if stated.startswith(OUTPATIENT):
                    return OUTPATIENT
                if stated.startswith(INPATIENT):
                    return INPATIENT
    return None


def states_inpatient_fields(encounter_type: str | None = None) -> bool:
    """Whether an encounter of this type may state stay-shaped fields at all."""
    return is_outpatient(encounter_type) is not True

