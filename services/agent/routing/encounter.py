"""Is this record a hospital admission, or a visit that was never a stay?"""

from __future__ import annotations

from contextvars import ContextVar
from typing import Any

OUTPATIENT = "outpatient"
INPATIENT = "inpatient"

_CURRENT: ContextVar[str | None] = ContextVar("encounter_type", default=None)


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


def set_current(value: str | None) -> None:
    """Record the encounter type for the rest of this turn."""
    _CURRENT.set(value)


def current() -> str | None:
    """The encounter type of the turn being served, or None when it was not stated."""
    return _CURRENT.get()


def current_is_outpatient() -> bool | None:
    """`is_outpatient` for the turn being served."""
    return is_outpatient(_CURRENT.get())


def states_inpatient_fields() -> bool:
    """Whether this turn may state stay-shaped fields at all."""
    return current_is_outpatient() is not True
