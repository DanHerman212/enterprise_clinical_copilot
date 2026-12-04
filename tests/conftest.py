"""Test-session fixtures for the enterprise clinical copilot suite."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _clean_encounter_state():
    """Encounter state is explicit per-turn now (no ContextVar to reset)."""
    yield
