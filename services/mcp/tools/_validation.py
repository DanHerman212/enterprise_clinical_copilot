"""Shared request validation for the MCP tools (ECC-28)."""

from typing import Any


def valid_hadm_id(hadm_id: Any) -> bool:
    """True iff hadm_id is a positive int (bool is an int subclass — reject)."""
    return (
        isinstance(hadm_id, int)
        and not isinstance(hadm_id, bool)
        and hadm_id > 0
    )
