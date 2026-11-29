"""Feature source accessor and process-wide cached BigQuery singleton."""

import threading

from .base import FeatureRow, FeatureSource, to_instance, to_vector
from .profile import decode_profile

__all__ = [
    "FeatureRow",
    "FeatureSource",
    "clear_feature_cache",
    "decode_profile",
    "get_feature_source",
    "to_instance",
    "to_vector",
]

_SOURCE_LOCK = threading.Lock()
_SOURCE: FeatureSource | None = None


def get_feature_source() -> FeatureSource:
    """Return the process-wide cached feature source."""
    global _SOURCE
    with _SOURCE_LOCK:
        if _SOURCE is None:
            from .bigquery_source import BigQueryFeatureSource

            _SOURCE = BigQueryFeatureSource()
        return _SOURCE


def clear_feature_cache() -> None:
    """Clear the cached feature source and any cached admission rows (for tests)."""
    global _SOURCE
    with _SOURCE_LOCK:
        if _SOURCE is not None:
            clear = getattr(_SOURCE, "clear_cache", None)
            if callable(clear):
                clear()
        _SOURCE = None
