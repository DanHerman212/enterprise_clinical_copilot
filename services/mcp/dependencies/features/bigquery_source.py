"""BigQuery feature source with bounded, thread-safe in-memory row caching."""

from collections import OrderedDict
import os
import threading
import time
from typing import Any

from google.cloud import bigquery

from ...config import ENTITY_ID_COLUMN, PROJECT, TABLE
from .base import FeatureRow
from .manifest import feature_order
from .profile import decode_profile

_DEFAULT_CACHE_MAX_ENTRIES = 256


def _cache_ttl_seconds() -> float:
    raw = os.environ.get("MCP_DATA_CACHE_TTL_SECONDS", "300")
    try:
        return max(0.0, float(raw))
    except ValueError:
        return 300.0


class BigQueryFeatureSource:
    """Reads and caches admission feature rows from BigQuery."""

    def __init__(self, project: str = PROJECT, table: str = TABLE) -> None:
        self._project = project
        self._client: bigquery.Client | None = None
        self._table = table
        self._init_cache_state()

    def _init_cache_state(self) -> None:
        if not hasattr(self, "_cache_lock"):
            self._cache_lock = threading.Lock()
        if not hasattr(self, "_row_cache"):
            self._row_cache: OrderedDict[int, tuple[float, dict[str, Any] | None]] = OrderedDict()

    def _bq_client(self) -> bigquery.Client:
        self._init_cache_state()
        if self._client is None:
            with self._cache_lock:
                if self._client is None:
                    self._client = bigquery.Client(project=self._project)
        return self._client

    def clear_cache(self) -> None:
        self._init_cache_state()
        with self._cache_lock:
            self._row_cache.clear()

    def _get_cached_row(self, hadm_id: int) -> tuple[bool, dict[str, Any] | None]:
        """Return (cache_hit, raw_row_or_none)."""
        self._init_cache_state()
        ttl = _cache_ttl_seconds()
        if ttl <= 0:
            return False, None
        now = time.monotonic()
        with self._cache_lock:
            entry = self._row_cache.get(hadm_id)
            if entry is None:
                return False, None
            expires_at, row = entry
            if now >= expires_at:
                self._row_cache.pop(hadm_id, None)
                return False, None
            self._row_cache.move_to_end(hadm_id)
            return True, (dict(row) if row is not None else None)

    def _put_cached_row(self, hadm_id: int, row: dict[str, Any] | None) -> None:
        self._init_cache_state()
        ttl = _cache_ttl_seconds()
        if ttl <= 0:
            return
        expires_at = time.monotonic() + ttl
        with self._cache_lock:
            self._row_cache[hadm_id] = (expires_at, dict(row) if row is not None else None)
            self._row_cache.move_to_end(hadm_id)
            while len(self._row_cache) > _DEFAULT_CACHE_MAX_ENTRIES:
                self._row_cache.popitem(last=False)

    def _fetch_raw_row(self, hadm_id: int) -> dict[str, Any]:
        hit, cached = self._get_cached_row(hadm_id)
        if hit:
            if cached is None:
                raise KeyError(f"No row found for {ENTITY_ID_COLUMN}={hadm_id}")
            return cached

        query = f"SELECT * FROM {self._table} WHERE {ENTITY_ID_COLUMN} = @hid LIMIT 1"
        job_config = bigquery.QueryJobConfig(
            query_parameters=[bigquery.ScalarQueryParameter("hid", "INT64", hadm_id)]
        )
        rows = list(self._bq_client().query(query, job_config=job_config).result())
        if not rows:
            self._put_cached_row(hadm_id, None)
            raise KeyError(f"No row found for {ENTITY_ID_COLUMN}={hadm_id}")
        raw = dict(rows[0].items())
        self._put_cached_row(hadm_id, raw)
        return dict(raw)

    def exists(self, hadm_id: int) -> bool:
        """Return whether this admission exists in the served dataset."""
        hit, cached = self._get_cached_row(hadm_id)
        if hit:
            return cached is not None
        query = (
            f"SELECT 1 FROM {self._table} WHERE {ENTITY_ID_COLUMN} = @hid LIMIT 1"
        )
        job_config = bigquery.QueryJobConfig(
            query_parameters=[bigquery.ScalarQueryParameter("hid", "INT64", hadm_id)]
        )
        return bool(list(self._bq_client().query(query, job_config=job_config).result()))

    def fetch(self, hadm_id: int) -> FeatureRow:
        """Fetch model feature columns only; absent columns stay absent rather than filled."""
        row = self._fetch_raw_row(hadm_id)
        expected = set(feature_order())
        return {
            col: (None if value is None else float(value))
            for col, value in row.items()
            if col in expected
        }

    def fetch_profile(self, hadm_id: int) -> dict[str, str]:
        """Decode the administrative profile from the same admission feature row."""
        return decode_profile(self._fetch_raw_row(hadm_id))
