"""BigQuery feature source with bounded, thread-safe in-memory row caching."""

import logging
import os
import threading
import time
from collections import OrderedDict
from typing import Any

from google.cloud import bigquery

from ...config import COHORT_TABLE, ENTITY_ID_COLUMN, PROJECT, TABLE
from .base import FeatureRow
from .manifest import feature_order
from .profile import decode_profile

_DEFAULT_CACHE_MAX_ENTRIES = 256
_LOG = logging.getLogger(__name__)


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
        if not hasattr(self, "_warm_lock"):
            self._warm_lock = threading.Lock()
        if not hasattr(self, "_warm_until"):
            self._warm_until = 0.0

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
        with self._warm_lock:
            self._warm_until = 0.0

    def warm_cohort_cache(self) -> int:
        """Bulk-load served cohort rows into memory in one BigQuery query."""
        self._init_cache_state()
        ttl = _cache_ttl_seconds()
        if ttl <= 0 or self._table != TABLE:
            return 0
        now = time.monotonic()
        with self._warm_lock:
            if now < self._warm_until:
                return 0
            try:
                query = (
                    f"SELECT f.* FROM {self._table} AS f "
                    f"INNER JOIN {COHORT_TABLE} AS c USING ({ENTITY_ID_COLUMN})"
                )
                rows = list(self._bq_client().query(query).result())
            except Exception as exc:  # noqa: BLE001 — fall back cleanly to single-row reads
                _LOG.debug("cohort cache warm skipped: %s", exc)
                return 0
            expires_at = time.monotonic() + ttl
            loaded = 0
            with self._cache_lock:
                for row_obj in rows:
                    raw = dict(row_obj.items())
                    hid = raw.get(ENTITY_ID_COLUMN)
                    if hid is None:
                        continue
                    try:
                        hid_int = int(hid)
                    except (TypeError, ValueError):
                        continue
                    self._row_cache[hid_int] = (expires_at, raw)
                    self._row_cache.move_to_end(hid_int)
                    loaded += 1
                while len(self._row_cache) > max(_DEFAULT_CACHE_MAX_ENTRIES, loaded):
                    self._row_cache.popitem(last=False)
            self._warm_until = time.monotonic() + ttl
            _LOG.info("cohort cache warmed with %d admission rows", loaded)
            return loaded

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

        self._init_cache_state()
        if (
            self._client is None
            and self._table == TABLE
            and time.monotonic() >= self._warm_until
        ):
            self.warm_cohort_cache()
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
