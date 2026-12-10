"""Patient-scoped clinical note retrieval tools (`rag_search`, `rag_search_sections`, `discharge_medications`)."""

from __future__ import annotations

import asyncio
import importlib
import logging
import os
import re
import threading
import time
from collections import OrderedDict
from functools import lru_cache
from typing import Annotated, Any

from google.api_core import exceptions as google_exceptions
from pydantic import Field

from services.mcp.dependencies.features import FeatureSource, get_feature_source
from services.mcp.retrieval.chunking import (
    DEFAULT_MAX_CHARS,
    DEFAULT_PACK_TO,
    INDEX_SECTIONS,
    _norm_body,
    chunk_note,
)
from services.mcp.retrieval.embed import (
    EMBEDDING_MODEL,
    OUTPUT_DIMENSIONALITY,
    RESTRICT_NAMESPACE,
)
from services.mcp.retrieval.sections import (
    ADMISSION_DIAGNOSIS,
    ASSESSMENT_AND_PLAN,
    BRIEF_HOSPITAL_COURSE,
    DISCHARGE_DIAGNOSIS,
    DISCHARGE_INSTRUCTIONS,
    DISCHARGE_MEDICATIONS,
    DISCHARGE_SUMMARY,
    HISTORY_OF_PRESENT_ILLNESS,
    MEDICATIONS_ON_ADMISSION,
    MEDICATIONS_ON_TRANSFER,
    parse_note,
    redaction_profile,
)

from ..config import (
    DEPLOYED_INDEX_ID,
    DISCHARGE_TABLE,
    INDEX_ENDPOINT_NAME,
    LOCATION,
    PROJECT,
)
from ..contracts import (
    RetrievalResult,
    ToolContractError,
    ToolError,
    tool_error,
    validate_retrieval_result,
)
from ._validation import valid_hadm_id

_LOG = logging.getLogger(__name__)

_KNOWN_SECTIONS = INDEX_SECTIONS
_SECTION_RE = re.compile(r"_(?P<section>(" + "|".join(_KNOWN_SECTIONS) + r"))_")

TRANSIENT_SEARCH_ERRORS: tuple[type[BaseException], ...] = (
    google_exceptions.ServiceUnavailable,
    google_exceptions.DeadlineExceeded,
    google_exceptions.InternalServerError,
    ConnectionError,
)
RETRY_PAUSES: tuple[float, ...] = (0.0, 0.5, 1.5)

TOP_K_MIN = 1
TOP_K_MAX = 20

_EMBED_TIMEOUT_MS = 15_000
_MAX_DRIFT_NOTE_CHARS = DEFAULT_MAX_CHARS * 2
_NOTE_CACHE_MAX_ENTRIES = 256
_ADMIN_HEADER_SECTIONS = frozenset({
    "name",
    "unit_no",
    "date_of_birth",
    "sex",
    "admission_date",
    "discharge_date",
    "attending",
    "service",
    "facility",
})

_INDEX_LOCK = threading.Lock()
_EMBED_LOCK = threading.Lock()
_EMBED_THREAD_LOCAL = threading.local()
_EMBED_CLIENT_GEN = 0

_BQ_LOCK = threading.Lock()
_BQ_CLIENT: Any = None

_NOTE_CACHE_LOCK = threading.Lock()
_NOTE_ROW_CACHE: OrderedDict[int, tuple[float, tuple[str | None, str | None]]] = OrderedDict()
_NOTE_TEXT_CACHE: OrderedDict[str, tuple[float, int, str]] = OrderedDict()


def __getattr__(name: str) -> Any:
    """Lazy-load heavy Google Cloud SDKs only when actually accessed."""
    if name == "aiplatform":
        mod = importlib.import_module("google.cloud.aiplatform")
        globals()["aiplatform"] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _cache_ttl_seconds() -> float:
    raw = os.environ.get("MCP_DATA_CACHE_TTL_SECONDS", "300")
    try:
        return max(0.0, float(raw))
    except ValueError:
        return 300.0


def clear_caches() -> None:
    """Clear in-memory note and BigQuery client caches (used across unit tests)."""
    global _BQ_CLIENT
    with _NOTE_CACHE_LOCK:
        _NOTE_ROW_CACHE.clear()
        _NOTE_TEXT_CACHE.clear()
    with _BQ_LOCK:
        _BQ_CLIENT = None


@lru_cache(maxsize=1)
def _lookup_index_endpoint() -> Any:
    sdk = globals().get("aiplatform") or __getattr__("aiplatform")
    sdk.init(project=PROJECT, location=LOCATION)
    for ep in sdk.MatchingEngineIndexEndpoint.list():
        if ep.display_name == INDEX_ENDPOINT_NAME:
            return sdk.MatchingEngineIndexEndpoint(ep.resource_name)
    raise RuntimeError(
        f"No index endpoint with display_name={INDEX_ENDPOINT_NAME!r} "
        f"in {PROJECT}/{LOCATION}. Redeploy with scripts/deploy_index.py."
    )


def _index_endpoint() -> Any:
    with _INDEX_LOCK:
        return _lookup_index_endpoint()


def _reset_index_endpoint() -> None:
    with _INDEX_LOCK:
        _lookup_index_endpoint.cache_clear()


_index_endpoint.cache_clear = _reset_index_endpoint


def _embed_client() -> Any:
    """Thread-local bounded-timeout genai client to avoid shared httpx deadlocks."""
    from google import genai
    from google.genai import types

    with _EMBED_LOCK:
        gen = _EMBED_CLIENT_GEN
    cached_gen = getattr(_EMBED_THREAD_LOCAL, "gen", None)
    cached_client = getattr(_EMBED_THREAD_LOCAL, "client", None)
    if cached_client is not None and cached_gen == gen:
        return cached_client
    client = genai.Client(
        vertexai=True,
        project=PROJECT,
        location=LOCATION,
        http_options=types.HttpOptions(timeout=_EMBED_TIMEOUT_MS),
    )
    _EMBED_THREAD_LOCAL.client = client
    _EMBED_THREAD_LOCAL.gen = gen
    return client


def _reset_embed_client() -> None:
    global _EMBED_CLIENT_GEN
    with _EMBED_LOCK:
        _EMBED_CLIENT_GEN += 1
    _EMBED_THREAD_LOCAL.client = None
    _EMBED_THREAD_LOCAL.gen = None


_embed_client.cache_clear = _reset_embed_client


def _embed_with_retry(query: str) -> Any:
    from google.genai import types

    last: BaseException | None = None
    for pause in RETRY_PAUSES:
        if pause:
            time.sleep(pause)
            _embed_client.cache_clear()
        try:
            return _embed_client().models.embed_content(
                model=EMBEDDING_MODEL,
                contents=[query],
                config=types.EmbedContentConfig(
                    output_dimensionality=OUTPUT_DIMENSIONALITY,
                    task_type="RETRIEVAL_QUERY",
                ),
            )
        except TRANSIENT_SEARCH_ERRORS as exc:
            last = exc
            continue
    raise last if last is not None else RuntimeError("embed_content failed")


def _find_neighbors_with_retry(query_vec: list[float], top_k: int, hadm_id: int) -> Any:
    from google.cloud.aiplatform.matching_engine.matching_engine_index_endpoint import (
        Namespace,
    )

    last: BaseException | None = None
    for pause in RETRY_PAUSES:
        if pause:
            time.sleep(pause)
            _index_endpoint.cache_clear()
        try:
            return _index_endpoint().find_neighbors(
                deployed_index_id=DEPLOYED_INDEX_ID,
                queries=[query_vec],
                num_neighbors=top_k,
                filter=[Namespace(RESTRICT_NAMESPACE, [str(hadm_id)])],
            )
        except TRANSIENT_SEARCH_ERRORS as exc:
            last = exc
            continue
    raise last if last is not None else RuntimeError("find_neighbors failed")


def _bigquery() -> Any:
    global _BQ_CLIENT
    with _BQ_LOCK:
        if _BQ_CLIENT is None:
            from google.cloud import bigquery

            _BQ_CLIENT = bigquery.Client(project=PROJECT)
        return _BQ_CLIENT


def _error(
    hadm_id: int, code: str, message: str, *, detail: str | None = None
) -> dict[str, Any]:
    if detail:
        _LOG.warning("%s refused for hadm %s: %s", code, hadm_id, detail)
    return tool_error(code, message, hadm_id=hadm_id)


def _admission_source() -> FeatureSource:
    return get_feature_source()


def _admission_known(hadm_id: int) -> bool | None:
    try:
        return _admission_source().exists(hadm_id)
    except Exception:
        _LOG.error("admission lookup failed for hadm %s", hadm_id, exc_info=True)
        return None


def _unknown_if_absent(hadm_id: int) -> dict[str, Any] | None:
    if _admission_known(hadm_id) is False:
        return _error(
            hadm_id, "unknown_patient",
            "No such admission in the dataset.",
            detail="absent from the feature source (admission lookup returned no row)",
        )
    return None


def _nothing_retrieved(hadm_id: int, query: str) -> dict[str, Any]:
    unknown = _unknown_if_absent(hadm_id)
    if unknown:
        return unknown
    _LOG.info("rag_search: nothing retrieved for hadm %s", hadm_id)
    return {
        "hadm_id": hadm_id,
        "query": query,
        "returned": 0,
        "passages": [],
        "note": "no passages were retrieved for this admission",
    }


def _parse_datapoint_id(datapoint_id: str) -> tuple[str | None, str | None]:
    match = _SECTION_RE.search(datapoint_id)
    if not match:
        return None, None
    return datapoint_id[:match.start()], match.group("section")


class IsolationViolation(Exception):
    """A retrieved note resolved to a different admission (R1 isolation breach)."""


def _raise_on_foreign_notes(foreign: list[str], hadm_id: int) -> None:
    if foreign:
        raise IsolationViolation(
            f"Index returned note(s) {foreign} that do not belong to "
            f"admission {hadm_id} — index restrict defect; refusing to serve."
        )


def _fetch_texts(note_ids: list[str], hadm_id: int) -> dict[str, str]:
    """Resolve note_id -> text with caching while enforcing per-row hadm_id matching."""
    if not note_ids:
        return {}

    from google.cloud import bigquery

    deduped = sorted(set(note_ids))
    ttl = _cache_ttl_seconds()
    now = time.monotonic()

    texts: dict[str, str] = {}
    foreign: list[str] = []
    missing: list[str] = []

    if ttl > 0:
        with _NOTE_CACHE_LOCK:
            for nid in deduped:
                entry = _NOTE_TEXT_CACHE.get(nid)
                if entry is not None and now < entry[0]:
                    _NOTE_TEXT_CACHE.move_to_end(nid)
                    if entry[1] != hadm_id:
                        foreign.append(nid)
                    else:
                        texts[nid] = entry[2]
                else:
                    if entry is not None:
                        _NOTE_TEXT_CACHE.pop(nid, None)
                    missing.append(nid)
    else:
        missing = deduped

    if missing:
        params = [bigquery.ArrayQueryParameter("note_ids", "STRING", missing)]
        rows = _bigquery().query(
            f"SELECT note_id, hadm_id, text FROM `{DISCHARGE_TABLE}` "
            "WHERE note_id IN UNNEST(@note_ids)",
            job_config=bigquery.QueryJobConfig(query_parameters=params),
        ).result()
        fetched_entries: list[tuple[str, int, str]] = []
        for r in rows:
            nid = str(r["note_id"])
            row_hadm = int(r["hadm_id"])
            row_text = r["text"]
            fetched_entries.append((nid, row_hadm, row_text))
            if row_hadm != hadm_id:
                foreign.append(nid)
            else:
                texts[nid] = row_text
        if ttl > 0 and fetched_entries:
            exp = time.monotonic() + ttl
            with _NOTE_CACHE_LOCK:
                for nid, row_hadm, row_text in fetched_entries:
                    _NOTE_TEXT_CACHE[nid] = (exp, row_hadm, row_text)
                    _NOTE_TEXT_CACHE.move_to_end(nid)
                    while len(_NOTE_TEXT_CACHE) > _NOTE_CACHE_MAX_ENTRIES:
                        _NOTE_TEXT_CACHE.popitem(last=False)

    _raise_on_foreign_notes(foreign, hadm_id)
    return texts


def _fetch_note_row(hadm_id: int) -> tuple[str | None, str | None]:
    """Return cached or queried (note_id, text) for one admission."""
    from google.cloud import bigquery

    ttl = _cache_ttl_seconds()
    now = time.monotonic()
    if ttl > 0:
        with _NOTE_CACHE_LOCK:
            entry = _NOTE_ROW_CACHE.get(hadm_id)
            if entry is not None:
                if now < entry[0]:
                    _NOTE_ROW_CACHE.move_to_end(hadm_id)
                    return entry[1]
                _NOTE_ROW_CACHE.pop(hadm_id, None)

    rows = _bigquery().query(
        f"SELECT note_id, text FROM `{DISCHARGE_TABLE}` "
        "WHERE hadm_id = @hadm_id ORDER BY note_id LIMIT 1",
        job_config=bigquery.QueryJobConfig(query_parameters=[
            bigquery.ScalarQueryParameter("hadm_id", "INTEGER", hadm_id),
        ]),
    ).result()
    result: tuple[str | None, str | None] = (None, None)
    for row in rows:
        result = (str(row["note_id"]), row["text"])
        break

    if ttl > 0:
        with _NOTE_CACHE_LOCK:
            exp = time.monotonic() + ttl
            _NOTE_ROW_CACHE[hadm_id] = (exp, result)
            _NOTE_ROW_CACHE.move_to_end(hadm_id)
            while len(_NOTE_ROW_CACHE) > _NOTE_CACHE_MAX_ENTRIES:
                _NOTE_ROW_CACHE.popitem(last=False)
            if result[0] is not None and result[1] is not None:
                _NOTE_TEXT_CACHE[result[0]] = (exp, hadm_id, result[1])
                _NOTE_TEXT_CACHE.move_to_end(result[0])
                while len(_NOTE_TEXT_CACHE) > _NOTE_CACHE_MAX_ENTRIES:
                    _NOTE_TEXT_CACHE.popitem(last=False)
    return result


def _fetch_note(hadm_id: int) -> str | None:
    """Return discharge note text for section anchoring via `_fetch_note_row`."""
    return _fetch_note_row(hadm_id)[1]


def cached_note_text(hadm_id: int, *, fetch_if_missing: bool = False) -> str:
    """Return note text from in-memory cache, optionally querying BigQuery on miss."""
    now = time.monotonic()
    with _NOTE_CACHE_LOCK:
        entry = _NOTE_ROW_CACHE.get(hadm_id)
        if entry is not None and now < entry[0]:
            _NOTE_ROW_CACHE.move_to_end(hadm_id)
            return entry[1][1] or ""
    if not fetch_if_missing:
        return ""
    try:
        return _fetch_note_row(hadm_id)[1] or ""
    except Exception:
        return ""


def _chunk_texts_for(note_id: str, text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    if not text:
        return out
    for chunk in chunk_note(
        {"hadm_id": 0, "note_id": note_id, "text": text},
        max_chars=DEFAULT_MAX_CHARS,
        pack_to=DEFAULT_PACK_TO,
    ):
        out[chunk.chunk_id.replace(":", "_")] = chunk.text
    return out


def _section_bodies(hadm_id: int) -> dict[str, str]:
    try:
        text = _fetch_note(hadm_id)
    except Exception as exc:
        _LOG.warning("rag_search: section body lookup failed for hadm %s", hadm_id, exc_info=exc)
        return {}
    if not text:
        return {}
    return {s.name: s.body for s in parse_note(text).sections}


_SECTION_QUERY_TARGETS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("discharge_medications", re.compile(
        r"\b(?:discharge medications?|medications?|discharged on|meds)\b", re.IGNORECASE
    )),
    ("discharge_diagnosis", re.compile(
        r"\b(?:discharge diagnos(?:is|es)|diagnoses|final diagnos(?:is|es))\b", re.IGNORECASE
    )),
    ("admission_diagnosis", re.compile(
        r"\b(?:admission diagnos(?:is|es)|admitting diagnos(?:is|es))\b", re.IGNORECASE
    )),
    ("discharge_instructions", re.compile(
        r"\b(?:discharge instructions?|instructions?|follow-?ups?|follow up|activity restrictions?)\b",
        re.IGNORECASE,
    )),
    ("brief_hospital_course", re.compile(
        r"\b(?:hospital course|admission course)\b", re.IGNORECASE
    )),
    ("past_surgical_history", re.compile(
        r"\b(?:surgical history|past surgical|prior surger(?:y|ies)|"
        r"past surger(?:y|ies)|prior operations?|previous surger(?:y|ies)|previous operations?|"
        r"prior transplants?)\b",
        re.IGNORECASE,
    )),
    ("past_medical_history", re.compile(
        r"\b(?:past medical history|medical history|pmh|comorbidit\w*)\b", re.IGNORECASE
    )),
    ("major_procedure", re.compile(
        r"\b(?:major procedures?|operative procedures?|procedures? performed|procedures?|operations?)\b",
        re.IGNORECASE,
    )),
    ("allergies", re.compile(r"\ballerg\w*\b", re.IGNORECASE)),
    ("physical_exam", re.compile(
        r"\b(?:physical exam\w*|vital signs|vitals)\b", re.IGNORECASE
    )),
    ("pertinent_results", re.compile(
        r"\b(?:pertinent results?|admission labs?|preoperative labs?|pre-op labs?)\b", re.IGNORECASE
    )),
    ("social_history", re.compile(
        r"\b(?:social history|smoking|tobacco|alcohol|ethanol)\b", re.IGNORECASE
    )),
    ("family_history", re.compile(r"\bfamily history\b", re.IGNORECASE)),
    ("chief_complaint", re.compile(
        r"\b(?:chief complaint|reason for admission)\b", re.IGNORECASE
    )),
    ("history_of_present_illness", re.compile(
        r"\b(?:history of present illness|presenting symptoms?)\b", re.IGNORECASE
    )),
    ("complications", re.compile(r"\bcomplication\w*\b", re.IGNORECASE)),
    ("consults", re.compile(r"\bconsult\w*\b", re.IGNORECASE)),
)


def _sections_for_query(query: str) -> tuple[str, ...]:
    """Map a free-text query to targeted discharge-note sections using word boundaries."""
    q = query.lower().strip()
    matched = [section for section, pattern in _SECTION_QUERY_TARGETS if pattern.search(q)]
    if re.search(r"\bwhy (?:was|were)\b.*\badmitted\b", q) and "major_procedure" not in matched:
        matched.append("major_procedure")
    return tuple(matched)


def _validate_search_inputs(hadm_id: int, query: str, top_k: int) -> dict[str, Any] | None:
    """Validate `rag_search` arguments before calling external services."""
    if not valid_hadm_id(hadm_id):
        return _error(hadm_id, "bad_request", "hadm_id must be a positive integer")
    if not query or not query.strip():
        return _error(hadm_id, "bad_request", "query must be non-empty")
    if not (TOP_K_MIN <= top_k <= TOP_K_MAX):
        return _error(
            hadm_id,
            "bad_request",
            f"top_k must be between {TOP_K_MIN} and {TOP_K_MAX}",
        )
    return None


def _query_index_neighbors(
    hadm_id: int, query: str, top_k: int
) -> tuple[list[Any] | None, dict[str, Any] | None]:
    """Embed `query` and query Vector Search, returning `(neighbors, error)`."""
    try:
        resp = _embed_with_retry(query)
        query_vec = [float(v) for v in resp.embeddings[0].values]
    except Exception as exc:
        _LOG.error("rag_search: embed failed for hadm %s", hadm_id, exc_info=exc)
        return None, _error(
            hadm_id,
            "embed_failed",
            "The embedding service could not be reached. Try again shortly.",
        )

    try:
        res = _find_neighbors_with_retry(query_vec, top_k, hadm_id)
    except Exception as exc:
        _LOG.error("rag_search: index query failed for hadm %s", hadm_id, exc_info=exc)
        return None, _error(
            hadm_id,
            "search_failed",
            "The retrieval index could not be reached. Try again shortly.",
        )

    return (res[0] if res else []), None


def _retry_single_anchor(
    hadm_id: int, query: str, top_k: int, anchor: str, neighbors: list[Any]
) -> dict[str, Any] | None:
    """Retry search with the patient's own section text when top-1 misses `anchor`."""
    needs_anchor = (not neighbors) or (_parse_datapoint_id(neighbors[0].id)[1] != anchor)
    if not needs_anchor:
        return None
    body = _section_bodies(hadm_id).get(anchor)
    if not body:
        return None
    retried = _search(hadm_id, body, top_k, is_retry=True)
    if not neighbors:
        if retried.get("error"):
            return retried
        return {**retried, "query": query}
    if not retried.get("error") and retried.get("returned", 0) > 0:
        return {**retried, "query": query}
    return None


def _lookup_anchored_neighbor(hadm_id: int, section: str, body: str) -> Any | None:
    """Query the index using an anchored section body, failing open on transport errors."""
    try:
        a_resp = _embed_with_retry(body)
        a_vec = [float(v) for v in a_resp.embeddings[0].values]
        a_res = _find_neighbors_with_retry(a_vec, 2, hadm_id)
    except Exception:
        return None
    for cand in (a_res[0] if a_res else []):
        if _parse_datapoint_id(cand.id)[1] == section:
            return cand
    return None


def _augment_multi_anchor_neighbors(
    hadm_id: int, top_k: int, anchors: tuple[str, ...], neighbors: list[Any]
) -> list[Any]:
    """Prepend anchored section neighbors for missing multi-section query targets."""
    seen_sections = {_parse_datapoint_id(nb.id)[1] for nb in neighbors}
    missing_anchors = [sec for sec in anchors if sec not in seen_sections]
    if not missing_anchors:
        return neighbors

    bodies = _section_bodies(hadm_id)
    missing_present = [sec for sec in missing_anchors if bodies.get(sec)]
    anchored_neighbors: list[Any] = []
    for sec in missing_present[:2]:
        cand = _lookup_anchored_neighbor(hadm_id, sec, bodies[sec])
        if cand is not None:
            anchored_neighbors.append(cand)
    if not anchored_neighbors:
        return neighbors

    merged: list[Any] = []
    seen_ids: set[str] = set()
    for nb in [*anchored_neighbors, *neighbors]:
        if nb.id not in seen_ids:
            seen_ids.add(nb.id)
            merged.append(nb)
    return merged[:top_k]


def _fetch_neighbor_texts(
    hadm_id: int, note_ids: list[str]
) -> tuple[dict[str, str] | None, dict[str, Any] | None]:
    """Fetch source note texts for retrieved neighbor note IDs with R1 isolation."""
    try:
        return _fetch_texts(note_ids, hadm_id), None
    except IsolationViolation as exc:
        return None, _error(
            hadm_id,
            "isolation_violation",
            "A retrieved note did not belong to the requested admission; no passage was served.",
            detail=str(exc),
        )
    except Exception as exc:
        _LOG.error("rag_search: note fetch failed for hadm %s", hadm_id, exc_info=exc)
        return None, _error(
            hadm_id,
            "search_failed",
            "The discharge note store could not be reached. Try again shortly.",
        )


def _build_passage_or_error(
    hadm_id: int,
    nb: Any,
    note_id: str | None,
    section: str | None,
    texts: dict[str, str],
    chunk_texts: dict[str, dict[str, str]],
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Construct one cited passage dict or return a structured datapoint/note error."""
    if note_id is None:
        return None, _error(
            hadm_id,
            "unparsed_datapoint",
            "The index returned an identifier this server does not recognise.",
            detail=(
                f"datapoint id {nb.id!r} does not match "
                "'{note_id}_{section}_{ordinal}' for any indexed section"
            ),
        )
    text = texts.get(note_id)
    if text is None:
        return None, _error(
            hadm_id,
            "missing_text",
            "The index returned a passage with no text in the source table.",
            detail=f"note {note_id} is not in {DISCHARGE_TABLE}",
        )
    body = chunk_texts.get(note_id, {}).get(nb.id)
    fallback_body = (
        text if len(text) <= _MAX_DRIFT_NOTE_CHARS
        else text[:_MAX_DRIFT_NOTE_CHARS].rstrip() + "..."
    )
    passage: dict[str, Any] = {
        "id": nb.id,
        "section": section,
        "text": body if body is not None else fallback_body,
        "score": round(float(nb.distance), 4),
    }
    if body is None:
        _LOG.warning(
            "rag_search: chunk %s not reproduced by the serving chunker; "
            "returning capped note text",
            nb.id,
        )
        passage["granularity"] = "note"
    return passage, None


def _assemble_passages(
    hadm_id: int,
    neighbors: list[Any],
    parsed: list[tuple[str | None, str | None]],
    texts: dict[str, str],
) -> tuple[list[dict[str, Any]] | None, dict[str, Any] | None]:
    """Re-chunk retrieved notes and assemble ordered passage dicts."""
    chunk_texts = {nid: _chunk_texts_for(nid, t) for nid, t in texts.items()}
    passages: list[dict[str, Any]] = []
    for nb, (note_id, section) in zip(neighbors, parsed, strict=True):
        passage, err = _build_passage_or_error(
            hadm_id, nb, note_id, section, texts, chunk_texts
        )
        if err is not None:
            return None, err
        if passage is not None:
            passages.append(passage)
    return passages, None


def _search(
    hadm_id: int, query: str, top_k: int, *, is_retry: bool = False
) -> dict[str, Any]:
    validation_err = _validate_search_inputs(hadm_id, query, top_k)
    if validation_err is not None:
        return validation_err

    neighbors, query_err = _query_index_neighbors(hadm_id, query, top_k)
    if query_err is not None:
        return query_err
    if neighbors is None:
        return _nothing_retrieved(hadm_id, query)

    anchors = () if is_retry else _sections_for_query(query)
    if len(anchors) == 1:
        retried = _retry_single_anchor(hadm_id, query, top_k, anchors[0], neighbors)
        if retried is not None:
            return retried
    elif anchors:
        neighbors = _augment_multi_anchor_neighbors(hadm_id, top_k, anchors, neighbors)

    if not neighbors:
        return _nothing_retrieved(hadm_id, query)

    parsed = [_parse_datapoint_id(nb.id) for nb in neighbors]
    note_ids = [p[0] for p in parsed if p[0]]
    texts, fetch_err = _fetch_neighbor_texts(hadm_id, note_ids)
    if fetch_err is not None:
        return fetch_err
    if texts is None:
        return _nothing_retrieved(hadm_id, query)

    passages, assemble_err = _assemble_passages(hadm_id, neighbors, parsed, texts)
    if assemble_err is not None:
        return assemble_err
    if not passages:
        return _nothing_retrieved(hadm_id, query)

    return {
        "hadm_id": hadm_id,
        "query": query,
        "returned": len(passages),
        "passages": passages,
    }


async def rag_search(
    hadm_id: int,
    query: str,
    top_k: Annotated[
        int,
        Field(
            ge=TOP_K_MIN,
            le=TOP_K_MAX,
            description="max passages to return (1-20, default 5)",
        ),
    ] = 5,
) -> RetrievalResult | ToolError:
    """Retrieve cited discharge-note passages for a patient admission and query."""
    payload = await asyncio.to_thread(_search, hadm_id, query, top_k)
    try:
        return validate_retrieval_result(payload)
    except ToolContractError:
        _LOG.error("rag_search: produced payload outside its tool contract")
        return _error(hadm_id, "invalid_tool_response", "Retrieval response was malformed.")


def _ordered_sections(parsed: Any, normalised: str) -> list[tuple[str, str]]:
    """Return non-empty, non-redacted sections in document order (including preamble)."""
    found: list[tuple[str, str]] = []
    if parsed.sections:
        first = parsed.sections[0]
        preamble = normalised[:first.start].strip()
        if preamble and not redaction_profile(preamble).is_placeholder_only:
            found.append((HISTORY_OF_PRESENT_ILLNESS, preamble))
        for section in parsed.sections:
            body = section.body.strip()
            if not body or redaction_profile(body).is_placeholder_only:
                continue
            found.append((section.name, body))
    else:
        body = normalised.strip()
        if body and not redaction_profile(body).is_placeholder_only:
            found.append((DISCHARGE_SUMMARY, body))
    return found


def _keep_final_diagnosis(
    passage: dict[str, Any], incoming: str, note_id: str, ordinals: dict[str, int]
) -> None:
    if passage.get("section") != ADMISSION_DIAGNOSIS or incoming != DISCHARGE_DIAGNOSIS:
        return
    if ordinals.get(ADMISSION_DIAGNOSIS):
        ordinals[ADMISSION_DIAGNOSIS] -= 1
    ordinals[DISCHARGE_DIAGNOSIS] = ordinals.get(DISCHARGE_DIAGNOSIS, 0) + 1
    passage["section"] = DISCHARGE_DIAGNOSIS
    passage["id"] = f"{note_id}_{DISCHARGE_DIAGNOSIS}_{ordinals[DISCHARGE_DIAGNOSIS]}"


def _search_sections(hadm_id: int) -> dict[str, Any]:
    """Return every clinical discharge-note section for an admission in document order."""
    if not valid_hadm_id(hadm_id):
        return _error(hadm_id, "bad_request", "hadm_id must be a positive integer")
    try:
        note_id, text = _fetch_note_row(hadm_id)
    except Exception as exc:
        _LOG.error("rag_search_sections: note fetch failed for hadm %s", hadm_id, exc_info=exc)
        return _error(
            hadm_id, "search_failed",
            "The discharge note store could not be reached. Try again shortly.",
        )

    if not text:
        unknown = _unknown_if_absent(hadm_id)
        if unknown:
            return unknown
        return {
            "hadm_id": hadm_id,
            "query": "discharge notes",
            "returned": 0,
            "passages": [],
            "note": "no discharge note found for this admission",
        }

    normalised = text.replace("\r\n", "\n").replace("\r", "\n")
    ordered = _ordered_sections(parse_note(text), normalised)

    passages: list[dict[str, Any]] = []
    ordinals: dict[str, int] = {}
    seen_bodies: dict[str, int] = {}

    for name, body in ordered:
        if name in _ADMIN_HEADER_SECTIONS:
            continue
        key = _norm_body(body)
        existing = seen_bodies.get(key)
        if existing is not None:
            _keep_final_diagnosis(passages[existing], name, str(note_id), ordinals)
            continue
        ordinals[name] = ordinals.get(name, 0) + 1
        passages.append({
            "id": f"{note_id}_{name}_{ordinals[name]}",
            "section": name,
            "text": body,
            "retrieval": "deterministic",
        })
        seen_bodies[key] = len(passages) - 1

    if not passages:
        return {
            "hadm_id": hadm_id,
            "query": "discharge notes",
            "returned": 0,
            "passages": [],
            "note": "no readable sections found in this note",
        }
    return {
        "hadm_id": hadm_id,
        "query": "discharge notes",
        "returned": len(passages),
        "passages": passages,
    }


async def rag_search_sections(hadm_id: int) -> RetrievalResult | ToolError:
    """Retrieve all clinical sections of the admission's discharge note in order."""
    payload = await asyncio.to_thread(_search_sections, hadm_id)
    try:
        return validate_retrieval_result(payload)
    except ToolContractError:
        _LOG.error("rag_search_sections: produced payload outside its tool contract")
        return _error(hadm_id, "invalid_tool_response", "Retrieval response was malformed.")


_DEDICATED_MED_SECTIONS = (
    DISCHARGE_MEDICATIONS,
    DISCHARGE_INSTRUCTIONS,
)

_FALLBACK_MED_SECTIONS = (
    ASSESSMENT_AND_PLAN,
    BRIEF_HOSPITAL_COURSE,
    MEDICATIONS_ON_ADMISSION,
    MEDICATIONS_ON_TRANSFER,
    HISTORY_OF_PRESENT_ILLNESS,
    DISCHARGE_SUMMARY,
)


def _no_medication_sections_payload(hadm_id: int, note_id: str | None) -> dict[str, Any]:
    _LOG.info("discharge_medications: no medication section in note %s (hadm %s)", note_id, hadm_id)
    return {
        "hadm_id": hadm_id,
        "query": "discharge medications",
        "returned": 0,
        "passages": [],
        "dedicated_section_present": False,
        "note": "no discharge medication section found in this note",
    }


def _search_medication_sections(hadm_id: int) -> dict[str, Any]:
    """Return dedicated discharge medication sections, or narrative fallbacks if absent."""
    if not valid_hadm_id(hadm_id):
        return _error(hadm_id, "bad_request", "hadm_id must be a positive integer")
    try:
        note_id, text = _fetch_note_row(hadm_id)
    except Exception as exc:
        _LOG.error("discharge_medications: note fetch failed for hadm %s", hadm_id, exc_info=exc)
        return _error(
            hadm_id, "search_failed",
            "The discharge note store could not be reached. Try again shortly.",
        )

    if not text:
        unknown = _unknown_if_absent(hadm_id)
        if unknown:
            return unknown
        return {
            "hadm_id": hadm_id,
            "query": "discharge medications",
            "returned": 0,
            "passages": [],
            "note": "no discharge note found for this admission",
        }

    normalised = text.replace("\r\n", "\n").replace("\r", "\n")
    ordered = _ordered_sections(parse_note(text), normalised)

    dedicated = [entry for entry in ordered if entry[0] in _DEDICATED_MED_SECTIONS]
    has_list = any(name == DISCHARGE_MEDICATIONS for name, _ in dedicated)
    chosen = (
        dedicated
        if has_list
        else dedicated + [entry for entry in ordered if entry[0] in _FALLBACK_MED_SECTIONS]
    )

    passages: list[dict[str, Any]] = []
    ordinals: dict[str, int] = {}
    seen_bodies: set[str] = set()
    for name, body in chosen:
        key = _norm_body(body)
        if key in seen_bodies:
            continue
        seen_bodies.add(key)
        ordinals[name] = ordinals.get(name, 0) + 1
        passages.append({
            "id": f"{note_id}_{name}_{ordinals[name]}",
            "section": name,
            "text": body,
            "retrieval": "deterministic",
            "medication_source": "dedicated" if name in _DEDICATED_MED_SECTIONS else "narrative",
        })

    if not passages:
        return _no_medication_sections_payload(hadm_id, note_id)
    return {
        "hadm_id": hadm_id,
        "query": "discharge medications",
        "returned": len(passages),
        "passages": passages,
        "dedicated_section_present": has_list,
    }


async def discharge_medications(hadm_id: int) -> RetrievalResult | ToolError:
    """Retrieve complete discharge medication and instructions sections for one admission."""
    payload = await asyncio.to_thread(_search_medication_sections, hadm_id)
    try:
        return validate_retrieval_result(payload)
    except ToolContractError:
        _LOG.error("discharge_medications: produced payload outside its tool contract")
        return _error(hadm_id, "invalid_tool_response", "Retrieval response was malformed.")
