"""The search_literature MCP tool querying PubMed E-utilities without patient identifiers."""

from __future__ import annotations

import asyncio
import logging
import math
import re
import weakref
import xml.etree.ElementTree as ElementTree
from typing import Annotated, Any, Sequence

import httpx
from pydantic import Field

from ..config import NCBI_API_KEY, NCBI_EMAIL, NCBI_EUTILS_BASE, NCBI_TIMEOUT_SECONDS
from ..contracts import (
    LiteratureResult,
    ToolContractError,
    ToolError,
    tool_error,
    validate_literature_result,
)
from ..retrieval.sections import split_sentences

MAX_RESULTS_MIN = 1
MAX_RESULTS_MAX = 10
DEFAULT_MAX_RESULTS = 3
MAX_QUERY_CHARS = 300

SORT_ORDER = "relevance"
RECENCY_YEARS = 5
RECENCY_DAYS = RECENCY_YEARS * 366

_TOOL_NAME = "ecc-clinical-copilot"
_LOG = logging.getLogger(__name__)
_LITERATURE_UNAVAILABLE = "PubMed literature search is temporarily unavailable."

_RATE_LIMIT_RETRIES = 2
_RATE_LIMIT_BACKOFF_SECONDS = 0.6
_TRANSIENT_STATUSES = frozenset({500, 502, 503, 504})
_TRANSIENT_HTTP_ERRORS: tuple[type[BaseException], ...] = (
    httpx.ConnectError,
    httpx.ReadError,
    httpx.RemoteProtocolError,
    httpx.ConnectTimeout,
    httpx.ReadTimeout,
)

_LOOP_CLIENTS: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, httpx.AsyncClient] = (
    weakref.WeakKeyDictionary()
)


def _pooled_client() -> httpx.AsyncClient:
    loop = asyncio.get_running_loop()
    client = _LOOP_CLIENTS.get(loop)
    if client is None or client.is_closed:
        client = httpx.AsyncClient(timeout=NCBI_TIMEOUT_SECONDS)
        _LOOP_CLIENTS[loop] = client
    return client


def _error(code: str, message: str, *, detail: str | None = None) -> ToolError:
    if detail:
        _LOG.warning("literature %s: %s", code, detail)
    return tool_error(code, message)


def _empty(query: str, note: str) -> LiteratureResult:
    return {"query": query, "returned": 0, "articles": [], "note": note}


def _degraded(
    query: str, code: str, detail: str, *, misconfiguration: bool = False
) -> LiteratureResult:
    log = _LOG.error if misconfiguration else _LOG.warning
    log("literature %s (degraded): %s", code, detail)
    return {
        "query": query,
        "returned": 0,
        "articles": [],
        "note": _LITERATURE_UNAVAILABLE,
        "degraded": True,
    }


def _request_params() -> dict[str, str]:
    params = {"tool": _TOOL_NAME}
    if NCBI_EMAIL:
        params["email"] = NCBI_EMAIL
    if NCBI_API_KEY:
        params["api_key"] = NCBI_API_KEY
    return params


def _text(node: ElementTree.Element | None) -> str:
    if node is None:
        return ""
    return " ".join("".join(node.itertext()).split())


_TITLE_PLACEHOLDERS = frozenset({
    "",
    "not available",
    "not available]",
    "no title",
    "untitled",
    "untitled article",
    "n/a",
    "na",
    "none",
    "title not available",
    "no title available",
})
UNTITLED_ARTICLE = "Untitled article"


def _strip_title_brackets(text: str) -> str:
    body = " ".join(str(text or "").split())
    if not body:
        return ""
    trailing = ""
    while body and body[-1] in ".!?,;:":
        trailing = body[-1] + trailing
        body = body[:-1].rstrip()
    if len(body) >= 2 and body.startswith("[") and body.endswith("]"):
        inner = body[1:-1].strip()
        if inner:
            return inner + trailing
    return body + trailing


def _is_placeholder_title(text: str) -> bool:
    core = _strip_title_brackets(text).strip().rstrip(".!?,;: ").strip().lower()
    return core in _TITLE_PLACEHOLDERS


def _title(article: ElementTree.Element) -> str:
    for path in (".//Article/ArticleTitle", ".//Article/VernacularTitle"):
        candidate = _strip_title_brackets(_text(article.find(path)))
        if not _is_placeholder_title(candidate):
            return candidate
    return UNTITLED_ARTICLE


def _pub_date(article: ElementTree.Element) -> str:
    published = article.find(".//Journal/JournalIssue/PubDate")
    if published is None:
        return ""
    medline = _text(published.find("MedlineDate"))
    if medline:
        return medline
    parts = (
        _text(published.find("Year")),
        _text(published.find("Month")),
        _text(published.find("Day")),
    )
    return " ".join(part for part in parts if part)


def _abstract(article: ElementTree.Element) -> str:
    parts: list[str] = []
    for node in article.findall(".//Abstract/AbstractText"):
        text = _text(node)
        if not text:
            continue
        label = (node.get("Label") or "").strip()
        parts.append(f"{label}: {text}" if label else text)
    return " ".join(parts)


def _authors(article: ElementTree.Element) -> str:
    names: list[str] = []
    for node in article.findall(".//AuthorList/Author"):
        last = _text(node.find("LastName"))
        if not last:
            collective = _text(node.find("CollectiveName"))
            if collective:
                names.append(collective)
            continue
        initials = _text(node.find("Initials"))
        names.append(f"{last} {initials}".strip())
    if not names:
        return ""
    head = ", ".join(names[:3])
    return f"{head}, et al." if len(names) > 3 else head


def _pmids(payload: Any) -> list[str]:
    if not isinstance(payload, dict):
        return []
    result = payload.get("esearchresult")
    if not isinstance(result, dict):
        return []
    identifiers = result.get("idlist")
    if not isinstance(identifiers, list):
        return []
    return [str(identifier) for identifier in identifiers if str(identifier)]


def _articles(root: ElementTree.Element) -> list[dict[str, str]]:
    articles: list[dict[str, str]] = []
    for node in root.findall(".//PubmedArticle"):
        pmid = _text(node.find(".//MedlineCitation/PMID"))
        if not pmid:
            continue
        journal = _text(node.find(".//Journal/Title")) or _text(
            node.find(".//Journal/ISOAbbreviation")
        )
        articles.append({
            "pmid": pmid,
            "title": _title(node),
            "journal": journal,
            "journal_abbrev": _text(node.find(".//Journal/ISOAbbreviation")),
            "pub_date": _pub_date(node),
            "authors": _authors(node),
            "abstract": _abstract(node),
            "url": f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
        })
    return articles


async def _get(
    client: httpx.AsyncClient, url: str, params: dict[str, str]
) -> httpx.Response:
    for attempt in range(_RATE_LIMIT_RETRIES + 1):
        final = attempt == _RATE_LIMIT_RETRIES
        try:
            response = await client.get(url, params=params)
        except _TRANSIENT_HTTP_ERRORS:
            if final:
                raise
            await asyncio.sleep(_RATE_LIMIT_BACKOFF_SECONDS * (2 ** attempt))
            continue
        if final:
            return response
        if response.status_code == 429 or response.status_code in _TRANSIENT_STATUSES:
            await asyncio.sleep(_RATE_LIMIT_BACKOFF_SECONDS * (2 ** attempt))
            continue
        return response
    raise AssertionError("unreachable")


async def _search(query: str, *, retmax: int, reldate_days: int) -> LiteratureResult:
    common = {**_request_params(), "db": "pubmed"}
    client = _pooled_client()

    try:
        found = await _get(
            client,
            f"{NCBI_EUTILS_BASE}/esearch.fcgi",
            {
                **common,
                "term": query,
                "retmode": "json",
                "retmax": str(retmax),
                "sort": SORT_ORDER,
                "datetype": "pdat",
                "reldate": str(reldate_days),
            },
        )
        found.raise_for_status()
        identifiers = _pmids(found.json())
        if not identifiers:
            return _empty(query, "PubMed found no articles for this search.")

        records = await _get(
            client,
            f"{NCBI_EUTILS_BASE}/efetch.fcgi",
            {**common, "id": ",".join(identifiers), "retmode": "xml"},
        )
        records.raise_for_status()
        body = records.text
    except httpx.TimeoutException as exc:
        return _degraded(query, "literature_timeout", str(exc))
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        code = "literature_rate_limited" if status == 429 else "literature_failed"
        return _degraded(query, code, f"{status} from {exc.request.url.path}")
    except (httpx.HTTPError, ValueError) as exc:
        return _degraded(query, "literature_failed", f"unreadable response: {exc}")

    try:
        articles = _articles(ElementTree.fromstring(body))
    except ElementTree.ParseError as exc:
        return _degraded(query, "literature_failed", f"unparsable xml: {exc}")

    if not articles:
        return _empty(query, "PubMed returned no readable records for this search.")

    _LOG.info("literature: %d article(s) for %r", len(articles), query[:80])
    return {"query": query, "returned": len(articles), "articles": articles}


_PUBMED_EXPLICIT_SYNTAX = re.compile(r"\b(?:AND|OR|NOT)\b|[\[\"]")
_LOW_SPECIFICITY_MODIFIERS = frozenset({
    "acute", "uncomplicated", "complicated", "chronic", "recent",
    "severe", "mild", "moderate", "recurrent", "bilateral",
    "unilateral", "primary", "secondary",
})


def _relax_plain_keywords(query: str) -> str:
    """Strip low-specificity modifier adjectives from plain-keyword queries if >= 2 tokens remain."""
    normalized = " ".join(str(query or "").split())
    if not normalized or _PUBMED_EXPLICIT_SYNTAX.search(normalized):
        return ""
    kept = [
        token for token in normalized.split()
        if token.lower().strip(",.;:") not in _LOW_SPECIFICITY_MODIFIERS
    ]
    if len(kept) < 2:
        return ""
    relaxed = " ".join(kept)
    return relaxed if relaxed != normalized else ""


async def _fetch(query: str, limit: int) -> LiteratureResult:
    result = await _search(query, retmax=limit, reldate_days=RECENCY_DAYS)
    if result.get("returned", 0) > 0 or result.get("degraded") or result.get("error"):
        return result

    wide_days = READMISSION_RECENCY_YEARS * 366
    widened = await _search(query, retmax=limit, reldate_days=wide_days)
    if widened.get("returned", 0) > 0 or widened.get("degraded") or widened.get("error"):
        return {**widened, "query": query}

    relaxed = _relax_plain_keywords(query)
    if not relaxed:
        return widened

    relaxed_result = await _search(relaxed, retmax=limit, reldate_days=wide_days)
    if relaxed_result.get("returned", 0) > 0 or relaxed_result.get("degraded") or relaxed_result.get("error"):
        return {**relaxed_result, "query": query}
    return widened


READMISSION_OUTCOME_CLAUSE = (
    '("30-day readmission"[Title/Abstract] OR "readmission rate"[Title/Abstract] '
    'OR "unplanned readmission"[Title/Abstract] OR "hospital readmission"[Title/Abstract])'
)
READMISSION_RECENCY_YEARS = 15
READMISSION_WIDE_CLAUSE = (
    "(readmission[Title/Abstract] OR readmitted[Title/Abstract] "
    "OR rehospitalization[Title/Abstract] OR rehospitalisation[Title/Abstract]) AND "
    '("30-day"[Title/Abstract] OR "30 days"[Title/Abstract] '
    'OR "thirty-day"[Title/Abstract] OR "thirty days"[Title/Abstract])'
)
READMISSION_CANDIDATE_POOL = 25
MIN_STRICT_CANDIDATES = 8

_READMISSION_TERM = re.compile(r"readmi(?:ssion|tted)|rehospitali[sz]ation", re.IGNORECASE)
_PERCENT = re.compile(r"\d+(?:\.\d+)?\s*%")
_THIRTY_DAY = re.compile(
    r"\b30[\s-]?days?\b|\bthirty[\s-]?days?\b|\bwithin 30 days\b", re.IGNORECASE
)
_VERBAL_ZERO = re.compile(
    r"no\s+(?:patient|cases?|patients)\s+(?:was|were)\s+(?:re)?admitted"
    r"|\bno\s+readmissions?\b|\bzero\s+readmissions?\b"
    r"|\bnone\s+(?:of\s+the\s+patients\s+)?(?:was|were)\s+(?:re)?admitted"
    r"|\bno\s+unplanned\s+readmissions?\b",
    re.IGNORECASE,
)
_SAMPLE_SIZE = re.compile(
    r"(?:n\s*=\s*|\b)(\d[\d,]{1,})\s+(?:[A-Za-z][A-Za-z()-]*\s+){0,3}?"
    r"(?:patients|cases|admissions|hospitali[sz]ations|encounters|discharges|procedures|"
    r"adults|subjects|participants|individuals|people|recipients)\b",
    re.IGNORECASE,
)
_SPACED_THOUSANDS = re.compile(r"(?<=\d)\s(?=\d{3}(?!\d))")

_PED_TERM = r"(?:aged\s*)?(?:under\s+18|<\s*18(?:\s*years)?|pediatric|paediatric|children|infants|adolescents)"
_NON_PEDIATRIC_CHILD_PHRASES = re.compile(
    r"\bchild[\s-]+pugh\b"
    rf"|\b(?:excluding|excluded|without)\s+(?:patients\s+|subjects\s+)?{_PED_TERM}"
    rf"(?:\s*(?:,|and|or)\s*{_PED_TERM})*"
    rf"|\b{_PED_TERM}(?:\s*(?:,|and|or)\s*{_PED_TERM})*(?:\s+patients)?\s+(?:were|was)\s+excluded\b",
    re.IGNORECASE,
)
_PEDIATRIC_MARKERS = re.compile(
    r"\b(?:pediatric|paediatric|children|child|infant|infants|neonatal|neonate|"
    r"adolescent|adolescents|juvenile|under 18|<\s*18)\b",
    re.IGNORECASE,
)

def names_pediatric_population(*parts: Any) -> bool:
    """Return True when text describes a pediatric cohort (ignoring Child-Pugh / exclusions)."""
    for part in parts:
        cleaned = _NON_PEDIATRIC_CHILD_PHRASES.sub(" ", f" {str(part or '')} ")
        if _PEDIATRIC_MARKERS.search(cleaned):
            return True
    return False


def readmission_rate_sentence(abstract: str) -> str:
    """Return the first sentence stating both readmission and a percentage, or ''."""
    for sentence in split_sentences(abstract or ""):
        if _READMISSION_TERM.search(sentence) and _PERCENT.search(sentence):
            return sentence
    return ""


def sample_size(abstract: str) -> int | None:
    """Return the largest stated cohort size (>= 10), or None."""
    text = abstract or ""
    previous = None
    while previous != text:
        previous, text = text, _SPACED_THOUSANDS.sub("", text)
    sizes = [
        int(value.replace(",", ""))
        for value in _SAMPLE_SIZE.findall(text)
        if int(value.replace(",", "")) >= 10
    ]
    return max(sizes) if sizes else None


def score_benchmark_candidate(
    article: dict, *, condition: str = "", anchors: Sequence[str] = ()
) -> dict:
    """Score and explain candidate fitness for the 30-day readmission benchmark table."""
    abstract = str(article.get("abstract") or "")
    title = str(article.get("title") or "")
    text = f"{title} {abstract}".lower()

    rate_sentence = readmission_rate_sentence(abstract)
    states_rate = bool(rate_sentence)
    horizon = bool(_THIRTY_DAY.search(rate_sentence) or _THIRTY_DAY.search(abstract))

    score = 0.0
    if states_rate:
        score += 40.0
    if states_rate and horizon:
        score += 25.0

    condition_text = str(condition or "").strip().lower()
    anchor_texts = [str(anchor or "").strip().lower() for anchor in anchors if str(anchor or "").strip()]
    if condition_text and condition_text in text:
        score += 12.0 + (4.0 if condition_text in title.lower() else 0.0)
    for anchor in anchor_texts:
        if anchor and anchor != condition_text and anchor in text:
            score += 18.0 + (6.0 if anchor in title.lower() else 0.0)
            break

    size = sample_size(abstract)
    if size is not None:
        score += min(20.0, round(5.0 * math.log10(max(size, 1)), 2))

    verbal_zero = bool(_VERBAL_ZERO.search(abstract))
    if (not states_rate and verbal_zero) or (size is not None and size < 50):
        score -= 15.0

    return {
        "rank_score": round(score, 2),
        "sample_size_n": size,
        "has_readmission_rate_sentence": states_rate,
    }


def _clinical_clause(terms: str | list[str] | tuple[str, ...]) -> str:
    phrases = [terms] if isinstance(terms, str) else list(terms or [])
    quoted = [
        f'"{" ".join(str(phrase).split())}"'
        for phrase in phrases
        if str(phrase or "").strip()
    ]
    return f"({' OR '.join(quoted)})" if quoted else ""


def readmission_query(
    terms: str | list[str] | tuple[str, ...], *, wide: bool = False
) -> str:
    if wide:
        clinical = _clinical_clause(terms)
        return f"{clinical} AND {READMISSION_WIDE_CLAUSE}" if clinical else READMISSION_WIDE_CLAUSE
    core = terms[0] if isinstance(terms, (list, tuple)) and terms else terms
    core = " ".join(str(core or "").split())
    return f"({core}) AND {READMISSION_OUTCOME_CLAUSE}" if core else READMISSION_OUTCOME_CLAUSE


def quantitative_readmission_articles(articles: list[dict]) -> list[dict]:
    kept: list[dict] = []
    for article in articles or []:
        if not isinstance(article, dict):
            continue
        abstract = str(article.get("abstract") or "")
        if not abstract or not _READMISSION_TERM.search(abstract):
            continue
        if not _PERCENT.search(abstract) and not _VERBAL_ZERO.search(abstract):
            continue
        kept.append(article)
    return kept


async def search_readmission_benchmarks(
    terms: str | list[str] | tuple[str, ...],
    *,
    wide: bool = False,
    max_results: int = READMISSION_CANDIDATE_POOL,
) -> LiteratureResult:
    """Search, filter, score, and rank 30-day adult readmission benchmark cohorts."""
    del wide
    condition = terms[0] if isinstance(terms, (list, tuple)) and terms else str(terms or "")
    anchors = [
        str(term).strip()
        for term in (terms[1:] if isinstance(terms, (list, tuple)) else [])
        if str(term).strip()
    ]

    strict_term = readmission_query(terms, wide=False)
    result = await _search(
        strict_term,
        retmax=READMISSION_CANDIDATE_POOL,
        reldate_days=READMISSION_RECENCY_YEARS * 366,
    )
    if result.get("degraded") or result.get("error"):
        return result

    articles = quantitative_readmission_articles(result.get("articles") or [])
    term = strict_term
    if len(articles) < MIN_STRICT_CANDIDATES:
        broad_term = readmission_query(terms, wide=True)
        broader = await _search(
            broad_term,
            retmax=READMISSION_CANDIDATE_POOL,
            reldate_days=READMISSION_RECENCY_YEARS * 366,
        )
        if not (broader.get("degraded") or broader.get("error")):
            known = {str(article.get("pmid") or "") for article in articles}
            added = [
                article
                for article in quantitative_readmission_articles(broader.get("articles") or [])
                if str(article.get("pmid") or "") not in known
            ]
            articles += added
            term = broad_term if added else strict_term

    adults = [
        article
        for article in articles
        if not names_pediatric_population(
            article.get("title"), article.get("journal"), article.get("abstract")
        )
    ]
    for article in adults:
        article.update(score_benchmark_candidate(
            article, condition=str(condition), anchors=anchors
        ))
    adults.sort(key=lambda article: -float(article.get("rank_score") or 0.0))
    adults = adults[:max_results]

    if not adults:
        return _empty(term, "PubMed returned no record stating a 30-day readmission rate.")
    _LOG.info("literature: %d benchmark record(s) for %r", len(adults), term[:80])
    return {"query": term, "returned": len(adults), "articles": adults}


async def search_literature(
    query: Annotated[
        str,
        Field(
            min_length=1,
            max_length=MAX_QUERY_CHARS,
            description=(
                "De-identified PubMed search terms, never patient text or an admission id."
            ),
        ),
    ],
    max_results: Annotated[
        int,
        Field(
            ge=MAX_RESULTS_MIN,
            le=MAX_RESULTS_MAX,
            description="how many articles to return (1-10, default 3)",
        ),
    ] = DEFAULT_MAX_RESULTS,
    scope: Annotated[
        str,
        Field(
            description="'general' for clinical questions; 'readmission' for 30-day cohorts."
        ),
    ] = "general",
    synonyms: Annotated[
        list[str] | None,
        Field(description="readmission scope only: clinical synonyms for the condition."),
    ] = None,
) -> LiteratureResult | ToolError:
    """Search PubMed for recent peer-reviewed literature using de-identified terms."""
    cleaned = " ".join(query.split())
    if not cleaned:
        payload: Any = _error(
            "bad_request", "A literature search needs search terms, not blank space."
        )
    else:
        normalised_scope = str(scope or "general").strip().lower()
        if normalised_scope not in ("general", "readmission"):
            payload = _error(
                "bad_request",
                f"Unsupported literature scope {scope!r}; expected 'general' or 'readmission'.",
            )
        else:
            bounded_query = cleaned[:MAX_QUERY_CHARS]
            if not NCBI_EMAIL:
                payload = _degraded(
                    bounded_query,
                    "literature_unavailable",
                    "NCBI_EMAIL is not set",
                    misconfiguration=True,
                )
            elif normalised_scope == "readmission":
                limit = max(MAX_RESULTS_MIN, min(int(max_results), READMISSION_CANDIDATE_POOL))
                terms: str | list[str] = bounded_query
                if synonyms:
                    terms = [
                        bounded_query,
                        *(
                            str(synonym).strip()
                            for synonym in synonyms
                            if str(synonym or "").strip()
                        ),
                    ]
                payload = await search_readmission_benchmarks(terms, max_results=limit)
            else:
                limit = max(MAX_RESULTS_MIN, min(int(max_results), MAX_RESULTS_MAX))
                payload = await _fetch(bounded_query, limit)

    try:
        return validate_literature_result(payload)
    except ToolContractError:
        _LOG.error("literature: produced payload outside its tool contract")
        return _error("invalid_tool_response", "Literature response was malformed.")
