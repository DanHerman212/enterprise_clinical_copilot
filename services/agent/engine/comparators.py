"""Readmission benchmark comparators: clinical target derivation and abstract verification."""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import json
import logging
import random
import re
from dataclasses import dataclass, field, replace
from typing import Any, Callable

from langchain_core.messages import HumanMessage, SystemMessage

from services.agent.engine import gateway, prompts
from services.agent.engine import model as model_turn
from services.agent.engine.mcp_client import RecordedToolCall
from services.agent.engine.model import text_of
from services.agent.postprocess import answer as answer_text
from services.agent.routing import routing
from services.mcp import config as mcp_config
from services.mcp.retrieval.sections import ADMISSION_DIAGNOSIS

logger = logging.getLogger(__name__)

RETRY_MAX_ATTEMPTS = 4
RETRY_BASE_SECONDS = 1.5
RETRY_MAX_SECONDS = 20.0


def _rate_limited(exc: BaseException) -> bool:
    """Whether the provider refused this call for capacity rather than for content."""
    return gateway.classify_error(exc) == gateway.CAPACITY


async def _pause_before_retry(attempt: int, what: str) -> None:
    """Wait, with jitter, before retrying a rate-limited request."""
    ceiling = min(RETRY_BASE_SECONDS * (2 ** (attempt - 1)), RETRY_MAX_SECONDS)
    wait = ceiling * (0.5 + random.random())
    logger.warning(
        "%s was refused for capacity (attempt %d of %d); retrying in %.1fs",
        what, attempt, RETRY_MAX_ATTEMPTS, wait,
    )
    await asyncio.sleep(wait)


_PAUSE_HOOK: contextvars.ContextVar[Callable[[int, str], Any] | None] = (
    contextvars.ContextVar("comparator_retry_pause", default=None)
)


@contextlib.contextmanager
def use_retry_pause(pause_fn: Callable[[int, str], Any]):
    """Temporarily override the retry pause coroutine for comparator calls."""
    token = _PAUSE_HOOK.set(pause_fn)
    try:
        yield
    finally:
        _PAUSE_HOOK.reset(token)


async def _retrying(
    call: Callable[[], Any],
    *,
    what: str,
    attempts: int = RETRY_MAX_ATTEMPTS,
    pause_fn: Callable[[int, str], Any] | None = None,
) -> Any:
    """Await `call()`, retrying capacity refusals up to `attempts` times."""
    pauser = pause_fn or _PAUSE_HOOK.get() or _pause_before_retry
    for attempt in range(1, max(1, attempts) + 1):
        try:
            return await call()
        except Exception as exc:
            if attempt >= max(1, attempts) or not _rate_limited(exc):
                raise
            await pauser(attempt, what)
    raise AssertionError("unreachable: the loop returns or raises")


def _extract_json_object(text: str) -> dict[str, Any] | None:
    """Parse a JSON object from model output, tolerating Markdown code fences."""
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```[a-zA-Z]*\s*", "", stripped)
        if stripped.endswith("```"):
            stripped = stripped[:-3].rstrip()
    try:
        parsed = json.loads(stripped)
    except ValueError:
        start, end = stripped.find("{"), stripped.rfind("}")
        if start == -1 or end <= start:
            logger.warning("no JSON object found in the extraction reply")
            return None
        try:
            parsed = json.loads(stripped[start:end + 1])
        except ValueError:
            logger.warning("extraction reply was not valid JSON")
            return None
    return parsed if isinstance(parsed, dict) else None


_TARGET_SECTION_ORDER = ("discharge_diagnosis", "brief_hospital_course")

_MIN_ANCHOR_CHARS = 4

_AMBIGUOUS_ANCHOR_WORDS = frozenset({
    "hip", "knee", "spine", "back", "pain", "joint", "bone", "wound",
    "surgery", "care", "stay", "cohort", "adult", "adults", "elderly",
    "patient", "patients", "hospital", "arthroplasty", "replacement",
    "fusion", "decompression", "fixation", "repair", "resection",
})

MAX_ANCHORS = 8

MIN_COMPARATORS = 2

MAX_FALLBACK_LITERATURE = 2

_COMPARATOR_HORIZON_DAYS = 30

_THIRTY_DAY = re.compile(
    r"\b30[\s-]?days?\b|\bthirty[\s-]?days?\b|\bwithin 30 days\b", re.IGNORECASE
)
_OTHER_HORIZON = re.compile(
    r"\b(?:60|90|180|365)[\s-]?days?\b"
    r"|\b(?:six|nine|twelve|eighteen|twenty[\s-]?four)[\s-]?months?\b"
    r"|\b(?:one|two|three|four|five|ten|\d{1,2})[\s-]?years?\b",
    re.IGNORECASE,
)
_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_PERCENT_IN_TEXT = re.compile(r"(?<!\d)(\d{1,12}(?:\.\d{1,12})?)\s{0,10}%")
_READMISSION_TERM = re.compile(r"readmi(?:ssion|tted)|rehospitali[sz]ation", re.IGNORECASE)
_VERBAL_ZERO = re.compile(
    r"\bno\s+(?:patients?|cases?|subjects?|individuals?|persons?)\b[^.;]{0,80}?"
    r"\b(?:readmitted|readmissions?)\b"
    r"|\b(?:there\s+were|had)\s+no\s+readmissions?\b"
    r"|\bzero\s+readmissions?\b",
    re.IGNORECASE,
)


def _shares_a_percent_sign(figures: list[str], sentence: str) -> bool:
    """Whether every figure is stated in a clause that carries a percentage marker."""
    if not figures:
        return False
    if "%" not in sentence and not re.search(r"\bpercent\b", sentence, re.IGNORECASE):
        return False
    return all(
        re.search(rf"(?<![\d.]){re.escape(figure)}(?![\d])", sentence)
        for figure in figures
    )


_DISPERSION_SIGN_BEFORE = re.compile(
    r"(?:\u00b1|\+\s*/\s*-|plus\s+or\s+minus|plus\s*/\s*minus)\s*$",
    re.IGNORECASE,
)

_DISPERSION_LABEL_AFTER = re.compile(
    r"^[\s%]*[),;]?\s*(?:\(?\s*)?"
    r"(?:SD|s\.d\.|std\.?\s*dev\.?|standard\s+deviation|"
    r"SEM|SE|s\.e\.m?\.?|standard\s+error|"
    r"IQR|interquartile\s+range)\b",
    re.IGNORECASE,
)
_DISPERSION_LABEL_BEFORE = re.compile(
    r"\b(?:SD|s\.d\.|std\.?\s*dev\.?|standard\s+deviation|"
    r"SEM|SE|s\.e\.m?\.?|standard\s+error|"
    r"IQR|interquartile\s+range)\s*(?:[:=]|of\s*)?\s*$",
    re.IGNORECASE,
)


def _is_dispersion_figure(figure: str, sentence: str) -> bool:
    """Whether every place this figure appears in the sentence is a spread, not a rate."""
    text = str(sentence or "")
    pattern = re.compile(rf"(?<![\d.]){re.escape(str(figure))}(?![\d])")
    seen = False
    for match in pattern.finditer(text):
        seen = True
        before, after = text[:match.start()], text[match.end():]
        if _DISPERSION_SIGN_BEFORE.search(before):
            continue
        if _DISPERSION_LABEL_BEFORE.search(before):
            continue
        if _DISPERSION_LABEL_AFTER.match(after):
            continue
        return False
    return seen

_RANGE_RATE = re.compile(
    r"\d\s{0,10}(?:%\s{0,10})?(?:to|through|\u2013|\u2014|-)\s{0,10}\d",
    re.IGNORECASE,
)


def _horizon_context(article: dict, sentence: str) -> str:
    """The record's own statement of its horizon: its title, and the text just before the quoted sentence."""
    abstract = " ".join(str(article.get("abstract") or "").split())
    index = abstract.find(sentence)
    window = abstract[max(0, index - 240):index] if index > 0 else ""
    local = f"{article.get('title') or ''} {window}".strip()
    if _THIRTY_DAY.search(local):
        return local
    return f"{local} {abstract}".strip()


def _top_level_clauses(sentence: str) -> list[tuple[int, str]]:
    """Split `sentence` on commas and semicolons outside parentheses."""
    clauses: list[tuple[int, str]] = []
    depth = 0
    start = 0
    for idx, ch in enumerate(sentence):
        if ch == "(":
            depth += 1
        elif ch == ")" and depth > 0:
            depth -= 1
        elif ch in (",", ";") and depth == 0:
            clauses.append((start, sentence[start:idx]))
            start = idx + 1
    clauses.append((start, sentence[start:]))
    return clauses


def _thirty_day_rate(sentence: str) -> str | None:
    """The percentage the sentence attaches to its 30-day horizon, when it states one."""
    marker = _THIRTY_DAY.search(sentence)
    if marker is None:
        return None
    clauses = _top_level_clauses(sentence)
    for index, (offset, clause) in enumerate(clauses):
        local_marker = _THIRTY_DAY.search(clause)
        if local_marker is None:
            continue
        clause_figs = [
            (match.start(), match.group(1))
            for match in _PERCENT_IN_TEXT.finditer(clause)
        ]
        if clause_figs:
            return min(
                clause_figs,
                key=lambda entry: abs(entry[0] - local_marker.start()),
            )[1]
        if index + 1 < len(clauses):
            _, next_clause = clauses[index + 1]
            if not _OTHER_HORIZON.search(next_clause):
                next_figs = _PERCENT_IN_TEXT.findall(next_clause)
                if next_figs:
                    return next_figs[0]
        break
    figures = [(match.start(), match.group(1))
               for match in _PERCENT_IN_TEXT.finditer(sentence)]
    if not figures:
        return None
    return min(figures, key=lambda entry: abs(entry[0] - marker.start()))[1]


def rate_kind(reported_rate: Any) -> str:
    """Whether a verified rate is one figure, a span, or a two-arm contrast."""
    return normalise_rate(reported_rate)[1]


_COMPARISON_RATE = re.compile(
    r"\d\s*%\s*(?:vs\.?|versus|and)\s*\d", re.IGNORECASE
)


def normalise_rate(reported_rate: Any) -> tuple[str, str]:
    """The rate as it should be published, and its kind: point, range, or comparison."""
    text = " ".join(str(reported_rate or "").split())
    figures = _NUMBER.findall(text)
    if len(figures) >= 2 and _COMPARISON_RATE.search(text):
        return f"{figures[0]}% vs. {figures[1]}%", "comparison"
    if _RANGE_RATE.search(text):
        return text, "range"
    return text, "point"


_PEDIATRIC_MARKERS = re.compile(
    r"\b(?:pediatric|paediatric|children|child|infant|infants|neonatal|neonate|"
    r"adolescent|adolescents|juvenile|under 18|< ?18)\b",
    re.IGNORECASE,
)


def names_pediatric_population(*parts: Any) -> bool:
    """Whether any of these texts describes a cohort of children."""
    return any(_PEDIATRIC_MARKERS.search(f" {str(part or '')} ") for part in parts)


_ELDERLY_COHORT = re.compile(
    r"\b(?:elderly|geriatric|octogenarian|nonagenarian|centenarian"
    r"|(?:age|aged)\s*(?:>=|≥|>|over|above|of)?\s*(?:6[5-9]|7\d|8\d|9\d)"
    r"|(?:6[5-9]|7\d|8\d)\s*(?:years?\s*)?(?:and\s*older|or\s*older|\+)"
    r"|older\s+adults?|very\s+old)\b",
    re.IGNORECASE,
)

_YOUNG_ADULT_COHORT = re.compile(
    r"\b(?:young\s+adults?|younger\s+adults?|adolescents?|pediatric|paediatric"
    r"|under\s+(?:2\d|3\d|40|4\d|50)\b"
    r"|(?:18|19|2\d)\s*(?:-|–|to|through)\s*(?:2\d|3\d|4\d)\b"
    r"|non-?elderly)\b",
    re.IGNORECASE,
)


def _cohort_matches_patient_age(cohort_text: Any, snippet_text: Any,
                                patient_age: int | None) -> bool:
    """Whether a published cohort is a population this patient could belong to."""
    if patient_age is None:
        return True
    text = f"{cohort_text or ''} {snippet_text or ''}"
    if patient_age < 65 and _ELDERLY_COHORT.search(text):
        return False
    if patient_age >= 65 and _YOUNG_ADULT_COHORT.search(text):
        return False
    return True


def is_pediatric_target(target: ClinicalTarget) -> bool:
    """Whether this admission says of itself that it is a child's."""
    return names_pediatric_population(target.condition, target.procedure, *target.anchors)


def _all_rate_sentences_age_incompatible(article: dict, patient_age: int | None) -> bool:
    """True when the abstract has >=1 quantitative readmission sentence and all fail age matching."""
    if patient_age is None:
        return False
    abstract = " ".join(str(article.get("abstract") or "").split())
    if not abstract:
        return False
    rate_sentences = [
        s for s in re.split(r"(?<=[.!?])\s+", abstract)
        if _READMISSION_TERM.search(s) and _PERCENT_IN_TEXT.search(s)
    ]
    return bool(rate_sentences) and all(
        not _cohort_matches_patient_age("", s, patient_age) for s in rate_sentences
    )


def adult_cohorts(articles: list[dict] | None,
                  target: ClinicalTarget) -> tuple[list[dict], list[dict]]:
    """The pool without cohorts of a population this admission is not in."""
    pool = [article for article in articles or [] if isinstance(article, dict)]
    if is_pediatric_target(target):
        return pool, []
    kept: list[dict] = []
    refused: list[dict] = []
    for article in pool:
        pmid = str(article.get("pmid") or "").strip()
        if names_pediatric_population(
            article.get("title"), article.get("journal"), article.get("abstract")
        ):
            refused.append({
                "pmid": pmid,
                "reason": "cohort is a paediatric population and this admission is not",
            })
            continue
        if _all_rate_sentences_age_incompatible(article, target.patient_age):
            refused.append({
                "pmid": pmid,
                "reason": (
                    f"cohort reports readmission rates only for an age-restricted population "
                    f"that excludes this patient (age {target.patient_age})"
                ),
            })
            continue
        kept.append(article)
    return kept, refused


@dataclass(frozen=True)
class ClinicalTarget:
    """What this admission was, in the terms a literature search can be run with."""

    condition: str
    procedure: str = ""
    anchors: tuple[str, ...] = ()
    patient_age: int | None = None
    patient_sex: str = ""

    @property
    def search_terms(self) -> str:
        """The clinical half of the E-utilities query: condition, then procedure."""
        return " ".join(part for part in (self.condition, self.procedure) if part)


def _normalise_text(value: Any) -> str:
    return " ".join(str(value or "").split()).lower()


def _usable_anchor(phrase: Any) -> str:
    """One candidate anchor, or empty when it could not identify a condition."""
    text = _normalise_text(phrase).strip(" .,;:")
    if len(text) < _MIN_ANCHOR_CHARS:
        return ""
    if " " not in text and text in _AMBIGUOUS_ANCHOR_WORDS:
        return ""
    return text


_MANIFEST_AGE = re.compile(r"^\s*-\s*age:\s*(\d{1,3})\s*$", re.MULTILINE | re.IGNORECASE)
_MANIFEST_SEX = re.compile(r"^\s*-\s*gender:\s*(\S+)", re.MULTILINE | re.IGNORECASE)
_NOTE_AGE = re.compile(r"\b(\d{2,3})[-\s]year[-\s]old\b", re.IGNORECASE)
_NOTE_SEX = re.compile(
    r"\b(\d{2,3})[-\s]year[-\s]old\s+(male|female|man|woman|gentleman|lady|boy|girl)\b",
    re.IGNORECASE,
)

_SEX_WORDS: dict[str, str] = {
    "male": "male", "man": "male", "gentleman": "male", "boy": "male",
    "female": "female", "woman": "female", "lady": "female", "girl": "female",
}


def _normalise_sex(value: Any) -> str:
    word = str(value or "").strip().lower()
    return _SEX_WORDS.get(word, word if word in ("male", "female") else "")


def patient_demographics(admission_context: str,
                         sections: dict | None) -> tuple[int | None, str]:
    """The index patient's age and sex, from the manifest first and the note second."""
    context = str(admission_context or "")
    age: int | None = None
    sex = ""
    manifest_age = _MANIFEST_AGE.search(context)
    if manifest_age:
        age = int(manifest_age.group(1))
    manifest_sex = _MANIFEST_SEX.search(context)
    if manifest_sex:
        sex = _normalise_sex(manifest_sex.group(1))

    if age is None or not sex:
        note_text = " ".join(str(body or "") for body in (sections or {}).values())
        if age is None:
            stated = _NOTE_AGE.search(note_text)
            if stated:
                age = int(stated.group(1))
        if not sex:
            named = _NOTE_SEX.search(note_text)
            if named:
                if age is None:
                    age = int(named.group(1))
                sex = _normalise_sex(named.group(2))

    if age is not None and not 0 <= age <= 120:
        age = None
    return age, sex


def build_target(payload: dict | None, *, patient_age: int | None = None,
                 patient_sex: str = "") -> ClinicalTarget | None:
    """The `ClinicalTarget` a reply describes, or None when it names no condition."""
    if not isinstance(payload, dict):
        return None
    condition = " ".join(str(payload.get("condition") or "").split())
    procedure = " ".join(str(payload.get("procedure") or "").split())
    if not condition:
        return None
    proposed = payload.get("anchor_terms")
    if not isinstance(proposed, list):
        proposed = []
    anchors: list[str] = []
    for candidate in (*(proposed or []), condition, procedure):
        anchor = _usable_anchor(candidate)
        if anchor and anchor not in anchors:
            anchors.append(anchor)
        if len(anchors) >= MAX_ANCHORS:
            break
    if not anchors:
        return None
    return ClinicalTarget(condition=condition, procedure=procedure, anchors=tuple(anchors),
                          patient_age=patient_age, patient_sex=patient_sex)


def note_sections(recorded: list[RecordedToolCall] | None) -> dict[str, str]:
    """The note sections this turn's retrieval returned, in reading order."""
    collected: dict[str, str] = {}
    for call in recorded or []:
        if not isinstance(call, dict):
            continue
        payload = call.get("response")
        for passage in (payload or {}).get("passages") or []:
            if not isinstance(passage, dict):
                continue
            name = str(passage.get("section") or "").strip()
            text = str(passage.get("text") or "").strip()
            if not name or not text:
                continue
            collected[name] = f"{collected[name]} {text}".strip() if name in collected else text
    ordered: dict[str, str] = {}
    for name in _TARGET_SECTION_ORDER:
        if name in collected:
            ordered[name] = collected.pop(name)
    ordered.update(collected)
    return ordered


REPLY_WITHHELD = "withheld"
REPLY_NOT_JSON = "not_json"
REPLY_RATE_LIMITED = "rate_limited"

STRUCTURED_MAX_ATTEMPTS = 2

_STRUCTURED_CALL_PARAMS: dict[str, Any] = {
    "effort": gateway.EFFORT_EXTRACTION,
    "json_mode": True,
}


async def _structured_reply(
    llm, system: str, human: str, config: dict | None,
) -> tuple[dict | None, str]:
    """One model reply as (JSON object, "") or (None, why it produced nothing)."""
    messages = [SystemMessage(content=system), HumanMessage(content=human)]
    bound = _bounded_call(llm, _STRUCTURED_CALL_PARAMS)
    try:
        response = await _retrying(
            lambda: bound.ainvoke(messages, config=config or {}),
            what="the literature extraction",
            attempts=STRUCTURED_MAX_ATTEMPTS,
        )
    except Exception as exc:
        if not _rate_limited(exc):
            raise
        logger.warning(
            "literature extraction: the endpoint was rate limited on every attempt; "
            "degrading this step instead of failing the turn (%s)",
            str(exc)[:160],
        )
        return None, REPLY_RATE_LIMITED
    if answer_text.reply_withheld(
        model_turn.finish_reason(response),
        blocked=bool(model_turn.blocked_reason(response)),
    ):
        logger.warning(
            "literature extraction: the reply was withheld (%s%s)",
            model_turn.finish_reason(response) or "unreported",
            "".join(f", {category}"
                    for category in model_turn.filtered_categories(response) or []),
        )
        return None, REPLY_WITHHELD
    content = getattr(response, "content", response)
    payload = _extract_json_object(text_of(content))
    return (payload, "") if payload is not None else (None, REPLY_NOT_JSON)


_REPLY_PROBLEM = {
    REPLY_WITHHELD: "was withheld by the model's safety filter",
    REPLY_NOT_JSON: "was not a JSON object",
    REPLY_RATE_LIMITED: "was refused for capacity on every attempt",
}


def reply_problem(reason: str) -> str:
    """The sentence form of a `_structured_reply` reason."""
    return _REPLY_PROBLEM.get(reason, "produced no reply")


@dataclass(frozen=True)
class TargetResult:
    """The target, where it came from, and the reason there is none."""

    target: ClinicalTarget | None
    reason: str = ""
    source: str = "model"


_SECTION_HEADER = re.compile(r"^\s{0,20}([A-Z][A-Z0-9 ,/&()'.-]{2,80}):(.*)$")

_ENUMERATION = re.compile(r"^\s*(?:\d+[.)]|[-*\u2022\u00b7])\s+")

_LEADING_DATE = re.compile(
    r"^\s*(?:January|February|March|April|May|June|July|August|September|October|"
    r"November|December)\s+\d{1,2},\s+\d{4}\s*:\s*",
    re.IGNORECASE,
)

_SENTENCE_STARTS = frozenset({
    "the", "a", "an", "she", "he", "they", "this", "that", "there",
    "her", "his", "we", "it", "patient", "patient's",
})


def _first_clause(line: Any) -> str:
    """The leading noun phrase of one line: the first sentence, up to its first separator."""
    text = _LEADING_DATE.sub("", _ENUMERATION.sub("", str(line or "").strip()))
    sentence = re.split(r"(?<=[.!?])\s+", text, maxsplit=1)[0]
    for separator in (",", ";", "("):
        index = sentence.find(separator)
        if index > 0:
            sentence = sentence[:index]
    return " ".join(sentence.split()).strip(" .:-").strip()


def _reads_as_condition(phrase: str) -> bool:
    words = phrase.split()
    if not words or len(phrase) < 4:
        return False
    if words[0].lower() in _SENTENCE_STARTS:
        return False
    return any(character.isalpha() for character in phrase)


def fallback_target_from_sections(sections: dict | None) -> ClinicalTarget | None:
    """The condition a chart names, read off its own headers, with no model involved."""
    blocks: list[str] = []
    for key in ("discharge_diagnosis", ADMISSION_DIAGNOSIS):
        blocks.extend(str((sections or {}).get(key) or "").splitlines())
    for line in str((sections or {}).get("brief_hospital_course") or "").splitlines():
        header = _SECTION_HEADER.match(line)
        if header:
            blocks.append((header.group(2) or "").strip())
    for block in blocks:
        phrase = _first_clause(block)
        if not _reads_as_condition(phrase):
            continue
        anchor = _usable_anchor(phrase)
        if anchor:
            return ClinicalTarget(condition=phrase, procedure="", anchors=(anchor,))
    return None


async def derive_target(llm, sections: dict | None, *, config: dict | None = None,
                        patient_age: int | None = None,
                        patient_sex: str = "") -> TargetResult:
    """The admission's primary condition and index procedure, read from its own note."""
    def _with_demographics(target: ClinicalTarget) -> ClinicalTarget:
        return replace(target, patient_age=patient_age, patient_sex=patient_sex)

    payload, why = await _structured_reply(
        llm,
        prompts.LITERATURE_TARGET_PROMPT,
        prompts.literature_target_input(sections),
        config,
    )
    if payload is not None:
        target = build_target(payload, patient_age=patient_age, patient_sex=patient_sex)
        if target is not None:
            return TargetResult(target=target)
        why = "the reply named no condition"

    if why != REPLY_WITHHELD:
        salvaged = fallback_target_from_sections(sections)
        if salvaged is not None:
            return TargetResult(
                target=_with_demographics(salvaged),
                reason=(
                    f"the model produced no condition ({reply_problem(why)}); "
                    "the condition was read from the chart's own headers"
                ),
                source="chart_headers",
            )

    retry, retry_why = await _structured_reply(
        llm,
        prompts.LITERATURE_TARGET_FALLBACK_PROMPT,
        prompts.literature_target_input(sections),
        config,
    )
    if retry is not None:
        target = build_target(retry, patient_age=patient_age, patient_sex=patient_sex)
        if target is not None:
            return TargetResult(target=target, source="model_short_prompt")

    salvaged = fallback_target_from_sections(sections)
    if salvaged is not None:
        return TargetResult(
            target=_with_demographics(salvaged),
            reason=(
                "the model produced no condition "
                f"(first reply {reply_problem(why)}; retry {reply_problem(retry_why)}); "
                "the condition was read from the chart's own headers"
            ),
            source="chart_headers",
        )
    return TargetResult(
        None,
        f"first reply {reply_problem(why)}; retry {reply_problem(retry_why)}; "
        "and the chart states no condition header",
    )


def _verify_comparator_eligibility(
    row: dict, pmid: str, article: dict, target: ClinicalTarget
) -> str:
    if not is_pediatric_target(target) and names_pediatric_population(
        article.get("title"), article.get("journal"),
        row.get("cohort_summary"), article.get("abstract"),
    ):
        return f"pmid {pmid} is a cohort of children and this admission is not"
    if row.get("clinical_match") is False:
        declined = " ".join(str(row.get("rationale") or "").split())[:160]
        return f"pmid {pmid} was declined: {declined or 'no rationale given'}"
    if not _cohort_matches_patient_age(
        row.get("cohort_summary"), row.get("rate_sentence"), target.patient_age
    ):
        return (
            f"pmid {pmid} reports its rate for an age-restricted population that "
            f"excludes this patient (age {target.patient_age})"
        )
    raw_horizon = row.get("horizon_days")
    if raw_horizon is None:
        return f"pmid {pmid} states no horizon"
    try:
        horizon = int(raw_horizon)
    except (TypeError, ValueError):
        return f"pmid {pmid} states no horizon"
    if horizon != _COMPARATOR_HORIZON_DAYS:
        return f"pmid {pmid} horizon is {horizon} days, not 30"
    return ""


def _verify_comparator_sentence(pmid: str, article: dict, sentence: str) -> str:
    abstract = " ".join(str(article.get("abstract") or "").split())
    if not sentence:
        return f"pmid {pmid} quotes no sentence"
    if sentence not in abstract:
        return f"pmid {pmid} rate_sentence is not verbatim from the abstract"
    if not _THIRTY_DAY.search(sentence):
        if _OTHER_HORIZON.search(sentence):
            return f"pmid {pmid} rate_sentence states a different horizon"
        if not _THIRTY_DAY.search(_horizon_context(article, sentence)):
            return (
                f"pmid {pmid} states no 30-day horizon in its sentence, its title "
                "or the lines before it"
            )
    return ""


def _verify_comparator_rate(
    pmid: str, row: dict, sentence: str
) -> tuple[str, str, str]:
    rate, kind = normalise_rate(row.get("reported_rate"))
    figures = _NUMBER.findall(rate)
    if not figures:
        return rate, kind, f"pmid {pmid} states no numeric rate"
    if any(_is_dispersion_figure(fig, sentence) for fig in figures):
        return rate, kind, (
            f"pmid {pmid} rate {rate} is the dispersion term of its own sentence, not "
            "the cohort rate"
        )
    if (
        figures[0] not in _PERCENT_IN_TEXT.findall(sentence)
        and not (figures[0] in {"0", "0.0"} and _VERBAL_ZERO.search(sentence))
        and not _shares_a_percent_sign(figures, sentence)
    ):
        return rate, kind, f"pmid {pmid} rate {rate} is not the figure its own sentence states"
    owned = _thirty_day_rate(sentence) if _OTHER_HORIZON.search(sentence) else None
    if owned is not None and figures[0] != owned:
        return rate, kind, (
            f"pmid {pmid} rate {rate} is not the figure its 30-day horizon states "
            f"({owned}%)"
        )
    return rate, kind, ""


def verify_comparator(row: dict | None, articles: dict[str, dict],
                      target: ClinicalTarget) -> tuple[dict | None, str]:
    """One proposed row, verified against the record it claims to come from."""
    if not isinstance(row, dict):
        return None, "row is not an object"
    pmid = str(row.get("pmid") or "").strip()
    article = articles.get(pmid)
    if article is None:
        return None, f"pmid {pmid or '(none)'} is not one this search retrieved"

    eligibility_err = _verify_comparator_eligibility(row, pmid, article, target)
    if eligibility_err:
        return None, eligibility_err

    sentence = " ".join(str(row.get("rate_sentence") or "").split())
    sentence_err = _verify_comparator_sentence(pmid, article, sentence)
    if sentence_err:
        return None, sentence_err

    rate, kind, rate_err = _verify_comparator_rate(pmid, row, sentence)
    if rate_err:
        return None, rate_err

    return {
        "pmid": pmid,
        "reported_rate": rate,
        "rate_kind": kind,
        "rate_sentence": sentence,
        "cohort_summary": " ".join(str(row.get("cohort_summary") or "").split()),
        "evidence_tier": " ".join(str(row.get("evidence_tier") or "").split()),
        "horizon_days": _COMPARATOR_HORIZON_DAYS,
        "title": str(article.get("title") or "").strip(),
        "journal": str(article.get("journal") or "").strip(),
        "journal_abbrev": str(article.get("journal_abbrev") or "").strip(),
        "pub_date": str(article.get("pub_date") or "").strip(),
        "authors": str(article.get("authors") or "").strip(),
        "url": str(article.get("url") or "").strip(),
    }, ""


def verify_comparators(rows: list[dict] | None, articles: list[dict] | None,
                       target: ClinicalTarget) -> tuple[list[dict], list[dict]]:
    """Every proposed row, verified; the failures come back with their reasons."""
    by_pmid = {
        str(article.get("pmid") or "").strip(): article
        for article in articles or [] if isinstance(article, dict)
    }
    verified: list[dict] = []
    rejected: list[dict] = []
    for row in rows or []:
        kept, reason = verify_comparator(row, by_pmid, target)
        if kept is not None:
            if kept["pmid"] not in {entry["pmid"] for entry in verified}:
                verified.append(kept)
        else:
            rejected.append({
                "pmid": str((row or {}).get("pmid") or "").strip(),
                "reason": reason,
                "sentence": " ".join(
                    str((row or {}).get("rate_sentence") or "").split())[:300],
            })
    return verified, rejected


MAX_COMPARATORS = 2


@dataclass(frozen=True)
class ComparatorPass:
    """What one query contributed, so a thin result can be read as a retrieval fact."""

    query: str
    wide: bool
    candidates: int
    aligned: int
    verified: int
    rejected: tuple[dict, ...] = ()
    excluded: int = 0
    pool_size: int = 0
    pooled: bool = False
    outcome: str = routing.OUTCOME_VERIFIED_EMPTY


def benchmark_outcome(passes: list["ComparatorPass"]) -> str:
    """What the turn's benchmark retrieval came to, across every pass."""
    if any(pass_.outcome == routing.OUTCOME_VERIFIED for pass_ in passes):
        return routing.OUTCOME_VERIFIED
    if any(pass_.outcome == routing.OUTCOME_EXTRACTION_DEGRADED for pass_ in passes):
        return routing.OUTCOME_EXTRACTION_DEGRADED
    return routing.OUTCOME_VERIFIED_EMPTY


@dataclass(frozen=True)
class ComparatorResult:
    """Verified rows, every refusal with its reason, and the passes that produced them."""

    rows: list[dict]
    rejected: list[dict]
    passes: list[ComparatorPass]
    pool: list[dict] = field(default_factory=list)


async def extract_comparators(
    llm, target: ClinicalTarget, *, search, config: dict | None = None,
    max_rows: int = MAX_COMPARATORS,
) -> ComparatorResult:
    """Comparator rows for this patient: ONE retrieval, ONE extraction."""
    candidates = await candidate_pass(search, target)
    verified, refused_rows, outcome = await _extract_pass(
        llm, target, candidates.aligned, config)
    rejected = [*candidates.refused, *refused_rows]
    return ComparatorResult(
        rows=_by_evidence_scale(verified)[:max_rows], rejected=rejected,
        passes=[candidates.report(verified=len(verified),
                                  rejected=candidates.refused, outcome=outcome)],
        pool=[article for article in candidates.aligned if isinstance(article, dict)],
    )


def _by_evidence_scale(rows: list[dict] | None) -> list[dict]:
    """Verified rows, the strongest evidence first."""
    return sorted(
        [row for row in rows or [] if isinstance(row, dict)],
        key=lambda row: (
            not row.get("has_readmission_rate_sentence"),
            -(int(row.get("sample_size_n") or 0)),
            -float(row.get("rank_score") or 0.0),
        ),
    )


@dataclass(frozen=True)
class CandidatePass:
    """One query's contribution to the pool the model reads, before it has read it."""

    query: str
    wide: bool
    candidates: int
    aligned: tuple[dict, ...]
    refused: tuple[dict, ...]
    excluded: int
    pool_size: int = 0

    def report(self, *, verified: int, rejected: tuple[dict, ...],
               outcome: str) -> ComparatorPass:
        return ComparatorPass(
            query=self.query, wide=self.wide, candidates=self.candidates,
            aligned=len(self.aligned), verified=verified,
            rejected=tuple(rejected), excluded=self.excluded,
            pool_size=self.pool_size, outcome=outcome,
        )


MAX_EXTRACTION_CANDIDATES = 8

_RATE_BEARING_SLOTS = 8


def _alignment_delta(article: dict, target: ClinicalTarget) -> float:
    """Target-alignment bonus/penalty for ranking comparator candidates without mutating rank_score."""
    title = str(article.get("title") or "").lower()
    abstract = str(article.get("abstract") or "").lower()
    text = f"{title} {abstract}"
    proc = " ".join(str(target.procedure or "").split()).lower()
    cond = " ".join(str(target.condition or "").split()).lower()

    delta = 0.0
    proc_terms = [proc] if proc else []
    if "anterior cervical" in proc:
        proc_terms.extend(("acdf", "anterior cervical"))
    if any(term in text for term in proc_terms):
        delta += 15.0

    target_text = f"{cond} {proc}"
    if "revision" not in target_text and "repeat" not in target_text:
        if "revision" in title or "repeat" in title or "after a revision" in abstract:
            delta -= 25.0

    if "anterior" in proc and "posterior" not in proc:
        if "posterior" in title and "anterior" not in title:
            delta -= 25.0

    return delta


def _candidate_sort_score(article: dict, target: ClinicalTarget) -> float:
    """Adjusted ranking score combining tool rank_score with procedure/approach alignment."""
    return float(article.get("rank_score") or 0.0) + _alignment_delta(article, target)


def _comparator_relevance(article: dict, target: ClinicalTarget) -> tuple:
    """How likely this abstract is to state a usable 30-day rate for this admission."""
    text = f"{article.get('title') or ''} {article.get('abstract') or ''}".lower()
    states_rate = (bool(_THIRTY_DAY.search(text))
                   and bool(_PERCENT_IN_TEXT.search(text)))
    procedure = str(target.procedure or "").strip().lower()
    condition = str(target.condition or "").strip().lower()
    return (
        not states_rate,
        not (procedure and procedure in text),
        not (condition and condition in text),
    )


def _articles_of(response: dict | None) -> list[dict]:
    """The records a `search_literature` response carries, as a fresh list."""
    return [article for article in (response or {}).get("articles") or []
            if isinstance(article, dict)]


async def candidate_pass(search, target: ClinicalTarget) -> CandidatePass:
    """The one readmission query this turn runs, and what it left to read."""
    search_terms = list(dict.fromkeys(
        cleaned
        for raw_term in (target.condition, target.procedure, *target.anchors)
        if (cleaned := " ".join(str(raw_term or "").split()))
    ))
    result = await search(search_terms, True)
    result = result if isinstance(result, dict) else {}
    query = str(result.get("query") or "")
    articles = _articles_of(result)
    pool, refused = adult_cohorts(articles, target)
    if any("rank_score" in article for article in pool):
        ranked = sorted(pool, key=lambda article: -_candidate_sort_score(article, target))
    else:
        ranked = sorted(
            pool,
            key=lambda article: (
                _comparator_relevance(article, target)[0],
                -_alignment_delta(article, target),
                *_comparator_relevance(article, target)[1:],
            ),
        )
    rate_bearing = [article for article in ranked
                    if article.get("has_readmission_rate_sentence")]
    selected = (rate_bearing[:_RATE_BEARING_SLOTS]
                + [article for article in ranked if article not in rate_bearing])
    selected = selected[:MAX_EXTRACTION_CANDIDATES]
    logger.info(
        "comparators: reading %d abstract(s), %d of them rate-bearing: %s",
        len(selected), len([a for a in selected if a.get("has_readmission_rate_sentence")]),
        ", ".join(
            f"{article.get('pmid')}(score={article.get('rank_score')},"
            f"n={article.get('sample_size_n')},"
            f"rate={'y' if article.get('has_readmission_rate_sentence') else 'n'})"
            for article in selected),
    )
    return CandidatePass(
        query=query, wide=True, candidates=len(articles),
        aligned=tuple(selected),
        refused=tuple(refused),
        pool_size=len(pool),
        excluded=len(refused),
    )


COMPARATOR_REPLY_TOKENS = mcp_config.GEMINI_MAX_OUTPUT_TOKENS

COMPARATOR_POOL_SPLIT_THRESHOLD = 1


def _bounded_call(llm, params: dict[str, Any]):
    """The model with one call's generation parameters bound."""
    return gateway.bind(llm, params)


def _bounded(llm, tokens: int):
    """The model with an explicit output ceiling, when it can carry one."""
    return gateway.bind(llm, {"max_output_tokens": tokens})


def _reply_rows(payload: dict, pool: list[dict], target: ClinicalTarget,
                rejected_rows: list[dict]) -> list[dict]:
    """The rows one parsed reply verified, with its own refusals appended to the caller's."""
    verified, refused = verify_comparators(
        payload.get("comparators"), pool, target)
    by_pmid = {str(article.get("pmid") or "").strip(): article
               for article in pool or [] if isinstance(article, dict)}
    for row in verified:
        article = by_pmid.get(str(row.get("pmid") or "").strip())
        if not isinstance(article, dict):
            continue
        for field in ("sample_size_n", "rank_score", "has_readmission_rate_sentence"):
            if field in article and field not in row:
                row[field] = article[field]
    for item in payload.get("rejected") or []:
        if isinstance(item, dict):
            rejected_rows.append({
                "pmid": str(item.get("pmid") or "").strip(),
                "reason": " ".join(str(item.get("reason") or "").split())[:200],
            })
    rejected_rows.extend(refused)
    proposed = payload.get("comparators")
    det_log = logging.getLogger("services.agent.engine.deterministic")
    det_log.info(
        "comparator extraction: %d proposed, %d verified, %d refused, over %d abstract(s)",
        len(proposed) if isinstance(proposed, list) else 0,
        len(verified), len(refused), len(pool),
    )
    for rejection in refused:
        det_log.info(
            "comparator extraction: refused %s — %s | quoted=%r",
            rejection.get("pmid") or "(no pmid)", rejection.get("reason") or "",
            rejection.get("sentence") or "",
        )
    return verified


async def _extract_pass(
    llm, target: ClinicalTarget, aligned: tuple[dict, ...] | list[dict],
    config: dict | None,
) -> tuple[list[dict], list[dict], str]:
    """Read `aligned` and return `(rows, rejections, outcome)`."""
    pool = [article for article in aligned or [] if isinstance(article, dict)]
    if not pool:
        return [], [], routing.OUTCOME_VERIFIED_EMPTY
    rows, rejected, why = await _extract_once(llm, target, pool, config)
    if not why:
        return rows, rejected, (routing.OUTCOME_VERIFIED if rows
                                else routing.OUTCOME_VERIFIED_EMPTY)
    if len(pool) > COMPARATOR_POOL_SPLIT_THRESHOLD and why == REPLY_NOT_JSON:
        middle = len(pool) // 2
        halves = (pool[:middle], pool[middle:])
        merged: list[dict] = []
        every_rejection = list(rejected)
        any_read = False
        for half in halves:
            if not half:
                continue
            half_rows, half_rejected, half_why = await _extract_once(
                llm, target, half, config)
            every_rejection.extend(half_rejected)
            merged.extend(half_rows)
            any_read = any_read or not half_why
        if any_read:
            seen: set[str] = set()
            unique = [row for row in merged
                      if not (row["pmid"] in seen or seen.add(row["pmid"]))]
            return (unique, every_rejection,
                    routing.OUTCOME_VERIFIED if unique
                    else routing.OUTCOME_VERIFIED_EMPTY)
        return [], every_rejection, routing.OUTCOME_EXTRACTION_DEGRADED
    return [], rejected, routing.OUTCOME_EXTRACTION_DEGRADED


async def _extract_once(
    llm, target: ClinicalTarget, pool: list[dict], config: dict | None,
) -> tuple[list[dict], list[dict], str]:
    """One extraction call. Returns `(rows, rejections, why_it_produced_nothing)`."""
    payload, why = await _structured_reply(
        _bounded(llm, COMPARATOR_REPLY_TOKENS),
        prompts.LITERATURE_COMPARATOR_PROMPT,
        prompts.literature_comparator_input(target, pool),
        config,
    )
    if payload is None:
        return [], [{"pmid": "", "reason": f"the extraction reply {reply_problem(why)}"}], why
    rejected: list[dict] = []
    rows = _reply_rows(payload, pool, target, rejected)
    return rows, rejected, ""
