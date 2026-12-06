"""Readmission benchmark comparators: clinical target derivation and abstract verification."""

from __future__ import annotations

import asyncio
import json
import logging
import random
import re
from dataclasses import dataclass, field, replace
from typing import Any, Callable

from langchain_core.messages import HumanMessage, SystemMessage

from services.agent.engine import gateway, model as model_turn, prompts
from services.agent.engine.tool_executor import RecordedToolCall
from services.agent.postprocess import answer as answer_text
from services.agent.routing import routing
from services.agent.telemetry import observability
from services.mcp.retrieval.sections import ADMISSION_DIAGNOSIS, split_sentences

logger = logging.getLogger(__name__)

RETRY_MAX_ATTEMPTS = 4
RETRY_BASE_SECONDS = 1.5
RETRY_MAX_SECONDS = 20.0
_TARGET_SECTION_ORDER = ("discharge_diagnosis", "brief_hospital_course")
_MIN_ANCHOR_CHARS = 4
MAX_ANCHORS = 8
MAX_FALLBACK_LITERATURE = 2
_COMPARATOR_HORIZON_DAYS = 30
_AMBIGUOUS_ANCHOR_WORDS = frozenset({
    "hip", "knee", "spine", "back", "pain", "joint", "bone", "wound",
    "surgery", "care", "stay", "cohort", "adult", "adults", "elderly",
    "patient", "patients", "hospital", "arthroplasty", "replacement",
    "fusion", "decompression", "fixation", "repair", "resection",
})


def _ci(pattern: str):
    return re.compile(pattern, re.IGNORECASE)


def _rate_limited(exc: BaseException) -> bool:
    return gateway.classify_error(exc) == gateway.CAPACITY


async def _pause_before_retry(attempt: int, what: str) -> None:
    ceiling = min(RETRY_BASE_SECONDS * (2 ** (attempt - 1)), RETRY_MAX_SECONDS)
    wait = ceiling * (0.5 + random.random())
    logger.warning("%s was refused for capacity (attempt %d); retrying in %.1fs", what, attempt, wait)
    await asyncio.sleep(wait)


async def retrying(
    call: Callable[[], Any], *, what: str, attempts: int = RETRY_MAX_ATTEMPTS,
    pause_fn: Callable[[int, str], Any] | None = None,
) -> Any:
    """Await `call()`, retrying capacity refusals up to `attempts` times."""
    pauser = pause_fn or _pause_before_retry
    for attempt in range(1, max(1, attempts) + 1):
        try:
            return await call()
        except Exception as exc:
            if attempt >= max(1, attempts) or not _rate_limited(exc):
                raise
            await pauser(attempt, what)
    raise AssertionError("unreachable: the loop returns or raises")


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Parse a JSON object from model output, tolerating Markdown code fences."""
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = stripped[3:]
        idx = 0
        while idx < len(stripped) and stripped[idx].isalpha():
            idx += 1
        stripped = stripped[idx:].strip()
        if stripped.endswith("```"):
            stripped = stripped[:-3].strip()
    for candidate in (stripped, stripped[stripped.find("{"):stripped.rfind("}") + 1]):
        if not candidate:
            continue
        try:
            parsed = json.loads(candidate)
            return parsed if isinstance(parsed, dict) else None
        except ValueError:
            pass
    logger.warning("extraction reply contained no valid JSON object")
    return None


_THIRTY_DAY = _ci(r"\b30[\s-]?days?\b|\bthirty[\s-]?days?\b|\bwithin 30 days\b")
_OTHER_HORIZON = _ci(
    r"\b(?:60|90|180|365)[\s-]?days?\b"
    r"|\b(?:six|nine|twelve|eighteen|twenty[\s-]?four)[\s-]?months?\b"
    r"|(?<!\bage\s)(?<!\baged\s)\b(?:one|two|three|four|five|ten|[1-9]|1\d)[\s-]?years?\b"
    r"(?!\s*[-]?\s*(?:old\b|of\s+age\b|(?:or|and)\s+(?:older|younger)\b))"
)
_NUMBER = re.compile(r"(?<![\d.])(\d+(?:\.\d+)?)(?!\d|\.\d)")
_PERCENT_IN_TEXT = re.compile(r"(\d+(?:\.\d+)?)\s*%")
_READMISSION_TERM = _ci(r"readmi(?:ssion|tted)|rehospitali[sz]ation")
_PERCENT_FOLLOW = _ci(
    r"^\s*(?:(?:to|through|and|or|vs\.?|versus|\u2013|\u2014|-|/)\s*\d+(?:\.\d+)?\s*)?(?:%|percent\b)"
)
_VERBAL_ZERO = _ci(
    r"\bno\s+(?:patients?|cases?|subjects?|individuals?|persons?)\b[^.;]{0,80}?\b(?:readmitted|readmissions?)\b"
    r"|\b(?:there\s+were|had)\s+no\s+readmissions?\b|\bzero\s+readmissions?\b"
)
_DISPERSION_SIGN_BEFORE = _ci(r"(?:\u00b1|\+/-|\+\s*/\s*-|plus\s+or\s+minus|plus\s*/\s*minus)\s*$")
_DISPERSION_LABEL = (
    r"(?:SD|s\.d\.|std\.?\s*dev\.?|standard\s+deviation|"
    r"SEM|SE|s\.e\.m?\.?|standard\s+error|IQR|interquartile\s+range)"
)
_DISPERSION_LABEL_AFTER = _ci(rf"^[\s%]*[),;]?\s*(?:\(?\s*)?{_DISPERSION_LABEL}\b")
_DISPERSION_LABEL_BEFORE = _ci(rf"\b{_DISPERSION_LABEL}\s*(?:[:=]|of\s*)?\s*$")
_RANGE_RATE = _ci(r"\d\s*%?\s*(?:to|through|\u2013|\u2014|-)\s*\d")
_COMPARISON_RATE = _ci(r"\d\s*%\s*(?:vs\.?|versus|and)\s*\d")


def _figure_spans(figure: str, text: str) -> list[tuple[int, int]]:
    target = str(figure)
    return [(m.start(), m.end()) for m in _NUMBER.finditer(text) if m.group(1) == target]


def _shares_a_percent_sign(figures: list[str], sentence: str) -> bool:
    """Whether every figure is stated in a clause that carries a percentage marker."""
    if not figures:
        return False
    return all(
        any(_PERCENT_FOLLOW.match(sentence[end:]) for _, end in _figure_spans(fig, sentence))
        for fig in figures
    )


def _is_dispersion_figure(figure: str, sentence: str) -> bool:
    """Whether every place this figure appears in the sentence is a spread, not a rate."""
    text = str(sentence or "")
    spans = _figure_spans(str(figure), text)
    if not spans:
        return False
    for start, end in spans:
        before, after = text[:start], text[end:]
        if not (_DISPERSION_SIGN_BEFORE.search(before)
                or _DISPERSION_LABEL_BEFORE.search(before)
                or _DISPERSION_LABEL_AFTER.match(after)):
            return False
    return True


def _horizon_context(article: dict, sentence: str) -> str:
    """The record's own statement of its horizon: its title, and the text just before the quoted sentence."""
    abstract = _clean_space(article.get("abstract"))
    index = abstract.find(sentence)
    window = abstract[max(0, index - 240):index] if index > 0 else ""
    local = f"{article.get('title') or ''} {window}".strip()
    return local if _THIRTY_DAY.search(local) else f"{local} {abstract}".strip()


def _top_level_clauses(sentence: str) -> list[str]:
    """Split `sentence` on commas and semicolons outside parentheses."""
    clauses, depth, start = [], 0, 0
    for idx, ch in enumerate(sentence):
        if ch == "(":
            depth += 1
        elif ch == ")" and depth > 0:
            depth -= 1
        elif ch in (",", ";") and depth == 0:
            clauses.append(sentence[start:idx])
            start = idx + 1
    return [*clauses, sentence[start:]]


def _thirty_day_rate(sentence: str) -> str | None:
    """The percentage the sentence attaches to its 30-day horizon, when it states one."""
    if (marker := _THIRTY_DAY.search(sentence)) is None:
        return None
    clauses = _top_level_clauses(sentence)
    for index, clause in enumerate(clauses):
        if (local_marker := _THIRTY_DAY.search(clause)) is None:
            continue
        if clause_figs := [(m.start(), m.group(1)) for m in _PERCENT_IN_TEXT.finditer(clause)]:
            return min(clause_figs, key=lambda entry: abs(entry[0] - local_marker.start()))[1]
        if index + 1 < len(clauses) and not _OTHER_HORIZON.search(clauses[index + 1]):
            if next_figs := _PERCENT_IN_TEXT.findall(clauses[index + 1]):
                return next_figs[0]
        break
    figures = [(m.start(), m.group(1)) for m in _PERCENT_IN_TEXT.finditer(sentence)]
    return min(figures, key=lambda entry: abs(entry[0] - marker.start()))[1] if figures else None


def normalise_rate(reported_rate: Any) -> tuple[str, str]:
    """The rate as it should be published, and its kind: point, range, or comparison."""
    text = _clean_space(reported_rate)
    figures = _NUMBER.findall(text)
    if len(figures) >= 2 and _COMPARISON_RATE.search(text):
        return f"{figures[0]}% vs. {figures[1]}%", "comparison"
    return (text, "range") if _RANGE_RATE.search(text) else (text, "point")


_PED_TERM = r"(?:aged\s*)?(?:under\s+18|<\s*18(?:\s*years)?|pediatric|paediatric|children|infants|adolescents)"
_NON_PEDIATRIC_CHILD_PHRASES = _ci(
    r"\bchild[\s-]+pugh\b"
    rf"|\b(?:excluding|excluded|without)\s+(?:patients\s+|subjects\s+)?{_PED_TERM}(?:\s*(?:,|and|or)\s*{_PED_TERM})*"
    rf"|(?<!\w){_PED_TERM}(?:\s*(?:,|and|or)\s*{_PED_TERM})*(?:\s+patients)?\s+(?:were|was)\s+excluded\b"
)
_PEDIATRIC_MARKERS = _ci(
    r"(?:\b(?:pediatric|paediatric|children|child|infant|infants|neonatal|neonate|"
    r"adolescent|adolescents|juvenile|under\s+18)\b|(?<!\w)<\s*18\b(?!\s*%))"
)
_ELDERLY_COHORT = _ci(
    r"\b(?:elderly|geriatric|octogenarian|nonagenarian|centenarian|older\s+adults?|very\s+old)\b"
    r"|(?<!\bmean\s)(?<!\bmedian\s)(?<!\baverage\s)\b(?:age|aged)\s*(?:>=|≥|>|over|above|of)?\s*(?:6[5-9]|7\d|8\d|9\d)\b"
    r"|\b(?:6[5-9]|7\d|8\d|9\d)\s*(?:\+(?:\s*years?)?|(?:years?\s*)?(?:and\s*older|or\s*older)\b)"
)
_YOUNG_ADULT_COHORT = _ci(
    r"\b(?:young\s+adults?|younger\s+adults?|adolescents?|pediatric|paediatric"
    r"|under\s+(?:2\d|3\d|40|4\d|50)\b|(?:18|19|2\d)\s*(?:-|–|to|through)\s*(?:2\d|3\d|4\d)\b|non-?elderly)\b"
)


def names_pediatric_population(*parts: Any) -> bool:
    """Whether any of these texts describes a cohort of children."""
    return any(_PEDIATRIC_MARKERS.search(_NON_PEDIATRIC_CHILD_PHRASES.sub(" ", f" {str(part or '')} ")) for part in parts)


def _cohort_matches_patient_age(cohort_text: Any, snippet_text: Any, patient_age: int | None) -> bool:
    """Whether a published cohort is a population this patient could belong to."""
    if patient_age is None:
        return True
    text = f"{cohort_text or ''} {snippet_text or ''}"
    return not ((patient_age < 65 and _ELDERLY_COHORT.search(text)) or (patient_age >= 65 and _YOUNG_ADULT_COHORT.search(text)))


def is_pediatric_target(target: ClinicalTarget) -> bool:
    """Whether this admission says of itself that it is a child's."""
    return names_pediatric_population(target.condition, target.procedure, *target.anchors)


def _all_rate_sentences_age_incompatible(article: dict, patient_age: int | None) -> bool:
    """True when the abstract has >=1 quantitative readmission sentence and all fail age matching."""
    if patient_age is None:
        return False
    rate_sentences = [
        s for s in split_sentences(str(article.get("abstract") or ""))
        if _READMISSION_TERM.search(s) and _PERCENT_IN_TEXT.search(s)
    ]
    return bool(rate_sentences) and all(
        not _cohort_matches_patient_age("", s, patient_age) for s in rate_sentences
    )


def adult_cohorts(articles: list[dict] | None, target: ClinicalTarget) -> tuple[list[dict], list[dict]]:
    """The pool without cohorts of a population this admission is not in."""
    pool = [article for article in articles or [] if isinstance(article, dict)]
    if is_pediatric_target(target):
        return pool, []
    kept, refused = [], []
    for article in pool:
        pmid = str(article.get("pmid") or "").strip()
        if names_pediatric_population(article.get("title"), article.get("journal"), article.get("abstract")):
            refused.append({"pmid": pmid, "reason": "cohort is a paediatric population and this admission is not"})
        elif _all_rate_sentences_age_incompatible(article, target.patient_age):
            refused.append({
                "pmid": pmid,
                "reason": (
                    f"cohort reports readmission rates only for an age-restricted population "
                    f"that excludes this patient (age {target.patient_age})"
                ),
            })
        else:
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


def _clean_space(value: Any) -> str:
    return " ".join(str(value or "").split())


def _usable_anchor(phrase: Any) -> str:
    text = _clean_space(phrase).lower().strip(" .,;:")
    return "" if len(text) < _MIN_ANCHOR_CHARS or (" " not in text and text in _AMBIGUOUS_ANCHOR_WORDS) else text


_NOTE_AGE = _ci(r"\b(\d{2,3})[-\s]year[-\s]old\b")
_NOTE_SEX = _ci(r"\b(\d{2,3})[-\s]year[-\s]old\s+(male|female|man|woman|gentleman|lady|boy|girl)\b")
_SEX_WORDS = {
    "male": "male", "man": "male", "gentleman": "male", "boy": "male",
    "female": "female", "woman": "female", "lady": "female", "girl": "female",
}


def _normalise_sex(value: Any) -> str:
    return _SEX_WORDS.get(str(value or "").strip().lower(), "")


def patient_demographics(admission_context: str, sections: dict | None) -> tuple[int | None, str]:
    """The index patient's age and sex, from the manifest first and the note second."""
    age: int | None = None
    sex = ""
    for raw_line in str(admission_context or "").splitlines():
        stripped = raw_line.strip()
        if not stripped.startswith("-"):
            continue
        body = stripped[1:].lstrip()
        lowered = body.lower()
        if age is None and lowered.startswith("age:") and (val := body[4:].strip()).isdigit():
            age = int(val)
        elif not sex and lowered.startswith("gender:") and (parts := body[7:].split(None, 1)):
            sex = _normalise_sex(parts[0])
    if age is None or not sex:
        note_text = " ".join(str(body or "") for body in (sections or {}).values())
        if age is None and (stated := _NOTE_AGE.search(note_text)):
            age = int(stated.group(1))
        if not sex and (named := _NOTE_SEX.search(note_text)):
            sex = _normalise_sex(named.group(2))
    return (age if age is not None and 0 <= age <= 120 else None), sex


def build_target(payload: dict | None, *, patient_age: int | None = None,
                 patient_sex: str = "") -> ClinicalTarget | None:
    """The `ClinicalTarget` a reply describes, or None when it names no condition."""
    if not isinstance(payload, dict):
        return None
    condition, procedure = _clean_space(payload.get("condition")), _clean_space(payload.get("procedure"))
    if not condition:
        return None
    proposed = payload.get("anchor_terms") if isinstance(payload.get("anchor_terms"), list) else []
    anchors: list[str] = []
    for candidate in (*proposed, condition, procedure):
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
        for passage in (call.get("response") or {}).get("passages") or []:
            if not isinstance(passage, dict):
                continue
            name, text = str(passage.get("section") or "").strip(), str(passage.get("text") or "").strip()
            if name and text:
                collected[name] = f"{collected[name]} {text}".strip() if name in collected else text
    ordered = {name: collected.pop(name) for name in _TARGET_SECTION_ORDER if name in collected}
    ordered.update(collected)
    return ordered


REPLY_WITHHELD = "withheld"
REPLY_NOT_JSON = "not_json"
REPLY_RATE_LIMITED = "rate_limited"
REPLY_NO_CONDITION = "no_condition"

STRUCTURED_MAX_ATTEMPTS = 2


async def _structured_reply(
    llm, system: str, human: str, config: dict | None, *, max_output_tokens: int | None = None,
) -> tuple[dict | None, str]:
    """One model reply as (JSON object, "") or (None, why it produced nothing)."""
    messages = [SystemMessage(content=system), HumanMessage(content=human)]
    bound = gateway.bind_profile(
        llm,
        gateway.CallProfile(
            name=gateway.CALL_PROFILE_EXTRACTION, effort=gateway.EFFORT_EXTRACTION,
            json_mode=True, max_output_tokens=max_output_tokens,
        ),
    )
    try:
        response = await retrying(
            lambda: bound.ainvoke(messages, config=config or {}),
            what="the literature extraction", attempts=STRUCTURED_MAX_ATTEMPTS,
        )
    except Exception as exc:  # noqa: BLE001 - re-raised below unless it is capacity
        if not _rate_limited(exc):
            raise
        logger.warning("literature extraction: rate limited on every attempt (%s)", str(exc)[:160])
        return None, REPLY_RATE_LIMITED
    if answer_text.reply_withheld(
        model_turn.finish_reason(response), blocked=bool(model_turn.blocked_reason(response)),
    ):
        cats = "".join(f", {c}" for c in model_turn.filtered_categories(response) or [])
        logger.warning("literature extraction: withheld (%s%s)", model_turn.finish_reason(response) or "unreported", cats)
        return None, REPLY_WITHHELD
    payload = extract_json_object(model_turn.text_of(getattr(response, "content", response)))
    return (payload, "") if payload is not None else (None, REPLY_NOT_JSON)


_REPLY_PROBLEM = {
    REPLY_WITHHELD: "was withheld by the model's safety filter",
    REPLY_NOT_JSON: "was not a JSON object",
    REPLY_RATE_LIMITED: "was refused for capacity on every attempt",
    REPLY_NO_CONDITION: "named no condition",
}


def reply_problem(reason: str) -> str:
    return _REPLY_PROBLEM.get(reason, "produced no reply")


@dataclass(frozen=True)
class TargetResult:
    target: ClinicalTarget | None
    reason: str = ""
    source: str = "model"


_SECTION_HEADER = re.compile(r"^\s*([A-Z][A-Z0-9 ,/&()'.-]{2,}):\s*(.*)$")
_ENUMERATION = re.compile(r"^\s*(?:\d+[.)]|[-*\u2022\u00b7])\s+")
_LEADING_DATE = _ci(
    r"^\s*(?:January|February|March|April|May|June|July|August|September|October|"
    r"November|December)\s+\d{1,2},\s+\d{4}\s*:\s*"
)
_SENTENCE_STARTS = frozenset({
    "the", "a", "an", "she", "he", "they", "this", "that", "there",
    "her", "his", "we", "it", "patient", "patient's",
})


def _first_clause(line: Any) -> str:
    text = _LEADING_DATE.sub("", _ENUMERATION.sub("", str(line or "").strip()))
    sentences = split_sentences(text)
    sentence = sentences[0] if sentences else text
    for sep in (",", ";", "("):
        if (idx := sentence.find(sep)) > 0:
            sentence = sentence[:idx]
    return _clean_space(sentence).strip(" .:-").strip()


def _reads_as_condition(phrase: str) -> bool:
    words = phrase.split()
    return bool(words) and len(phrase) >= 4 and words[0].lower() not in _SENTENCE_STARTS and any(c.isalpha() for c in phrase)


def fallback_target_from_sections(sections: dict | None) -> ClinicalTarget | None:
    """The condition a chart names, read off its own headers, with no model involved."""
    blocks: list[str] = []
    for key in ("discharge_diagnosis", ADMISSION_DIAGNOSIS):
        blocks.extend(str((sections or {}).get(key) or "").splitlines())
    for line in str((sections or {}).get("brief_hospital_course") or "").splitlines():
        if header := _SECTION_HEADER.match(line):
            blocks.append(header.group(2) or "")
    for block in blocks:
        phrase = _first_clause(block)
        if _reads_as_condition(phrase) and (anchor := _usable_anchor(phrase)):
            return ClinicalTarget(condition=phrase, procedure="", anchors=(anchor,))
    return None


def _chart_header_result(sections: dict | None, detail: str, age: int | None, sex: str) -> TargetResult | None:
    if (salvaged := fallback_target_from_sections(sections)) is None:
        return None
    return TargetResult(
        target=replace(salvaged, patient_age=age, patient_sex=sex),
        reason=f"the model produced no condition ({detail}); the condition was read from the chart's own headers",
        source="chart_headers",
    )


async def derive_target(llm, sections: dict | None, *, config: dict | None = None,
                        patient_age: int | None = None, patient_sex: str = "") -> TargetResult:
    """The admission's primary condition and index procedure, read from its own note."""
    with observability.observation("comparators.derive_target"):
        chart_input = prompts.literature_target_input(sections)
        payload, why = await _structured_reply(llm, prompts.LITERATURE_TARGET_PROMPT, chart_input, config)
        if payload is not None:
            if (target := build_target(payload, patient_age=patient_age, patient_sex=patient_sex)) is not None:
                return TargetResult(target=target)
            why = REPLY_NO_CONDITION
        if why != REPLY_WITHHELD and (res := _chart_header_result(sections, reply_problem(why), patient_age, patient_sex)):
            return res
        retry, retry_why = await _structured_reply(llm, prompts.LITERATURE_TARGET_FALLBACK_PROMPT, chart_input, config)
        if retry is not None:
            if (target := build_target(retry, patient_age=patient_age, patient_sex=patient_sex)) is not None:
                return TargetResult(target=target, source="model_short_prompt")
            retry_why = REPLY_NO_CONDITION
        if why == REPLY_WITHHELD and (res := _chart_header_result(sections, f"first reply {reply_problem(why)}; retry {reply_problem(retry_why)}", patient_age, patient_sex)):
            return res
        return TargetResult(None, f"first reply {reply_problem(why)}; retry {reply_problem(retry_why)}; and the chart states no condition header")


def verify_comparator(row: dict | None, articles: dict[str, dict], target: ClinicalTarget) -> tuple[dict | None, str]:
    """One proposed row, verified against the record it claims to come from."""
    if not isinstance(row, dict):
        return None, "row is not an object"
    pmid = str(row.get("pmid") or "").strip()
    if (article := articles.get(pmid)) is None:
        return None, f"pmid {pmid or '(none)'} is not one this search retrieved"
    if not is_pediatric_target(target) and names_pediatric_population(article.get("title"), article.get("journal"), row.get("cohort_summary"), article.get("abstract")):
        return None, f"pmid {pmid} is a cohort of children and this admission is not"
    if row.get("clinical_match") is False:
        return None, f"pmid {pmid} was declined: {_clean_space(row.get('rationale'))[:160] or 'no rationale given'}"
    if not _cohort_matches_patient_age(row.get("cohort_summary"), row.get("rate_sentence"), target.patient_age):
        return None, f"pmid {pmid} reports its rate for an age-restricted population that excludes this patient (age {target.patient_age})"
    try:
        horizon = int(row.get("horizon_days"))
    except (TypeError, ValueError):
        return None, f"pmid {pmid} states no horizon"
    if horizon != _COMPARATOR_HORIZON_DAYS:
        return None, f"pmid {pmid} horizon is {horizon} days, not 30"

    abstract, sentence = _clean_space(article.get("abstract")), _clean_space(row.get("rate_sentence"))
    if not sentence:
        return None, f"pmid {pmid} quotes no sentence"
    if sentence not in abstract:
        return None, f"pmid {pmid} rate_sentence is not verbatim from the abstract"
    if not _THIRTY_DAY.search(sentence):
        if _OTHER_HORIZON.search(sentence):
            return None, f"pmid {pmid} rate_sentence states a different horizon"
        if not _THIRTY_DAY.search(_horizon_context(article, sentence)):
            return None, f"pmid {pmid} states no 30-day horizon in its sentence, its title or the lines before it"

    rate, kind = normalise_rate(row.get("reported_rate"))
    figures = _NUMBER.findall(rate)
    if not figures:
        return None, f"pmid {pmid} states no numeric rate"
    if any(_is_dispersion_figure(fig, sentence) for fig in figures):
        return None, f"pmid {pmid} rate {rate} is the dispersion term of its own sentence, not the cohort rate"
    pct_in_sentence = _PERCENT_IN_TEXT.findall(sentence)
    missing = [fig for fig in figures if fig not in pct_in_sentence and not (fig in {"0", "0.0"} and _VERBAL_ZERO.search(sentence))]
    if missing and not _shares_a_percent_sign(figures, sentence):
        return None, f"pmid {pmid} rate {rate} is not the figure its own sentence states"
    owned = _thirty_day_rate(sentence) if _OTHER_HORIZON.search(sentence) else None
    if owned is not None and figures[0] != owned:
        return None, f"pmid {pmid} rate {rate} is not the figure its 30-day horizon states ({owned}%)"

    verified_row: dict[str, Any] = {
        "pmid": pmid, "reported_rate": rate, "rate_kind": kind, "rate_sentence": sentence,
        "cohort_summary": _clean_space(row.get("cohort_summary")),
        "evidence_tier": _clean_space(row.get("evidence_tier")),
        "horizon_days": _COMPARATOR_HORIZON_DAYS,
        **{f: str(article.get(f) or "").strip() for f in ("title", "journal", "journal_abbrev", "pub_date", "authors", "url")},
        **{f: article[f] for f in ("sample_size_n", "rank_score", "has_readmission_rate_sentence") if f in article},
    }
    return verified_row, ""


def verify_comparators(rows: list[dict] | None, articles: list[dict] | None, target: ClinicalTarget) -> tuple[list[dict], list[dict]]:
    """Every proposed row, verified; the failures come back with their reasons."""
    by_pmid = {str(a.get("pmid") or "").strip(): a for a in articles or [] if isinstance(a, dict)}
    verified, seen_pmids, rejected = [], set(), []
    for row in rows or []:
        kept, reason = verify_comparator(row, by_pmid, target)
        if kept is not None:
            if kept["pmid"] not in seen_pmids:
                seen_pmids.add(kept["pmid"])
                verified.append(kept)
        else:
            rejected.append({"pmid": str((row or {}).get("pmid") or "").strip(), "reason": reason,
                             "sentence": _clean_space((row or {}).get("rate_sentence"))[:300]})
    return verified, rejected


MAX_COMPARATORS = 2


@dataclass(frozen=True)
class ComparatorPass:
    query: str
    wide: bool
    candidates: int
    aligned: int
    verified: int
    rejected: tuple[dict, ...] = ()
    excluded: int = 0
    pool_size: int = 0
    outcome: str = routing.OUTCOME_VERIFIED_EMPTY


def benchmark_outcome(passes: list["ComparatorPass"]) -> str:
    if any(p.outcome == routing.OUTCOME_VERIFIED for p in passes):
        return routing.OUTCOME_VERIFIED
    if any(p.outcome == routing.OUTCOME_EXTRACTION_DEGRADED for p in passes):
        return routing.OUTCOME_EXTRACTION_DEGRADED
    return routing.OUTCOME_VERIFIED_EMPTY


@dataclass(frozen=True)
class ComparatorResult:
    rows: list[dict]
    rejected: list[dict]
    passes: list[ComparatorPass]
    pool: list[dict] = field(default_factory=list)


async def extract_comparators(
    llm, target: ClinicalTarget, *, search, config: dict | None = None, max_rows: int = MAX_COMPARATORS,
) -> ComparatorResult:
    """Comparator rows for this patient: ONE retrieval, ONE extraction."""
    candidates = await candidate_pass(search, target)
    verified, refused_rows, outcome = await _extract_pass(llm, target, candidates.aligned, config)
    rejected = [*candidates.refused, *refused_rows]
    return ComparatorResult(
        rows=_by_evidence_scale(verified)[:max_rows], rejected=rejected,
        passes=[candidates.report(verified=len(verified), rejected=rejected, outcome=outcome)],
        pool=list(candidates.aligned),
    )


def _by_evidence_scale(rows: list[dict] | None) -> list[dict]:
    return sorted(
        [row for row in rows or [] if isinstance(row, dict)],
        key=lambda row: (not row.get("has_readmission_rate_sentence"), -(int(row.get("sample_size_n") or 0)), -float(row.get("rank_score") or 0.0)),
    )


@dataclass(frozen=True)
class CandidatePass:
    query: str
    wide: bool
    candidates: int
    aligned: tuple[dict, ...]
    refused: tuple[dict, ...]
    excluded: int
    pool_size: int = 0

    def report(self, *, verified: int, rejected: tuple[dict, ...], outcome: str) -> ComparatorPass:
        return ComparatorPass(
            query=self.query, wide=self.wide, candidates=self.candidates, aligned=len(self.aligned),
            verified=verified, rejected=tuple(rejected), excluded=self.excluded, pool_size=self.pool_size, outcome=outcome,
        )


MAX_EXTRACTION_CANDIDATES = 8


def _alignment_delta(article: dict, target: ClinicalTarget) -> float:
    """Target-alignment bonus/penalty for ranking comparator candidates without mutating rank_score."""
    title = str(article.get("title") or "").lower()
    abstract = str(article.get("abstract") or "").lower()
    text = f"{title} {abstract}"
    proc = _clean_space(target.procedure).lower()
    cond = _clean_space(target.condition).lower()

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
    text = f"{article.get('title') or ''} {article.get('abstract') or ''}".lower()
    states_rate = bool(_THIRTY_DAY.search(text)) and bool(_PERCENT_IN_TEXT.search(text))
    proc, cond = str(target.procedure or "").strip().lower(), str(target.condition or "").strip().lower()
    return (not states_rate, not (proc and proc in text), not (cond and cond in text))


def _articles_of(response: dict | None) -> list[dict]:
    return [article for article in (response or {}).get("articles") or [] if isinstance(article, dict)]


async def candidate_pass(search, target: ClinicalTarget) -> CandidatePass:
    """The one readmission query this turn runs, and what it left to read."""
    search_terms = list(dict.fromkeys(
        cleaned for raw_term in (target.condition, target.procedure, *target.anchors)
        if (cleaned := _clean_space(raw_term))
    ))
    raw = await search(search_terms, True)
    result = raw if isinstance(raw, dict) else {}
    query, articles = str(result.get("query") or ""), _articles_of(result)
    pool, refused = adult_cohorts(articles, target)
    has_rank = any("rank_score" in a for a in pool)
    ranked = sorted(
        pool,
        key=(
            (lambda a: -_candidate_sort_score(a, target))
            if has_rank
            else (lambda a: (
                _comparator_relevance(a, target)[0],
                -_alignment_delta(a, target),
                *_comparator_relevance(a, target)[1:],
            ))
        ),
    )
    selected = sorted(ranked, key=lambda a: not a.get("has_readmission_rate_sentence"))[:MAX_EXTRACTION_CANDIDATES]
    logger.info(
        "comparators: reading %d abstract(s), %d of them rate-bearing: %s",
        len(selected), sum(1 for a in selected if a.get("has_readmission_rate_sentence")),
        ", ".join(f"{a.get('pmid')}(score={a.get('rank_score')},n={a.get('sample_size_n')},rate={'y' if a.get('has_readmission_rate_sentence') else 'n'})" for a in selected),
    )
    return CandidatePass(query=query, wide=True, candidates=len(articles), aligned=tuple(selected),
                         refused=tuple(refused), pool_size=len(pool), excluded=len(refused))


COMPARATOR_REPLY_TOKENS = gateway.GEMINI_MAX_OUTPUT_TOKENS
COMPARATOR_POOL_SPLIT_THRESHOLD = 1


def _reply_rows(payload: dict, pool: list[dict], target: ClinicalTarget,
                rejected_rows: list[dict]) -> list[dict]:
    """The rows one parsed reply verified, with its own refusals appended to the caller's."""
    verified, refused = verify_comparators(payload.get("comparators"), pool, target)
    for item in payload.get("rejected") or []:
        if isinstance(item, dict):
            rejected_rows.append({"pmid": str(item.get("pmid") or "").strip(), "reason": _clean_space(item.get("reason"))[:200]})
    rejected_rows.extend(refused)
    proposed = payload.get("comparators")
    logger.info(
        "comparator extraction: %d proposed, %d verified, %d refused, over %d abstract(s)",
        len(proposed) if isinstance(proposed, list) else 0, len(verified), len(refused), len(pool),
    )
    for r in refused:
        logger.info("comparator extraction: refused %s — %s | quoted=%r",
                    r.get("pmid") or "(no pmid)", r.get("reason") or "", r.get("sentence") or "")
    return verified


async def _extract_pass(
    llm, target: ClinicalTarget, aligned: tuple[dict, ...] | list[dict], config: dict | None,
) -> tuple[list[dict], list[dict], str]:
    """Read `aligned` and return `(rows, rejections, outcome)`."""
    pool = [article for article in aligned or [] if isinstance(article, dict)]
    if not pool:
        return [], [], routing.OUTCOME_VERIFIED_EMPTY
    with observability.observation("comparators.extract"):
        rows, rejected, why = await _extract_once(llm, target, pool, config)
        if not why:
            return rows, rejected, (routing.OUTCOME_VERIFIED if rows else routing.OUTCOME_VERIFIED_EMPTY)
        if len(pool) > COMPARATOR_POOL_SPLIT_THRESHOLD and why == REPLY_NOT_JSON:
            mid = len(pool) // 2
            merged, every_rejection, all_read = [], list(rejected), True
            for half in (pool[:mid], pool[mid:]):
                half_rows, half_rejected, half_why = await _extract_once(llm, target, half, config)
                every_rejection.extend(half_rejected)
                merged.extend(half_rows)
                all_read = all_read and not half_why
            if merged:
                seen: set[str] = set()
                unique = [row for row in merged if not (row["pmid"] in seen or seen.add(row["pmid"]))]
                return unique, every_rejection, routing.OUTCOME_VERIFIED
            return [], every_rejection, (routing.OUTCOME_VERIFIED_EMPTY if all_read else routing.OUTCOME_EXTRACTION_DEGRADED)
        return [], rejected, routing.OUTCOME_EXTRACTION_DEGRADED


async def _extract_once(
    llm, target: ClinicalTarget, pool: list[dict], config: dict | None,
) -> tuple[list[dict], list[dict], str]:
    """One extraction call. Returns `(rows, rejections, why_it_produced_nothing)`."""
    payload, why = await _structured_reply(
        llm,
        prompts.LITERATURE_COMPARATOR_PROMPT,
        prompts.literature_comparator_input(target, pool),
        config,
        max_output_tokens=COMPARATOR_REPLY_TOKENS,
    )
    if payload is None:
        return [], [{"pmid": "", "reason": f"the extraction reply {reply_problem(why)}"}], why
    rejected: list[dict] = []
    return _reply_rows(payload, pool, target, rejected), rejected, ""


def pass_rows(passes: list[ComparatorPass]) -> list[dict]:
    """The passes as the turn state carries them, and the shape a log reader depends on."""
    return [
        {"query": e.query, "wide": e.wide, "candidates": e.candidates, "aligned": e.aligned,
         "verified": e.verified, "excluded": e.excluded, "outcome": e.outcome, "pool_size": e.pool_size}
        for e in passes or []
    ]


def fallback_literature(rows: list[dict] | None, pool: list[dict] | None) -> list[dict]:
    """The records a zero-row turn still publishes, or none."""
    return [] if rows else [a for a in (pool or []) if isinstance(a, dict)][:MAX_FALLBACK_LITERATURE]
