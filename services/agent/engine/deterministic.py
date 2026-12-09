"""The deterministic path: a command runs its tool, then formats the result."""

from __future__ import annotations

import asyncio
import logging
import re
from typing import Any, Callable

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from services.agent.engine import comparators, gateway, prompts
from services.agent.engine import model as model_gateway
from services.agent.engine import model as model_turn
from services.agent.engine.mcp_client import (
    RecordedToolCall,
    _execute_tool_calls,
    _presented_call,
    _presented_for_model,
    _presented_prediction,
)
from services.agent.engine.model import text_of
from services.agent.engine.prompts import (
    EHR_RECORD_QUERY,
    FORMATTER_PREAMBLE,
    MEDS_FALLBACK_FORMATTING,
    MEDS_FORMATTING,
    OUTPATIENT_ENCOUNTER_NOTICE,
    SYSTEM_PROMPT,
    formatting_for,
)
from services.agent.postprocess import answer as answer_text
from services.agent.postprocess import citations
from services.agent.postprocess import evidence_state as session_evidence
from services.agent.routing import admission_context as admission_block
from services.agent.routing import encounter, routing
from services.agent.routing.routing import (
    Command,
    supplementary_arguments,
    tool_arguments,
)
from services.agent.telemetry import stages
from services.agent.telemetry.stages import emit as _emit
from services.mcp import config as mcp_config
from services.mcp.retrieval.sections import ADMISSION_DIAGNOSIS  # noqa: F401
from shared.labels import cite_labels_from

logger = logging.getLogger(__name__)

COMPARATOR_BUDGET_S = 25.0

def _deterministic_fallback_literature_prose(
    articles: list[dict[str, Any]] | None,
) -> str:
    """Format fallback PubMed articles into cited prose when no 30-day cohort verified."""
    citations_out: list[str] = []
    for article in articles or []:
        if not isinstance(article, dict):
            continue
        pmid = str(article.get("pmid") or "").strip()
        title = " ".join(str(article.get("title") or "").split()).rstrip(".")
        if not pmid or not title:
            continue
        journal = " ".join(str(article.get("journal") or "").split())
        year = " ".join(str(article.get("pub_date") or "").split())
        meta = ", ".join(part for part in (journal, year) if part)
        venue = f" ({meta})" if meta else ""
        citations_out.append(f"{title}{venue} ^[PMID: {pmid}]")
        if len(citations_out) >= MAX_FALLBACK_LITERATURE:
            break
    if not citations_out:
        return ""
    if len(citations_out) == 1:
        joined = citations_out[0]
    else:
        joined = " and ".join(citations_out)
    return f"Related published literature retrieved for this condition includes {joined}."


_DOSE_RE = re.compile(
    r"(?<!\d)\d{1,10}(?:\.\d{1,6})?\s{0,8}(?:mg|mcg|g|ml|units?|iu|meq|%)",
    re.IGNORECASE,
)


def _source_text(recorded: list[RecordedToolCall]) -> str:
    """Every passage the tool returned, as one searchable string."""
    parts: list[str] = []
    for call in recorded:
        response = call.get("response")
        if not isinstance(response, dict):
            continue
        for passage in response.get("passages") or []:
            if isinstance(passage, dict) and isinstance(passage.get("text"), str):
                parts.append(passage["text"])
    return "\n".join(parts)


def _normalise(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip().lower()


def _medication_sections(recorded: list[RecordedToolCall]) -> tuple[str, ...]:
    """The note sections this turn's medication retrieval actually returned, in order."""
    sections: list[str] = []
    for call in recorded:
        response = call.get("response")
        if not isinstance(response, dict):
            continue
        for passage in response.get("passages") or []:
            if not isinstance(passage, dict):
                continue
            section = str(passage.get("section") or "").strip()
            if section and section not in sections:
                sections.append(section)
    return tuple(sections)


_DISCHARGE_MEDS_SECTION = "discharge_medications"

_DISCHARGE_PLAN_SECTIONS = frozenset({
    "discharge_medications",
    "discharge_instructions",
    "discharge_disposition",
    "discharge_plan",
    "medications_on_discharge",
})


def _has_discharge_section(recorded: list[RecordedToolCall]) -> bool:
    """Whether this turn retrieved a section that exists to state a discharge plan."""
    return any(section in _DISCHARGE_PLAN_SECTIONS
               for section in _medication_sections(recorded))


def meds_formatting_for(sections: tuple[str, ...]) -> str:
    """The extraction instruction this record's own retrieval calls for."""
    if _DISCHARGE_MEDS_SECTION in sections:
        return MEDS_FORMATTING
    return MEDS_FALLBACK_FORMATTING


def parse_medications(
    model_output: str, source_text: str, *, flags: list[str] | None = None
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """The extracted rows, and the rows refused because the note does not say them."""
    payload = _extract_json_object(model_output)
    rows = payload.get("medications") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        logger.warning("medication extraction returned no 'medications' array")
        return [], []

    source = _normalise(source_text)
    verified: list[dict[str, str]] = []
    dropped: list[dict[str, str]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        name = _normalise(str(row.get("medication") or ""))
        dosage = _normalise(str(row.get("dosage") or ""))
        frequency = _normalise(str(row.get("frequency") or ""))
        if not name:
            continue
        reason = None
        if name not in source:
            reason = "medication not present in the note text"
        elif dosage and not _dose_supported(dosage, source):
            reason = "dosage not present in the note text"
        if reason:
            dropped.append({"medication": row.get("medication", ""), "reason": reason})
            continue
        setting = _normalise(str(row.get("setting") or ""))
        if setting not in ("discharge", "inpatient"):
            setting = ""
        frequency, moved = _split_regimen_detail(frequency)
        verified.append({
            "medication": str(row.get("medication") or "").strip(),
            "dosage": str(row.get("dosage") or "").strip(),
            "frequency": frequency,
            "route": _regimen_route(
                str(row.get("route") or "").strip(), moved, source),
            "setting": setting,
        })
    if verified:
        all_names = [row["medication"] for row in verified]
        for row in verified:
            clause = _medication_clause_windows(row["medication"], all_names, source)
            cleaned_freq, row_flags = _verify_row_durations(
                row["medication"], row["frequency"], clause
            )
            if row_flags:
                row["frequency"] = cleaned_freq
                if flags is not None:
                    flags.extend(row_flags)
    return verified, dropped


_ROUTE_IN_CELL = re.compile(
    r"(?<![\w.])(?:p\.?o\.?|i\.?v\.?|i\.?m\.?|subcut\w*|subcu|subq|s\.?c\.?)"
    r"(?![\w])",
    re.IGNORECASE,
)

_SITE_IN_CELL = re.compile(r"\bto the [A-Za-z ]+", re.IGNORECASE)

_INDICATION_IN_CELL = re.compile(r"\bfor [A-Za-z][A-Za-z \-]*$", re.IGNORECASE)

_DURATION_WORDS = frozenset({
    "day", "days", "week", "weeks", "month", "months",
    "hour", "hours", "minute", "minutes", "dose", "doses", "dosing",
    "time", "times",
})

_CALENDAR_NUMBER = re.compile(
    r"\b(?:a|an|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|\d+)\b",
    re.IGNORECASE,
)

_FILLER_IN_CELL = re.compile(
    r"\b(?:to be used|to be taken|to be applied|as directed)\b", re.IGNORECASE)

_DURATION_PHRASE_RE = re.compile(
    r"\bfor\s+(?:a|an|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|\d+)"
    r"\s+(?:day|days|week|weeks|month|months|hour|hours|minute|minutes|dose|doses|dosing|time|times)\b",
    re.IGNORECASE,
)

_WORD_TO_DIGIT: dict[str, str] = {
    "a": "1", "an": "1", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
    "ten": "10", "eleven": "11", "twelve": "12",
}


def _canon_duration_phrase(phrase: str) -> str:
    """Normalize `for two weeks` and `for 2 week(s)` to one canonical token."""
    tokens = [tok.lower() for tok in re.findall(r"[A-Za-z0-9]+", phrase)]
    if len(tokens) < 3 or tokens[0] != "for":
        return " ".join(tokens)
    qty = _WORD_TO_DIGIT.get(tokens[1], tokens[1])
    unit = tokens[2].rstrip("s")
    return f"for {qty} {unit}"


def _med_name_pattern(name: str) -> re.Pattern[str] | None:
    """Boundary-aware regex for a medication name, tolerating hyphen vs. space."""
    parts = [re.escape(part) for part in re.split(r"[\s\-]+", name.strip()) if part]
    if not parts:
        return None
    joined = r"[\s\-]+".join(parts)
    return re.compile(rf"(?<![A-Za-z0-9]){joined}(?![A-Za-z0-9])", re.IGNORECASE)


def _medication_clause_windows(name: str, all_names: list[str], source: str) -> str:
    """Slice `source` spans owned by `name`, bounded at the next distinct medication."""
    norm_name = _normalise(name)
    pat = _med_name_pattern(norm_name)
    if pat is None or len(norm_name) < 3 or not source:
        return ""
    hyphen_fold = re.sub(r"[\s\-]+", " ", norm_name)
    other_starts: list[int] = []
    for candidate in dict.fromkeys(_normalise(item) for item in all_names if item):
        if len(candidate) < 3 or candidate == norm_name:
            continue
        cand_fold = re.sub(r"[\s\-]+", " ", candidate)
        if cand_fold in hyphen_fold or hyphen_fold in cand_fold:
            continue
        other_pat = _med_name_pattern(candidate)
        if other_pat is None:
            continue
        other_starts.extend(m.start() for m in other_pat.finditer(source))
    other_starts.sort()

    windows: list[str] = []
    for match in pat.finditer(source):
        end = len(source)
        for boundary in other_starts:
            if boundary >= match.end():
                end = boundary
                break
        windows.append(source[match.start():end])
    return "\n".join(windows)


def _verify_row_durations(
    medication: str, frequency: str, clause_text: str
) -> tuple[str, list[str]]:
    """Strip explicit durations not supported within this medication's own note clause."""
    if not frequency or not clause_text:
        return frequency, []
    matches = list(_DURATION_PHRASE_RE.finditer(frequency))
    if not matches:
        return frequency, []
    supported = {
        _canon_duration_phrase(m.group(0))
        for m in _DURATION_PHRASE_RE.finditer(clause_text)
    }
    flags: list[str] = []
    out: list[str] = []
    cursor = 0
    for match in matches:
        if _canon_duration_phrase(match.group(0)) in supported:
            continue
        out.append(frequency[cursor:match.start()])
        cursor = match.end()
        flags.append(f"med_duration_unsupported:{medication}:{match.group(0).strip()}")
    if not flags:
        return frequency, []
    out.append(frequency[cursor:])
    cleaned = "".join(out)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\s{1,16}([,;])", r"\1", cleaned)
    cleaned = cleaned.strip(" ,;")
    return cleaned, flags


def _is_duration_phrase(phrase: str) -> bool:
    """Whether a trailing `for …` names how LONG rather than what FOR."""
    tokens = {token.lower() for token in re.findall(r"[A-Za-z]+", phrase)}
    if tokens & _DURATION_WORDS:
        return True
    return bool(_CALENDAR_NUMBER.search(phrase))


def _split_regimen_detail(frequency: str) -> tuple[str, list[str]]:
    """`frequency` with any non-schedule detail taken out of it, and that detail."""
    if not frequency:
        return "", []
    moved: list[str] = []
    rest = frequency
    for pattern in (_ROUTE_IN_CELL, _SITE_IN_CELL, _INDICATION_IN_CELL):
        while True:
            match = pattern.search(rest)
            if match is None:
                break
            phrase = match.group(0).strip()
            if pattern is _INDICATION_IN_CELL and _is_duration_phrase(phrase):
                break
            moved.append(phrase)
            rest = f"{rest[:match.start()]} {rest[match.end():]}"
    if not moved:
        return frequency, []
    rest = _FILLER_IN_CELL.sub(" ", rest)
    rest = re.sub(r"[ \t]{2,}", " ", rest)
    rest = re.sub(r"\s{1,16}([,;])", r"\1", rest)
    rest = rest.strip(" ,;")
    return rest, [part for part in moved if part]


def _supported_in(text: str, source: str) -> bool:
    """Whether the note states this fragment, compared the way `parse_medications` does."""
    needle = _normalise(text)
    return bool(needle) and needle in source


def _regimen_route(stated: str, moved: list[str], source: str) -> str:
    """The route column: what the model stated, plus what it put in the schedule."""
    parts: list[str] = []
    seen: set[str] = set()
    for candidate in ([stated] if stated else []) + list(moved):
        if not _supported_in(candidate, source):
            continue
        key = re.sub(r"[^a-z0-9]+", " ", candidate.lower()).strip()
        if not key or key in seen:
            continue
        seen.add(key)
        parts.append(candidate)
    return ", ".join(parts)


def _dose_supported(dosage: str, source: str) -> bool:
    """Whether a dosage is stated in the note."""
    match = _DOSE_RE.search(dosage)
    if match:
        return _normalise(match.group(0)) in source
    return dosage in source


def _passage_count(recorded: list[RecordedToolCall]) -> int:
    """How many passages this turn's tool calls actually returned."""
    return sum(
        len((call.get("response") or {}).get("passages") or [])
        for call in recorded
        if isinstance(call.get("response"), dict)
    )


def _retrieved_records(recorded: list[RecordedToolCall]) -> list[Any]:
    """Everything the turn retrieved that a reader can read on the page."""
    records: list[Any] = []
    for call in recorded or []:
        response = (call or {}).get("response")
        if not isinstance(response, dict):
            continue
        records.extend(
            passage for passage in response.get("passages") or []
            if isinstance(passage, dict)
        )
        records.extend(
            article for article in response.get("articles") or []
            if isinstance(article, dict)
        )
    return records


def _passage_supports(passage: dict, row: dict[str, str]) -> bool:
    """Whether this passage states the drug a row names, and the dose it states for it."""
    body = _normalise(str(passage.get("text") or ""))
    name = _normalise(str(row.get("medication") or ""))
    if not name or name not in body:
        return False
    dosage = _normalise(str(row.get("dosage") or ""))
    return not dosage or _dose_supported(dosage, body)


def _passage_names(passage: dict, row: dict[str, str]) -> bool:
    """Whether this passage names the drug at all, whatever it says about the dose."""
    body = _normalise(str(passage.get("text") or ""))
    name = _normalise(str(row.get("medication") or ""))
    return bool(name) and name in body


def _medication_passage_positions(recorded: list[RecordedToolCall],
                                  evidence_state: Any,
                                  verified: list[dict[str, str]]) -> tuple[int, ...]:
    """The record positions of the passages the narrative reports on, in payload order."""
    positions: list[int] = []
    if evidence_state is not None:
        located: list[tuple[int, dict]] = []
        for call in recorded or []:
            response = call.get("response")
            if not isinstance(response, dict):
                continue
            for passage in response.get("passages") or []:
                if not isinstance(passage, dict):
                    continue
                passage_id = str(passage.get("id") or "").strip()
                if not passage_id:
                    continue
                position = evidence_state.position_of_note_passage(passage_id)
                if position is not None:
                    located.append((position, passage))
        if located:
            rows = [row for row in verified or [] if isinstance(row, dict)]
            complete = (
                [(position, passage) for position, passage in located
                 if all(_passage_supports(passage, row) for row in rows)]
                if rows else []
            )
            partial = (
                [position for position, passage in located
                 if any(_passage_names(passage, row) for row in rows)]
                if rows and not complete else []
            )
            if complete:
                positions = [complete[0][0]]
            elif partial:
                positions = list(dict.fromkeys(partial))
            else:
                positions = list(dict.fromkeys(position for position, _ in located))
    return tuple(positions)


def medication_narrative(verified: list[dict[str, str]], returned_passages: int,
                         *, cite: int | None = None) -> str:
    """Deprecated forward: the narrative is written in `postprocess.answer`."""
    return answer_text.medication_narrative(verified, returned_passages, cite=cite)


_NO_READMISSION = OUTPATIENT_ENCOUNTER_NOTICE


def _context_block(admission_context: str, hadm_id: int | None = None) -> str:
    """The pre-flight manifest, as the text that qualifies a prompt."""
    parts = [(admission_context or "").strip()]
    if encounter.current_is_outpatient() is True:
        parts.append("<encounter_notice>\n"
                     f"{prompts.OUTPATIENT_ENCOUNTER_NOTICE}\n"
                     "</encounter_notice>")
    text = "\n\n".join(part for part in parts if part)
    return f"\n\n{text}" if text else ""


def _raw_prediction(recorded: list[RecordedToolCall] | None) -> dict[str, Any] | None:
    """The raw `predict_readmission` payload from this turn's calls, or None."""
    for call in recorded or []:
        if call.get("name") != "predict_readmission":
            continue
        response = call.get("response")
        if isinstance(response, dict) and not response.get("error"):
            return response
    return None


def _build_ehr_risk_section(
    recorded: list[RecordedToolCall],
    comparators: list[dict[str, Any]] | None,
    admission_context: str,
    *,
    fallback_literature_prose: str = "",
) -> str:
    """Deterministically build `/ehr`'s `**Readmission risk & trajectory.**` paragraph."""
    raw = _raw_prediction(recorded)
    if raw is None:
        return ""
    administrative = admission_block.administrative_values(admission_context)
    projected = _presented_prediction("predict_readmission", raw, administrative)
    prob = raw.get("probability")
    thresh = raw.get("threshold")
    return answer_text.render_readmission_section(
        projected,
        comparators,
        raw_probability=float(prob) if isinstance(prob, (int, float)) and not isinstance(prob, bool) else None,
        raw_threshold=float(thresh) if isinstance(thresh, (int, float)) and not isinstance(thresh, bool) else None,
        fallback_literature_prose=fallback_literature_prose,
        raw_factors=raw.get("top_factors") if isinstance(raw.get("top_factors"), list) else None,
    )


def _with_response_text(response: Any, new_text: str) -> Any:
    """Return `response` with updated text while preserving metadata and usage."""
    if isinstance(response, AIMessage):
        return response.model_copy(update={"content": new_text})
    return response


def _patient_estimate(recorded: list[RecordedToolCall] | None) -> float | None:
    """The probability `predict_readmission` returned for this admission, or None."""
    for call in recorded or []:
        if call.get("name") != "predict_readmission":
            continue
        response = call.get("response") or {}
        value = response.get("probability") if isinstance(response, dict) else None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            continue
        return float(value)
    return None


def _day_text(day: object) -> str:
    """A hospital day written whole: `0.0` is day 0, never "day 0.0"."""
    if isinstance(day, bool) or not isinstance(day, (int, float)):
        return str(day)
    return f"{float(day):g}"


def lab_flag_annotation(recorded: list[RecordedToolCall]) -> str:
    """Per analyte: how many readings are flagged, and the flag on the baseline."""
    lines: list[str] = []
    for call in recorded or []:
        response = call.get("response")
        if not isinstance(response, dict):
            continue
        for trend in response.get("trends") or []:
            if not isinstance(trend, dict):
                continue
            series = [point for point in trend.get("series") or []
                      if isinstance(point, dict)]
            if not series:
                continue
            label = str(trend.get("label") or trend.get("key") or "value").strip()
            unit = str(trend.get("unit") or "").strip()
            flags = [str(point.get("flag") or "normal").strip().lower()
                     for point in series]
            abnormal = [flag for flag in flags if flag != "normal"]
            baseline = series[0]
            lines.append(
                f"- {label}{f' ({unit})' if unit else ''}: {len(abnormal)} of "
                f"{len(series)} readings flagged abnormal; baseline "
                f"day {_day_text(baseline.get('day'))} flag={flags[0]}."
            )
    if not lines:
        return ""
    if _panel_has_abnormal(recorded) and not _panel_has_critical(recorded):
        lines.append("- No reading in this panel carries a critical flag.")
    elif not _panel_has_abnormal(recorded):
        shift = _notable_in_range_shift(recorded)
        if shift:
            lines.append(shift)
    return ("<lab_flags>\nHow many readings of each analyte the panel flags abnormal, "
            "and the flag on the baseline (first) reading:\n"
            + "\n".join(lines) + "\n</lab_flags>")


def _notable_in_range_shift(recorded: list[RecordedToolCall]) -> str:
    """One line naming the analyte that moved most, in proportion, inside its range."""
    best: tuple[float, dict[str, Any], dict[str, Any], dict[str, Any]] | None = None
    for call in recorded or []:
        response = call.get("response")
        if not isinstance(response, dict):
            continue
        for trend in response.get("trends") or []:
            if not isinstance(trend, dict):
                continue
            series = [point for point in trend.get("series") or []
                      if isinstance(point, dict)]
            if len(series) < 2:
                continue
            if any(str(point.get("flag") or "normal").strip().lower() != "normal"
                   for point in series):
                continue
            start = _value_of(series[0].get("value"))
            end = _value_of(series[-1].get("value"))
            if start is None or end is None or start == 0:
                continue
            share = abs(end - start) / abs(start)
            if share <= 0:
                continue
            if best is None or share > best[0]:
                best = (share, trend, series[0], series[-1])
    if best is None:
        return ""
    _, trend, first, last = best
    label = str(trend.get("label") or trend.get("key") or "value").strip()
    unit = str(trend.get("unit") or "").strip()
    decimals = trend.get("decimals")
    low = _value_of(trend.get("reference_low"))
    high = _value_of(trend.get("reference_high"))
    reference = ""
    if low is not None and high is not None:
        reference = (f" (reference {_formatted(low, decimals)}"
                     f"\u2013{_formatted(high, decimals)}"
                     f"{' ' + unit if unit else ''})")
    return (f"- Notable in-range shift: {label} "
            f"{_formatted(_value_of(first.get('value')), decimals)} -> "
            f"{_formatted(_value_of(last.get('value')), decimals)}"
            f"{' ' + unit if unit else ''}{reference}.")


def _value_of(value: object) -> float | None:
    """A payload number as a float, or None when it is absent or not a number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _formatted(value: float | None, decimals: object) -> str:
    """A value at the payload's own number of decimal places."""
    if value is None:
        return "?"
    if isinstance(decimals, int) and not isinstance(decimals, bool):
        return f"{value:.{decimals}f}"
    return f"{value:g}"


def _panel_flags(recorded: list[RecordedToolCall]) -> list[str]:
    """Every timepoint flag the panel carries, lower-cased, in payload order."""
    flags: list[str] = []
    for call in recorded or []:
        response = call.get("response")
        if not isinstance(response, dict):
            continue
        for trend in response.get("trends") or []:
            if not isinstance(trend, dict):
                continue
            for point in trend.get("series") or []:
                if isinstance(point, dict):
                    flags.append(str(point.get("flag") or "normal").strip().lower())
    return flags


def _panel_has_abnormal(recorded: list[RecordedToolCall]) -> bool:
    """Whether any timepoint in the panel sits outside its reference interval."""
    return any(flag != "normal" for flag in _panel_flags(recorded))


def _panel_has_critical(recorded: list[RecordedToolCall]) -> bool:
    """Whether any timepoint in the panel carries a critical flag."""
    return any(flag.startswith("critical") for flag in _panel_flags(recorded))


def _formatter_input(tool_messages: list[Any], outpatient: bool,
                     question: str | None = None,
                     comparators: list[dict] | None = None,
                     context_block: str = "",
                     session_block: str = "",
                     patient_estimate: float | None = None,
                     fallback_literature: list[dict] | None = None,
                     lab_flags: str = "") -> str:
    """What the formatting turn reads: the question, the tool results, the caveat."""
    text = "\n\n".join(str(m.content) for m in tool_messages)
    if outpatient:
        text = f"{text}\n\n{_NO_READMISSION}"
    block = comparator_block(comparators, patient_estimate=patient_estimate)
    if block:
        text = f"{text}\n\n{block}"
    else:
        fallback = fallback_literature_block(fallback_literature)
        if fallback:
            text = f"{text}\n\n{fallback}"
    if (session_block or "").strip():
        text = f"{text}\n\n{session_block.strip()}"
    if (lab_flags or "").strip():
        text = f"{text}\n\n{lab_flags.strip()}"
    if (context_block or "").strip():
        text = f"{text}{context_block}"
    asked = routing.strip_admission_suffix((question or "").strip())
    return f"Question asked: {asked}\n\n{text}" if asked else text


def comparator_block(comparators: list[dict] | None,
                     *, patient_estimate: float | None = None) -> str:
    """The verified cohorts as the formatting turn reads them, or ""."""
    rows = [row for row in comparators or [] if isinstance(row, dict)]
    if not rows:
        return ""
    lines = [
        "<verified_comparators>",
        "Published 30-day readmission cohorts for this admission's condition. Retrieval "
        "found these candidates and each row was checked against the abstract it was read "
        "from. Cite a row with its PMID, written ^[PMID: <pmid>], immediately after the "
        "sentence that draws on it. These are POPULATION benchmarks, not predictions "
        "about this patient.",
    ]
    for row in rows:
        pmid = str(row.get("pmid") or "").strip()
        if not pmid:
            continue
        journal = str(row.get("journal") or "").strip()
        year = str(row.get("year") or "").strip()
        source = " · ".join(part for part in (journal, year) if part) or "record"
        rate = str(row.get("reported_rate") or "").strip()
        kind = str(row.get("rate_kind") or "").strip()
        cohort = str(row.get("cohort_summary") or "").strip()
        tier = str(row.get("evidence_tier") or "").strip()
        shape = {
            "comparison": "two arms, published as two figures — quote both",
            "range": "a range, quote it as stated",
        }.get(kind, "a single figure")
        detail = f" · {tier}" if tier else ""
        lines.append(f"- PMID {pmid} · {source} · {rate} ({shape}){detail}")
        if cohort:
            lines.append(f"  cohort: {cohort}")
        relation = _rate_relation(patient_estimate, rate, kind)
        if relation:
            lines.append(f"  relation: {relation}")
    lines.append("</verified_comparators>")
    return "\n".join(lines)


def _rate_relation(patient_estimate: float | None, reported_rate: str,
                   rate_kind_value: str = "") -> str:
    """Where this patient's estimate sits against one published rate, in one clause."""
    if patient_estimate is None:
        return ""
    tokens = _NUMBER.findall(str(reported_rate or ""))
    figures = [float(value) for value in tokens]
    if not figures:
        return ""
    estimate = patient_estimate * 100.0
    shown = f"{estimate:.1f}%"
    low, high = min(figures), max(figures)
    kind = str(rate_kind_value or "")
    if kind == "comparison" and len(tokens) >= 2:
        arms = " and ".join(f"{token}%" for token in tokens[:2])
        if estimate > high:
            return f"patient estimate ({shown}) is above both published rates ({arms})"
        if estimate < low:
            return f"patient estimate ({shown}) is below both published rates ({arms})"
        return f"patient estimate ({shown}) sits between the two published rates ({arms})"
    if kind == "range" and len(figures) > 1:
        span = " ".join(str(reported_rate or "").split())
        if estimate > high:
            return f"patient estimate ({shown}) is above the published range ({span})"
        if estimate < low:
            return f"patient estimate ({shown}) is below the published range ({span})"
        return f"patient estimate ({shown}) is within the published range ({span})"
    rate = f"{low:g}%"
    if estimate > low:
        return f"patient estimate ({shown}) is higher than the published rate ({rate})"
    if estimate < low:
        return f"patient estimate ({shown}) is lower than the published rate ({rate})"
    return f"patient estimate ({shown}) equals the published rate ({rate})"


_FALLBACK_ABSTRACT_CHARS = 600


def fallback_literature_block(articles: list[dict] | None) -> str:
    """The retrieved studies, as the formatting turn reads them when no cohort verified."""
    records = [article for article in articles or [] if isinstance(article, dict)]
    if not records:
        return ""
    lines = [
        "<retrieved_readmission_literature>",
        "Peer-reviewed studies retrieved from PubMed for this admission's condition and "
        "procedure. NONE of them states a single 30-day readmission percentage for a "
        "cohort this patient belongs to, so there is NO benchmark figure to set this "
        "patient's estimate against. Summarise what they report about readmission risk, "
        "post-discharge outcomes or clinical trajectory, and cite each study you use with "
        "its PMID, written ^[PMID: <pmid>], immediately after the sentence that draws on "
        "it.",
    ]
    for article in records:
        pmid = str(article.get("pmid") or "").strip()
        if not pmid:
            continue
        journal = str(article.get("journal") or "").strip()
        year = str(article.get("pub_date") or "").strip()
        title = " ".join(str(article.get("title") or "").split())
        source = " · ".join(part for part in (journal, year) if part) or "record"
        lines.append(f"- PMID {pmid} · {source}")
        if title:
            lines.append(f"  title: {title}")
        abstract = " ".join(str(article.get("abstract") or "").split())
        if abstract:
            if len(abstract) > _FALLBACK_ABSTRACT_CHARS:
                abstract = abstract[:_FALLBACK_ABSTRACT_CHARS].rstrip() + " …"
            lines.append(f"  reports: {abstract}")
    lines.append("</retrieved_readmission_literature>")
    return "\n".join(lines)


async def _pause_before_retry(attempt: int, what: str) -> None:
    """Delegate capacity retry backoff to comparators._pause_before_retry."""
    await comparators._pause_before_retry(attempt, what)


async def _retrying(
    call: Callable[[], Any],
    *,
    what: str,
    attempts: int = comparators.RETRY_MAX_ATTEMPTS,
) -> Any:
    """Await `call()`, retrying capacity refusals with `deterministic._pause_before_retry`."""
    return await comparators._retrying(
        call, what=what, attempts=attempts, pause_fn=_pause_before_retry
    )

STREAM_FIRST_TOKEN_TIMEOUT_S = 25.0
MEDS_AINVOKE_TIMEOUT_S = 12.0
STREAM_CHUNK_TIMEOUT_S = 30.0
FALLBACK_AINVOKE_TIMEOUT_S = 35.0


async def _formatting_turn(
    llm: Any,
    prompt: list[Any],
    *,
    config: dict | None,
    announce: Callable[[str], None] | None = None,
    on_thought: Callable[[str], None] | None = None,
    invoke_timeout_s: float | None = None,
) -> Any:
    """Run one formatting model turn, streaming deltas when `announce` is provided."""
    if announce is None:
        if invoke_timeout_s is None:
            return await _retrying(
                lambda: llm.ainvoke(prompt, config=config), what="the formatting turn"
            )
        try:
            return await _retrying(
                lambda: asyncio.wait_for(
                    llm.ainvoke(prompt, config=config), timeout=invoke_timeout_s
                ),
                what="the formatting turn",
            )
        except (TimeoutError, asyncio.TimeoutError) as exc:
            logger.warning(
                "formatting ainvoke exceeded %.1fs (%s); retrying once with bounded fallback",
                invoke_timeout_s,
                exc,
            )
            return await _retrying(
                lambda: asyncio.wait_for(
                    llm.ainvoke(prompt, config=config),
                    timeout=FALLBACK_AINVOKE_TIMEOUT_S,
                ),
                what="the formatting turn",
                attempts=2,
            )

    attempt = 1
    while True:
        turn: Any = None
        seen_text = False
        seen_thought = False
        headlines = model_turn.ThoughtHeadlineExtractor()
        try:
            stream = llm.astream(prompt, config=config).__aiter__()
            try:
                while True:
                    try:
                        timeout = (
                            STREAM_FIRST_TOKEN_TIMEOUT_S
                            if not (seen_text or seen_thought)
                            else STREAM_CHUNK_TIMEOUT_S
                        )
                        chunk = await asyncio.wait_for(stream.__anext__(), timeout=timeout)
                    except StopAsyncIteration:
                        break
                    turn = chunk if turn is None else turn + chunk
                    piece = text_of(chunk.content)
                    if piece:
                        seen_text = True
                        announce(piece)
                    else:
                        thought = model_turn.deliberation_text(chunk)
                        if thought:
                            seen_thought = True
                            if on_thought is not None and not seen_text:
                                for title in headlines.feed(thought):
                                    on_thought(title)
            finally:
                aclose = getattr(stream, "aclose", None)
                if callable(aclose):
                    try:
                        await aclose()
                    except Exception:  # noqa: BLE001 — ignore stream close errors
                        pass
            break
        except Exception as exc:
            if seen_text:
                raise
            if attempt < RETRY_MAX_ATTEMPTS and _rate_limited(exc):
                await _pause_before_retry(attempt, "the formatting turn")
                attempt += 1
                continue
            if (
                isinstance(exc, (TimeoutError, asyncio.TimeoutError))
                or gateway.classify_error(exc) == gateway.TRANSPORT
            ) and callable(getattr(llm, "ainvoke", None)):
                logger.warning(
                    "formatting stream stalled or hit transport error before visible text (%s); "
                    "falling back once to bounded ainvoke",
                    exc,
                )
                reply = await _retrying(
                    lambda: asyncio.wait_for(
                        llm.ainvoke(prompt, config=config),
                        timeout=FALLBACK_AINVOKE_TIMEOUT_S,
                    ),
                    what="the formatting turn",
                    attempts=2,
                )
                piece = text_of(getattr(reply, "content", None))
                if piece:
                    announce(piece)
                return reply
            raise
    if turn is None:
        raise RuntimeError("the formatting model returned no chunks")
    return turn


_DEFAULT_EXTRACTION_FACTORY = model_gateway.build_extraction_llm

extraction_llm_factory: Callable[[str], Any] = _DEFAULT_EXTRACTION_FACTORY


def _ehr_helper_llm(model: str) -> Any:
    """The client the two `/ehr` PubMed helper calls run on."""
    if extraction_llm_factory is not _DEFAULT_EXTRACTION_FACTORY:
        return extraction_llm_factory(model)
    if model == mcp_config.GEMINI_MODEL:
        return model_gateway.build_extraction_llm(
            mcp_config.FAST_COMMAND_MODEL,
            call_profile=model_gateway.CALL_PROFILE_ZERO,
        )
    return model_gateway.build_extraction_llm(
        model, call_profile=model_gateway.CALL_PROFILE_LOW)


def _pass_rows(passes: list["ComparatorPass"]) -> list[dict]:
    """The passes as the turn state carries them, and the shape a log reader depends on."""
    return [
        {"query": entry.query, "wide": entry.wide, "candidates": entry.candidates,
         "aligned": entry.aligned, "verified": entry.verified,
         "excluded": entry.excluded, "outcome": entry.outcome,
         "pool_size": entry.pool_size}
        for entry in passes or []
    ]


def _fallback_literature(rows: list[dict] | None,
                         pool: list[dict] | None) -> list[dict]:
    """The records a zero-row turn still publishes, or none."""
    if rows:
        return []
    return [article for article in (pool or [])
            if isinstance(article, dict)][:MAX_FALLBACK_LITERATURE]


async def _readmission_comparators(
    toolbox: Any, model: str, recorded: list[RecordedToolCall], on_event,
    *, extraction_llm: Any = None, evidence_state: Any = None,
    admission_context: str = "", callbacks: list[Any] | None = None,
) -> tuple[list[dict], dict | None, list[RecordedToolCall], list[dict], str,
           list[dict]]:
    """The published cohorts this admission's estimate is compared against."""
    sections = note_sections(recorded)
    if not sections:
        return [], None, [], [], routing.OUTCOME_EXTRACTION_DEGRADED, []

    patient_age, patient_sex = patient_demographics(admission_context, sections)

    llm = extraction_llm if extraction_llm is not None else _ehr_helper_llm(model)
    if llm is None:
        return ([], {"source": "unavailable",
                     "reason": "no extraction client is configured here"}, [], [],
                routing.OUTCOME_EXTRACTION_DEGRADED, [])
    derived = await derive_target(
        llm, sections, config={"callbacks": list(callbacks)} if callbacks else None,
        patient_age=patient_age, patient_sex=patient_sex,
    )
    target = derived.target
    if target is None:
        logger.warning(
            "comparators: no clinical target (%s: %s)", derived.source, derived.reason,
        )
        return ([], {"source": derived.source, "reason": derived.reason}, [], [],
                routing.OUTCOME_EXTRACTION_DEGRADED, [])

    calls_made: list[RecordedToolCall] = []
    counter = {"calls": 0}

    async def search(terms, wide: bool) -> dict:
        ordered: list[str] = []
        for term in [terms] if isinstance(terms, str) else list(terms or []):
            cleaned = " ".join(str(term or "").split())
            if cleaned and cleaned.lower() not in {entry.lower() for entry in ordered}:
                ordered.append(cleaned)
        if not ordered:
            return {}
        counter["calls"] += 1
        args: dict[str, Any] = {
            "query": ordered[0],
            "max_results": 10,
            "scope": "readmission",
        }
        if len(ordered) > 1:
            args["synonyms"] = ordered[1:]
        call = {
            "name": "search_literature",
            "args": args,
            "id": f"summarize-literature-{counter['calls']}",
        }
        _, recorded_calls = await _execute_tool_calls(
            toolbox, [call], on_event, project=_presented_for_model, traced=True,
            evidence_state=evidence_state,
        )
        calls_made.extend(recorded_calls)
        response = recorded_calls[-1].get("response") if recorded_calls else {}
        return response if isinstance(response, dict) else {}

    result = await extract_comparators(
        llm, target, search=search,
        config={"callbacks": list(callbacks)} if callbacks else None,
    )
    payload = {
        "condition": target.condition,
        "procedure": target.procedure,
        "anchors": list(target.anchors),
        "patient_age": target.patient_age,
        "patient_sex": target.patient_sex,
        "source": derived.source,
    }
    passes = _pass_rows(result.passes)
    fallback_literature = _fallback_literature(result.rows, result.pool)
    if fallback_literature:
        announced = [str(article.get("pmid") or "").strip()
                     for article in fallback_literature
                     if str(article.get("pmid") or "").strip()]
        for call in calls_made:
            if call.get("name") not in routing.LITERATURE_TOOLS:
                continue
            response = call.get("response")
            if isinstance(response, dict):
                call["response"] = {**response, "fallback_pmids": announced}
    if fallback_literature:
        logger.info(
            "comparators: no verified row; %d retrieved record(s) published for the "
            "narrative to cite: %s",
            len(fallback_literature),
            ", ".join(str(article.get("pmid") or "") for article in fallback_literature),
        )
    outcome = benchmark_outcome(result.passes)
    for entry in result.passes:
        logger.info(
            "comparators: query=%r wide=%s candidates=%d pool_size=%d "
            "sent_to_extractor=%d aligned=%d verified=%d "
            "excluded=%d outcome=%s",
            entry.query, entry.wide, entry.candidates, entry.pool_size,
            entry.aligned, entry.aligned,
            entry.verified, entry.excluded, entry.outcome,
        )
    logger.info(
        "comparators: condition=%r procedure=%r patient=%s/%s rows=%d outcome=%s",
        target.condition, target.procedure, target.patient_age or "?",
        target.patient_sex or "?", len(result.rows), outcome,
    )
    for rejection in result.rejected:
        logger.info("comparators: refused %s — %s",
                    rejection.get("pmid") or "(no pmid)",
                    rejection.get("reason") or "")
    return result.rows, payload, calls_made, passes, outcome, fallback_literature


_FORMATTING_PROFILE = model_gateway.FORMATTING_PROFILES


def _formatting_client(command: Command, model: str) -> Any:
    """The client this command's formatting turn runs on."""
    if str(command.wire) in ("meds", "summarize", "labs") and model == mcp_config.GEMINI_MODEL:
        return model_gateway.build_llm(
            mcp_config.FAST_COMMAND_MODEL,
            call_profile=model_gateway.CALL_PROFILE_ZERO,
        )
    profile = _FORMATTING_PROFILE.get(str(command.wire))
    if profile is None:
        return model_gateway.build_llm(model)
    return model_gateway.build_llm(model, call_profile=profile)


async def run_command(
    toolbox,
    command: Command,
    hadm_id: int | None,
    *,
    topic: str | None = None,
    question: str,
    model: str,
    on_event: Callable[[dict[str, Any]], None] | None = None,
    callbacks: list[Any] | None = None,
    replayed_calls: list[RecordedToolCall] | None = None,
    prose_stream: bool = False,
    trace_metadata: dict | None = None,
    extraction_llm: Any = None,
    admission_context: str = "",
    context_task: Any = None,
    evidence_state: Any = None,
) -> dict[str, Any]:
    """Run one command to completion and return a state the pipeline understands."""

    arguments = tool_arguments(command, hadm_id, topic)
    _emit(on_event, stages.planning_event(command.wire))

    def project(name: str, payload: Any) -> Any:
        """What the MODEL reads for one command call: the same projection as free text."""
        return _presented_for_model(name, payload, admission_block.administrative_values(admission_context))

    calls = [{"name": command.tool, "args": arguments, "id": f"{command.wire}-1"}]
    supplementary = supplementary_arguments(command, hadm_id, topic)
    calls += [
        {"name": name, "args": extra, "id": f"{command.wire}-{index}"}
        for index, (name, extra) in enumerate(supplementary, start=2)
    ]
    if evidence_state is None and hadm_id is not None:
        evidence_state = session_evidence.SessionEvidenceState.hydrate_from_calls(
            hadm_id, [_presented_call(call) for call in (replayed_calls or [])]
        )
    prior_session_block = ""
    if evidence_state is not None and (
        evidence_state.position_count()
        or evidence_state.checked_sections
        or evidence_state.prediction
        or evidence_state.literature
    ):
        prior_session_block = evidence_state.render_for_prompt()
    replay_positions = evidence_state.position_count() if evidence_state is not None else 0

    if command.wire == "summarize":
        predict_calls = [c for c in calls if c["name"] == "predict_readmission"]
        primary_calls = [c for c in calls if c["name"] != "predict_readmission"]
    else:
        predict_calls = []
        primary_calls = calls

    tools_coro = _execute_tool_calls(
        toolbox, primary_calls, on_event, project=project,
        traced=True,
        order=None,
        cite_offset=(evidence_state.position_count() if evidence_state is not None
                     else 0),
        evidence_state=evidence_state,
    )
    prose_started = False
    reviewing_started = False

    def _predict_event_sink(event: dict[str, Any]) -> None:
        if not prose_started and not reviewing_started:
            _emit(on_event, event)

    predict_task = (
        asyncio.create_task(_execute_tool_calls(
            toolbox, predict_calls, _predict_event_sink, project=project,
            traced=True, order=None, cite_offset=0, evidence_state=None,
        ))
        if predict_calls
        else None
    )

    try:
        if context_task is not None:
            (tool_messages, recorded), (hydrated_context, enc_type) = await asyncio.gather(
                tools_coro, context_task
            )
            encounter.set_current(enc_type)
            if hydrated_context:
                admission_context = hydrated_context
        else:
            tool_messages, recorded = await tools_coro

        primary_msg_count = len(tool_messages)
        primary_rec_count = len(recorded)

        async def _merge_predict() -> None:
            nonlocal tool_messages, recorded
            if predict_task is None:
                return
            pred_msgs, pred_rec = await predict_task
            tool_messages = [
                *tool_messages[:primary_msg_count],
                *pred_msgs,
                *tool_messages[primary_msg_count:],
            ]
            recorded = [
                *recorded[:primary_rec_count],
                *pred_rec,
                *recorded[primary_rec_count:],
            ]
            if evidence_state is not None:
                admin_vals = admission_block.administrative_values(admission_context)
                for call in pred_rec:
                    if isinstance(call.get("response"), dict):
                        evidence_state.ingest_tool_output(
                            str(call.get("name") or ""),
                            dict(call.get("args") or {}),
                            _presented_for_model(
                                str(call.get("name") or ""),
                                call["response"],
                                admin_vals,
                            ),
                        )

        outpatient = (
            not encounter.states_inpatient_fields()
            and any(spec.tool == "predict_readmission" for spec in command.supplementary)
        )

        if command.wire == "summarize" and hadm_id is not None and not _passage_count(recorded):
            fallback = [{
                "name": "rag_search",
                "args": {"hadm_id": hadm_id, "query": EHR_RECORD_QUERY},
                "id": f"{command.wire}-record",
            }]
            extra_messages, extra_recorded = await _execute_tool_calls(
                toolbox, fallback, on_event, project=project, traced=True,
                order=None,
                cite_offset=(evidence_state.position_count()
                             if evidence_state is not None else _passage_count(recorded)),
                evidence_state=evidence_state,
            )
            tool_messages += extra_messages
            recorded += extra_recorded

        outpatient_record = (
            hadm_id is not None and encounter.current_is_outpatient() is True
        )

        def _session_evidence() -> Any:
            """This turn's evidence record, or `None` when there is no admission to scope it to."""
            return evidence_state

        if command.wire == "summarize" and outpatient_record:
            await _merge_predict()
            return {
                "messages": [
                    SystemMessage(content=SYSTEM_PROMPT),
                    HumanMessage(content=question),
                    *tool_messages,
                ],
                "tool_calls": recorded,
                "replayed_tool_calls": replayed_calls or [],
                "command": command.wire,
                "deterministic_answer": answer_text.outpatient_ehr_notice(),
                "zero_llm": True,
                "manifest_answered": True,
                "hadm_id": hadm_id,
                "evidence_state": _session_evidence(),
                "replay_positions": replay_positions,
                "admission_context": admission_context,
                "is_outpatient": outpatient_record,
            }

        async def _run_comparators_bounded() -> tuple[
            list[dict], dict | None, list[RecordedToolCall], list[dict], str, list[dict]
        ]:
            try:
                return await asyncio.wait_for(
                    _readmission_comparators(
                        toolbox, model, list(recorded), None,
                        extraction_llm=extraction_llm,
                        evidence_state=evidence_state,
                        admission_context=admission_context,
                        callbacks=callbacks,
                    ),
                    timeout=COMPARATOR_BUDGET_S,
                )
            except asyncio.TimeoutError:
                logger.warning(
                    "comparator step exceeded its %.0fs budget; serving chart-only /ehr",
                    COMPARATOR_BUDGET_S,
                )
                return [], None, [], [], routing.OUTCOME_EXTRACTION_DEGRADED, []

        command_extras: dict[str, Any] = {}
        context_block = (
            _context_block(admission_context, hadm_id)
            if command.wire == "summarize" and not outpatient_record
            else ""
        )
        llm = _formatting_client(command, model)  # no bind_tools: cannot call anything
        config = {"callbacks": list(callbacks)} if callbacks else {}
        if trace_metadata:
            config["metadata"] = dict(trace_metadata)
        streams = bool(prose_stream and command.streams_prose and on_event is not None)

        def _announce(piece: str) -> None:
            nonlocal prose_started
            prose_started = True
            _emit(on_event, stages.answer_delta_event(piece))

        def _announce_thought(title: str) -> None:
            if not prose_started:
                _emit(on_event, stages.reviewing_event(label=title))

        sections = _medication_sections(recorded)

        if command.wire == "summarize" and not outpatient_record and command.prose:
            command_extras["has_discharge_section"] = _has_discharge_section(recorded)
            reviewing_started = True
            _emit(on_event, stages.reviewing_event(
                cite_labels=cite_labels_from(evidence_state, recorded),
            ))
            instruction = prompts.ehr_formatting_for(
                comparators=False,
                literature=False,
                has_discharge_section=command_extras["has_discharge_section"],
            )
            format_messages = [
                SystemMessage(content=f"{FORMATTER_PREAMBLE}\n\n{instruction}"),
                HumanMessage(content=_formatter_input(
                    tool_messages, outpatient, question,
                    None,
                    context_block=context_block,
                    session_block=prior_session_block,
                    patient_estimate=_patient_estimate(recorded),
                    fallback_literature=None,
                    lab_flags="",
                )),
            ]
            format_task = asyncio.create_task(_formatting_turn(
                llm,
                format_messages,
                config=config,
                announce=_announce if streams and command.prose_is_model_output else None,
                on_thought=_announce_thought if streams and command.prose_is_model_output and on_event is not None else None,
            ))
            comp_task = asyncio.create_task(_run_comparators_bounded())
            try:
                response = await format_task
                (comparators, target_payload, literature_recorded, passes, outcome,
                 fallback_literature) = await comp_task
                await _merge_predict()
            finally:
                for pending in (format_task, comp_task):
                    if not pending.done():
                        pending.cancel()

            recorded += literature_recorded
            command_extras["comparators"] = comparators
            command_extras["clinical_target"] = target_payload
            command_extras["comparator_passes"] = passes
            command_extras["fallback_literature"] = fallback_literature
            command_extras["comparator_outcome"] = outcome
        else:
            await _merge_predict()
            _emit(on_event, stages.reviewing_event(
                cite_labels=cite_labels_from(evidence_state, recorded),
            ))

            if not command.prose:
                return {
                    "messages": [
                        SystemMessage(content=SYSTEM_PROMPT),
                        HumanMessage(content=question),
                        *tool_messages,
                    ],
                    "tool_calls": recorded,
                    "replayed_tool_calls": replayed_calls or [],
                    "command": command.wire,
                    "deterministic_answer": "",
                    "answer_in_surface": True,
                    **{"hadm_id": hadm_id, "evidence_state": _session_evidence(),
                       "replay_positions": replay_positions,
                       "admission_context": admission_context,
                       "is_outpatient": outpatient_record},
                    **command_extras,
                }

            instruction = formatting_for(command.wire)
            if command.wire == "meds":
                instruction = meds_formatting_for(sections)
            format_session_block = (
                "" if command.wire in ("meds", "labs") else prior_session_block
            )
            format_messages = [
                SystemMessage(content=f"{FORMATTER_PREAMBLE}\n\n{instruction}"),
                HumanMessage(content=_formatter_input(
                    tool_messages, outpatient, question,
                    command_extras.get("comparators"),
                    context_block=context_block,
                    session_block=(format_session_block
                                   if command.wire != "literature" else ""),
                    patient_estimate=_patient_estimate(recorded),
                    fallback_literature=command_extras.get("fallback_literature"),
                    lab_flags=(lab_flag_annotation(recorded)
                               if command.wire == "labs" else ""),
                )),
            ]
            response = await _formatting_turn(
                llm,
                format_messages,
                config=config,
                announce=_announce if streams and command.prose_is_model_output else None,
                on_thought=_announce_thought if streams and command.prose_is_model_output and on_event is not None else None,
                invoke_timeout_s=(
                    MEDS_AINVOKE_TIMEOUT_S if command.wire == "meds" else None
                ),
            )
    finally:
        if predict_task is not None and not predict_task.done():
            predict_task.cancel()
    text = (
        text_of(response.content)
        if hasattr(response, "content")
        else (response.text if isinstance(getattr(response, "text", None), str) else str(response))
    )

    if command.wire == "labs":
        text = citations.strip_markers(text)

    if command.wire == "summarize" and not command_extras.get("has_discharge_section"):
        text = answer_text.fold_unsupported_plan_heading(text)

    if command.wire == "summarize" and str(text).strip():
        had_readmission_section = bool(answer_text.extract_readmission_body(text))
        fallback_body = (
            answer_text.extract_readmission_body(text)
            or _deterministic_fallback_literature_prose(command_extras.get("fallback_literature"))
            if command_extras.get("fallback_literature") and not command_extras.get("comparators")
            else ""
        )
        risk_section = _build_ehr_risk_section(
            recorded,
            command_extras.get("comparators"),
            admission_context,
            fallback_literature_prose=fallback_body,
        )
        if risk_section:
            text = answer_text.attach_readmission_section(text, risk_section)
            response = _with_response_text(response, text)
            if streams and command.prose_is_model_output and not had_readmission_section:
                _announce(f"\n\n{risk_section}")

    state: dict[str, Any] = {
        "messages": [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=question),
            *tool_messages,
            response,
        ],
        "tool_calls": recorded,
        "replayed_tool_calls": replayed_calls or [],
        "command": command.wire,
        **{
            "hadm_id": hadm_id,
            "evidence_state": _session_evidence(),
            "replay_positions": replay_positions,
            "admission_context": admission_context,
            "is_outpatient": outpatient_record,
        },
        **command_extras,
    }

    if command.prose and not str(text).strip():
        withheld = answer_text.reply_withheld(
            model_turn.finish_reason(response),
            blocked=bool(model_turn.blocked_reason(response)),
        )
        records = _retrieved_records(recorded)
        if withheld and records:
            logger.warning(
                "command.%s: the formatting reply was withheld (%s%s); serving the %d "
                "retrieved record(s) without a summary",
                command.wire,
                model_turn.finish_reason(response) or "unreported",
                "".join(f", {category}"
                        for category in model_turn.filtered_categories(response) or []),
                len(records),
            )
        state["deterministic_answer"] = answer_text.empty_turn_sentence(
            finish_reason=model_turn.finish_reason(response),
            blocked=bool(model_turn.blocked_reason(response)),
            records_retrieved=len(records),
            outpatient=outpatient_record,
        )

    if command.wire == "meds":
        source = _source_text(recorded)
        med_flags: list[str] = []
        verified, dropped = parse_medications(text, source, flags=med_flags)
        if med_flags:
            state.setdefault("guardrail_flags", []).extend(med_flags)
        returned = _passage_count(recorded)
        home_rows = [row for row in verified
                     if str(row.get("setting") or "").strip().lower() != "inpatient"]
        grid_rows = home_rows or verified
        state["command_payload"] = {
            "medications": grid_rows,
            "dropped": dropped,
            "returned_passages": returned,
            "sections": list(sections),
        }
        state["deterministic_answer"] = answer_text.medication_narrative(
            verified, returned, sections=sections,
            cite=_medication_passage_positions(recorded, evidence_state, verified))
        if streams:
            _announce(state["deterministic_answer"])

    return state


from services.agent.engine import comparators
from services.agent.engine.comparators import (  # noqa: F401
    _AMBIGUOUS_ANCHOR_WORDS,
    _COMPARATOR_HORIZON_DAYS,
    _DISPERSION_LABEL_AFTER,
    _DISPERSION_LABEL_BEFORE,
    _DISPERSION_SIGN_BEFORE,
    _MIN_ANCHOR_CHARS,
    _NUMBER,
    _OTHER_HORIZON,
    _PERCENT_IN_TEXT,
    _RATE_BEARING_SLOTS,
    _REPLY_PROBLEM,
    _STRUCTURED_CALL_PARAMS,
    _TARGET_SECTION_ORDER,
    _THIRTY_DAY,
    _VERBAL_ZERO,
    COMPARATOR_POOL_SPLIT_THRESHOLD,
    COMPARATOR_REPLY_TOKENS,
    MAX_ANCHORS,
    MAX_COMPARATORS,
    MAX_EXTRACTION_CANDIDATES,
    MAX_FALLBACK_LITERATURE,
    MIN_COMPARATORS,
    REPLY_NOT_JSON,
    REPLY_RATE_LIMITED,
    REPLY_WITHHELD,
    RETRY_BASE_SECONDS,
    RETRY_MAX_ATTEMPTS,
    RETRY_MAX_SECONDS,
    STRUCTURED_MAX_ATTEMPTS,
    CandidatePass,
    ClinicalTarget,
    ComparatorPass,
    ComparatorResult,
    TargetResult,
    _articles_of,
    _bounded,
    _bounded_call,
    _by_evidence_scale,
    _cohort_matches_patient_age,
    _comparator_relevance,
    _extract_json_object,
    _first_clause,
    _horizon_context,
    _is_dispersion_figure,
    _normalise_sex,
    _normalise_text,
    _rate_limited,
    _reads_as_condition,
    _reply_rows,
    _shares_a_percent_sign,
    _thirty_day_rate,
    _usable_anchor,
    adult_cohorts,
    benchmark_outcome,
    build_target,
    candidate_pass,
    fallback_target_from_sections,
    is_pediatric_target,
    names_pediatric_population,
    normalise_rate,
    note_sections,
    patient_demographics,
    rate_kind,
    reply_problem,
    verify_comparator,
    verify_comparators,
)


async def _structured_reply(*args: Any, **kwargs: Any) -> tuple[dict | None, str]:
    """Run one bounded structured JSON model call using `deterministic._pause_before_retry`."""
    with comparators.use_retry_pause(_pause_before_retry):
        return await comparators._structured_reply(*args, **kwargs)


async def derive_target(*args: Any, **kwargs: Any) -> TargetResult:
    """Derive a clinical target cohort description from discharge note sections."""
    with comparators.use_retry_pause(_pause_before_retry):
        return await comparators.derive_target(*args, **kwargs)


async def extract_comparators(*args: Any, **kwargs: Any) -> ComparatorResult:
    """Extract and verify 30-day readmission comparator cohorts against PubMed abstracts."""
    with comparators.use_retry_pause(_pause_before_retry):
        return await comparators.extract_comparators(*args, **kwargs)


async def _extract_pass(*args: Any, **kwargs: Any):
    """Run one bounded comparator extraction pass over candidate PubMed abstracts."""
    with comparators.use_retry_pause(_pause_before_retry):
        return await comparators._extract_pass(*args, **kwargs)
