"""The deterministic path: a command runs its tool, then formats the result."""

from __future__ import annotations

import asyncio
import logging
import re
import time
from dataclasses import dataclass, field
from functools import partial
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

COMPARATOR_BUDGET_S = gateway.EGRESS_BUDGETS.comparator_budget_s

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


def _context_block(
    admission_context: str,
    hadm_id: int | None = None,
    *,
    is_outpatient: bool | None = None,
) -> str:
    """The pre-flight manifest, as the text that qualifies a prompt."""
    parts = [(admission_context or "").strip()]
    outpatient = (
        is_outpatient if is_outpatient is not None else encounter.current_is_outpatient()
    )
    if outpatient is True:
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

STREAM_HEDGE_DELAY_S = gateway.EGRESS_BUDGETS.stream_hedge_delay_s
STREAM_FIRST_TOKEN_TIMEOUT_S = gateway.EGRESS_BUDGETS.command_first_token_timeout_s
MEDS_AINVOKE_TIMEOUT_S = gateway.EGRESS_BUDGETS.meds_ainvoke_timeout_s
STREAM_CHUNK_TIMEOUT_S = gateway.EGRESS_BUDGETS.stream_chunk_timeout_s
FALLBACK_AINVOKE_TIMEOUT_S = gateway.EGRESS_BUDGETS.fallback_ainvoke_timeout_s


@dataclass
class _FormatStreamState:
    turn: Any = None
    seen_text: bool = False
    seen_thought: bool = False
    headlines: Any = field(default_factory=model_turn.ThoughtHeadlineExtractor)


async def _invoke_formatting_turn(
    llm: Any,
    prompt: list[Any],
    *,
    config: dict | None,
    invoke_timeout_s: float | None,
) -> Any:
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
    except TimeoutError as exc:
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


async def _close_formatting_stream(stream: Any) -> None:
    aclose = getattr(stream, "aclose", None)
    if not callable(aclose):
        return
    try:
        coro: Any = aclose()
        await coro
    except Exception as exc:  # noqa: BLE001 — ignore stream close errors
        logger.debug("Ignoring formatting stream close error: %s", exc)


def _consume_formatting_chunk(
    chunk: Any,
    state: _FormatStreamState,
    *,
    announce: Callable[[str], None],
    on_thought: Callable[[str], None] | None,
) -> None:
    state.turn = chunk if state.turn is None else state.turn + chunk
    piece = text_of(chunk.content)
    if piece:
        state.seen_text = True
        announce(piece)
        return
    thought = model_turn.deliberation_text(chunk)
    if thought:
        state.seen_thought = True
        if on_thought is not None and not state.seen_text:
            for title in state.headlines.feed(thought):
                on_thought(title)


async def _read_formatting_stream(
    llm: Any,
    prompt: list[Any],
    *,
    config: dict | None,
    state: _FormatStreamState,
    announce: Callable[[str], None],
    on_thought: Callable[[str], None] | None,
    enable_hedge: bool = True,
) -> None:
    stream = None
    try:
        try:
            stream, first_chunk = await model_turn.acquire_first_chunk_hedged(
                lambda: llm.astream(prompt, config=config).__aiter__(),
                first_token_timeout_s=STREAM_FIRST_TOKEN_TIMEOUT_S,
                hedge_delay_s=STREAM_HEDGE_DELAY_S,
                heartbeat_interval_s=0.0,
                enable_hedge=enable_hedge,
            )
        except StopAsyncIteration:
            return
        _consume_formatting_chunk(
            first_chunk, state, announce=announce, on_thought=on_thought
        )
        while True:
            timeout = (
                STREAM_FIRST_TOKEN_TIMEOUT_S
                if not (state.seen_text or state.seen_thought)
                else STREAM_CHUNK_TIMEOUT_S
            )
            try:
                chunk = await asyncio.wait_for(stream.__anext__(), timeout=timeout)
            except StopAsyncIteration:
                break
            _consume_formatting_chunk(
                chunk, state, announce=announce, on_thought=on_thought
            )
    finally:
        if stream is not None:
            await _close_formatting_stream(stream)


async def _fallback_formatting_ainvoke(
    llm: Any,
    prompt: list[Any],
    *,
    config: dict | None,
    announce: Callable[[str], None],
    exc: Exception,
) -> Any:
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


async def _run_formatting_regional_failover(
    failover_factory: Callable[[], Any],
    prompt: list[Any],
    *,
    config: dict | None,
    announce: Callable[[str], None],
    on_thought: Callable[[str], None] | None,
    exc: Exception,
) -> Any:
    elapsed_primary = getattr(exc, "elapsed_seconds", None)
    logger.warning(
        "formatting stream failing over to regional backup (elapsed=%s error=%s)",
        f"{elapsed_primary:.1f}s" if isinstance(elapsed_primary, (int, float)) else "n/a",
        exc,
    )
    backup_llm = failover_factory()
    if not callable(getattr(backup_llm, "astream", None)):
        reply = await _retrying(
            lambda: asyncio.wait_for(
                backup_llm.ainvoke(prompt, config=config),
                timeout=FALLBACK_AINVOKE_TIMEOUT_S,
            ),
            what="the formatting turn",
            attempts=2,
        )
        piece = text_of(getattr(reply, "content", None))
        if piece:
            announce(piece)
        return reply

    started = time.monotonic()
    state = _FormatStreamState()
    try:
        await asyncio.wait_for(
            _read_formatting_stream(
                backup_llm,
                prompt,
                config=config,
                state=state,
                announce=announce,
                on_thought=on_thought,
                enable_hedge=False,
            ),
            timeout=FALLBACK_AINVOKE_TIMEOUT_S,
        )
    except TimeoutError as timeout_exc:
        elapsed = time.monotonic() - started
        raise model_turn.ModelTimeoutError(
            f"regional failover formatting stream timed out after {elapsed:.1f}s "
            f"(budget {FALLBACK_AINVOKE_TIMEOUT_S:.0f}s)",
            timeout_source="regional_failover_timeout",
            budget_seconds=FALLBACK_AINVOKE_TIMEOUT_S,
            elapsed_seconds=elapsed,
        ) from timeout_exc
    if state.turn is None:
        raise RuntimeError("the regional failover formatting model returned no chunks")
    return state.turn


async def _recover_formatting_stream_error(
    llm: Any,
    prompt: list[Any],
    *,
    config: dict | None,
    announce: Callable[[str], None],
    on_thought: Callable[[str], None] | None = None,
    exc: Exception,
    attempt: int,
    seen_text: bool,
    failover_factory: Callable[[], Any] | None = None,
) -> tuple[bool, Any]:
    if seen_text:
        raise exc
    kind = gateway.classify_error(exc)
    timed_out = isinstance(exc, TimeoutError)
    if failover_factory is not None and (
        timed_out or kind in (gateway.TRANSPORT, gateway.CAPACITY)
    ):
        reply = await _run_formatting_regional_failover(
            failover_factory,
            prompt,
            config=config,
            announce=announce,
            on_thought=on_thought,
            exc=exc,
        )
        return False, reply
    if attempt < RETRY_MAX_ATTEMPTS and _rate_limited(exc):
        await _pause_before_retry(attempt, "the formatting turn")
        return True, None
    if (
        timed_out or kind == gateway.TRANSPORT
    ) and callable(getattr(llm, "ainvoke", None)):
        reply = await _fallback_formatting_ainvoke(
            llm, prompt, config=config, announce=announce, exc=exc
        )
        return False, reply
    raise exc


async def _formatting_turn(
    llm: Any,
    prompt: list[Any],
    *,
    config: dict | None,
    announce: Callable[[str], None] | None = None,
    on_thought: Callable[[str], None] | None = None,
    invoke_timeout_s: float | None = None,
    failover_factory: Callable[[], Any] | None = None,
) -> Any:
    """Run one formatting model turn, streaming deltas when `announce` is provided."""
    if announce is None:
        return await _invoke_formatting_turn(
            llm, prompt, config=config, invoke_timeout_s=invoke_timeout_s
        )

    attempt = 1
    state = _FormatStreamState()
    while True:
        state = _FormatStreamState()
        try:
            await _read_formatting_stream(
                llm,
                prompt,
                config=config,
                state=state,
                announce=announce,
                on_thought=on_thought,
            )
            break
        except Exception as exc:  # noqa: BLE001 — delegates to recovery helper
            should_retry, fallback_reply = await _recover_formatting_stream_error(
                llm,
                prompt,
                config=config,
                announce=announce,
                on_thought=on_thought,
                exc=exc,
                attempt=attempt,
                seen_text=state.seen_text,
                failover_factory=failover_factory,
            )
            if should_retry:
                attempt += 1
                continue
            return fallback_reply
    if state.turn is None:
        raise RuntimeError("the formatting model returned no chunks")
    return state.turn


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


def _clean_search_terms(terms: Any) -> list[str]:
    ordered: list[str] = []
    seen: set[str] = set()
    for term in [terms] if isinstance(terms, str) else list(terms or []):
        cleaned = " ".join(str(term or "").split())
        key = cleaned.lower()
        if cleaned and key not in seen:
            seen.add(key)
            ordered.append(cleaned)
    return ordered


async def _comparator_literature_search(
    toolbox: Any,
    on_event: Any,
    evidence_state: Any,
    calls_made: list[RecordedToolCall],
    counter: dict[str, int],
    terms: Any,
    wide: bool,
) -> dict:
    del wide
    ordered = _clean_search_terms(terms)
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


def _annotate_fallback_literature(
    calls_made: list[RecordedToolCall],
    fallback_literature: list[dict],
) -> None:
    if not fallback_literature:
        return
    announced = [str(article.get("pmid") or "").strip()
                 for article in fallback_literature
                 if str(article.get("pmid") or "").strip()]
    for call in calls_made:
        if call.get("name") not in routing.LITERATURE_TOOLS:
            continue
        response = call.get("response")
        if isinstance(response, dict):
            call["response"] = {**response, "fallback_pmids": announced}
    logger.info(
        "comparators: no verified row; %d retrieved record(s) published for the "
        "narrative to cite: %s",
        len(fallback_literature),
        ", ".join(str(article.get("pmid") or "") for article in fallback_literature),
    )


def _log_comparator_summary(target: Any, result: Any, outcome: str) -> None:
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
    search_fn = partial(
        _comparator_literature_search,
        toolbox,
        on_event,
        evidence_state,
        calls_made,
        counter,
    )
    result = await extract_comparators(
        llm, target, search=search_fn,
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
    _annotate_fallback_literature(calls_made, fallback_literature)
    outcome = benchmark_outcome(result.passes)
    _log_comparator_summary(target, result, outcome)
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


@dataclass
class _CommandContext:
    toolbox: Any
    command: Command
    hadm_id: int | None
    question: str
    model: str
    on_event: Callable[[dict[str, Any]], None] | None
    callbacks: list[Any] | None
    replayed_calls: list[RecordedToolCall] | None
    prose_stream: bool
    trace_metadata: dict | None
    extraction_llm: Any
    admission_context: str
    evidence_state: Any
    replay_positions: int
    prior_session_block: str
    streams: bool
    prose_started: bool = False
    reviewing_started: bool = False
    tool_messages: list[Any] = field(default_factory=list)
    recorded: list[RecordedToolCall] = field(default_factory=list)
    command_extras: dict[str, Any] = field(default_factory=dict)
    outpatient: bool = False
    outpatient_record: bool = False
    primary_msg_count: int = 0
    primary_rec_count: int = 0

    def project(self, name: str, payload: Any) -> Any:
        """What the MODEL reads for one command call: the same projection as free text."""
        return _presented_for_model(
            name, payload, admission_block.administrative_values(self.admission_context)
        )

    def predict_event_sink(self, event: dict[str, Any]) -> None:
        if not self.prose_started and not self.reviewing_started:
            _emit(self.on_event, event)

    def announce(self, piece: str) -> None:
        self.prose_started = True
        _emit(self.on_event, stages.answer_delta_event(piece))

    def announce_thought(self, title: str) -> None:
        if not self.prose_started:
            _emit(self.on_event, stages.reviewing_event(label=title))

    def format_config(self) -> dict[str, Any]:
        config: dict[str, Any] = {"callbacks": list(self.callbacks)} if self.callbacks else {}
        if self.trace_metadata:
            config["metadata"] = dict(self.trace_metadata)
        return config

    def base_state(
        self,
        *,
        messages: list[Any],
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        state: dict[str, Any] = {
            "messages": messages,
            "tool_calls": self.recorded,
            "replayed_tool_calls": self.replayed_calls or [],
            "command": self.command.wire,
            "hadm_id": self.hadm_id,
            "evidence_state": self.evidence_state,
            "replay_positions": self.replay_positions,
            "admission_context": self.admission_context,
            "is_outpatient": self.outpatient_record,
        }
        if extra:
            state.update(extra)
        state.update(self.command_extras)
        return state


def _prepare_command_calls(
    command: Command,
    hadm_id: int | None,
    topic: str | None,
    *,
    is_outpatient: bool | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    arguments = tool_arguments(command, hadm_id, topic)
    calls = [{"name": command.tool, "args": arguments, "id": f"{command.wire}-1"}]
    supplementary = supplementary_arguments(
        command, hadm_id, topic, is_outpatient=is_outpatient
    )
    calls += [
        {"name": name, "args": extra, "id": f"{command.wire}-{index}"}
        for index, (name, extra) in enumerate(supplementary, start=2)
    ]
    if command.wire == "summarize":
        predict_calls = [c for c in calls if c["name"] == "predict_readmission"]
        primary_calls = [c for c in calls if c["name"] != "predict_readmission"]
        return primary_calls, predict_calls
    return calls, []


def _hydrate_command_evidence(
    hadm_id: int | None,
    evidence_state: Any,
    replayed_calls: list[RecordedToolCall] | None,
) -> tuple[Any, str, int]:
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
    return evidence_state, prior_session_block, replay_positions


async def _merge_predict_task(
    ctx: _CommandContext, predict_task: asyncio.Task[Any] | None
) -> None:
    if predict_task is None:
        return
    pred_msgs, pred_rec = await predict_task
    ctx.tool_messages = [
        *ctx.tool_messages[:ctx.primary_msg_count],
        *pred_msgs,
        *ctx.tool_messages[ctx.primary_msg_count:],
    ]
    ctx.recorded = [
        *ctx.recorded[:ctx.primary_rec_count],
        *pred_rec,
        *ctx.recorded[ctx.primary_rec_count:],
    ]
    if ctx.evidence_state is None:
        return
    admin_vals = admission_block.administrative_values(ctx.admission_context)
    for call in pred_rec:
        if isinstance(call.get("response"), dict):
            ctx.evidence_state.ingest_tool_output(
                str(call.get("name") or ""),
                dict(call.get("args") or {}),
                _presented_for_model(
                    str(call.get("name") or ""),
                    call["response"],
                    admin_vals,
                ),
            )


async def _maybe_run_summarize_fallback(ctx: _CommandContext) -> None:
    if ctx.command.wire != "summarize" or ctx.hadm_id is None or _passage_count(ctx.recorded):
        return
    fallback = [{
        "name": "rag_search",
        "args": {"hadm_id": ctx.hadm_id, "query": EHR_RECORD_QUERY},
        "id": f"{ctx.command.wire}-record",
    }]
    extra_messages, extra_recorded = await _execute_tool_calls(
        ctx.toolbox, fallback, ctx.on_event, project=ctx.project, traced=True,
        order=None,
        cite_offset=(ctx.evidence_state.position_count()
                     if ctx.evidence_state is not None else _passage_count(ctx.recorded)),
        evidence_state=ctx.evidence_state,
    )
    ctx.tool_messages += extra_messages
    ctx.recorded += extra_recorded


async def _run_comparators_bounded(ctx: _CommandContext) -> tuple[
    list[dict], dict | None, list[RecordedToolCall], list[dict], str, list[dict]
]:
    try:
        return await asyncio.wait_for(
            _readmission_comparators(
                ctx.toolbox, ctx.model, list(ctx.recorded), None,
                extraction_llm=ctx.extraction_llm,
                evidence_state=ctx.evidence_state,
                admission_context=ctx.admission_context,
                callbacks=ctx.callbacks,
            ),
            timeout=COMPARATOR_BUDGET_S,
        )
    except TimeoutError:
        logger.warning(
            "comparator step exceeded its %.0fs budget; serving chart-only /ehr",
            COMPARATOR_BUDGET_S,
        )
        return [], None, [], [], routing.OUTCOME_EXTRACTION_DEGRADED, []


async def _run_summarize_formatting(
    ctx: _CommandContext,
    llm: Any,
    context_block: str,
    predict_task: asyncio.Task[Any] | None,
) -> Any:
    ctx.command_extras["has_discharge_section"] = _has_discharge_section(ctx.recorded)
    ctx.reviewing_started = True
    _emit(ctx.on_event, stages.reviewing_event(
        cite_labels=cite_labels_from(ctx.evidence_state, ctx.recorded),
    ))
    instruction = prompts.ehr_formatting_for(
        comparators=False,
        literature=False,
        has_discharge_section=ctx.command_extras["has_discharge_section"],
    )
    format_messages = [
        SystemMessage(content=f"{FORMATTER_PREAMBLE}\n\n{instruction}"),
        HumanMessage(content=_formatter_input(
            ctx.tool_messages, ctx.outpatient, ctx.question,
            None,
            context_block=context_block,
            session_block=ctx.prior_session_block,
            patient_estimate=_patient_estimate(ctx.recorded),
            fallback_literature=None,
            lab_flags="",
        )),
    ]
    announce_cb = ctx.announce if ctx.streams and ctx.command.prose_is_model_output else None
    thought_cb = (
        ctx.announce_thought
        if ctx.streams and ctx.command.prose_is_model_output and ctx.on_event is not None
        else None
    )
    format_task = asyncio.create_task(_formatting_turn(
        llm,
        format_messages,
        config=ctx.format_config(),
        announce=announce_cb,
        on_thought=thought_cb,
    ))
    comp_task = asyncio.create_task(_run_comparators_bounded(ctx))
    try:
        response = await format_task
        (comparators_rows, target_payload, literature_recorded, passes, outcome,
         fallback_literature) = await comp_task
        await _merge_predict_task(ctx, predict_task)
    finally:
        for pending in (format_task, comp_task):
            if not pending.done():
                pending.cancel()

    ctx.recorded += literature_recorded
    ctx.command_extras["comparators"] = comparators_rows
    ctx.command_extras["clinical_target"] = target_payload
    ctx.command_extras["comparator_passes"] = passes
    ctx.command_extras["fallback_literature"] = fallback_literature
    ctx.command_extras["comparator_outcome"] = outcome
    return response


async def _run_standard_formatting(
    ctx: _CommandContext,
    llm: Any,
    context_block: str,
    sections: tuple[str, ...],
) -> Any:
    command = ctx.command
    instruction = formatting_for(command.wire)
    if command.wire == "meds":
        instruction = meds_formatting_for(sections)
    format_session_block = (
        "" if command.wire in ("meds", "labs") else ctx.prior_session_block
    )
    format_messages = [
        SystemMessage(content=f"{FORMATTER_PREAMBLE}\n\n{instruction}"),
        HumanMessage(content=_formatter_input(
            ctx.tool_messages, ctx.outpatient, ctx.question,
            ctx.command_extras.get("comparators"),
            context_block=context_block,
            session_block=(format_session_block
                           if command.wire != "literature" else ""),
            patient_estimate=_patient_estimate(ctx.recorded),
            fallback_literature=ctx.command_extras.get("fallback_literature"),
            lab_flags=(lab_flag_annotation(ctx.recorded)
                       if command.wire == "labs" else ""),
        )),
    ]
    failover_spec = (
        model_gateway.failover_target(ctx.model)
        if command.wire == "literature"
        else None
    )
    failover_factory = (
        (lambda spec=failover_spec: model_gateway.build_llm(spec[0], call_profile=spec[1]))
        if failover_spec is not None
        else None
    )
    return await _formatting_turn(
        llm,
        format_messages,
        config=ctx.format_config(),
        announce=ctx.announce if ctx.streams and command.prose_is_model_output else None,
        on_thought=(
            ctx.announce_thought
            if ctx.streams and command.prose_is_model_output and ctx.on_event is not None
            else None
        ),
        invoke_timeout_s=(
            MEDS_AINVOKE_TIMEOUT_S if command.wire == "meds" else None
        ),
        failover_factory=failover_factory,
    )


def _extract_response_text(response: Any) -> str:
    if hasattr(response, "content"):
        return text_of(response.content)
    if isinstance(getattr(response, "text", None), str):
        return response.text
    return str(response)


def _postprocess_command_text(
    ctx: _CommandContext, response: Any, text: str
) -> tuple[Any, str]:
    if ctx.command.wire == "labs":
        text = citations.strip_markers(text)

    if ctx.command.wire == "summarize" and not ctx.command_extras.get("has_discharge_section"):
        text = answer_text.fold_unsupported_plan_heading(text)

    if ctx.command.wire == "summarize" and str(text).strip():
        had_readmission_section = bool(answer_text.extract_readmission_body(text))
        fallback_body = (
            answer_text.extract_readmission_body(text)
            or _deterministic_fallback_literature_prose(ctx.command_extras.get("fallback_literature"))
            if ctx.command_extras.get("fallback_literature") and not ctx.command_extras.get("comparators")
            else ""
        )
        risk_section = _build_ehr_risk_section(
            ctx.recorded,
            ctx.command_extras.get("comparators"),
            ctx.admission_context,
            fallback_literature_prose=fallback_body,
        )
        if risk_section:
            text = answer_text.attach_readmission_section(text, risk_section)
            response = _with_response_text(response, text)
            if ctx.streams and ctx.command.prose_is_model_output and not had_readmission_section:
                ctx.announce(f"\n\n{risk_section}")
    return response, text


def _apply_empty_turn_fallback(
    ctx: _CommandContext, response: Any, text: str, state: dict[str, Any]
) -> None:
    if not (ctx.command.prose and not str(text).strip()):
        return
    withheld = answer_text.reply_withheld(
        model_turn.finish_reason(response),
        blocked=bool(model_turn.blocked_reason(response)),
    )
    records = _retrieved_records(ctx.recorded)
    if withheld and records:
        logger.warning(
            "command.%s: the formatting reply was withheld (%s%s); serving the %d "
            "retrieved record(s) without a summary",
            ctx.command.wire,
            model_turn.finish_reason(response) or "unreported",
            "".join(f", {category}"
                    for category in model_turn.filtered_categories(response) or []),
            len(records),
        )
    state["deterministic_answer"] = answer_text.empty_turn_sentence(
        finish_reason=model_turn.finish_reason(response),
        blocked=bool(model_turn.blocked_reason(response)),
        records_retrieved=len(records),
        outpatient=ctx.outpatient_record,
    )


def _apply_meds_command_payload(
    ctx: _CommandContext, text: str, sections: tuple[str, ...], state: dict[str, Any]
) -> None:
    if ctx.command.wire != "meds":
        return
    source = _source_text(ctx.recorded)
    med_flags: list[str] = []
    verified, dropped = parse_medications(text, source, flags=med_flags)
    if med_flags:
        state.setdefault("guardrail_flags", []).extend(med_flags)
    returned = _passage_count(ctx.recorded)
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
        cite=_medication_passage_positions(ctx.recorded, ctx.evidence_state, verified))
    if ctx.streams:
        ctx.announce(state["deterministic_answer"])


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
    is_outpatient: bool | None = None,
) -> dict[str, Any]:
    """Run one command to completion and return a state the pipeline understands."""
    _emit(on_event, stages.planning_event(command.wire))

    evidence_state, prior_session_block, replay_positions = _hydrate_command_evidence(
        hadm_id, evidence_state, replayed_calls
    )
    primary_calls, predict_calls = _prepare_command_calls(
        command, hadm_id, topic, is_outpatient=is_outpatient
    )
    ctx = _CommandContext(
        toolbox=toolbox,
        command=command,
        hadm_id=hadm_id,
        question=question,
        model=model,
        on_event=on_event,
        callbacks=callbacks,
        replayed_calls=replayed_calls,
        prose_stream=prose_stream,
        trace_metadata=trace_metadata,
        extraction_llm=extraction_llm,
        admission_context=admission_context,
        evidence_state=evidence_state,
        replay_positions=replay_positions,
        prior_session_block=prior_session_block,
        streams=bool(prose_stream and command.streams_prose and on_event is not None),
    )

    tools_coro = _execute_tool_calls(
        toolbox, primary_calls, on_event, project=ctx.project,
        traced=True,
        order=None,
        cite_offset=(evidence_state.position_count() if evidence_state is not None else 0),
        evidence_state=evidence_state,
    )
    predict_task = (
        asyncio.create_task(_execute_tool_calls(
            toolbox, predict_calls, ctx.predict_event_sink, project=ctx.project,
            traced=True, order=None, cite_offset=0, evidence_state=None,
        ))
        if predict_calls
        else None
    )

    try:
        if context_task is not None:
            (ctx.tool_messages, ctx.recorded), (hydrated_context, enc_type) = await asyncio.gather(
                tools_coro, context_task
            )
            resolved_is_outpatient = (
                encounter.is_outpatient(enc_type)
                if enc_type is not None
                else is_outpatient
            )
            if hydrated_context:
                ctx.admission_context = hydrated_context
        else:
            ctx.tool_messages, ctx.recorded = await tools_coro
            resolved_is_outpatient = (
                is_outpatient
                if is_outpatient is not None
                else encounter.current_is_outpatient()
            )

        ctx.primary_msg_count = len(ctx.tool_messages)
        ctx.primary_rec_count = len(ctx.recorded)
        ctx.outpatient = (
            resolved_is_outpatient is True
            and any(spec.tool == "predict_readmission" for spec in command.supplementary)
        )
        await _maybe_run_summarize_fallback(ctx)
        ctx.outpatient_record = (
            hadm_id is not None and resolved_is_outpatient is True
        )

        if command.wire == "summarize" and ctx.outpatient_record:
            await _merge_predict_task(ctx, predict_task)
            return ctx.base_state(
                messages=[
                    SystemMessage(content=SYSTEM_PROMPT),
                    HumanMessage(content=question),
                    *ctx.tool_messages,
                ],
                extra={
                    "deterministic_answer": answer_text.outpatient_ehr_notice(),
                    "zero_llm": True,
                    "manifest_answered": True,
                },
            )

        context_block = (
            _context_block(
                ctx.admission_context, hadm_id, is_outpatient=resolved_is_outpatient
            )
            if command.wire == "summarize" and not ctx.outpatient_record
            else ""
        )
        llm = _formatting_client(command, model)  # no bind_tools: cannot call anything
        sections = _medication_sections(ctx.recorded)

        if command.wire == "summarize" and not ctx.outpatient_record and command.prose:
            response = await _run_summarize_formatting(ctx, llm, context_block, predict_task)
        else:
            await _merge_predict_task(ctx, predict_task)
            _emit(on_event, stages.reviewing_event(
                cite_labels=cite_labels_from(ctx.evidence_state, ctx.recorded),
            ))
            if not command.prose:
                return ctx.base_state(
                    messages=[
                        SystemMessage(content=SYSTEM_PROMPT),
                        HumanMessage(content=question),
                        *ctx.tool_messages,
                    ],
                    extra={"deterministic_answer": "", "answer_in_surface": True},
                )
            response = await _run_standard_formatting(ctx, llm, context_block, sections)
    finally:
        if predict_task is not None and not predict_task.done():
            predict_task.cancel()

    text = _extract_response_text(response)
    response, text = _postprocess_command_text(ctx, response, text)
    state = ctx.base_state(
        messages=[
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=question),
            *ctx.tool_messages,
            response,
        ],
    )
    _apply_empty_turn_fallback(ctx, response, text, state)
    _apply_meds_command_payload(ctx, text, sections, state)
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
