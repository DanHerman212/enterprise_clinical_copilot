"""The deterministic path: a command runs its tool, then formats the result."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import inspect
import logging
import re
from typing import Any, Callable, Iterator

from langchain_core.messages import HumanMessage, SystemMessage

from services.agent.engine import comparators, gateway, model as model_turn, prompts
from services.agent.engine.tool_executor import (
    RecordedToolCall, execute_tool_calls, presented_call, presented_for_model, presented_prediction,
)
from services.agent.postprocess import answer as answer_text, citations, evidence_state as session_evidence
from services.agent.routing import admission_context as admission_block, encounter, routing
from services.agent.routing.routing import Command, supplementary_arguments, tool_arguments
from services.agent.telemetry import observability, stages
from shared.labels import cite_labels_from

logger = logging.getLogger(__name__)

COMPARATOR_BUDGET_S = 25.0
MEDS_AINVOKE_TIMEOUT_S = 12.0
_DISCHARGE_MEDS_SECTION = "discharge_medications"
_DISCHARGE_PLAN_SECTIONS = frozenset({
    "discharge_medications", "discharge_instructions", "discharge_disposition",
    "discharge_plan", "medications_on_discharge",
})
_presented_for_model = presented_for_model


def _ci(pattern: str):
    return re.compile(pattern, re.IGNORECASE)


_DOSE_RE = _ci(r"\d+(?:\.\d+)?\s*(?:mg|mcg|g|ml|units?|iu|meq|%)")
_REGIMEN_SPECS = (
    ("route", _ci(r"(?<![\w.])(?:p\.?o\.?|i\.?v\.?|i\.?m\.?|subcut\w*|subcu|subq|s\.?c\.?)(?![\w])")),
    ("site", _ci(r"\bto the [A-Za-z ]+")),
    ("indication", _ci(r"\bfor [A-Za-z][A-Za-z \-]*$")),
)
_WORD_TO_DIGIT = {
    "a": "1", "an": "1", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10", "eleven": "11", "twelve": "12",
}
_DURATION_WORDS = frozenset({
    "day", "days", "week", "weeks", "month", "months", "hour", "hours",
    "minute", "minutes", "dose", "doses", "dosing", "time", "times",
})
_FILLER_IN_CELL = _ci(r"\b(?:to be used|to be taken|to be applied|as directed)\b")
_DURATION_PHRASE_RE = _ci(
    rf"\bfor\s+(?:{'|'.join(_WORD_TO_DIGIT)}|\d+)\s+(?:{'|'.join(sorted(_DURATION_WORDS, key=len, reverse=True))})\b"
)


def _normalise(value: str) -> str:
    return " ".join(value.split()).lower()


def _source_text(recorded: list[RecordedToolCall]) -> str:
    """Every passage the tool returned, as one searchable string."""
    return "\n".join(
        passage["text"]
        for call in recorded
        if isinstance(response := call.get("response"), dict)
        for passage in response.get("passages") or []
        if isinstance(passage, dict) and isinstance(passage.get("text"), str)
    )


def _medication_sections(recorded: list[RecordedToolCall]) -> tuple[str, ...]:
    """The note sections this turn's medication retrieval actually returned, in order."""
    sections: list[str] = []
    for call in recorded:
        if not isinstance(response := call.get("response"), dict):
            continue
        for passage in response.get("passages") or []:
            if isinstance(passage, dict) and (sec := str(passage.get("section") or "").strip()):
                if sec not in sections:
                    sections.append(sec)
    return tuple(sections)


def _has_discharge_section(recorded: list[RecordedToolCall]) -> bool:
    """Whether this turn retrieved a section that exists to state a discharge plan."""
    return any(sec in _DISCHARGE_PLAN_SECTIONS for sec in _medication_sections(recorded))


def meds_formatting_for(sections: tuple[str, ...]) -> str:
    """The extraction instruction this record's own retrieval calls for."""
    return prompts.MEDS_FORMATTING if _DISCHARGE_MEDS_SECTION in sections else prompts.MEDS_FALLBACK_FORMATTING


def _canon_duration_phrase(phrase: str) -> str:
    tokens = phrase.lower().split()
    if len(tokens) < 3 or tokens[0] != "for":
        return " ".join(tokens)
    return f"for {_WORD_TO_DIGIT.get(tokens[1], tokens[1])} {tokens[2].rstrip('s')}"


def _med_name_pattern(name: str):
    parts = [re.escape(part) for seg in name.strip().split("-") for part in seg.split() if part]
    if not parts:
        return None
    joined = r"[\s\-]+".join(parts)
    return _ci(rf"(?<![A-Za-z0-9]){joined}(?![A-Za-z0-9])")


def _medication_clause_windows(name: str, all_names: list[str], source: str) -> str:
    """Slice `source` spans owned by `name`, bounded at the next distinct medication."""
    norm_name = _normalise(name)
    pat = _med_name_pattern(norm_name)
    if pat is None or len(norm_name) < 3 or not source:
        return ""
    hyphen_fold = " ".join(norm_name.replace("-", " ").split())
    other_starts: list[int] = []
    for cand in dict.fromkeys(_normalise(item) for item in all_names if item):
        if len(cand) < 3 or cand == norm_name:
            continue
        cand_fold = " ".join(cand.replace("-", " ").split())
        if cand_fold in hyphen_fold or hyphen_fold in cand_fold:
            continue
        if other_pat := _med_name_pattern(cand):
            other_starts.extend(m.start() for m in other_pat.finditer(source))
    other_starts.sort()
    windows: list[str] = []
    for match in pat.finditer(source):
        end = next((b for b in other_starts if b >= match.end()), len(source))
        windows.append(source[match.start():end])
    return "\n".join(windows)


def _tidy_frequency_text(text: str) -> str:
    cleaned = " ".join(text.split())
    for sep in (",", ";"):
        cleaned = cleaned.replace(f" {sep}", sep)
    return cleaned.strip(" ,;")


def _verify_row_durations(medication: str, frequency: str, clause_text: str) -> tuple[str, list[str]]:
    """Strip explicit durations not supported within this medication's own note clause."""
    if not frequency or not clause_text or not (matches := list(_DURATION_PHRASE_RE.finditer(frequency))):
        return frequency, []
    supported = {_canon_duration_phrase(m.group(0)) for m in _DURATION_PHRASE_RE.finditer(clause_text)}
    flags, out, cursor = [], [], 0
    for match in matches:
        if _canon_duration_phrase(match.group(0)) in supported:
            continue
        out.append(frequency[cursor:match.start()])
        cursor = match.end()
        flags.append(f"med_duration_unsupported:{medication}:{match.group(0).strip()}")
    if not flags:
        return frequency, []
    out.append(frequency[cursor:])
    return _tidy_frequency_text("".join(out)), flags


def _is_duration_phrase(phrase: str) -> bool:
    words = {w.strip(".,;:()") for w in phrase.lower().split()}
    return bool(words & (_DURATION_WORDS | _WORD_TO_DIGIT.keys())) or any(c.isdigit() for c in phrase)


def _split_regimen_detail(frequency: str) -> tuple[str, list[str]]:
    """`frequency` with any non-schedule detail taken out of it, and that detail."""
    if not frequency:
        return "", []
    moved, rest = [], frequency
    for kind, pattern in _REGIMEN_SPECS:
        while (match := pattern.search(rest)) is not None:
            phrase = match.group(0).strip()
            if kind == "indication" and _is_duration_phrase(phrase):
                break
            moved.append(phrase)
            rest = f"{rest[:match.start()]} {rest[match.end():]}"
    if not moved:
        return frequency, []
    return _tidy_frequency_text(_FILLER_IN_CELL.sub(" ", rest)), [p for p in moved if p]


def _regimen_route(stated: str, moved: list[str], source: str) -> str:
    """The route column: what the model stated, plus what it put in the schedule."""
    parts, seen = [], set()
    for cand in ([stated] if stated else []) + list(moved):
        if not (needle := _normalise(cand)) or needle not in source:
            continue
        key = " ".join("".join(c if c.isalnum() else " " for c in cand.lower()).split())
        if key and key not in seen:
            seen.add(key)
            parts.append(cand)
    return ", ".join(parts)


def _dose_supported(dosage: str, source: str) -> bool:
    """Whether a dosage is stated in the note."""
    match = _DOSE_RE.search(dosage)
    return (_normalise(match.group(0)) in source) if match else (dosage in source)


def parse_medications(
    model_output: str, source_text: str, *, flags: list[str] | None = None
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """The extracted rows, and the rows refused because the note does not say them."""
    payload = comparators.extract_json_object(model_output)
    rows = payload.get("medications") if isinstance(payload, dict) else None
    if not isinstance(rows, list):
        logger.warning("medication extraction returned no 'medications' array")
        return [], []
    source, verified, dropped = _normalise(source_text), [], []
    for row in rows:
        if not isinstance(row, dict) or not (name := _normalise(str(row.get("medication") or ""))):
            continue
        dosage = _normalise(str(row.get("dosage") or ""))
        if name not in source:
            dropped.append({"medication": row.get("medication", ""), "reason": "medication not present in the note text"})
            continue
        if dosage and not _dose_supported(dosage, source):
            dropped.append({"medication": row.get("medication", ""), "reason": "dosage not present in the note text"})
            continue
        setting = _normalise(str(row.get("setting") or ""))
        frequency, moved = _split_regimen_detail(_normalise(str(row.get("frequency") or "")))
        verified.append({
            "medication": str(row.get("medication") or "").strip(),
            "dosage": str(row.get("dosage") or "").strip(),
            "frequency": frequency,
            "route": _regimen_route(str(row.get("route") or "").strip(), moved, source),
            "setting": setting if setting in ("discharge", "inpatient") else "",
        })
    if verified:
        all_names = [row["medication"] for row in verified]
        for row in verified:
            clause = _medication_clause_windows(row["medication"], all_names, source)
            cleaned_freq, row_flags = _verify_row_durations(row["medication"], row["frequency"], clause)
            if row_flags:
                row["frequency"] = cleaned_freq
                if flags is not None:
                    flags.extend(row_flags)
    return verified, dropped


def _passage_count(recorded: list[RecordedToolCall]) -> int:
    return sum(
        len((call.get("response") or {}).get("passages") or [])
        for call in recorded if isinstance(call.get("response"), dict)
    )


def _retrieved_records(recorded: list[RecordedToolCall]) -> list[Any]:
    records: list[Any] = []
    for call in recorded or []:
        if not isinstance(response := (call or {}).get("response"), dict):
            continue
        records.extend(p for p in response.get("passages") or [] if isinstance(p, dict))
        records.extend(a for a in response.get("articles") or [] if isinstance(a, dict))
    return records


def _passage_supports(passage: dict, row: dict[str, str]) -> bool:
    body = _normalise(str(passage.get("text") or ""))
    name = _normalise(str(row.get("medication") or ""))
    if not name or name not in body:
        return False
    dosage = _normalise(str(row.get("dosage") or ""))
    return not dosage or _dose_supported(dosage, body)


def _medication_passage_positions(recorded: list[RecordedToolCall],
                                  evidence_state: Any,
                                  verified: list[dict[str, str]]) -> tuple[int, ...]:
    """The record positions of the passages the narrative reports on, in payload order."""
    if evidence_state is None:
        return ()
    located: list[tuple[int, dict]] = []
    for call in recorded or []:
        if not isinstance(response := call.get("response"), dict):
            continue
        for passage in response.get("passages") or []:
            if isinstance(passage, dict) and (pid := str(passage.get("id") or "").strip()):
                if (pos := evidence_state.position_of_note_passage(pid)) is not None:
                    located.append((pos, passage))
    if not located:
        return ()
    if rows := [row for row in verified or [] if isinstance(row, dict)]:
        if complete := [(pos, p) for pos, p in located if all(_passage_supports(p, r) for r in rows)]:
            return (complete[0][0],)
        if partial := [pos for pos, p in located if any((n := _normalise(str(r.get("medication") or ""))) and n in _normalise(str(p.get("text") or "")) for r in rows)]:
            return tuple(dict.fromkeys(partial))
    return tuple(dict.fromkeys(pos for pos, _ in located))


def _context_block(admission_context: str, hadm_id: int | None = None, *, is_outpatient: bool | None = None) -> str:
    """The pre-flight manifest, as the text that qualifies a prompt."""
    del hadm_id
    text_ctx = (admission_context or "").strip()
    outpatient = is_outpatient if is_outpatient is not None else encounter.is_outpatient(encounter.from_context(text_ctx))
    parts = [text_ctx, prompts.encounter_notice_block() if outpatient is True else ""]
    text = "\n\n".join(part for part in parts if part)
    return f"\n\n{text}" if text else ""


def _raw_prediction(recorded: list[RecordedToolCall] | None) -> dict[str, Any] | None:
    for call in recorded or []:
        if call.get("name") == "predict_readmission" and isinstance(resp := call.get("response"), dict) and not resp.get("error"):
            return resp
    return None


def _patient_estimate(recorded: list[RecordedToolCall] | None) -> float | None:
    raw = _raw_prediction(recorded)
    return _value_of(raw.get("probability")) if raw is not None else None


def _iter_lab_trends(recorded: list[RecordedToolCall] | None) -> Iterator[tuple[dict[str, Any], list[dict[str, Any]]]]:
    for call in recorded or []:
        if not isinstance(response := call.get("response"), dict):
            continue
        for trend in response.get("trends") or []:
            if isinstance(trend, dict) and (series := [pt for pt in trend.get("series") or [] if isinstance(pt, dict)]):
                yield trend, series


def lab_flag_annotation(recorded: list[RecordedToolCall]) -> str:
    """Per analyte: how many readings are flagged, and the flag on the baseline."""
    lines: list[str] = []
    has_abnormal = has_critical = False
    for trend, series in _iter_lab_trends(recorded):
        label = str(trend.get("label") or trend.get("key") or "value").strip()
        unit = str(trend.get("unit") or "").strip()
        flags = [str(pt.get("flag") or "normal").strip().lower() for pt in series]
        abnormal = [flag for flag in flags if flag != "normal"]
        if abnormal:
            has_abnormal = True
            has_critical = has_critical or any(f.startswith("critical") for f in abnormal)
        lines.append(
            f"- {label}{f' ({unit})' if unit else ''}: {len(abnormal)} of "
            f"{len(series)} readings flagged abnormal; baseline day {citations.day_text(series[0].get('day'))} flag={flags[0]}."
        )
    if not lines:
        return ""
    if has_abnormal and not has_critical:
        lines.append("- No reading in this panel carries a critical flag.")
    elif not has_abnormal and (shift := _notable_in_range_shift(recorded)):
        lines.append(shift)
    return prompts.lab_flags_block(lines)


def _notable_in_range_shift(recorded: list[RecordedToolCall]) -> str:
    """One line naming the analyte that moved most, in proportion, inside its range."""
    best: tuple[float, dict[str, Any], dict[str, Any], dict[str, Any]] | None = None
    for trend, series in _iter_lab_trends(recorded):
        if len(series) < 2 or any(str(pt.get("flag") or "normal").strip().lower() != "normal" for pt in series):
            continue
        start, end = _value_of(series[0].get("value")), _value_of(series[-1].get("value"))
        if start is None or end is None or start == 0:
            continue
        share = abs(end - start) / abs(start)
        if share > 0 and (best is None or share > best[0]):
            best = (share, trend, series[0], series[-1])
    if best is None:
        return ""
    _, trend, first, last = best
    label = str(trend.get("label") or trend.get("key") or "value").strip()
    unit, decimals = str(trend.get("unit") or "").strip(), trend.get("decimals")
    low, high = _value_of(trend.get("reference_low")), _value_of(trend.get("reference_high"))
    ref = f" (reference {_formatted(low, decimals)}\u2013{_formatted(high, decimals)}{' ' + unit if unit else ''})" if low is not None and high is not None else ""
    return f"- Notable in-range shift: {label} {_formatted(_value_of(first.get('value')), decimals)} -> {_formatted(_value_of(last.get('value')), decimals)}{' ' + unit if unit else ''}{ref}."


def _value_of(value: object) -> float | None:
    return None if isinstance(value, bool) or not isinstance(value, (int, float)) else float(value)


def _formatted(value: float | None, decimals: object) -> str:
    if value is None:
        return "?"
    return f"{value:.{decimals}f}" if isinstance(decimals, int) and not isinstance(decimals, bool) else f"{value:g}"


def _panel_flags(recorded: list[RecordedToolCall]) -> list[str]:
    return [str(pt.get("flag") or "normal").strip().lower() for _, series in _iter_lab_trends(recorded) for pt in series]


def _panel_has_abnormal(recorded: list[RecordedToolCall]) -> bool:
    return any(flag != "normal" for flag in _panel_flags(recorded))


def _panel_has_critical(recorded: list[RecordedToolCall]) -> bool:
    return any(flag.startswith("critical") for flag in _panel_flags(recorded))


def _formatter_input(
    tool_messages: list[Any], outpatient: bool, question: str | None = None,
    verified_comparators: list[dict] | None = None, context_block: str = "",
    session_block: str = "", patient_estimate: float | None = None,
    fallback_literature: list[dict] | None = None, lab_flags: str = "",
) -> str:
    """What the formatting turn reads: the question, the tool results, the caveat."""
    parts = [str(m.content) for m in tool_messages]
    if outpatient:
        parts.append(prompts.OUTPATIENT_ENCOUNTER_NOTICE)
    lit_block = (
        prompts.comparator_block(verified_comparators, patient_estimate=patient_estimate)
        or prompts.fallback_literature_block(fallback_literature)
    )
    parts.extend(x for x in (lit_block, (session_block or "").strip(), (lab_flags or "").strip()) if x)
    text = "\n\n".join(parts)
    if (context_block or "").strip():
        text = f"{text}{context_block}"
    asked = routing.strip_admission_suffix((question or "").strip())
    return f"Question asked: {asked}\n\n{text}" if asked else text


_DEFAULT_EXTRACTION_FACTORY = model_turn.build_extraction_llm
extraction_llm_factory: Callable[[str], Any] = _DEFAULT_EXTRACTION_FACTORY


def _ehr_helper_llm(model: str) -> Any:
    """The client for background `/ehr` PubMed target and comparator extraction."""
    if extraction_llm_factory is not _DEFAULT_EXTRACTION_FACTORY:
        return extraction_llm_factory(model)
    target = gateway.FAST_COMMAND_MODEL if model == gateway.GEMINI_MODEL else model
    return model_turn.build_extraction_llm(target, call_profile=gateway.CALL_PROFILE_EXTRACTION)


async def _readmission_comparators(
    toolbox: Any, model: str, recorded: list[RecordedToolCall], on_event,
    *, extraction_llm: Any = None, evidence_state: Any = None,
    admission_context: str = "", callbacks: list[Any] | None = None,
) -> tuple[list[dict], dict | None, list[RecordedToolCall], list[dict], str, list[dict]]:
    """The published cohorts this admission's estimate is compared against."""
    sections = comparators.note_sections(recorded)
    if not sections:
        return [], None, [], [], routing.OUTCOME_EXTRACTION_DEGRADED, []
    patient_age, patient_sex = comparators.patient_demographics(admission_context, sections)
    llm = extraction_llm if extraction_llm is not None else _ehr_helper_llm(model)
    if llm is None:
        return [], {"source": "unavailable", "reason": "no extraction client is configured here"}, [], [], routing.OUTCOME_EXTRACTION_DEGRADED, []
    cb_config = {"callbacks": list(callbacks)} if callbacks else None
    derived = await comparators.derive_target(llm, sections, config=cb_config, patient_age=patient_age, patient_sex=patient_sex)
    if (target := derived.target) is None:
        logger.warning("comparators: no clinical target (%s: %s)", derived.source, derived.reason)
        return [], {"source": derived.source, "reason": derived.reason}, [], [], routing.OUTCOME_EXTRACTION_DEGRADED, []

    calls_made: list[RecordedToolCall] = []
    search_counter = 0

    async def search(terms: Any, wide: bool) -> dict:
        nonlocal search_counter
        del wide
        ordered: list[str] = []
        for term in [terms] if isinstance(terms, str) else list(terms or []):
            if (cleaned := " ".join(str(term or "").split())) and cleaned.lower() not in {e.lower() for e in ordered}:
                ordered.append(cleaned)
        if not ordered:
            return {}
        search_counter += 1
        args: dict[str, Any] = {"query": ordered[0], "max_results": 10, "scope": "readmission"}
        if len(ordered) > 1:
            args["synonyms"] = ordered[1:]
        call = {"name": "search_literature", "args": args, "id": f"summarize-literature-{search_counter}"}
        _, recorded_calls = await execute_tool_calls(toolbox, [call], on_event, project=_presented_for_model, traced=True, evidence_state=evidence_state)
        calls_made.extend(recorded_calls)
        resp = recorded_calls[-1].get("response") if recorded_calls else {}
        return resp if isinstance(resp, dict) else {}

    result = await comparators.extract_comparators(llm, target, search=search, config=cb_config)
    payload = {"condition": target.condition, "procedure": target.procedure, "anchors": list(target.anchors),
               "patient_age": target.patient_age, "patient_sex": target.patient_sex, "source": derived.source}
    passes, fallback_lit = comparators.pass_rows(result.passes), comparators.fallback_literature(result.rows, result.pool)
    if fallback_lit:
        announced = [pmid for a in fallback_lit if (pmid := str(a.get("pmid") or "").strip())]
        for call in calls_made:
            if call.get("name") in routing.LITERATURE_TOOLS and isinstance(call.get("response"), dict):
                call["response"] = {**call["response"], "fallback_pmids": announced}
        logger.info("comparators: no verified row; %d retrieved record(s) published for the narrative to cite: %s", len(fallback_lit), ", ".join(announced))
    outcome = comparators.benchmark_outcome(result.passes)
    for e in result.passes:
        logger.info("comparators: query=%r wide=%s candidates=%d pool_size=%d sent_to_extractor=%d aligned=%d verified=%d excluded=%d outcome=%s",
                    e.query, e.wide, e.candidates, e.pool_size, e.aligned, e.aligned, e.verified, e.excluded, e.outcome)
    logger.info("comparators: condition=%r procedure=%r patient=%s/%s rows=%d outcome=%s",
                target.condition, target.procedure, target.patient_age or "?", target.patient_sex or "?", len(result.rows), outcome)
    for rej in result.rejected:
        logger.info("comparators: refused %s — %s", rej.get("pmid") or "(no pmid)", rej.get("reason") or "")
    return result.rows, payload, calls_made, passes, outcome, fallback_lit


def _formatting_target(command: Command, model: str) -> tuple[str, str]:
    return model_turn.command_model_and_profile(command.wire, model=model)


def _formatting_client(command: Command, model: str) -> Any:
    target_model, call_profile = _formatting_target(command, model)
    return model_turn.build_llm(target_model) if call_profile == model_turn.CALL_PROFILE_DEFAULT else model_turn.build_llm(target_model, call_profile=call_profile)


@dataclass
class _CommandRun:
    toolbox: Any
    command: Command
    hadm_id: int | None
    topic: str | None
    question: str
    model: str
    on_event: Callable[[dict[str, Any]], None] | None
    callbacks: list[Any] | None
    replayed_calls: list[RecordedToolCall]
    extraction_llm: Any
    admission_context: str
    evidence_state: Any
    replay_positions: int
    prior_session_block: str
    enc_type: str | None
    streams: bool
    stream_model: bool
    prose_started: bool = False
    reviewing_started: bool = False
    outpatient_record: bool = False
    tool_messages: list[Any] = field(default_factory=list)
    recorded: list[RecordedToolCall] = field(default_factory=list)
    primary_msg_count: int = 0
    primary_rec_count: int = 0

    def project(self, name: str, payload: Any) -> Any:
        return _presented_for_model(name, payload, admission_block.administrative_values(self.admission_context))

    def emit_predict_event(self, event: dict[str, Any]) -> None:
        if not self.prose_started and not self.reviewing_started:
            stages.emit(self.on_event, event)

    def emit_stream_event(self, event: dict[str, Any]) -> None:
        if event.get("stage") == stages.STAGE_ANSWER_DELTA:
            self.prose_started = True
        if not (event.get("stage") == stages.STAGE_REVIEWING and self.prose_started):
            stages.emit(self.on_event, event)


def _command_state(run: _CommandRun, response: Any = None, **extras: Any) -> dict[str, Any]:
    messages: list[Any] = [SystemMessage(content=prompts.SYSTEM_PROMPT), HumanMessage(content=run.question), *run.tool_messages]
    if response is not None:
        messages.append(response)
    return {
        "messages": messages, "tool_calls": run.recorded, "replayed_tool_calls": run.replayed_calls,
        "command": run.command.wire, "hadm_id": run.hadm_id, "evidence_state": run.evidence_state,
        "replay_positions": run.replay_positions, "admission_context": run.admission_context,
        "encounter_type": run.enc_type, "is_outpatient": run.outpatient_record, **extras,
    }


def _build_command_calls(command: Command, hadm_id: int | None, topic: str | None, enc_type: str | None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    calls = [
        {"name": command.tool, "args": tool_arguments(command, hadm_id, topic), "id": f"{command.wire}-1"},
        *({"name": name, "args": extra, "id": f"{command.wire}-{index}"}
          for index, (name, extra) in enumerate(supplementary_arguments(command, hadm_id, topic, encounter_type=enc_type), start=2)),
    ]
    if command.wire == "summarize":
        return [c for c in calls if c["name"] != "predict_readmission"], [c for c in calls if c["name"] == "predict_readmission"]
    return calls, []


async def _gather_command_tools(run: _CommandRun, primary_calls: list[dict[str, Any]], context_task: Any) -> None:
    cite_offset = run.evidence_state.position_count() if run.evidence_state is not None else 0
    tools_coro = execute_tool_calls(run.toolbox, primary_calls, run.on_event, project=run.project,
                                    traced=True, order=None, cite_offset=cite_offset, evidence_state=run.evidence_state)
    if context_task is not None:
        (run.tool_messages, run.recorded), (hydrated, task_enc) = await asyncio.gather(tools_coro, context_task)
        if task_enc is not None:
            run.enc_type = task_enc
        if hydrated:
            run.admission_context = hydrated
            if run.enc_type is None:
                run.enc_type = encounter.from_context(run.admission_context)
    else:
        run.tool_messages, run.recorded = await tools_coro
    run.primary_msg_count, run.primary_rec_count = len(run.tool_messages), len(run.recorded)
    if run.command.wire == "summarize" and run.hadm_id is not None and not _passage_count(run.recorded):
        fallback = [{"name": "rag_search", "args": {"hadm_id": run.hadm_id, "query": prompts.EHR_RECORD_QUERY}, "id": f"{run.command.wire}-record"}]
        extra_msgs, extra_rec = await execute_tool_calls(run.toolbox, fallback, run.on_event, project=run.project,
                                                         traced=True, order=None, cite_offset=cite_offset, evidence_state=run.evidence_state)
        run.tool_messages += extra_msgs
        run.recorded += extra_rec


async def _merge_predict_task(run: _CommandRun, predict_task: Any) -> None:
    if predict_task is None:
        return
    pred_msgs, pred_rec = await predict_task
    run.tool_messages = [*run.tool_messages[:run.primary_msg_count], *pred_msgs, *run.tool_messages[run.primary_msg_count:]]
    run.recorded = [*run.recorded[:run.primary_rec_count], *pred_rec, *run.recorded[run.primary_rec_count:]]
    if run.evidence_state is not None:
        admin_vals = admission_block.administrative_values(run.admission_context)
        for call in pred_rec:
            if isinstance(call.get("response"), dict):
                run.evidence_state.ingest_tool_output(str(call.get("name") or ""), dict(call.get("args") or {}),
                                                      _presented_for_model(str(call.get("name") or ""), call["response"], admin_vals))


async def _invoke_formatter(run: _CommandRun, llm: Any, messages: list[Any], config: dict[str, Any], *, timeout_s: float | None = None) -> Any:
    cfg = config or None
    if run.stream_model:
        try:
            sig = inspect.signature(model_turn.streamed_turn)
            accepts_config = (
                "config" in sig.parameters
                or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
            )
        except (TypeError, ValueError):
            accepts_config = True
        if accepts_config:
            return await model_turn.streamed_turn(
                llm, messages, run.emit_stream_event, immediate=True, config=cfg,
            )
        configured = llm.with_config(config) if config and callable(getattr(llm, "with_config", None)) else llm
        return await model_turn.streamed_turn(configured, messages, run.emit_stream_event, immediate=True)
    try:
        return await model_turn.ainvoke_with_retry(llm, messages, config=cfg, timeout_s=timeout_s, on_retry=None, max_attempts=3)
    except (TimeoutError, asyncio.TimeoutError) as exc:
        if timeout_s is None:
            raise
        logger.warning("formatting ainvoke exceeded %.1fs (%s); retrying once with bounded fallback", timeout_s, exc)
        return await model_turn.ainvoke_with_retry(llm, messages, config=cfg, timeout_s=model_turn.FALLBACK_AINVOKE_TIMEOUT_S, on_retry=None, max_attempts=2)


def _stamp_comparator_span(span: Any, metadata: dict[str, Any]) -> None:
    if span is not None and callable(getattr(span, "update", None)):
        try:
            span.update(metadata=metadata)
        except Exception:  # noqa: BLE001 — telemetry never fails clinical execution
            pass


async def _comparators_bounded(run: _CommandRun) -> tuple[list[dict], dict | None, list[RecordedToolCall], list[dict], str, list[dict]]:
    target_model = gateway.FAST_COMMAND_MODEL if run.model == gateway.GEMINI_MODEL else run.model
    with observability.observation("comparators.pipeline") as span:
        _stamp_comparator_span(span, {
            "hadm_id": run.hadm_id, "model": target_model, "budget_s": COMPARATOR_BUDGET_S,
        })
        try:
            result = await asyncio.wait_for(
                _readmission_comparators(run.toolbox, run.model, list(run.recorded), None, extraction_llm=run.extraction_llm,
                                         evidence_state=run.evidence_state, admission_context=run.admission_context, callbacks=run.callbacks),
                timeout=COMPARATOR_BUDGET_S,
            )
            rows, _payload, _calls, _passes, outcome, _fallback = result
            _stamp_comparator_span(span, {"outcome": outcome, "rows": len(rows), "timed_out": False})
            return result
        except asyncio.TimeoutError:
            _stamp_comparator_span(span, {"outcome": routing.OUTCOME_EXTRACTION_DEGRADED, "rows": 0, "timed_out": True})
            logger.warning("comparator step exceeded its %.0fs budget; serving chart-only /ehr", COMPARATOR_BUDGET_S)
            return [], None, [], [], routing.OUTCOME_EXTRACTION_DEGRADED, []


async def _run_summarize_branch(run: _CommandRun, llm: Any, config: dict[str, Any], outpatient: bool, predict_task: Any) -> tuple[Any, dict[str, Any]]:
    run.reviewing_started = True
    stages.emit(run.on_event, stages.reviewing_event(cite_labels=cite_labels_from(run.evidence_state, run.recorded)))
    has_discharge = _has_discharge_section(run.recorded)
    instruction = prompts.ehr_formatting_for(comparators=False, literature=False, has_discharge_section=has_discharge)
    format_messages = [
        SystemMessage(content=f"{prompts.FORMATTER_PREAMBLE}\n\n{instruction}"),
        HumanMessage(content=_formatter_input(run.tool_messages, outpatient, run.question, None,
                                              context_block=_context_block(run.admission_context, run.hadm_id, is_outpatient=run.outpatient_record),
                                              session_block=run.prior_session_block)),
    ]
    format_task, comp_task = asyncio.create_task(_invoke_formatter(run, llm, format_messages, config)), asyncio.create_task(_comparators_bounded(run))
    try:
        response = await format_task
        verified_comparators, target_payload, lit_rec, passes, outcome, fallback_lit = await comp_task
        await _merge_predict_task(run, predict_task)
    finally:
        for pending in (format_task, comp_task):
            if not pending.done():
                pending.cancel()
    run.recorded += lit_rec
    extras: dict[str, Any] = {
        "has_discharge_section": has_discharge, "comparators": verified_comparators, "clinical_target": target_payload,
        "comparator_passes": passes, "fallback_literature": fallback_lit, "comparator_outcome": outcome,
    }
    if (raw_pred := _raw_prediction(run.recorded)) is not None:
        projected_pred = presented_prediction("predict_readmission", raw_pred, admission_block.administrative_values(run.admission_context))
        extras["prediction"] = projected_pred
        extras["risk_section_data"] = {
            "prediction": projected_pred, "raw_probability": _value_of(raw_pred.get("probability")),
            "raw_threshold": _value_of(raw_pred.get("threshold")),
            "raw_factors": raw_pred.get("top_factors") if isinstance(raw_pred.get("top_factors"), list) else None,
            "comparators": verified_comparators, "fallback_literature": fallback_lit,
            "max_fallback_literature": comparators.MAX_FALLBACK_LITERATURE,
        }
    return response, extras


async def _run_standard_branch(run: _CommandRun, llm: Any, config: dict[str, Any], outpatient: bool, predict_task: Any, sections: tuple[str, ...]) -> Any:
    await _merge_predict_task(run, predict_task)
    command = run.command
    review_label = "Synthesizing Literature Findings" if command.wire == "literature" else None
    stages.emit(run.on_event, stages.reviewing_event(cite_labels=cite_labels_from(run.evidence_state, run.recorded), label=review_label))
    instruction = meds_formatting_for(sections) if command.wire == "meds" else prompts.formatting_for(command.wire)
    format_session_block = "" if command.wire in ("meds", "labs") else run.prior_session_block
    format_messages = [
        SystemMessage(content=f"{prompts.FORMATTER_PREAMBLE}\n\n{instruction}"),
        HumanMessage(content=_formatter_input(
            run.tool_messages, outpatient, run.question, None,
            session_block=(format_session_block if command.wire != "literature" else ""),
            patient_estimate=_patient_estimate(run.recorded),
            lab_flags=(lab_flag_annotation(run.recorded) if command.wire == "labs" else ""),
        )),
    ]
    return await _invoke_formatter(run, llm, format_messages, config, timeout_s=(MEDS_AINVOKE_TIMEOUT_S if command.wire == "meds" else None))


def _apply_meds_or_empty_fallback(run: _CommandRun, state: dict[str, Any], text: str, response: Any, sections: tuple[str, ...]) -> None:
    if not str(text).strip():
        records = _retrieved_records(run.recorded)
        if answer_text.reply_withheld(model_turn.finish_reason(response), blocked=bool(model_turn.blocked_reason(response))) and records:
            cats = "".join(f", {c}" for c in model_turn.filtered_categories(response) or [])
            logger.warning("command.%s: the formatting reply was withheld (%s%s); serving the %d retrieved record(s) without a summary",
                           run.command.wire, model_turn.finish_reason(response) or "unreported", cats, len(records))
        state["deterministic_answer"] = answer_text.empty_turn_sentence(
            finish_reason=model_turn.finish_reason(response), blocked=bool(model_turn.blocked_reason(response)),
            records_retrieved=len(records), outpatient=run.outpatient_record,
        )
    if run.command.wire == "meds":
        med_flags: list[str] = []
        verified, dropped = parse_medications(text, _source_text(run.recorded), flags=med_flags)
        if med_flags:
            state.setdefault("guardrail_flags", []).extend(med_flags)
        returned = _passage_count(run.recorded)
        home_rows = [r for r in verified if str(r.get("setting") or "").strip().lower() != "inpatient"]
        state["command_payload"] = {"medications": home_rows or verified, "dropped": dropped, "returned_passages": returned, "sections": list(sections)}
        state["deterministic_answer"] = answer_text.medication_narrative(
            verified, returned, sections=sections, cite=_medication_passage_positions(run.recorded, run.evidence_state, verified),
        )
        if run.streams:
            run.prose_started = True
            stages.emit(run.on_event, stages.answer_delta_event(state["deterministic_answer"]))


async def run_command(
    toolbox, command: Command, hadm_id: int | None, *, topic: str | None = None, question: str, model: str,
    on_event: Callable[[dict[str, Any]], None] | None = None, callbacks: list[Any] | None = None,
    replayed_calls: list[RecordedToolCall] | None = None, prose_stream: bool = False,
    trace_metadata: dict | None = None, extraction_llm: Any = None, admission_context: str = "",
    context_task: Any = None, evidence_state: Any = None, encounter_type: str | None = None, is_outpatient: bool | None = None,
) -> dict[str, Any]:
    """Run one command to completion and return raw model output plus structured metadata."""
    stages.emit(on_event, stages.planning_event(command.wire))
    if evidence_state is None and hadm_id is not None:
        evidence_state = session_evidence.SessionEvidenceState.hydrate_from_calls(hadm_id, [presented_call(c) for c in (replayed_calls or [])])
    prior_session_block = (
        evidence_state.render_for_prompt()
        if evidence_state is not None and (evidence_state.position_count() or evidence_state.checked_sections or evidence_state.prediction or evidence_state.literature)
        else ""
    )
    enc_type = encounter_type or ((encounter.OUTPATIENT if is_outpatient else encounter.INPATIENT) if is_outpatient is not None else (encounter.from_context(admission_context) if admission_context else None))
    streams = bool(prose_stream and command.streams_prose and on_event is not None)
    run = _CommandRun(
        toolbox=toolbox, command=command, hadm_id=hadm_id, topic=topic, question=question, model=model,
        on_event=on_event, callbacks=callbacks, replayed_calls=replayed_calls or [], extraction_llm=extraction_llm,
        admission_context=admission_context, evidence_state=evidence_state,
        replay_positions=(evidence_state.position_count() if evidence_state is not None else 0),
        prior_session_block=prior_session_block, enc_type=enc_type, streams=streams, stream_model=streams and command.prose_is_model_output,
    )
    primary_calls, predict_calls = _build_command_calls(command, hadm_id, topic, enc_type)
    predict_task = (
        asyncio.create_task(execute_tool_calls(toolbox, predict_calls, run.emit_predict_event, project=run.project, traced=True, order=None, cite_offset=0, evidence_state=None))
        if predict_calls else None
    )
    try:
        await _gather_command_tools(run, primary_calls, context_task)
        outpatient = not encounter.states_inpatient_fields(run.enc_type) and any(s.tool == "predict_readmission" for s in command.supplementary)
        run.outpatient_record = hadm_id is not None and encounter.is_outpatient(run.enc_type) is True
        if command.wire == "summarize" and run.outpatient_record:
            if predict_task is not None and not predict_task.done():
                predict_task.cancel()
            return _command_state(run, deterministic_answer=answer_text.outpatient_ehr_notice(), zero_llm=True, manifest_answered=True, served_model=None, thinking_level=None)
        target_model, call_profile = _formatting_target(command, model)
        llm = _formatting_client(command, model)  # no bind_tools: cannot call anything
        config: dict[str, Any] = {"callbacks": list(callbacks)} if callbacks else {}
        if trace_metadata:
            config["metadata"] = dict(trace_metadata)
        sections = _medication_sections(run.recorded)
        if command.wire == "summarize":
            response, command_extras = await _run_summarize_branch(run, llm, config, outpatient, predict_task)
        else:
            response, command_extras = await _run_standard_branch(run, llm, config, outpatient, predict_task, sections), {}
    finally:
        if predict_task is not None and not predict_task.done():
            predict_task.cancel()
    text = (model_turn.text_of(response.content) if hasattr(response, "content") else (response.text if isinstance(getattr(response, "text", None), str) else str(response)))
    state = _command_state(run, response=response, served_model=(model_turn.served_model(response) or target_model), thinking_level=model_turn.resolved_thinking_level(call_profile), **command_extras)
    _apply_meds_or_empty_fallback(run, state, text, response, sections)
    return state
