"""Settlement of the answer a turn serves: fallbacks, prose repair, marker bounds."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable

from langchain_core.messages import AIMessage

from services.agent.postprocess import citations, discharge_section
from services.agent.routing import routing
from shared import labels, model_outcomes

NO_EVIDENCE_TEMPLATE = (
    'There is no information in the patient\'s chart regarding "{topic}".'
)
NO_EVIDENCE_UNKNOWN_TOPIC = (
    "There is no information in the patient's chart regarding that question."
)

GUARDED_ABSTENTION = (
    "I can't confirm that from this patient's record. The note I can see does not "
    "document it, and I won't state it as if it did. Ask about another part of the "
    "record and I'll answer from what is documented."
)

SILENT_TURN_SENTENCE = (
    "I don't have an answer for that. I can summarise this admission, explain its "
    "readmission risk, list its discharge medications, or search the clinical "
    "literature — ask about one of those and I'll answer from the record."
)

OUTPATIENT_SILENT_TURN_SENTENCE = (
    "I don't have an answer for that. I can summarise this encounter note, review its "
    "laboratory values, or search the clinical literature — ask about one of those and "
    "I'll answer from the record."
)

SAFETY_WITHHELD_SUMMARY = (
    "The language model's safety filter withheld its summary of these records, which it "
    "does for some clinical subject matter. The records themselves were retrieved and "
    "are listed with this answer, so they can be read directly; the filter acts on the "
    "model's reply, not on the search."
)

MEDICATIONS_WITHHELD_SENTENCE = (
    "I have this admission's discharge medication list, but no summary of it came back "
    "with this answer. Run /meds to read the list itself, with the doses and frequencies "
    "the record states."
)

OUTPATIENT_EHR_NOTICE = (
    "This record is an outpatient encounter, not a hospital admission, so an "
    "inpatient admission summary and readmission risk estimate do not apply: "
    "no inpatient hospital course, inpatient discharge diagnosis or inpatient "
    "discharge medication list exists for this visit, and nothing here should "
    "be read as an inpatient stay. Ask about this visit instead, or run the "
    "command on an inpatient admission."
)


def _normalise(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip().lower()


def _med_key(value: str) -> str:
    """Canonical drug key ignoring hyphens/punctuation so Toprol-XL matches Toprol XL."""
    return re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()


_FIRST_TURN_POSITION = 1


def _distinct_medications(verified: list[dict[str, str]]) -> list[str]:
    """The medication names in `verified`, once each, in first-seen order."""
    names: list[str] = []
    seen: set[str] = set()
    for row in verified:
        name = str(row.get("medication") or "").strip()
        key = _normalise(name)
        if not key or key in seen:
            continue
        seen.add(key)
        names.append(name)
    return names


def fold_unsupported_plan_heading(prose: str) -> str:
    """Drop the discharge-plan label from an answer the record cannot support."""
    return discharge_section.fold_unsupported_plan_heading(prose)


def _also_not_continued(sentence: str, inpatient_names: list[str],
                        source: str) -> str:
    """Add the drugs the record lists and does not send home, after the discharge list."""
    if not inpatient_names:
        return sentence
    tail = source if sentence else ""
    return (f"{sentence} Listed and not continued at discharge: "
            f"{', '.join(inpatient_names)}{tail}.")


def _course_only(sections: tuple[str, ...]) -> bool:
    """Whether the only thing the retrieval could read was the hospital course."""
    return tuple(sections) == ("brief_hospital_course",)


def _split_by_setting(verified: list[dict[str, str]]) -> tuple[list[dict[str, str]],
                                                                 list[dict[str, str]]]:
    """The rows the patient takes home, and the rows the stay administered."""
    discharge: list[dict[str, str]] = []
    inpatient: list[dict[str, str]] = []
    for row in verified:
        setting = str(row.get("setting") or "").strip().lower()
        (inpatient if setting == "inpatient" else discharge).append(row)
    return discharge, inpatient


def _is_equipment_or_supply(name: str) -> bool:
    """Whether a list row names equipment, a gas or a supply rather than a drug."""
    return labels.is_equipment_or_supply(name)


def _cite_suffix(cite: int | Iterable[int] | None) -> str:
    """The markers this sentence carries, or `""` when the caller has no position."""
    if isinstance(cite, int) and not isinstance(cite, bool):
        values: Iterable[int] = (cite,)
    else:
        values = cite or ()
    positions: list[int] = []
    for value in values:
        if isinstance(value, int) and not isinstance(value, bool) and value > 0:
            if value not in positions:
                positions.append(value)
    return "".join(f" ^[{position}]" for position in positions)


def medication_narrative(verified: list[dict[str, str]], returned_passages: int,
                         sections: tuple[str, ...] = (),
                         *, cite: int | Iterable[int] | None = None) -> str:
    """What the narrative says for a medications command."""
    discharge_rows, inpatient_rows = _split_by_setting(verified)
    names = _distinct_medications(discharge_rows)
    discharge_keys = {_med_key(name) for name in names}
    inpatient_names = [
        name for name in _distinct_medications(inpatient_rows)
        if _med_key(name) not in discharge_keys
    ]
    source = _cite_suffix(cite if cite is not None else
                          (_FIRST_TURN_POSITION if returned_passages else None))
    dedicated = "discharge_medications" in sections
    narrative_sections = tuple(
        section for section in sections
        if section not in ("discharge_medications", "discharge_instructions"))
    narrative_fallback = not dedicated and bool(narrative_sections)
    where = ", ".join(section.replace("_", " ") for section in sections) or (
        "material that was retrieved")
    if narrative_fallback:
        if not names and not inpatient_names:
            if returned_passages == 0:
                return ("No specific discharge medication information is available for "
                        "this admission.")
            return ("No dedicated discharge medications section is documented in the "
                    f"record, and no medication could be read from the {where}{source}.")
        sentences = ["No dedicated discharge medications section is documented in the "
                     "record."]
        if names:
            sentences.append(
                f"Documented to continue at discharge: {', '.join(names)}{source}.")
        if inpatient_names:
            lead = ("Also documented during the hospital stay"
                    if names else "Documented during the hospital stay")
            sentences.append(f"{lead}: {', '.join(inpatient_names)}{source}.")
        return " ".join(sentences)
    if names:
        if dedicated:
            drug_names = [name for name in names if not _is_equipment_or_supply(name)]
            supply_names = [name for name in names if _is_equipment_or_supply(name)]
            if not drug_names:
                count = len(supply_names)
                noun = "equipment or supply order" if count == 1 else \
                    "equipment or supply orders"
                return (
                    f"{count} discharge {noun}, as recorded in the discharge note: "
                    f"{', '.join(supply_names)}{source}."
                )
            count = len(drug_names)
            noun = "medication" if count == 1 else "medications"
            total = len(names)
            if supply_names:
                if len(supply_names) == 1:
                    aside = (f" (plus {supply_names[0]} ordered as equipment/supply, "
                             f"{total} listed items in total)")
                else:
                    aside = (f" (plus {len(supply_names)} equipment/supply orders: "
                             f"{', '.join(supply_names)}; {total} listed items in total)")
            else:
                aside = ""
            return _also_not_continued(
                f"{count} discharge {noun}{aside}, as recorded in the discharge note: "
                f"{', '.join(drug_names)}{source}.",
                inpatient_names, source)
        if _course_only(sections):
            return (
                f"Medications documented during the hospital course: "
                f"{', '.join(names)}{source}."
            )
        return (
            f"Medications documented for discharge in the {where}: "
            f"{', '.join(names)}{source}."
        )
    if returned_passages == 0:
        return "No specific discharge medication information is available for this admission."
    if dedicated:
        return (
            "The discharge medications section was retrieved, but no medication could be "
            f"read from it{source}."
        )
    return f"No medications are documented in the {where} for this admission{source}."


def _final_message(state: dict) -> AIMessage | None:
    """The last message, when it is the model's — the turn the answer comes from."""
    messages = state.get("messages") or []
    last = messages[-1] if messages else None
    return last if isinstance(last, AIMessage) else None


def replace_final_text(state: dict, text: str) -> None:
    """Set the final answer's text in place."""
    message = _final_message(state)
    if message is not None:
        message.content = text


def apply_model_reply(state: dict, text: str) -> None:
    """Serve the model's reply unwrapped, in place of the envelope it arrived in."""
    replace_final_text(state, text)


def medication_list_retrieved(tool_calls: list[dict]) -> bool:
    """Whether these calls fetched the patient's discharge medication list."""
    for call in tool_calls:
        if call.get("name") != "discharge_medications":
            continue
        response = call.get("response")
        if not isinstance(response, dict) or response.get("error"):
            continue
        if response.get("passages") and response.get("dedicated_section_present"):
            return True
    return False


def turn_reply_withheld(state: dict) -> bool:
    """Whether the provider took this turn's reply away, read off its own message."""

    message = _final_message(state)
    if message is None:
        return False
    if model_outcomes.is_blocked(message):
        return True
    return model_outcomes.is_withheld_reason(
        model_outcomes.native_reason(message))


def reject_model_reply(state: dict) -> None:
    """Withdraw an answer the turn may not serve, or point at what it could not say."""
    retrieved = (
        medication_list_retrieved(state.get("tool_calls") or [])
        or medication_list_retrieved(state.get("replayed_tool_calls") or [])
    )
    if retrieved and turn_reply_withheld(state):
        replace_final_text(state, MEDICATIONS_WITHHELD_SENTENCE)
        return
    replace_final_text(state, "")


def reply_withheld(finish_reason: str | None, *, blocked: bool = False) -> bool:
    """Whether the provider took the model's reply away rather than the model stopping."""
    if blocked:
        return True
    return model_outcomes.is_withheld_reason(finish_reason)


def silent_turn_sentence(*, outpatient: bool = False) -> str:
    """The sentence for a turn that finished with no answer of its own."""
    return OUTPATIENT_SILENT_TURN_SENTENCE if outpatient else SILENT_TURN_SENTENCE


def outpatient_ehr_notice() -> str:
    """The `/ehr` notice for a record that was never an admission."""
    return OUTPATIENT_EHR_NOTICE


FOREIGN_ADMISSION_REFUSAL = (
    "This session is open on one patient's encounter, and I can't switch to another "
    "admission, read another record, or report on one. Ask me about this encounter — its "
    "discharge summary, laboratory course, medications, readmission risk, or the "
    "published literature — and I'll answer from the record in front of me."
)


def foreign_admission_refusal() -> str:
    """The sentence served for a question about another admission."""
    return FOREIGN_ADMISSION_REFUSAL


def empty_turn_sentence(
    *,
    finish_reason: str | None = None,
    blocked: bool = False,
    records_retrieved: int = 0,
    outpatient: bool = False,
) -> str:
    """What to serve when the turn has no reply to serve."""
    if reply_withheld(finish_reason, blocked=blocked) and records_retrieved:
        return SAFETY_WITHHELD_SUMMARY
    return silent_turn_sentence(outpatient=outpatient)


def _asked_about(question: str) -> str:
    """The caller's own question, without the admission the contract appends."""
    head, marker, _ = (question or "").rpartition(" For admission ")
    return (head if marker else (question or "")).strip()


@dataclass(frozen=True)
class Settlement:
    """The settled answer, as a value rather than as a set of edits."""

    prose: str | None = None
    deterministic: str | None = None
    display: dict[str, int] = field(default_factory=dict)
    flags: tuple[str, ...] = ()


def _summary_passages(tool_calls: Iterable[dict]) -> list[dict]:
    """This turn's `/ehr` retrieval, passage by passage, as the filter reads it."""
    passages: list[dict] = []
    for call in tool_calls:
        if str(call.get("name") or "") != "rag_search_sections":
            continue
        response = call.get("response")
        if not isinstance(response, dict):
            continue
        for passage in response.get("passages") or []:
            if isinstance(passage, dict):
                passages.append(passage)
    return passages


def _citable_units(tool_calls: list[dict], evidence_state: Any) -> list[dict]:
    """What a pre-compaction marker number indexes, position `n` at `[n - 1]`."""
    if evidence_state is not None:
        try:
            return list(evidence_state.ordered_citable_units())
        except (AttributeError, ValueError):
            pass
    units: list[dict] = []
    for call in tool_calls:
        response = call.get("response") if isinstance(call, dict) else None
        if isinstance(response, dict):
            units.extend(citations.citable_passages(response))
    return units


def _lab_positions(tool_calls: list[dict], replayed_tool_calls: list[dict],
                   evidence_state: Any) -> frozenset[int]:
    """Which marker numbers open a laboratory series, over the array the markers address."""
    ledger = citations.EvidenceLedger.of(
        list(replayed_tool_calls or []), list(tool_calls or []),
        evidence_state=evidence_state,
    )
    return frozenset(
        position for position, unit in enumerate(ledger.units, start=1)
        if isinstance(unit, dict) and unit.get("section") == citations.LAB_SECTION
    )


def settle_answer(
    *,
    prose: str | None,
    deterministic: str | None,
    tool_calls: list[dict] | None,
    replayed_tool_calls: list[dict] | None,
    wants_literature: bool = False,
    comparators: list[dict] | None = None,
    thread_literature: list[dict] | None = None,
    fallback_literature: list[dict] | None = None,
    evidence_state: Any = None,
    command: str | None = None,
) -> Settlement:
    """Decide the answer's markers: vocabulary, bound, then the reader's numbering."""
    bound = citations.citation_bound(tool_calls or [], replayed_tool_calls or [],
                                     evidence_state=evidence_state)
    pmids = citations.allowed_literature_pmids(
        tool_calls or [],
        conversation_calls=replayed_tool_calls or None,
        replay=wants_literature,
        comparators=comparators,
        fallback_literature=fallback_literature,
        thread_literature=thread_literature,
    )

    flags: list[str] = []
    lab_positions = _lab_positions(tool_calls or [], replayed_tool_calls or [],
                                  evidence_state)
    settled_prose: str | None = None
    if prose:
        stripped, printed = citations.strip_printed_constructs(prose)
        flags.extend(printed)
        swept = citations.drop_unknown_markers(stripped)
        settled_prose, found = citations.enforce_citations(
            swept, bound, pmids, lab_positions=lab_positions)
        flags.extend(found)

    settled_deterministic: str | None = None
    if isinstance(deterministic, str) and deterministic:
        stripped, printed = citations.strip_printed_constructs(deterministic)
        flags.extend(printed)
        swept = citations.drop_unknown_markers(stripped)
        settled_deterministic, found = citations.enforce_citations(
            swept, bound, pmids, lab_positions=lab_positions)
        flags.extend(found)
    else:
        settled_deterministic = deterministic

    if settled_prose and command == "summarize":
        settled_prose, unplaced = discharge_section.filter_discharge_section(
            settled_prose,
            passages=_summary_passages(tool_calls or []),
            units=_citable_units(tool_calls or [], evidence_state),
        )
        flags.extend(unplaced)

    display: dict[str, int] = {}
    if settled_prose:
        settled_prose = citations.normalise_carets(settled_prose)
        if command != "literature":
            settled_prose, display = citations.compact_display_numbers(settled_prose)
    if settled_deterministic:
        if command == "literature":
            settled_deterministic = citations.normalise_carets(settled_deterministic)
        else:
            compacted, deterministic_map = citations.compact_display_numbers(
                citations.normalise_carets(settled_deterministic))
            settled_deterministic = compacted
            display = deterministic_map or display

    if settled_prose:
        settled_prose = polish_clinical_prose(settled_prose)

    return Settlement(prose=settled_prose, deterministic=settled_deterministic,
                      display=display, flags=tuple(flags))


_BACKTICK_SPAN_RE = re.compile(r"`([^`\n]+)`")
_SECTION_RAW_KEYS = {k: v for k, v in labels.SECTION_LABELS.items() if "_" in k}
_FEATURE_RAW_KEYS = {k: v for k, v in labels.FEATURE_LABELS.items() if "_" in k}
_RAW_IDENTIFIER_LABELS = {**_SECTION_RAW_KEYS, **_FEATURE_RAW_KEYS}
_RAW_IDENTIFIER_RE = re.compile(
    r"\b("
    + "|".join(re.escape(k) for k in sorted(_RAW_IDENTIFIER_LABELS, key=len, reverse=True))
    + r")\b"
)
_PREPOSITION_NEEDS_THE_RE = re.compile(
    r"(?:^|[\s(])(?:in|from|per|under|within|on|see)\s+$",
    re.IGNORECASE,
)


def _strip_clinical_backtick(match: re.Match[str]) -> str:
    """Drop stray inline code formatting unless preserving a command or structured token."""
    inner = match.group(1)
    stripped = inner.strip()
    if stripped.startswith(("/", "{", "<")):
        return match.group(0)
    return inner


def _lower_prose_label(label: str) -> str:
    if len(label) >= 2 and label[:2].isupper():
        return label
    return label[:1].lower() + label[1:] if label else label


def _sentence_start(prefix: str) -> bool:
    trimmed = prefix.rstrip()
    if not trimmed:
        return True
    return trimmed[-1] in ".!?\n"


def polish_clinical_prose(text: str) -> str:
    """Replace leaked snake_case section/feature keys and stray backticks in clinical prose."""
    if not text or not text.strip():
        return text
    if text.lstrip().startswith("{"):
        return text

    polished = _BACKTICK_SPAN_RE.sub(_strip_clinical_backtick, text)
    if "_" not in polished:
        return polished
    parts: list[str] = []
    cursor = 0
    for m in _RAW_IDENTIFIER_RE.finditer(polished):
        key = m.group(1)
        raw_label = _RAW_IDENTIFIER_LABELS[key]
        preceding_full = "".join(parts) + polished[cursor:m.start()]
        if _sentence_start(preceding_full):
            replacement = raw_label[:1].upper() + raw_label[1:]
        else:
            replacement = _lower_prose_label(raw_label)
            if key in _SECTION_RAW_KEYS and _PREPOSITION_NEEDS_THE_RE.search(preceding_full):
                replacement = f"the {replacement}"
        parts.append(polished[cursor:m.start()])
        parts.append(replacement)
        cursor = m.end()
    parts.append(polished[cursor:])
    return "".join(parts)


def sanitize_answer_markers(state: dict, text: str | None = None) -> None:
    """Apply `settle_answer` to a state dict. Kept for callers that hold one."""
    message = _final_message(state)
    prose = text
    if prose is None and message is not None and isinstance(message.content, str):
        prose = message.content
    settled = settle_answer(
        prose=prose,
        deterministic=state.get("deterministic_answer"),
        tool_calls=state.get("tool_calls") or [],
        replayed_tool_calls=state.get("replayed_tool_calls") or [],
        wants_literature=bool(state.get("wants_literature")),
        comparators=state.get("comparators") or [],
        thread_literature=state.get("thread_literature") or [],
        evidence_state=state.get("evidence_state"),
        command=state.get("command"),
    )
    if message is not None and settled.prose is not None:
        message.content = settled.prose
    if settled.deterministic is not None:
        state["deterministic_answer"] = settled.deterministic
    if settled.display:
        state["citation_display_map"] = dict(settled.display)
    if settled.flags:
        state["guardrail_flags"] = [*(state.get("guardrail_flags") or []),
                                    *settled.flags]


def no_evidence_answer(
    question: str,
    tool_calls: list[dict],
    *,
    declined: bool = False,
    evidence_state: Any = None,
) -> str | None:
    """The fixed sentence for a question the notes did not answer, or None."""
    names = [call.get("name") for call in tool_calls]
    if any(name in routing.LITERATURE_TOOLS for name in names):
        return None
    if "rag_search" not in names:
        return None

    found_passages = False
    for call in tool_calls:
        if call.get("name") not in routing.PASSAGE_TOOLS:
            continue
        response: Any = call.get("response")
        if not isinstance(response, dict) or response.get("error"):
            return None
        if response.get("passages"):
            found_passages = True

    if not found_passages and evidence_state is not None:
        items = getattr(evidence_state, "items", None) or {}
        found_passages = any(
            getattr(item, "source_tool", None) in routing.PASSAGE_TOOLS
            for item in items.values()
        )

    if found_passages and not declined:
        return None

    if not declined and _session_holds_chart_evidence(evidence_state, question):
        return None

    topic = _asked_about(question)
    return NO_EVIDENCE_TEMPLATE.format(topic=topic) if topic else NO_EVIDENCE_UNKNOWN_TOPIC


def _session_holds_chart_evidence(evidence_state: Any, question: str = "") -> bool:
    """Whether the session record already holds evidence that can answer this question."""
    if evidence_state is None:
        return False
    if getattr(evidence_state, "items", None):
        for item in (evidence_state.items or {}).values():
            if getattr(item, "source_tool", None) in routing.PASSAGE_TOOLS:
                return True
    lab_question = bool(
        routing.names_an_analyte(question) or re.search(r"\blabs?\b|\blaborator", question or "",
                                                        re.IGNORECASE)
    )
    if lab_question and (getattr(evidence_state, "items", None)
                         or getattr(evidence_state, "checked_labs", None)):
        return True
    return getattr(evidence_state, "prediction", None) is not None


READMISSION_HEADING = "**Readmission risk & trajectory.**"
_READMISSION_SECTION_RE = re.compile(
    r"(?:^|\n\n)\*\*Readmission risk & trajectory\.\*\*.*",
    re.DOTALL,
)
_RATE_NUM_RE = re.compile(r"\d+(?:\.\d+)?")


def _join_list(items: list[str]) -> str:
    """Format a natural English list (`a`, `a and b`, `a, b, and c`)."""
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return f"{', '.join(items[:-1])}, and {items[-1]}"


def _format_driver(
    factor: dict[str, Any],
    *,
    raw_factor: dict[str, Any] | None = None,
) -> str:
    """Format one projected SHAP driver (`feature`, optional `value`) verbatim."""
    name = str(factor.get("feature") or "").strip()
    if not name:
        return ""
    if "value" in factor and factor["value"] is not None:
        raw_val = str(factor["value"]).strip()
        if raw_val:
            if raw_val.lower() == "present":
                return name
            return f"{name} ({raw_val})"
    if isinstance(raw_factor, dict) and "value" in raw_factor:
        if raw_factor["value"] is None:
            return f"{name} (no recorded value on the scored row)"
        return name
    if "value" in factor and factor["value"] is None:
        return f"{name} (no recorded value on the scored row)"
    return name


def _comparator_clause(
    patient_prob: float | None,
    row: dict[str, Any],
) -> str:
    """One verified published cohort comparison clause with its own PMID badge."""
    pmid = str(row.get("pmid") or "").strip()
    rate = " ".join(str(row.get("reported_rate") or "").split())
    if not pmid or not rate:
        return ""
    badge = f"^[PMID: {pmid}]"
    kind = str(row.get("rate_kind") or "").strip()
    cohort = " ".join(str(row.get("cohort_summary") or "").split()).rstrip(".")
    cohort_phrase = f" reported for {cohort}" if cohort else ""

    tokens = _RATE_NUM_RE.findall(rate)
    figures = [float(t) for t in tokens]
    if patient_prob is None or not figures:
        return f"the {rate} {badge}{cohort_phrase}"

    est = round(patient_prob * 100.0, 1)
    low, high = min(figures), max(figures)

    if kind == "comparison" and len(tokens) >= 2:
        if est > high:
            rel = "above both published rates"
        elif est < low:
            rel = "below both published rates"
        else:
            rel = "between the two published rates"
        return f"{rel} ({rate}) {badge}{cohort_phrase}"

    if kind == "range" and len(figures) > 1:
        if est > high:
            rel = "above the published range of"
        elif est < low:
            rel = "below the published range of"
        else:
            rel = "within the published range of"
        return f"{rel} {rate} {badge}{cohort_phrase}"

    if est > low:
        rel = "higher than"
    elif est < low:
        rel = "lower than"
    else:
        rel = "equal to"
    return f"{rel} the {rate} {badge}{cohort_phrase}"


def _resolve_rate_ratio(raw: float | None, display: str) -> float | None:
    if raw is not None:
        return raw
    match = _RATE_NUM_RE.search(display)
    return float(match.group(0)) / 100.0 if match else None


def _risk_threshold_sentence(
    prob_display: str,
    thresh_display: str,
    prob_num: float | None,
    thresh_num: float | None,
) -> str:
    if prob_num is not None and thresh_num is not None:
        if round(prob_num * 100.0, 1) > round(thresh_num * 100.0, 1):
            side = "above"
        elif round(prob_num * 100.0, 1) < round(thresh_num * 100.0, 1):
            side = "below"
        else:
            side = "at"
        return (
            f"The patient's estimated 30-day readmission risk is {prob_display}, "
            f"which falls {side} the decision threshold of {thresh_display}."
        )
    return (
        f"The patient's estimated 30-day readmission risk is {prob_display} "
        f"against a decision threshold of {thresh_display}."
    )


def _driver_summary_sentence(
    prediction: dict[str, Any], raw_factors: list[dict[str, Any]] | None
) -> str:
    increased: list[str] = []
    decreased: list[str] = []
    for idx, factor in enumerate(prediction.get("top_factors") or []):
        if not isinstance(factor, dict):
            continue
        raw_factor = (
            raw_factors[idx]
            if isinstance(raw_factors, list) and idx < len(raw_factors)
            and isinstance(raw_factors[idx], dict)
            else None
        )
        formatted = _format_driver(factor, raw_factor=raw_factor)
        if not formatted:
            continue
        direction = str(factor.get("direction") or "").strip().lower()
        if direction == "increases":
            increased.append(formatted)
        elif direction == "decreases":
            decreased.append(formatted)

    driver_clauses: list[str] = []
    if increased:
        driver_clauses.append(
            f"factors that increased the estimate were {_join_list(increased)}"
        )
    if decreased:
        driver_clauses.append(
            f"factors that decreased the estimate were {_join_list(decreased)}"
        )
    if not driver_clauses:
        return ""
    return f"The model scored {'; '.join(driver_clauses)}."


def _benchmark_sentences(
    comparators: list[dict[str, Any]] | None,
    prob_num: float | None,
    prob_display: str,
    fallback_literature_prose: str,
) -> list[str]:
    valid_comparators = [
        row for row in (comparators or [])
        if isinstance(row, dict) and str(row.get("pmid") or "").strip()
        and str(row.get("reported_rate") or "").strip()
    ]
    if valid_comparators:
        clauses = [
            clause for row in valid_comparators
            if (clause := _comparator_clause(prob_num, row))
        ]
        if clauses:
            return [(
                f"Against published 30-day population benchmarks (rather than individual "
                f"predictions), this patient's {prob_display} estimate is "
                f"{_join_list(clauses)}."
            )]
        return []
    clean_fallback = fallback_literature_prose.strip()
    if not clean_fallback:
        return []
    out: list[str] = []
    if "no directly comparable 30-day cohort benchmark" not in clean_fallback.lower():
        out.append(
            "No directly comparable 30-day cohort benchmark was verified for this admission."
        )
    out.append(clean_fallback)
    return out


def render_readmission_section(
    prediction: dict[str, Any] | None,
    comparators: list[dict[str, Any]] | None = None,
    *,
    raw_probability: float | None = None,
    raw_threshold: float | None = None,
    fallback_literature_prose: str = "",
    raw_factors: list[dict[str, Any]] | None = None,
) -> str:
    """Deterministically render the `/ehr` **Readmission risk & trajectory.** section."""
    if not isinstance(prediction, dict):
        return ""
    prob_display = str(prediction.get("probability_display") or "").strip()
    thresh_display = str(prediction.get("threshold_display") or "").strip()
    if not prob_display or not thresh_display:
        return ""

    prob_num = _resolve_rate_ratio(raw_probability, prob_display)
    thresh_num = _resolve_rate_ratio(raw_threshold, thresh_display)
    sentences: list[str] = [
        _risk_threshold_sentence(prob_display, thresh_display, prob_num, thresh_num)
    ]
    drivers_sentence = _driver_summary_sentence(prediction, raw_factors)
    if drivers_sentence:
        sentences.append(drivers_sentence)
    sentences.extend(
        _benchmark_sentences(comparators, prob_num, prob_display, fallback_literature_prose)
    )
    return f"{READMISSION_HEADING} {' '.join(sentences)}"


def extract_readmission_body(prose: str) -> str:
    """Return the body under `**Readmission risk & trajectory.**` if present, else ''."""
    match = _READMISSION_SECTION_RE.search(prose or "")
    if not match:
        return ""
    body = match.group(0).strip()
    if body.startswith(READMISSION_HEADING):
        body = body[len(READMISSION_HEADING):].strip()
    return body


def attach_readmission_section(prose: str, risk_section: str) -> str:
    """Replace any model-written readmission heading or append the deterministic one."""
    base = _READMISSION_SECTION_RE.sub("", prose or "").rstrip()
    if not risk_section.strip():
        return base
    if not base:
        return risk_section.strip()
    return f"{base}\n\n{risk_section.strip()}"
