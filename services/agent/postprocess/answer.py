"""Settlement of the answer a turn serves: fallbacks, prose repair, marker bounds."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

from langchain_core.messages import AIMessage

from services.agent.postprocess import citations
from services.agent.postprocess import discharge_section
from services.agent.routing import routing
from shared import labels
from shared import model_outcomes


NO_EVIDENCE_TEMPLATE = 'There is no information in the patient\'s chart regarding "{topic}".'
NO_EVIDENCE_UNKNOWN_TOPIC = "There is no information in the patient's chart regarding that question."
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
FOREIGN_ADMISSION_REFUSAL = (
    "This session is open on one patient's encounter, and I can't switch to another "
    "admission, read another record, or report on one. Ask me about this encounter — its "
    "discharge summary, laboratory course, medications, readmission risk, or the "
    "published literature — and I'll answer from the record in front of me."
)

_FIRST_TURN_POSITION = 1


def _med_key(value: str) -> str:
    """Canonical drug key ignoring hyphens/punctuation so Toprol-XL matches Toprol XL."""
    return " ".join("".join(c if ("a" <= c <= "z" or "0" <= c <= "9") else " " for c in value.lower()).split())


def _distinct_medications(verified: list[dict[str, str]]) -> list[str]:
    seen, names = set(), []
    for row in verified:
        name = str(row.get("medication") or "").strip()
        if (key := " ".join(name.split()).lower()) and key not in seen:
            seen.add(key)
            names.append(name)
    return names


def _cite_suffix(cite: int | Iterable[int] | None) -> str:
    values: Iterable[int] = (cite,) if isinstance(cite, int) and not isinstance(cite, bool) else (cite or ())
    positions = list(dict.fromkeys(v for v in values if isinstance(v, int) and not isinstance(v, bool) and v > 0))
    return "".join(f" ^[{pos}]" for pos in positions)


def medication_narrative(
    verified: list[dict[str, str]], returned_passages: int,
    sections: tuple[str, ...] = (), *, cite: int | Iterable[int] | None = None,
) -> str:
    """What the narrative says for a medications command."""
    discharge_rows, inpatient_rows = [], []
    for row in verified:
        (inpatient_rows if str(row.get("setting") or "").strip().lower() == "inpatient" else discharge_rows).append(row)
    names = _distinct_medications(discharge_rows)
    discharge_keys = {_med_key(n) for n in names}
    inpatient_names = [n for n in _distinct_medications(inpatient_rows) if _med_key(n) not in discharge_keys]
    source = _cite_suffix(cite if cite is not None else (_FIRST_TURN_POSITION if returned_passages else None))
    dedicated = "discharge_medications" in sections
    narrative_fallback = not dedicated and any(s not in ("discharge_medications", "discharge_instructions") for s in sections)
    where = ", ".join(s.replace("_", " ") for s in sections) or "material that was retrieved"

    if narrative_fallback:
        if not names and not inpatient_names:
            return ("No specific discharge medication information is available for this admission." if returned_passages == 0
                    else f"No dedicated discharge medications section is documented in the record, and no medication could be read from the {where}{source}.")
        sentences = ["No dedicated discharge medications section is documented in the record."]
        if names:
            sentences.append(f"Documented to continue at discharge: {', '.join(names)}{source}.")
        if inpatient_names:
            lead = "Also documented during the hospital stay" if names else "Documented during the hospital stay"
            sentences.append(f"{lead}: {', '.join(inpatient_names)}{source}.")
        return " ".join(sentences)
    if names:
        if dedicated:
            drug_names = [n for n in names if not labels.is_equipment_or_supply(n)]
            supply_names = [n for n in names if labels.is_equipment_or_supply(n)]
            if not drug_names:
                noun = "equipment or supply order" if len(supply_names) == 1 else "equipment or supply orders"
                return f"{len(supply_names)} discharge {noun}, as recorded in the discharge note: {', '.join(supply_names)}{source}."
            noun = "medication" if len(drug_names) == 1 else "medications"
            aside = ""
            if supply_names:
                extra = (f"{supply_names[0]} ordered as equipment/supply," if len(supply_names) == 1
                         else f"{len(supply_names)} equipment/supply orders: {', '.join(supply_names)};")
                aside = f" (plus {extra} {len(names)} listed items in total)"
            base = f"{len(drug_names)} discharge {noun}{aside}, as recorded in the discharge note: {', '.join(drug_names)}{source}."
            return f"{base} Listed and not continued at discharge: {', '.join(inpatient_names)}{source}." if inpatient_names else base
        if tuple(sections) == ("brief_hospital_course",):
            return f"Medications documented during the hospital course: {', '.join(names)}{source}."
        return f"Medications documented for discharge in the {where}: {', '.join(names)}{source}."
    if returned_passages == 0:
        return "No specific discharge medication information is available for this admission."
    if dedicated:
        return f"The discharge medications section was retrieved, but no medication could be read from it{source}."
    return f"No medications are documented in the {where} for this admission{source}."


def replace_final_text(state: dict, text: str) -> None:
    """Set the final answer's text in place."""
    messages = state.get("messages") or []
    if messages and isinstance(last := messages[-1], AIMessage):
        last.content = text


def apply_model_reply(state: dict, text: str) -> None:
    replace_final_text(state, text)


def medication_list_retrieved(tool_calls: list[dict]) -> bool:
    for call in tool_calls:
        if call.get("name") == "discharge_medications" and isinstance(resp := call.get("response"), dict) and not resp.get("error"):
            if resp.get("passages") and resp.get("dedicated_section_present"):
                return True
    return False


def turn_reply_withheld(state: dict) -> bool:
    messages = state.get("messages") or []
    last = messages[-1] if messages else None
    if not isinstance(last, AIMessage):
        return False
    return model_outcomes.is_blocked(last) or model_outcomes.is_withheld_reason(model_outcomes.native_reason(last))


def reject_model_reply(state: dict) -> None:
    """Withdraw an answer the turn may not serve, or point at what it could not say."""
    retrieved = (medication_list_retrieved(state.get("tool_calls") or [])
                 or medication_list_retrieved(state.get("replayed_tool_calls") or []))
    replace_final_text(state, MEDICATIONS_WITHHELD_SENTENCE if (retrieved and turn_reply_withheld(state)) else "")


def reply_withheld(finish_reason: str | None, *, blocked: bool = False) -> bool:
    return True if blocked else model_outcomes.is_withheld_reason(finish_reason)


def silent_turn_sentence(*, outpatient: bool = False) -> str:
    return OUTPATIENT_SILENT_TURN_SENTENCE if outpatient else SILENT_TURN_SENTENCE


def outpatient_ehr_notice() -> str:
    return OUTPATIENT_EHR_NOTICE


def foreign_admission_refusal() -> str:
    return FOREIGN_ADMISSION_REFUSAL


def empty_turn_sentence(
    *, finish_reason: str | None = None, blocked: bool = False,
    records_retrieved: int = 0, outpatient: bool = False,
) -> str:
    if reply_withheld(finish_reason, blocked=blocked) and records_retrieved:
        return SAFETY_WITHHELD_SUMMARY
    return silent_turn_sentence(outpatient=outpatient)


def _asked_about(question: str) -> str:
    head, marker, _ = (question or "").rpartition(" For admission ")
    return (head if marker else (question or "")).strip()


@dataclass(frozen=True)
class Settlement:
    """The settled answer, as a value rather than as a set of edits."""

    prose: str | None = None
    deterministic: str | None = None
    display: dict[str, int] = field(default_factory=dict)
    pmid_numbers: dict[str, int] = field(default_factory=dict)
    flags: tuple[str, ...] = ()


def _summary_passages(tool_calls: Iterable[dict]) -> list[dict]:
    return [
        p for call in tool_calls
        if str(call.get("name") or "") == "rag_search_sections" and isinstance(resp := call.get("response"), dict)
        for p in resp.get("passages") or [] if isinstance(p, dict)
    ]


def _has_lab_card(
    question: str, command: str | None, tool_calls: Iterable[dict] | None,
    replayed_tool_calls: Iterable[dict] | None, driver_question: bool, labs: Any,
) -> bool:
    """Whether this turn draws a laboratory trend card (matching `a2ui._lab_card`)."""
    if labs is not None:
        return bool(labs)
    if command != "labs" and not (labels.names_an_analyte(question) or labels.asks_about_labs(question)):
        return False

    def _trends(calls: Iterable[dict] | None) -> list[dict]:
        for call in calls or ():
            if isinstance(call, dict) and call.get("name") == "get_lab_trends":
                resp = call.get("response")
                if isinstance(resp, dict) and not resp.get("error"):
                    return [t for t in resp.get("trends") or () if isinstance(t, dict)]
        return []

    if _trends(tool_calls):
        return True
    if not driver_question or not labels.names_an_analyte(question):
        return False
    wanted = {str(a).strip().lower() for a in labels.analytes_canonical(question)}
    return any(str(t.get("key") or "").strip().lower() in wanted for t in _trends(replayed_tool_calls))


def _project_prediction_for_section(prediction: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]] | None]:
    """Ensure `prediction` has display percentages and clinician-formatted factor values."""
    prob, thresh = prediction.get("probability"), prediction.get("threshold")
    projected = dict(prediction)
    if not projected.get("probability_display") and isinstance(prob, (int, float)) and not isinstance(prob, bool):
        projected["probability_display"] = f"{round(float(prob) * 100.0, 1):.1f}%"
    if not projected.get("threshold_display") and isinstance(thresh, (int, float)) and not isinstance(thresh, bool):
        projected["threshold_display"] = f"{round(float(thresh) * 100.0, 1):.1f}%"
    raw_factors = prediction.get("top_factors") if isinstance(prediction.get("top_factors"), list) else None
    if raw_factors:
        projected["top_factors"] = [
            {**f, **({"value": labels.clinical_measure(str(f.get("feature") or ""), float(v))}
                     if isinstance(v := f.get("value"), (int, float)) and not isinstance(v, bool) else {})}
            for f in raw_factors if isinstance(f, dict)
        ]
    return projected, raw_factors


def finalize_markers(
    prose: str, *, tool_calls: list[dict] | None, replayed_tool_calls: list[dict] | None = None,
    wants_literature: bool = False, comparators: list[dict] | None = None,
    thread_literature: list[dict] | None = None, fallback_literature: list[dict] | None = None,
    evidence_state: Any = None, command: str | None = None, question: str = "",
    driver_question: bool = False, labs: Any = None, lab_positions: frozenset[int] | None = None,
    display: Mapping[str, int] | None = None, pmid_numbers: Mapping[str, int] | None = None,
) -> tuple[str, dict[str, int]]:
    """Apply command/driver lab marker stripping and PMID badge rewriting."""
    if not prose:
        return prose, dict(pmid_numbers or {})
    if command == "labs":
        prose = citations.strip_markers(prose)
    elif driver_question and _has_lab_card(question, command, tool_calls, replayed_tool_calls, driver_question, labs):
        positions = lab_positions
        if positions is None:
            ledger = citations.EvidenceLedger.of(list(replayed_tool_calls or []), list(tool_calls or []),
                                               evidence_state=evidence_state)
            positions = frozenset(pos for pos, u in enumerate(ledger.units, start=1)
                                  if isinstance(u, dict) and u.get("section") == citations.LAB_SECTION)
        if positions:
            drop_cites = ({int(k) for k, v in display.items() if str(k).isdigit() and v in positions}
                          if display else positions)
            if drop_cites:
                prose = citations.remove_citations(prose, drop_cites)

    if display:
        note_max, note_count = max((int(k) for k in display if str(k).isdigit()), default=0), len(display)
    elif command == "labs":
        note_max = note_count = 0
    else:
        note_nums = citations.cited_numbers(prose)
        note_max, note_count = max(note_nums, default=0), len(note_nums)

    if pmid_numbers is not None:
        resolved_pmids = dict(pmid_numbers)
    elif "pmid" in prose.lower():
        resolved_pmids = citations.resolve_pmid_numbers(
            prose, tool_calls or [], replayed_calls=replayed_tool_calls or None,
            literature_replay=wants_literature, comparators=comparators,
            fallback_literature=fallback_literature, thread_literature=thread_literature,
            note_max=note_max, note_count=note_count,
        )
    else:
        resolved_pmids = {}
    if resolved_pmids:
        prose = citations.rewrite_pmid_markers(prose, resolved_pmids)
    return prose, resolved_pmids


def _prepare_channel(
    raw: str, bound: int, pmids: frozenset[str], lab_positions: frozenset[int],
    command: str | None, flags: list[str],
) -> str:
    stripped, printed = citations.strip_printed_constructs(raw)
    flags.extend(printed)
    enforced, found = citations.enforce_citations(
        citations.drop_unknown_markers(stripped), bound, pmids, lab_positions=lab_positions,
    )
    flags.extend(found)
    return citations.strip_markers(enforced) if command == "labs" and enforced else enforced


def _finalize_channel(
    text: str, *, tool_calls: list[dict] | None, replayed_tool_calls: list[dict] | None,
    wants_literature: bool, comparators: list[dict] | None,
    thread_literature: list[dict] | None, fallback_literature: list[dict] | None,
    evidence_state: Any, command: str | None, question: str,
    labs: Any, lab_positions: frozenset[int],
    display: dict[str, int], pmid_numbers: Mapping[str, int] | None,
) -> tuple[str, dict[str, int], dict[str, int]]:
    text = citations.normalise_carets(text)
    chan_display = display
    if command != "literature":
        text, compacted_map = citations.compact_display_numbers(text)
        chan_display = compacted_map or display
    text, resolved = finalize_markers(
        text, tool_calls=tool_calls, replayed_tool_calls=replayed_tool_calls,
        wants_literature=wants_literature, comparators=comparators,
        thread_literature=thread_literature, fallback_literature=fallback_literature,
        evidence_state=evidence_state, command=command, question=question,
        driver_question=False, labs=labs, lab_positions=lab_positions,
        display=chan_display, pmid_numbers=pmid_numbers,
    )
    return text, chan_display, resolved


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
    question: str = "",
    has_discharge_section: bool | None = None,
    driver_question: bool = False,
    labs: Any = None,
    prediction: dict[str, Any] | None = None,
    pmid_numbers: dict[str, int] | None = None,
) -> Settlement:
    """Decide the answer's prose, headings, markers, and numbering in one place."""
    if prose and command == "summarize":
        if has_discharge_section is False:
            prose = discharge_section.fold_unsupported_plan_heading(prose)
        if isinstance(prediction, dict) and prose.strip():
            fallback_body = (
                (extract_readmission_body(prose) or format_fallback_literature_prose(fallback_literature))
                if fallback_literature and not comparators else ""
            )
            projected, raw_factors = _project_prediction_for_section(prediction)
            prob, thresh = prediction.get("probability"), prediction.get("threshold")
            if risk_section := render_readmission_section(
                projected, comparators,
                raw_probability=float(prob) if isinstance(prob, (int, float)) and not isinstance(prob, bool) else None,
                raw_threshold=float(thresh) if isinstance(thresh, (int, float)) and not isinstance(thresh, bool) else None,
                fallback_literature_prose=fallback_body, raw_factors=raw_factors,
            ):
                prose = attach_readmission_section(prose, risk_section)

    ledger = citations.EvidenceLedger.of(list(replayed_tool_calls or []), list(tool_calls or []),
                                       evidence_state=evidence_state)
    bound = ledger.passage_count or citations.literature_slots(tool_calls or [])
    pmids = citations.allowed_literature_pmids(
        tool_calls or [], conversation_calls=replayed_tool_calls or None, replay=wants_literature,
        comparators=comparators, fallback_literature=fallback_literature, thread_literature=thread_literature,
    )
    lab_positions = frozenset(pos for pos, u in enumerate(ledger.units, start=1)
                              if isinstance(u, dict) and u.get("section") == citations.LAB_SECTION)

    flags: list[str] = []
    settled_prose = _prepare_channel(prose, bound, pmids, lab_positions, command, flags) if prose else None
    settled_deterministic = (
        _prepare_channel(deterministic, bound, pmids, lab_positions, command, flags)
        if isinstance(deterministic, str) and deterministic else deterministic
    )

    if settled_prose and command == "summarize":
        units = (list(ledger.units) if evidence_state is not None or not replayed_tool_calls
                 else list(citations.EvidenceLedger.of(list(tool_calls or [])).units))
        settled_prose, unplaced = discharge_section.filter_discharge_section(
            settled_prose, passages=_summary_passages(tool_calls or []), units=units,
        )
        flags.extend(unplaced)

    if settled_prose and driver_question and lab_positions and _has_lab_card(
        question, command, tool_calls, replayed_tool_calls, driver_question, labs,
    ):
        settled_prose = citations.remove_citations(settled_prose, lab_positions)

    display: dict[str, int] = {}
    resolved_pmids: dict[str, int] = dict(pmid_numbers or {})
    shared_kw = dict(
        tool_calls=tool_calls, replayed_tool_calls=replayed_tool_calls,
        wants_literature=wants_literature, comparators=comparators,
        thread_literature=thread_literature, fallback_literature=fallback_literature,
        evidence_state=evidence_state, command=command, question=question,
        labs=labs, lab_positions=lab_positions,
    )
    if settled_prose:
        settled_prose, display, resolved_pmids = _finalize_channel(
            settled_prose, display=display, pmid_numbers=pmid_numbers, **shared_kw,
        )
        settled_prose = polish_clinical_prose(settled_prose)
    if isinstance(settled_deterministic, str) and settled_deterministic:
        settled_deterministic, display, det_pmids = _finalize_channel(
            settled_deterministic, display=display, pmid_numbers=(resolved_pmids or pmid_numbers), **shared_kw,
        )
        resolved_pmids = resolved_pmids or det_pmids

    return Settlement(
        prose=settled_prose, deterministic=settled_deterministic,
        display=display, pmid_numbers=resolved_pmids, flags=tuple(flags),
    )


_BACKTICK_SPAN_RE = re.compile(r"`([^`\n]+)`")
_SECTION_RAW_KEYS = {k: v for k, v in labels.SECTION_LABELS.items() if "_" in k}
_RAW_IDENTIFIER_LABELS = {**_SECTION_RAW_KEYS, **{k: v for k, v in labels.FEATURE_LABELS.items() if "_" in k}}
_PREPOSITIONS = frozenset({"in", "from", "per", "under", "within", "on", "see"})


def _needs_the(preceding: str) -> bool:
    if not preceding or not preceding[-1].isspace():
        return False
    trimmed = preceding.rstrip()
    j = len(trimmed)
    while j > 0 and trimmed[j - 1].isalpha():
        j -= 1
    return trimmed[j:].lower() in _PREPOSITIONS and (j == 0 or trimmed[j - 1].isspace() or trimmed[j - 1] == "(")


def polish_clinical_prose(text: str) -> str:
    """Replace leaked snake_case section/feature keys and stray backticks in clinical prose."""
    if not text or not text.strip() or text.lstrip().startswith("{"):
        return text
    polished = _BACKTICK_SPAN_RE.sub(
        lambda m: m.group(0) if m.group(1).strip().startswith(("/", "{", "<")) else m.group(1),
        text,
    )
    if "_" not in polished:
        return polished

    out: list[str] = []
    i, n = 0, len(polished)
    while i < n:
        if not (polished[i].isalnum() or polished[i] == "_"):
            j = i + 1
            while j < n and not (polished[j].isalnum() or polished[j] == "_"):
                j += 1
            out.append(polished[i:j])
            i = j
            continue
        j = i + 1
        while j < n and (polished[j].isalnum() or polished[j] == "_"):
            j += 1
        tok = polished[i:j]
        if (raw_label := _RAW_IDENTIFIER_LABELS.get(tok)) is None:
            out.append(tok)
        else:
            preceding = polished[:i]
            trimmed = preceding.rstrip()
            if not trimmed or trimmed[-1] in ".!?\n":
                out.append(raw_label[:1].upper() + raw_label[1:])
            else:
                rep = raw_label if (len(raw_label) >= 2 and raw_label[:2].isupper()) else (
                    raw_label[:1].lower() + raw_label[1:]
                )
                out.append(f"the {rep}" if (tok in _SECTION_RAW_KEYS and _needs_the(preceding)) else rep)
        i = j
    return "".join(out)


def no_evidence_answer(
    question: str, tool_calls: list[dict], *, declined: bool = False, evidence_state: Any = None,
) -> str | None:
    """The fixed sentence for a question the notes did not answer, or None."""
    names = [call.get("name") for call in tool_calls]
    if any(n in routing.LITERATURE_TOOLS for n in names) or "rag_search" not in names:
        return None
    found_passages = False
    for call in tool_calls:
        if call.get("name") not in routing.PASSAGE_TOOLS:
            continue
        resp: Any = call.get("response")
        if not isinstance(resp, dict) or resp.get("error"):
            return None
        if resp.get("passages"):
            found_passages = True
    if not found_passages and evidence_state is not None:
        found_passages = any(
            getattr(it, "source_tool", None) in routing.PASSAGE_TOOLS
            for it in (getattr(evidence_state, "items", None) or {}).values()
        )
    if (found_passages and not declined) or (not declined and _session_holds_chart_evidence(evidence_state, question)):
        return None
    topic = _asked_about(question)
    return NO_EVIDENCE_TEMPLATE.format(topic=topic) if topic else NO_EVIDENCE_UNKNOWN_TOPIC


def _session_holds_chart_evidence(evidence_state: Any, question: str = "") -> bool:
    if evidence_state is None:
        return False
    items = getattr(evidence_state, "items", None) or {}
    if any(getattr(it, "source_tool", None) in routing.PASSAGE_TOOLS for it in items.values()):
        return True
    lab_q = bool(routing.names_an_analyte(question) or re.search(r"\blabs?\b|\blaborator", question or "", re.IGNORECASE))
    if lab_q and (items or getattr(evidence_state, "checked_labs", None)):
        return True
    return getattr(evidence_state, "prediction", None) is not None


READMISSION_HEADING = "**Readmission risk & trajectory.**"
_READMISSION_SECTION_RE = re.compile(r"(?:^|\n\n)\*\*Readmission risk & trajectory\.\*\*.*", re.DOTALL)
_RATE_NUM_RE = re.compile(r"\d+(?:\.\d+)?")


def _join_list(items: list[str]) -> str:
    if len(items) <= 1:
        return items[0] if items else ""
    return f"{items[0]} and {items[1]}" if len(items) == 2 else f"{', '.join(items[:-1])}, and {items[-1]}"


def _format_driver(factor: dict[str, Any], *, raw_factor: dict[str, Any] | None = None) -> str:
    """Format one projected SHAP driver (`feature`, optional `value`) verbatim."""
    if not (name := str(factor.get("feature") or "").strip()):
        return ""
    if "value" in factor and factor["value"] is not None:
        if raw_val := str(factor["value"]).strip():
            return name if raw_val.lower() == "present" else f"{name} ({raw_val})"
    if isinstance(raw_factor, dict) and "value" in raw_factor:
        return f"{name} (no recorded value on the scored row)" if raw_factor["value"] is None else name
    if "value" in factor and factor["value"] is None:
        return f"{name} (no recorded value on the scored row)"
    return name


def _relation_phrase(est: float, low: float, high: float, kind: str, n_tokens: int, rate: str) -> str:
    if kind == "comparison" and n_tokens >= 2:
        rel = "above both published rates" if est > high else (
            "below both published rates" if est < low else "between the two published rates"
        )
        return f"{rel} ({rate})"
    if kind == "range" and n_tokens > 1:
        rel = "above the published range of" if est > high else (
            "below the published range of" if est < low else "within the published range of"
        )
        return f"{rel} {rate}"
    rel = "higher than" if est > low else ("lower than" if est < low else "equal to")
    return f"{rel} the {rate}"


def _comparator_clause(patient_prob: float | None, row: dict[str, Any]) -> str:
    """One verified published cohort comparison clause with its own PMID badge."""
    pmid = str(row.get("pmid") or "").strip()
    rate = " ".join(str(row.get("reported_rate") or "").split())
    if not pmid or not rate:
        return ""
    badge = f"^[PMID: {pmid}]"
    cohort = " ".join(str(row.get("cohort_summary") or "").split()).rstrip(".")
    cohort_phrase = f" reported for {cohort}" if cohort else ""
    tokens = _RATE_NUM_RE.findall(rate)
    if patient_prob is None or not tokens:
        return f"the {rate} {badge}{cohort_phrase}"
    figures = [float(t) for t in tokens]
    phrase = _relation_phrase(
        round(patient_prob * 100.0, 1), min(figures), max(figures),
        str(row.get("rate_kind") or "").strip(), len(tokens), rate,
    )
    return f"{phrase} {badge}{cohort_phrase}"


def render_readmission_section(
    prediction: dict[str, Any] | None, comparators: list[dict[str, Any]] | None = None,
    *, raw_probability: float | None = None, raw_threshold: float | None = None,
    fallback_literature_prose: str = "", raw_factors: list[dict[str, Any]] | None = None,
) -> str:
    """Deterministically render the `/ehr` **Readmission risk & trajectory.** section."""
    if not isinstance(prediction, dict):
        return ""
    prob_display = str(prediction.get("probability_display") or "").strip()
    thresh_display = str(prediction.get("threshold_display") or "").strip()
    if not prob_display or not thresh_display:
        return ""

    prob_num = raw_probability if raw_probability is not None else (
        float(m.group(0)) / 100.0 if (m := _RATE_NUM_RE.search(prob_display)) else None
    )
    thresh_num = raw_threshold if raw_threshold is not None else (
        float(m.group(0)) / 100.0 if (m := _RATE_NUM_RE.search(thresh_display)) else None
    )
    if prob_num is not None and thresh_num is not None:
        p1, t1 = round(prob_num * 100.0, 1), round(thresh_num * 100.0, 1)
        side = "above" if p1 > t1 else ("below" if p1 < t1 else "at")
        risk_sentence = (f"The patient's estimated 30-day readmission risk is {prob_display}, "
                         f"which falls {side} the decision threshold of {thresh_display}.")
    else:
        risk_sentence = (f"The patient's estimated 30-day readmission risk is {prob_display} "
                         f"against a decision threshold of {thresh_display}.")
    sentences: list[str] = [risk_sentence]

    grouped: dict[str, list[str]] = {"increases": [], "decreases": []}
    for idx, factor in enumerate(prediction.get("top_factors") or []):
        if not isinstance(factor, dict):
            continue
        raw_f = raw_factors[idx] if isinstance(raw_factors, list) and idx < len(raw_factors) and isinstance(raw_factors[idx], dict) else None
        direction = str(factor.get("direction") or "").strip().lower()
        if direction in grouped and (formatted := _format_driver(factor, raw_factor=raw_f)):
            grouped[direction].append(formatted)
    driver_clauses = [f"factors that {verb} the estimate were {_join_list(grouped[key])}"
                      for key, verb in (("increases", "increased"), ("decreases", "decreased")) if grouped[key]]
    if driver_clauses:
        sentences.append(f"The model scored {'; '.join(driver_clauses)}.")

    clauses = [
        clause for row in (comparators or [])
        if isinstance(row, dict) and str(row.get("pmid") or "").strip() and str(row.get("reported_rate") or "").strip()
        and (clause := _comparator_clause(prob_num, row))
    ]
    if clauses:
        sentences.append(
            f"Against published 30-day population benchmarks (rather than individual predictions), "
            f"this patient's {prob_display} estimate is {_join_list(clauses)}."
        )
    elif clean_fb := fallback_literature_prose.strip():
        if "no directly comparable 30-day cohort benchmark" not in clean_fb.lower():
            sentences.append("No directly comparable 30-day cohort benchmark was verified for this admission.")
        sentences.append(clean_fb)

    return f"{READMISSION_HEADING} {' '.join(sentences)}"


def extract_readmission_body(prose: str) -> str:
    """Return the body under `**Readmission risk & trajectory.**` if present, else ''."""
    if not (match := _READMISSION_SECTION_RE.search(prose or "")):
        return ""
    body = match.group(0).strip()
    return body[len(READMISSION_HEADING):].strip() if body.startswith(READMISSION_HEADING) else body


def attach_readmission_section(prose: str, risk_section: str) -> str:
    """Replace any model-written readmission heading or append the deterministic one."""
    base = _READMISSION_SECTION_RE.sub("", prose or "").rstrip()
    if not risk_section.strip():
        return base
    return f"{base}\n\n{risk_section.strip()}" if base else risk_section.strip()


def format_fallback_literature_prose(articles: list[dict[str, Any]] | None, *, max_articles: int = 2) -> str:
    """Format fallback PubMed articles into cited prose when no 30-day cohort verified."""
    citations_out: list[str] = []
    for article in articles or []:
        if not isinstance(article, dict):
            continue
        pmid = str(article.get("pmid") or "").strip()
        title = " ".join(str(article.get("title") or "").split()).rstrip(".")
        if not pmid or not title:
            continue
        meta = ", ".join(p for p in (" ".join(str(article.get("journal") or "").split()),
                                     " ".join(str(article.get("pub_date") or "").split())) if p)
        citations_out.append(f"{title}{' (' + meta + ')' if meta else ''} ^[PMID: {pmid}]")
        if len(citations_out) >= max_articles:
            break
    if not citations_out:
        return ""
    joined = citations_out[0] if len(citations_out) == 1 else " and ".join(citations_out)
    return f"Related published literature retrieved for this condition includes {joined}."
