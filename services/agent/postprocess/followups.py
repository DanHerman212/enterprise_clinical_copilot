"""The follow-up chips offered beneath an answer: a deterministic, zero-LLM engine."""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from typing import Any

from services.agent.postprocess.citations import literature_calls
from services.agent.routing import routing
from shared import labels
from shared.labels import driver_question, humanize

logger = logging.getLogger(__name__)

FOLLOW_UP_COUNT = 3

_MAX_QUESTION_CHARS = 200

DRUG_CLASSES: dict[str, re.Pattern[str]] = {
    "anticoagulant": re.compile(
        r"warfarin|coumadin|jantoven|apixaban|eliquis|rivaroxaban|xarelto|dabigatran"
        r"|pradaxa|edoxaban|savaysa|enoxaparin|lovenox|dalteparin|fragmin|fondaparinux"
        r"|arixtra|heparin", re.I),
    "beta-blocker": re.compile(
        r"metoprolol|toprol|carvedilol|coreg|bisoprolol|zebeta|atenolol|tenormin"
        r"|labetalol|propranolol|inderal|nebivolol|bystolic", re.I),
    "diuretic": re.compile(
        r"furosemide|lasix|bumetanide|bumex|torsemide|demadex|hydrochlorothiazide"
        r"|\bhctz\b|microzide|chlorthalidone|spironolactone|aldactone|triamterene"
        r"|dyazide|metolazone|zaroxolyn", re.I),
    "taper": re.compile(r"taper|weaning|wean|then decrease|decrease to|reduce to", re.I),
}

_TAPER_TARGET = re.compile(
    r"(?:then\s+decrease\s+to|taper(?:ing)?(?:\s+to)?|wean(?:ing)?(?:\s+to)?"
    r"|reduce\s+to|decrease\s+to)\s+"
    r"([A-Za-z][A-Za-z0-9\-]{2,}(?:\s+(?:SR|ER|XL|CR|XR|HCT))?)",
    re.I)

_PRECAUTION_CUES = re.compile(
    r"return\s+(?:for|to|if)|repeat\s+\w+|stent|fever|groin|wound|drain|shower"
    r"|lifting|clear\s+liquids|restriction|call\s+(?:in|the|us|if)|warning\s+signs"
    r"|no\s+driving|do\s+not\s+drive|signs\s+of\s+infection",
    re.I)

_FOLLOW_UP_CUES = re.compile(
    r"follow[\s-]?up|clinic|appointment|urology|primary\s+care"
    r"|\bdr\.?\s+[A-Za-z]|in\s+(?:one|two|three|four|\d+)\s+(?:to\s+\w+\s+)?weeks?",
    re.I)

_PLAN_SECTIONS = frozenset({"discharge_medications", "discharge_instructions",
                            "discharge_disposition", "medications_on_transfer",
                            "followup_instructions"})

_MONITORING_CUES = re.compile(
    r"\binr\b|monday\s+and\s+thursday|sliding\s+scale|monitor|every\s+\w+day",
    re.I)


def _responses(state: dict[str, Any], *names: str) -> list[dict[str, Any]]:
    """Every response a named tool returned this turn, including replayed ones."""
    wanted = set(names)
    out: list[dict[str, Any]] = []
    for key in ("tool_calls", "replayed_tool_calls"):
        for call in state.get(key) or []:
            if not isinstance(call, dict) or call.get("name") not in wanted:
                continue
            response = call.get("response")
            if isinstance(response, dict):
                out.append(response)
    return out


def _passages(state: dict[str, Any]) -> list[dict[str, Any]]:
    """Every passage any tool returned this turn, in call order."""
    out: list[dict[str, Any]] = []
    for key in ("tool_calls", "replayed_tool_calls"):
        for call in state.get(key) or []:
            if not isinstance(call, dict):
                continue
            response = call.get("response")
            if not isinstance(response, dict):
                continue
            for passage in response.get("passages") or []:
                if isinstance(passage, dict):
                    out.append(passage)
    return out


def _chart_text(state: dict[str, Any]) -> str:
    return "\n\n".join(str(p.get("text") or "") for p in _passages(state))


def _plan_text(state: dict[str, Any]) -> str:
    """The passages that describe the discharge plan, and only those."""
    plan: list[str] = []
    for passage in _passages(state):
        if str(passage.get("section") or "") in _PLAN_SECTIONS:
            plan.append(str(passage.get("text") or ""))
    for response in _responses(state, "discharge_medications"):
        for passage in response.get("passages") or []:
            if isinstance(passage, dict):
                text = str(passage.get("text") or "")
                if text and text not in plan:
                    plan.append(text)
    return "\n\n".join(plan)


def _sections(state: dict[str, Any]) -> dict[str, str]:
    return {str(p.get("section") or ""): str(p.get("text") or "")
            for p in _passages(state)}


def _medication_rows(state: dict[str, Any]) -> list[str]:
    """The verified DRUG names an extraction produced, in the order it produced them."""
    payload = state.get("command_payload")
    if not isinstance(payload, dict):
        return []
    names: list[str] = []
    for row in payload.get("medications") or []:
        if isinstance(row, dict):
            name = str(row.get("medication") or "").strip()
            if name and name not in names and not labels.is_equipment_or_supply(name):
                names.append(name)
    return names


def _medications_absent(state: dict[str, Any]) -> bool:
    """Whether the medication section came back empty on a `/meds` turn."""
    payload = state.get("command_payload")
    if not isinstance(payload, dict):
        return False
    return payload.get("returned_passages") == 0


def _labs(state: dict[str, Any]) -> list[dict[str, Any]]:
    trends: list[dict[str, Any]] = []
    for response in _responses(state, "get_lab_trends"):
        trends.extend(t for t in response.get("trends") or [] if isinstance(t, dict))
    return trends


def _discharge_point(trend: dict[str, Any]) -> dict[str, Any]:
    series = trend.get("series") or []
    return series[-1] if series else {}


def _point_excursion(point: dict[str, Any], low: Any, high: Any) -> float:
    """How far outside its reference range one reading sits, in range-widths."""
    value = point.get("value") if isinstance(point, dict) else None
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return 0.0
    if not isinstance(low, (int, float)) or not isinstance(high, (int, float)):
        return 0.0
    if isinstance(low, bool) or isinstance(high, bool):
        return 0.0
    width = max(float(high) - float(low), 1e-9)
    if float(value) > float(high):
        return (float(value) - float(high)) / width
    if float(value) < float(low):
        return (float(low) - float(value)) / width
    return 0.0


def _excursion(trend: dict[str, Any]) -> float:
    """How far outside its reference range the DISCHARGE value sits, in range-widths."""
    return _point_excursion(_discharge_point(trend), trend.get("reference_low"),
                            trend.get("reference_high"))


def _max_series_excursion(trend: dict[str, Any]) -> float:
    """The worst excursion anywhere in the stay, in range-widths."""
    low, high = trend.get("reference_low"), trend.get("reference_high")
    series = trend.get("series") or []
    return max(
        (_point_excursion(point, low, high) for point in series if isinstance(point, dict)),
        default=0.0,
    )


def _has_critical_flag(trend: dict[str, Any]) -> bool:
    """Whether any reading in the stay reached a critical bound."""
    return any(
        str(point.get("flag") or "") in _CRITICAL_FLAGS
        for point in trend.get("series") or [] if isinstance(point, dict)
    )


def _formatted_value(trend: dict[str, Any]) -> str:
    """The discharge value at the precision the tool reports, never re-derived."""
    point = _discharge_point(trend)
    value = point.get("value")
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return ""
    decimals = trend.get("decimals")
    if isinstance(decimals, int) and not isinstance(decimals, bool) and decimals >= 0:
        return f"{float(value):.{decimals}f}"
    return str(value)


def _risk(state: dict[str, Any]) -> dict[str, Any] | None:
    responses = _responses(state, "predict_readmission")
    return responses[-1] if responses else None


def _increasing_driver(risk: dict[str, Any]) -> str:
    """The highest-ranked factor the model says pushes risk up, as a human label."""
    for factor in risk.get("top_factors") or []:
        if not isinstance(factor, dict):
            continue
        if str(factor.get("direction") or "").lower().startswith("increas"):
            feature = str(factor.get("feature") or "").strip()
            if not feature:
                continue
            return humanize(feature)
    return ""


def _decreasing_driver(risk: dict[str, Any]) -> str:
    """The highest-ranked factor the model says pushes risk DOWN, as a human label."""
    for factor in risk.get("top_factors") or []:
        if not isinstance(factor, dict):
            continue
        if str(factor.get("direction") or "").lower().startswith("decreas"):
            feature = str(factor.get("feature") or "").strip()
            if not feature:
                continue
            return humanize(feature)
    return ""


_MED_TAPER = "What is the dosing and taper schedule for {drug} at discharge?"
_MED_ANTICOAG_MONITORED = "What is the discharge dosing and monitoring plan for {drug}?"
_MED_ANTICOAG = "What is the discharge dosing plan for {drug}?"
_CARE_RED_FLAGS = ("What post-discharge activity restrictions, diet instructions, "
                   "or warning signs are documented?")
_CARE_FOLLOW_UP = ("What outpatient follow-up appointments or clinic visits are "
                   "scheduled after discharge?")
_MED_REGIMEN = "What are the discharge dosing instructions for {first} and {second}?"


_COURSE_TREATMENT = ("What does the hospital course record about how this admission was "
                     "treated?")
_MED_SINGLE_DOSING = "What are the discharge dosing instructions for {drug}?"
_LAB_PANEL_OVERVIEW = ("Which laboratory values were abnormal at discharge, and which "
                       "were within their reference ranges?")
_LAB_ABNORMAL = ("How does the abnormal discharge {label} ({value} {unit}) compare to "
                 "its reference range and trend?")
_LAB_NORMAL = ("What were the discharge values for {first} and {second} across the "
               "normal laboratory panels?")
_NOTE_OVERVIEW = ("What were the primary diagnosis and hospital course documented in "
                  "the clinical note?")
_LITERATURE = "What else does the published literature report on {topic}?"

_LAB_PREFIXES = ("How does the abnormal discharge ", "What were the discharge values ")

_CRITICAL_FLAGS = frozenset({"critical_low", "critical_high"})


def _filled(template: str, **slots: str) -> str:
    """The template with its slots, or "" when any slot is empty."""
    for name, value in slots.items():
        if not str(value or "").strip():
            logger.info("follow-up template dropped: slot %r is empty", name)
            return ""
    return " ".join(template.format(**slots).split())


def _taper_drug(text: str, rows: list[str]) -> str:
    """The drug a taper belongs to, or ""."""
    match = _TAPER_TARGET.search(text)
    if match:
        return match.group(1).strip()
    for name in rows:
        index = text.lower().find(name.lower())
        if index < 0:
            continue
        window = text[max(0, index - 160): index + 160]
        if DRUG_CLASSES["taper"].search(window):
            return name
    return ""


def _first_class_drug(text: str, drug_class: str) -> str:
    match = DRUG_CLASSES[drug_class].search(text)
    return match.group(0) if match else ""


def _second_drug(rows: list[str], text: str) -> tuple[str, str]:
    """Two verified drugs to name in a regimen question, or ("", "")."""
    if len(rows) >= 2:
        return rows[0], rows[1]
    named: list[str] = []
    for drug_class in ("anticoagulant", "beta-blocker", "diuretic"):
        drug = _first_class_drug(text, drug_class)
        if drug and drug.lower() not in {n.lower() for n in named}:
            named.append(drug)
    if len(named) >= 2:
        return named[0], named[1]
    return "", ""


def _rank_abnormal(trends: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The analytes abnormal at discharge, worst first."""
    abnormal = [t for t in trends if _excursion(t) > 0]
    return sorted(
        abnormal,
        key=lambda t: (_has_critical_flag(t), _max_series_excursion(t), _excursion(t)),
        reverse=True,
    )


_LITERATURE_WRAPPER = re.compile(
    r"^\s*(?:/pubmed|pubmed|search\s+pubmed|search\s+the\s+literature)\b"
    r"(?:\s+for\s+(?:recent\s+|peer-reviewed\s+)?(?:literature|evidence|articles)?)?"
    r"(?:\s+on)?\s*[:,-]?\s*",
    re.IGNORECASE,
)

_ADMISSION_SUFFIX = re.compile(r"\s*\bFor\s+admission\s+\d+\s*\.?\s*$", re.IGNORECASE)


def _literature_topic(state: dict[str, Any], question: str) -> str:
    """What the literature search was ABOUT, as the clinician would say it."""
    for call in reversed(literature_calls(
            state.get("tool_calls"), state.get("replayed_tool_calls"))):
        query = str((call.get("args") or {}).get("query") or "").strip()
        if query:
            return query.strip(" ?.")[:120]
    cleaned = _ADMISSION_SUFFIX.sub("", str(question or "")).strip()
    cleaned = _LITERATURE_WRAPPER.sub("", cleaned).strip()
    while True:
        again = _LITERATURE_WRAPPER.sub("", cleaned).strip()
        if again == cleaned:
            break
        cleaned = again
    return cleaned.strip(" ?.")[:120]


def _candidates(*, state: dict[str, Any], scope: str | None, question: str,
                outpatient: bool, literature: bool = False) -> list[str]:
    """Every chip this turn can offer, in priority order, before the cap is applied."""
    text = _chart_text(state)
    plan = _plan_text(state)
    rows = _medication_rows(state)
    sections = _sections(state)
    meds_absent = _medications_absent(state)
    labs = _labs(state)
    risk = _risk(state)
    chips: list[str] = []

    if literature or scope == "literature":
        topic = _literature_topic(state, question)
        chip = _filled(_LITERATURE, topic=topic)
        return [chip] if chip else []

    medications_available = bool(plan) and not meds_absent

    taper_present = bool(medications_available
                         and DRUG_CLASSES["taper"].search(plan))
    if taper_present:
        chip = _filled(_MED_TAPER, drug=_taper_drug(plan, rows))
        if chip:
            chips.append(chip)

    anticoag = _first_class_drug(plan, "anticoagulant") if medications_available else ""
    if anticoag:
        template = (_MED_ANTICOAG_MONITORED if _MONITORING_CUES.search(plan)
                    else _MED_ANTICOAG)
        chip = _filled(template, drug=anticoag)
        if chip:
            chips.append(chip)

    if plan and _PRECAUTION_CUES.search(plan):
        chips.append(_CARE_RED_FLAGS)

    if plan and _FOLLOW_UP_CUES.search(plan):
        chips.append(_CARE_FOLLOW_UP)

    if medications_available and not (anticoag and taper_present):
        first, second = _second_drug(rows, plan)
        if first and second:
            chip = _filled(_MED_REGIMEN, first=first, second=second)
            if chip:
                chips.append(chip)

    if risk:
        chip = driver_question(_increasing_driver(risk) or _decreasing_driver(risk))
        if chip:
            chips.append(chip)

    abnormal = _rank_abnormal(labs)
    if abnormal:
        worst = abnormal[0]
        chip = _filled(_LAB_ABNORMAL, label=str(worst.get("label") or ""),
                       value=_formatted_value(worst),
                       unit=str(worst.get("unit") or "").strip())
        if chip:
            chips.append(chip)
    elif len(labs) >= 2:
        labels = [str(t.get("label") or "") for t in labs if t.get("label")]
        if len(labels) >= 2:
            chip = _filled(_LAB_NORMAL, first=labels[0], second=labels[1])
            if chip:
                chips.append(chip)

    if state.get("command") != "summarize" and any(
            name in sections for name in
            ("discharge_diagnosis", "brief_hospital_course",
             "history_of_present_illness")):
        chips.append(_NOTE_OVERVIEW)

    if outpatient and not text:
        chips = [chip for chip in chips if chip.startswith(_LAB_PREFIXES)]
    elif not chips:
        chips.extend(_record_anchors(state, rows=rows, labs=labs))
    return chips


def _record_anchors(state: dict[str, Any], *,
                    rows: Sequence[dict[str, Any]],
                    labs: Sequence[dict[str, Any]]) -> list[str]:
    """Questions the record can answer, for a turn that produced no specific chip."""
    anchors: list[str] = []
    sections = _sections(state)
    if any(name in sections for name in ("brief_hospital_course", "discharge_diagnosis",
                                         "history_of_present_illness")):
        anchors.append(_COURSE_TREATMENT)
    if rows:
        drug = str(rows[0] or "").strip()
        if drug:
            chip = _filled(_MED_SINGLE_DOSING, drug=drug)
            if chip:
                anchors.append(chip)
    if labs:
        anchors.append(_LAB_PANEL_OVERVIEW)
    return anchors


def _routable(chip: str, scope: str | None, literature: bool = False) -> bool:
    """Whether the free-text loop can answer this chip on the next turn."""
    if literature or scope == "literature":
        return True
    return not routing.asks_for_literature(chip)


def _fingerprint(text: str) -> str:
    """A question reduced to what it asks, for comparison with what was asked."""
    return " ".join(re.sub(r"[^a-z0-9]+", " ", str(text or "").casefold()).split())


def _view(state: dict[str, Any], *, replayed: bool) -> dict[str, Any]:
    """This turn's state, optionally with the earlier turns' tool calls."""
    return {
        "tool_calls": state.get("tool_calls") or [],
        "replayed_tool_calls": (state.get("replayed_tool_calls") or []) if replayed else [],
        "command": state.get("command"),
        "command_payload": state.get("command_payload"),
    }


def _literature_articles(state: dict[str, Any]) -> int:
    """How many articles this turn's own literature search returned."""
    total = 0
    for response in _responses(state, "search_literature"):
        articles = response.get("articles")
        if isinstance(articles, list):
            total += len(articles)
    return total


def _fit(chips: list[str], *, asked: set[str], scope: str | None,
         taken: list[str], literature: bool = False) -> list[str]:
    """The chips that can be offered, on top of the ones already taken."""
    kept = list(taken)
    seen = {_fingerprint(chip) for chip in taken}
    for chip in _distinct(chips):
        if len(kept) >= FOLLOW_UP_COUNT:
            break
        fingerprint = _fingerprint(chip)
        if fingerprint in seen:
            continue
        if fingerprint in asked:
            logger.info("follow-up chip dropped: already asked in this thread")
            continue
        if len(chip) > _MAX_QUESTION_CHARS:
            logger.info("follow-up chip dropped: %s characters", len(chip))
            continue
        if not _routable(chip, scope, literature):
            logger.info("follow-up chip dropped: it would route to the literature")
            continue
        seen.add(fingerprint)
        kept.append(chip)
    return kept


def _distinct(chips: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for chip in chips:
        key = chip.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(chip)
    return out


def suggest(
    question: str,
    answer: str,
    *,
    scope: str | None = None,
    state: dict[str, Any] | None = None,
    outpatient: bool = False,
    asked: Sequence[str] = (),
    literature: bool = False,
) -> list[str]:
    """Up to `FOLLOW_UP_COUNT` chips for this turn, chosen from the record."""
    if not str(answer or "").strip():
        return []

    state = state or {}
    asks = {_fingerprint(item) for item in (*asked, question) if str(item or "").strip()}
    on_literature = literature or scope == "literature"

    if on_literature:
        ran_literature_now = state.get("command") == "literature" or any(
            isinstance(call, dict) and call.get("name") in routing.LITERATURE_TOOLS
            for call in (state.get("tool_calls") or [])
        )
        lit_state = _view(state, replayed=False) if ran_literature_now else state
        if not _literature_articles(lit_state):
            return []
        return _fit(_candidates(state=_view(state, replayed=True), scope=scope,
                                question=question, outpatient=outpatient,
                                literature=on_literature),
                    asked=asks, scope=scope, taken=[], literature=on_literature)

    chips = _fit(_candidates(state=_view(state, replayed=False), scope=scope,
                             question=question, outpatient=outpatient),
                 asked=asks, scope=scope, taken=[])
    if len(chips) < FOLLOW_UP_COUNT:
        chips = _fit(_candidates(state=_view(state, replayed=True), scope=scope,
                                 question=question, outpatient=outpatient),
                     asked=asks, scope=scope, taken=chips)
    return chips
