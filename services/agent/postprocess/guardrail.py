"""Deterministic post-hoc guardrails for the agent's free-text answer."""

from __future__ import annotations

import json
import logging
import re
from functools import partial
from typing import Callable

from services.agent.postprocess import answer as answer_text
from services.agent.postprocess import citations, discharge_section
from services.agent.routing import admission_context, routing

logger = logging.getLogger(__name__)


_REDACTED_AGE = re.compile(
    r"_{3}\s{0,10}(?:y(?:ea)?o|year[ -]?old|y)", re.IGNORECASE
)
_ANSWER_AGE = re.compile(
    r"\b(?:a|an|the)?\s*\d{1,3}(?:\s*-\s*|\s+)(?:y(?:ea)?o|year[ -]old)\b",
    re.IGNORECASE,
)


_DOSE_RE = re.compile(
    r"(?<![\d\-])(\d+(?:,\d{3})*(?:\.\d+)?)\s*(mg|mcg|g|mEq|units?|mL|cc|%)\b"
    r"(?!\s*/\s*(?:dL|L|min|uL|\u00b5L|mm3|10\^?3)\b)"
    r"(?![-])",
    re.IGNORECASE,
)


_DOSE_UNIT_ALIASES = {"cc": "ml"}


def _dose_key(num: str, unit: str) -> str:
    """The comparable key for a dose written as two strings rather than as a match."""
    canon = unit.lower().rstrip("s")  # units -> unit
    return f"{num.replace(',', '')}{_DOSE_UNIT_ALIASES.get(canon, canon)}"


def _norm_dose(m: re.Match) -> str:
    """Normalize a dose match to a comparable key (handles "10 units" vs
    "10units", "300  mg" vs "300 mg", "1000 units" vs "1000 UNIT",
    "2,000 mcg" vs "2000 mcg", and "15 cc" vs "15 mL")."""
    return _dose_key(m.group(1), m.group(2))


def _norm_doses(text: str) -> set[str]:
    """The STANDALONE dose tokens in this text — what `_DOSE_RE` can see on its own."""
    return {_norm_dose(m) for m in _DOSE_RE.finditer(text)}


_DOSE_RANGE = re.compile(
    r"(?<![\d.\-/])"
    r"(\d+(?:,\d{3})*(?:\.\d+)?)\s*(?:-|\u2013|\u2014|to)\s*"
    r"(\d+(?:,\d{3})*(?:\.\d+)?)\s*"
    r"(mg|mcg|g|mEq|units?|mL|cc|%)"
    r"(?!\s*/\s*(?:dL|L|min|uL|\u00b5L|mm3|10\^?3)\b)",
    re.IGNORECASE,
)

_DOSE_COMBO = re.compile(
    r"(?<![\d.\-/])"
    r"(\d+(?:,\d{3})*(?:\.\d+)?)\s*/\s*"
    r"(\d+(?:,\d{3})*(?:\.\d+)?)\s*"
    r"(mg|mcg|g|mEq|units?|mL|cc|%)",
    re.IGNORECASE,
)


def _source_doses(text: str) -> set[str]:
    """Every dose this EVIDENCE can state, in the forms an answer may write it."""
    doses = _norm_doses(text)
    for pattern in (_DOSE_RANGE, _DOSE_COMBO):
        for match in pattern.finditer(text):
            unit = match.group(3)
            doses.add(_dose_key(match.group(1), unit))
            doses.add(_dose_key(match.group(2), unit))
    return doses

_FREQ_PATTERNS = [
    (re.compile(r"\b(?:2|two)\s{0,5}(?:(?:x|times)\s{0,5})?(?:a\s{0,5}day|daily|per\s{0,5}day)\b"
                r"|\btwice\s{0,5}(?:a\s{0,5}day|daily)\b|\bBID\b", re.I), "BID"),
    (re.compile(r"\b(?:3|three)\s{0,5}(?:(?:x|times)\s{0,5})?(?:a\s{0,5}day|daily|per\s{0,5}day)\b|\bTID\b", re.I), "TID"),
    (re.compile(r"\b(?:4|four)\s{0,5}(?:(?:x|times)\s{0,5})?(?:a\s{0,5}day|daily|per\s{0,5}day)\b|\bQID\b", re.I), "QID"),
    (re.compile(r"\b(?:1|one)\s{0,5}(?:(?:x|times)\s{0,5})?(?:a\s{0,5}day|daily|per\s{0,5}day)\b"
                r"|\bonce\s{0,5}(?:a\s{0,5}day|daily)\b|\bevery\s{0,5}day\b|\bDAILY\b|\bQD\b|\bQAM\b", re.I), "DAILY"),
    (re.compile(r"\bat\s*bedtime\b|\bHS\b|\bQHS\b", re.I), "HS"),
    (re.compile(r"\bQ([1-9][0-9]?)H\b", re.I), lambda m: f"Q{m.group(1)}H"),
    (re.compile(r"\bPRN\b|\bas[\s\-]*needed\b", re.I), "PRN"),
    (re.compile(r"\b2X\s*/\s*WEEK\b|\b2\s*x\s*a\s*week\b|\btwice\s*a\s*week\b", re.I), "2X/WEEK"),
]


_DOTTED_ABBREVIATION = re.compile(
    r"(?<=[A-Za-z0-9])\.(?=[A-Za-z])|(?<=[A-Za-z])\.(?=[0-9])")

_FREQUENCY_EQUIVALENTS = {
    "Q12H": "BID", "Q8H": "TID", "Q6H": "QID", "Q24H": "DAILY",
}


def _canon_freqs(text: str) -> set[str]:
    out: set[str] = set()
    work = _DOTTED_ABBREVIATION.sub("", text)
    for pat, repl in _FREQ_PATTERNS:
        ms = list(pat.finditer(work))
        if not ms:
            continue
        for m in ms:
            out.add(repl(m) if callable(repl) else repl)
        chars = list(work)
        for m in ms:
            for i in range(m.start(), m.end()):
                chars[i] = " "
        work = "".join(chars)
    return {_FREQUENCY_EQUIVALENTS.get(freq, freq) for freq in out}


def _answer_freqs(text: str) -> set[str]:
    return _canon_freqs(text)


def _source_freqs(text: str) -> set[str]:
    return _canon_freqs(text)


_MEDICATION_FALLBACK_SECTIONS: tuple[str, ...] = (
    "discharge_instructions",
    "assessment_and_plan",
    "brief_hospital_course",
    "medications_on_admission",
    "medications_on_transfer",
    "history_of_present_illness",
    "discharge_summary",
)


def _passage_sections(tool_calls: list[dict]) -> tuple[list[dict], str]:
    """All (section, text) retrieved, plus concatenated medication text."""
    passages = []
    for tc in tool_calls or []:
        name = tc.get("name")
        if name not in routing.PASSAGE_TOOLS:
            continue
        for p in (tc.get("response") or {}).get("passages") or []:
            section = p.get("section")
            if not section and name == "discharge_medications":
                section = "discharge_medications"
            passages.append({"section": section, "text": p.get("text") or ""})
    med_texts = [
        p["text"] for p in passages
        if (p.get("section") or "").lower() == "discharge_medications"
    ]
    if not med_texts:
        med_texts = [
            p["text"] for p in passages
            if (p.get("section") or "").lower() in _MEDICATION_FALLBACK_SECTIONS
        ]
    return passages, "\n".join(med_texts)


def _record_med_source(record_items: list[dict]) -> str:
    """The medication text the SESSION holds, when no call carries it."""
    items = [
        str(item.get("text") or "") for item in record_items or []
        if (item.get("section") or "").lower() == "discharge_medications"
    ]
    if not items:
        items = [
            str(item.get("text") or "") for item in record_items or []
            if (item.get("section") or "").lower() in _MEDICATION_FALLBACK_SECTIONS
        ]
    return "\n".join(items)


def _source_has_redacted_age(passages: list[dict]) -> bool:
    for p in passages:
        if _REDACTED_AGE.search(p.get("text", "")):
            return True
    return False


def redact_invented_age(answer: str, passages: list[dict],
                        ground_truth_text: str = "") -> tuple[str, list[str]]:
    """Drop a specific age the agent invented if the source age is redacted."""
    if not _source_has_redacted_age(passages):
        return answer, []
    if not _ANSWER_AGE.search(answer):
        return answer, []

    def _strip(match: re.Match) -> str:
        if ground_truth_text:
            digits = re.search(r"\d{1,3}", match.group(0))
            if digits and _value_present(digits.group(0), ground_truth_text):
                return match.group(0)
        return " "

    cleaned = _ANSWER_AGE.sub(_strip, answer)
    if cleaned == answer:
        return answer, []
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    return cleaned, ["redacted_age_filled"]


def verify_med_tokens(answer: str, evidence_text: str) -> tuple[str, list[str]]:
    """Drop the SENTENCES whose dose the evidence does not state."""
    flags: list[str] = []
    if not evidence_text:
        return answer, flags  # no evidence -> can't verify, don't act

    source_norm = _source_doses(evidence_text)
    source_freqs = _source_freqs(evidence_text)
    answer_freqs = _answer_freqs(answer)

    for freq in sorted(answer_freqs - source_freqs):
        flags.append(f"med_freq_mismatch:{freq}")

    def unsupported(sentence: str) -> list[str]:
        return [f"med_dose_mismatch:{m.group(0)}"
                for m in _DOSE_RE.finditer(sentence)
                if _norm_dose(m) not in source_norm]

    cleaned, dropped = _drop_sentences(answer, unsupported)
    if not dropped:
        return answer, flags
    return cleaned, flags + dropped


def _literature_text(tool_calls: list[dict]) -> str:
    """The text of every literature record this conversation retrieved."""
    chunks: list[str] = []
    for call in tool_calls or []:
        if call.get("name") not in routing.LITERATURE_TOOLS:
            continue
        articles = (call.get("response") or {}).get("articles")
        if not isinstance(articles, list):
            continue
        for article in articles:
            if not isinstance(article, dict):
                continue
            chunks.append(str(article.get("title") or ""))
            chunks.append(str(article.get("abstract") or ""))
    return "\n".join(chunks)


def _lab_text(tool_calls: list[dict]) -> str:
    """The numeric content of every laboratory trajectory this conversation drew."""
    chunks: list[str] = []
    for call in tool_calls or []:
        if call.get("name") != "get_lab_trends":
            continue
        response = call.get("response") or {}
        if not isinstance(response, dict):
            continue
        trends = response.get("trends")
        if not isinstance(trends, list):
            continue
        for series in trends:
            if not isinstance(series, dict):
                continue
            unit = str(series.get("unit") or "")
            precision = series.get("decimals")
            if not isinstance(precision, int) or isinstance(precision, bool):
                precision = None
            numbers = [p.get("value") for p in series.get("series") or []
                       if isinstance(p, dict)]
            numbers += [series.get("reference_low"), series.get("reference_high")]
            for value in numbers:
                if not isinstance(value, (int, float)) or isinstance(value, bool):
                    continue
                forms = {f"{value:g}"}
                if precision is not None and precision >= 0:
                    forms.add(f"{float(value):.{precision}f}")
                for text in forms:
                    chunks.append(f"{text}{unit}")
                    chunks.append(f"{text} {unit}")
    return "\n".join(chunks)


_RISK_DECIMAL = re.compile(r"[+-]?\b0\.\d{2,6}\b")
_RISK_PERCENT = re.compile(r"\b(\d{1,2}(?:\.\d{1,2})?)\s*%")
_UNIT_TAIL = re.compile(r"\s*(?:%|(?:mg|mcg|g|mEq|units?|mL)\b)", re.IGNORECASE)


def _predict_values(tool_calls: list[dict]) -> list[float]:
    values: list[float] = []
    for tc in tool_calls or []:
        if tc.get("name") != "predict_readmission":
            continue
        resp = tc.get("response") or {}
        if not isinstance(resp, dict) or resp.get("error"):
            continue
        for key in ("probability", "threshold"):
            v = resp.get(key)
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                values.append(float(v))
    return values


def _factor_values(tool_calls: list[dict]) -> list[float]:
    """The served values of the drivers themselves, one per top factor."""
    return [value for _, value in _factor_entries(tool_calls)]


def _factor_entries(tool_calls: list[dict]) -> list[tuple[str, float]]:
    """Each driver's feature key beside its value."""
    entries: list[tuple[str, float]] = []
    for tc in tool_calls or []:
        if tc.get("name") != "predict_readmission":
            continue
        resp = tc.get("response") or {}
        if not isinstance(resp, dict) or resp.get("error"):
            continue
        for factor in resp.get("top_factors") or []:
            if not isinstance(factor, dict):
                continue
            v = factor.get("value")
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                entries.append((str(factor.get("feature") or ""), float(v)))
    return entries


def _contributions(tool_calls: list[dict]) -> list[float]:
    """The model's own attribution weight for each top factor, exactly as served."""
    values: list[float] = []
    for tc in tool_calls or []:
        if tc.get("name") != "predict_readmission":
            continue
        resp = tc.get("response") or {}
        if not isinstance(resp, dict) or resp.get("error"):
            continue
        for factor in resp.get("top_factors") or []:
            if not isinstance(factor, dict):
                continue
            v = factor.get("contribution")
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                values.append(float(v))
    return values


def _clean_number(value: float, feature: str = "") -> str:
    """The published precision, and no trailing zeros: 16.0417 -> "16.04", 2.5 -> "2.5"."""
    number = admission_context.clinical_value(feature, value)
    if isinstance(number, int):
        return str(number)
    return f"{number:.2f}".rstrip("0").rstrip(".")


def _served_factor_text(tool_calls: list[dict]) -> str:
    """The drivers' values in the form the prose is served, for the corpus checks."""
    return "\n".join(
        admission_context.clinical_measure(feature, value)
        for feature, value in _factor_entries(tool_calls)
    )


_HOSPITAL_DAY = re.compile(r"\bday\s+$", re.IGNORECASE)


def normalise_factor_values(answer: str,
                            tool_calls: list[dict]) -> tuple[str, list[str]]:
    """Rewrite a raw served factor value into the number a clinician would write."""
    flags: list[str] = []
    out = answer
    for feature, value in _factor_entries(tool_calls):
        raw = repr(value)
        if "." not in raw:
            continue
        _, _, frac = raw.partition(".")
        fractional = not value.is_integer()
        if not fractional:
            continue
        if len(frac.rstrip("0")) < 3:
            continue
        def _replace(match: re.Match, *, _feature: str = feature,
                     _value: float = value, _out: str = out) -> str:
            if _HOSPITAL_DAY.search(_out[: match.start()]):
                return match.group(0)
            try:
                written = float(match.group(0))
            except ValueError:  # pragma: no cover - the pattern only matches numbers
                return match.group(0)
            if abs(written - round(_value, 2)) > 0.005:
                return match.group(0)
            return _clean_number(_value, _feature)

        rewritten = re.sub(
            r"(?<![\d.])\d{1,12}\.\d{1,24}(?![\d])(?!\s{0,10}%)",
            _replace, out)
        if rewritten != out:
            flags.append(f"factor_value_rounded:{raw}")
            out = rewritten
    return out, flags


def _within_tolerance(
    x: float, candidates: list[float], tol: float, *, by_magnitude: bool = False
) -> bool:
    if by_magnitude:
        return any(abs(abs(x) - abs(v)) <= tol + 1e-12 for v in candidates)
    return any(abs(x - v) <= tol + 1e-12 for v in candidates)


def _token_in_texts(token: str, *texts: str) -> bool:
    return any(bool(text) and token in text for text in texts)


def _percent_in_texts(num: str, *texts: str) -> bool:
    return any(
        bool(text) and (f"{num}%" in text or f"{num} %" in text)
        for text in texts
    )


def _unsupported_risk_decimals(
    sentence: str,
    *,
    values: list[float],
    measurements: list[float],
    contributions: list[float],
    evidence_text: str,
    literature_text: str,
    lab_text: str,
) -> list[str]:
    found: list[str] = []
    for match in _RISK_DECIMAL.finditer(sentence):
        token = match.group(0)
        if _UNIT_TAIL.match(sentence, match.end()):
            continue
        if _token_in_texts(token, evidence_text, literature_text, lab_text):
            continue
        decimals = len(token.split(".")[1])
        tolerance = 0.5 * 10 ** -decimals
        value = float(token)
        if not (
            _within_tolerance(value, values, tolerance)
            or _within_tolerance(value, measurements, tolerance)
            or _within_tolerance(value, contributions, tolerance, by_magnitude=True)
        ):
            found.append(f"risk_number_unsupported:{token}")
    return found


def _unsupported_risk_percents(
    sentence: str,
    *,
    values: list[float],
    measurements: list[float],
    evidence_text: str,
    literature_text: str,
    lab_text: str,
) -> list[str]:
    found: list[str] = []
    for match in _RISK_PERCENT.finditer(sentence):
        num = match.group(1)
        if _percent_in_texts(num, evidence_text, literature_text, lab_text):
            continue
        decimals = len(num.split(".")[1]) if "." in num else 0
        tolerance = 0.5 * 10 ** -decimals
        if not (
            _within_tolerance(float(num) / 100.0, values, tolerance / 100.0)
            or _within_tolerance(float(num), measurements, tolerance)
        ):
            found.append(f"risk_number_unsupported:{match.group(0)}")
    return found


def _unsupported_risk_tokens(
    sentence: str,
    *,
    values: list[float],
    measurements: list[float],
    contributions: list[float],
    evidence_text: str,
    literature_text: str,
    lab_text: str,
) -> list[str]:
    return [
        *_unsupported_risk_decimals(
            sentence,
            values=values,
            measurements=measurements,
            contributions=contributions,
            evidence_text=evidence_text,
            literature_text=literature_text,
            lab_text=lab_text,
        ),
        *_unsupported_risk_percents(
            sentence,
            values=values,
            measurements=measurements,
            evidence_text=evidence_text,
            literature_text=literature_text,
            lab_text=lab_text,
        ),
    ]


def verify_risk_numbers(
    answer: str, tool_calls: list[dict], evidence_text: str = "",
    literature_text: str = "", lab_text: str = "",
) -> tuple[str, list[str]]:
    """Strip risk-shaped numbers no `predict_readmission` response supports."""
    values = _predict_values(tool_calls)
    contributions = _contributions(tool_calls)
    measurements = [*_factor_values(tool_calls), *contributions]
    unsupported = partial(
        _unsupported_risk_tokens,
        values=values,
        measurements=measurements,
        contributions=contributions,
        evidence_text=evidence_text,
        literature_text=literature_text,
        lab_text=lab_text,
    )

    cleaned, flags = _drop_sentences(answer, unsupported)
    if not flags:
        return answer, flags
    cleaned, orphaned = _drop_orphaned_risk_disclaimer(cleaned)
    return cleaned, flags + orphaned


_RISK_DISCLAIMER = re.compile(r"decision[\s-]*support signal", re.IGNORECASE)

_RISK_FIGURE = re.compile(r"\d{1,3}(?:\.\d{1,2})?\s*%|(?<![\d.])0\.\d{2,6}(?![\d])")

_RISK_ANCHOR = re.compile(r"\b(?:readmission|threshold)\b", re.IGNORECASE)


def _drop_orphaned_risk_disclaimer(answer: str) -> tuple[str, list[str]]:
    """Drop "this figure is a decision-support signal" when no figure is left to point at."""
    if not _RISK_DISCLAIMER.search(answer):
        return answer, []
    for sentence in discharge_section.split_sentences(answer):
        if _RISK_FIGURE.search(sentence) and _RISK_ANCHOR.search(sentence):
            return answer, []

    def orphan(sentence: str) -> list[str]:
        return ["risk_disclaimer_orphaned"] if _RISK_DISCLAIMER.search(sentence) else []

    return _drop_sentences(answer, orphan)


_ANSWER_DATE = re.compile(
    r"\b(?:January|February|March|April|May|June|July|August|September|"
    r"October|November|December)\s+\d{1,2}(?:,\s*\d{4})?\b"
    r"|\b\d{1,2}/\d{1,2}/\d{2,4}\b"
)


def flag_invented_dates(answer: str, passages: list[dict]) -> list[str]:
    """Flag concrete calendar dates the source cannot have supplied (ECC-35)."""
    if not any("___" in (p.get("text") or "") for p in passages):
        return []
    source = "\n".join(p.get("text") or "" for p in passages)
    return [
        f"redacted_date_filled:{m.group(0)}"
        for m in _ANSWER_DATE.finditer(answer)
        if m.group(0) not in source
    ]


_ENTRY_START = re.compile(r"(?m)^\s*\d+[\.\)]\s+")


def _med_name(chunk: str) -> str:
    """Leading med-name tokens up to the first digit ('metoprolol tartrate 25
    mg …' -> 'metoprolol tartrate'). Lowercased, punctuation stripped."""
    m = re.match(r"^[A-Za-z][A-Za-z\-']*(?:\s+[A-Za-z][A-Za-z\-']*)*", chunk)
    if not m:
        return ""
    return re.sub(r"[^a-z]+", " ", m.group(0).lower()).strip()


def _section_med_entries(med_text: str) -> list[dict]:
    """Per-med entries from the discharge_medications section: {name, doses, freqs}."""
    idx = med_text.find("Discharge Medications")
    body = med_text[idx:] if idx != -1 else med_text
    entries: list[dict] = []
    cur: list[str] = []
    for line in body.splitlines():
        if _ENTRY_START.match(line):
            if cur:
                entries.append(_make_entry(cur))
            cur = [line.strip()]
        elif line.strip():
            cur.append(line.strip())
    if cur:
        entries.append(_make_entry(cur))
    return [e for e in entries if e is not None]


def _make_entry(lines: list[str]) -> dict | None:
    """Build an entry dict from the lines of one numbered med entry."""
    text = " ".join(lines)
    first = lines[0] if lines else ""
    first = _ENTRY_START.sub("", first).strip()
    name = _med_name(first)
    if not name:
        return None
    return {
        "name": name,
        "doses": _source_doses(text),
        "freqs": _canon_freqs(text),
    }


def _match_entry(chunk: str, doses: set[str], entries: list[dict]) -> dict | None:
    """Best section entry for an answer med-chunk."""
    cl = chunk.lower()
    name_matches = [
        e for e in entries
        if e["name"] and len(e["name"]) >= 4 and e["name"] in cl
    ]
    if not name_matches:
        return None
    distinct = {e["name"] for e in name_matches}
    if len(distinct) > 1:
        return None
    if doses:
        for e in name_matches:
            if e["doses"] & doses:
                return e
    return next((e for e in name_matches if e["freqs"]), None)


def _sentence_units(paragraph: str) -> list[str]:
    """A paragraph's sentences, with any bold section label kept whole."""
    units: list[str] = []
    cursor = 0
    for match in _ANY_SECTION_LABEL.finditer(paragraph):
        units.extend(discharge_section.split_sentences(paragraph[cursor:match.start()]))
        units.append(match.group(0))
        cursor = match.end()
    units.extend(discharge_section.split_sentences(paragraph[cursor:]))
    return [unit.strip() for unit in units if unit.strip()]


def _drop_sentences(
    answer: str,
    decide: Callable[[str], list[str]],
) -> tuple[str, list[str]]:
    """Rebuild `answer` without the sentences `decide` rejects, keeping its headings."""
    flags: list[str] = []
    paragraphs: list[str] = []
    for paragraph in _PARAGRAPH_SPLIT.split(answer or ""):
        kept: list[str] = []
        heading = ""
        for sentence in _sentence_units(paragraph):
            if not sentence.strip():
                continue
            label = _SECTION_HEADING.match(sentence)
            head = label.group(0).strip() if label else ""
            body = sentence[label.end():] if label else sentence
            if head and not body.strip():
                heading = head
                continue
            condemned = decide(body or sentence)
            if condemned:
                flags += condemned
                if head:
                    heading = head
                continue
            if heading:
                kept.append(f"{heading} {sentence}".strip())
                heading = ""
            else:
                kept.append(sentence)
        if not kept:
            if heading:
                flags.append("section_without_sentences")
            continue
        paragraphs.append(" ".join(kept))
    if not flags:
        return answer, []
    return "\n\n".join(paragraphs).strip(), flags


_DISCHARGE_PLAN_LABEL = "**Discharge plan & medications.**"

_ANY_SECTION_LABEL = re.compile(r"\*\*[^*\n]+?\.\*\*")


def _med_region(answer: str) -> tuple[int, str]:
    """`(offset, text)` of the part of an answer that states a discharge regimen."""
    label_at = answer.find(_DISCHARGE_PLAN_LABEL)
    if label_at >= 0:
        base = label_at + len(_DISCHARGE_PLAN_LABEL)
        following = _ANY_SECTION_LABEL.search(answer, base)
        return base, answer[base:following.start() if following else len(answer)]
    idx = answer.lower().find("discharge medication")
    base = idx if idx != -1 else 0
    region = answer[base:]
    for hdr in ("discharge instructions", "brief hospital course",
                "discharge diagnosis", "discharge disposition"):
        j = region.lower().find(hdr)
        if j > 0:
            region = region[:j]
            break
    return base, region


_MED_JOINER = re.compile(
    r"^\s*(?:(?:,|/|&|\+|and|plus|with|as\s+well\s+as)\s*)+$", re.IGNORECASE)


def _conjoined_med_groups(
    sentence: str, entries: list[dict],
) -> list[tuple[int, int, list[dict]]]:
    """Runs of discharge medications this sentence names with only a joiner between them."""
    low = sentence.lower()
    seen: set[str] = set()
    hits: list[tuple[int, dict]] = []
    for entry in entries:
        name = str(entry.get("name") or "")
        if len(name) < 4 or name in seen:
            continue
        at = low.find(name)
        if at < 0:
            continue
        seen.add(name)
        hits.append((at, entry))
    hits.sort(key=lambda pair: pair[0])
    groups: list[tuple[int, int, list[dict]]] = []
    start = end = 0
    members: list[dict] = []
    for at, entry in hits:
        if not members:
            start, end, members = at, at + len(entry["name"]), [entry]
            continue
        if _MED_JOINER.match(low[end:at]):
            members.append(entry)
            end = at + len(entry["name"])
            continue
        if len(members) > 1:
            groups.append((start, end, members))
        start, end, members = at, at + len(entry["name"]), [entry]
    if len(members) > 1:
        groups.append((start, end, members))
    return groups


def _shared_schedule(sentence: str, start: int, end: int) -> set[str]:
    """The schedule a conjoined pair carries: what is stated BESIDE it, not the whole sentence's."""
    clause_start = max(sentence.rfind(";", 0, start),
                       sentence.rfind(",", 0, start)) + 1
    tail = sentence[end:]
    stop = min((i for i in (tail.find(","), tail.find(";")) if i >= 0), default=-1)
    return _canon_freqs(f"{sentence[clause_start:start]} "
                        f"{tail if stop < 0 else tail[:stop]}")


def _drop_conjoined_schedule_claims(
    answer: str, entries: list[dict],
) -> tuple[str, list[str]]:
    """Drop a sentence that gives two conjoined drugs ONE schedule the record gives neither."""
    def offending(sentence: str) -> list[str]:
        flags: list[str] = []
        for start, end, members in _conjoined_med_groups(sentence, entries):
            shared = _shared_schedule(sentence, start, end)
            if not shared:
                continue
            for entry in members:
                stated = set(entry.get("freqs") or ())
                if not stated:
                    continue
                for token in sorted(shared - stated):
                    flags.append(
                        f"med_freq_permed_mismatch:{entry['name']}:{token}")
            if flags:
                break
        return flags

    return _drop_sentences(answer, offending)


def verify_med_freqs_per_med(answer: str, med_text: str) -> tuple[str, list[str]]:
    """Drop the SENTENCES whose frequency contradicts the same med's discharge entry."""
    flags: list[str] = []
    if not med_text or not answer:
        return answer, flags
    entries = _section_med_entries(med_text)
    if not entries:
        return answer, flags

    answer, dropped = _drop_conjoined_schedule_claims(answer, entries)
    flags += dropped

    answer, dropped = _drop_contradicted_frequencies(answer, entries)
    flags += dropped
    return answer, flags


def _drop_contradicted_frequencies(
    answer: str, entries: list[dict],
) -> tuple[str, list[str]]:
    """Drop the sentences inside the discharge window that state a contradicted schedule."""
    base, region = _med_region(answer)
    if not region.strip():
        return answer, []

    def offending(sentence: str) -> list[str]:
        found: list[str] = []
        for m in re.finditer(r"[^\n,;]+", sentence):
            chunk = m.group(0).strip()
            if not chunk or not any(c.isdigit() for c in chunk):
                continue
            chunk_doses = _norm_doses(chunk)
            if len(chunk_doses) != 1:
                continue
            if re.search(r"\b(?:held|stop(?:ped)?|discontin|not\s*restart)\b", chunk, re.I):
                continue
            chunk_freqs = _canon_freqs(chunk)
            if not chunk_freqs:
                continue
            entry = _match_entry(chunk, chunk_doses, entries)
            if entry is None or not entry["freqs"]:
                continue
            bad = chunk_freqs - entry["freqs"]
            if not bad:
                continue
            found.extend(f"med_freq_permed_mismatch:{entry['name']}:{tok}"
                         for tok in sorted(bad))
        return found

    rebuilt, flags = _drop_sentences(region, offending)
    if not flags:
        return answer, []
    return _splice_region(answer, base, len(region), rebuilt), flags


def _splice_region(answer: str, base: int, width: int, body: str) -> str:
    """Put a rebuilt region back into the answer it came from, label and all."""
    label_at = answer.find(_DISCHARGE_PLAN_LABEL)
    head = answer[:label_at] if 0 <= label_at < base else answer[:base]
    prefix = answer[len(head):base]
    tail = answer[base + width:]
    body = body.strip()
    replaced = (f"{prefix} {body}" if prefix else body) if body else ""
    pieces = [part.strip() for part in (head, replaced, tail) if part.strip()]
    return "\n\n".join(pieces)


_DISPOSITIONS = {
    "skilled_nursing": re.compile(
        r"\bskilled nursing facilit(?:y|ies)\b|\bsnf\b", re.IGNORECASE),
    "rehabilitation": re.compile(
        r"\bdischarg\w*\s+to\s+(?:an?\s+|the\s+)?(?:inpatient\s+|acute\s+)?"
        r"rehab(?:ilitation)?\b"
        r"|\brehabilitation\s+(?:program|facility|unit|center)\b"
        r"|\binpatient rehab\b",
        re.IGNORECASE),
    "home": re.compile(
        r"\bdischarg\w*\s+to\s+(?:his\s+|her\s+|their\s+)?home\b"
        r"|\bsent home\b|\bhome with (?:home )?health\b|\bhome health\b",
        re.IGNORECASE),
    "hospice": re.compile(r"\bhospice\b|\bcomfort care\b", re.IGNORECASE),
    "long_term_acute": re.compile(
        r"\blong[- ]term acute care\b|\bltac\b", re.IGNORECASE),
    "assisted_living": re.compile(r"\bassisted living\b", re.IGNORECASE),
    "expired": re.compile(
        r"\b(?:patient )?(?:expired|died|deceased)\b|\bdeath\b", re.IGNORECASE),
    "psychiatric": re.compile(
        r"\bpsychiatric\s+(?:facility|unit|hospital|ward)\b", re.IGNORECASE),
}

_LAB_VALUE = re.compile(
    r"\b(\d{1,4}(?:\.\d{1,2})?)\s*"
    r"(mg/dl|mmol/l|meq/l|ml/min(?:/1\.73\s*m2)?|g/dl|mg/l|ng/ml|pg/ml|iu/l|u/l|"
    r"units?/l|mmhg|%|"
    r"[×x]10\^?[³3]/[µu]l|[×x]10\^?[⁶6]/[µu]l)\b",
    re.IGNORECASE,
)

_NEGATION = re.compile(r"\b(?:not|never|no longer|wasn't|isn't|without)\b", re.IGNORECASE)
_NEGATION_WINDOW = 30

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


_PARAGRAPH_SPLIT = re.compile(r"\n\s*\n")

_SECTION_HEADING = re.compile(r"^\s*\*\*[^*\n]+?\.\*\*")


def _asserted(category: str, sentence: str, pattern: re.Pattern) -> bool:
    """True when this sentence claims the disposition, rather than denying it."""
    for match in pattern.finditer(sentence):
        window = sentence[max(0, match.start() - _NEGATION_WINDOW):match.start()]
        if _NEGATION.search(window):
            continue
        return True
    return False


def _manifest_field(admission_context: str, field: str) -> str:
    """One `- field: value` line of the `<admission_metadata>` block, or ""."""
    for line in (admission_context or "").splitlines():
        text = line.strip()
        if not text.startswith("- ") or ":" not in text:
            continue
        name, _, value = text[2:].partition(":")
        if name.strip() == field:
            return value.strip()
    return ""


def _manifest_dispositions(admission_context: str) -> set[str]:
    """The dispositions the pre-flight row STATES, read as a field rather than as prose."""
    value = _manifest_field(admission_context, "discharge_location")
    if not value:
        return set()
    phrase = f"discharged to {value}"
    return {name for name, pattern in _DISPOSITIONS.items() if pattern.search(phrase)}


def verify_dispositions(answer: str, evidence_text: str,
                       supported_dispositions: set[str] | None = None,
                       ) -> tuple[str, list[str]]:
    """Drop sentences that assert a disposition the record does not contain."""
    supported = {
        name for name, pattern in _DISPOSITIONS.items()
        if pattern.search(evidence_text or "")
    } | set(supported_dispositions or ())
    flags: list[str] = []
    paragraphs: list[str] = []
    for paragraph in _PARAGRAPH_SPLIT.split(answer or ""):
        kept: list[str] = []
        heading = ""
        for sentence in _SENTENCE_SPLIT.split(paragraph):
            if not sentence.strip():
                continue
            label = _SECTION_HEADING.match(sentence)
            head = label.group(0).strip() if label else ""
            body = sentence[label.end():] if label else sentence
            unsupported = [
                name for name, pattern in _DISPOSITIONS.items()
                if name not in supported and _asserted(name, body or sentence, pattern)
            ]
            if unsupported:
                flags.append(f"disposition_unsupported:{unsupported[0]}")
                if head:
                    heading = head
                continue
            if heading:
                surviving = f"{heading} {sentence}".strip()
                heading = ""
            else:
                surviving = sentence
            kept.append(surviving)
        if not kept:
            if heading:
                flags.append("section_without_sentences")
            continue
        paragraphs.append(" ".join(kept))
    if not flags:
        return answer, []
    return "\n\n".join(paragraphs).strip(), flags


def _value_present(number: str, haystack: str) -> bool:
    """True when this exact measurement appears, not merely as part of a longer one."""
    return re.search(
        rf"(?<![\d.]){re.escape(number)}(?![\d])", haystack or ""
    ) is not None


def verify_lab_values(
    answer: str, evidence_text: str, lab_text: str = "", payload_text: str = ""
) -> tuple[str, list[str]]:
    """Drop sentences that state a measurement the record does not contain."""
    haystack = f"{evidence_text or ''}\n{lab_text or ''}\n{payload_text or ''}"
    flags: list[str] = []
    paragraphs: list[str] = []
    for paragraph in _PARAGRAPH_SPLIT.split(answer or ""):
        label = _SECTION_HEADING.match(paragraph)
        heading = label.group(0).strip() if label else ""
        body = (paragraph[label.end():] if label else paragraph).strip()
        kept: list[str] = []
        for sentence in _SENTENCE_SPLIT.split(body):
            if not sentence.strip():
                continue
            missing = [
                m.group(0) for m in _LAB_VALUE.finditer(sentence)
                if not _value_present(m.group(1), haystack)
            ]
            if missing:
                flags.append(f"lab_value_unsupported:{missing[0].strip()}")
                continue
            kept.append(sentence.strip())
        if not kept:
            if heading:
                flags.append("section_without_sentences")
            continue
        text = " ".join(kept)
        paragraphs.append(f"{heading} {text}".strip() if heading else text)
    if not flags:
        return answer, []
    return "\n\n".join(paragraphs).strip(), flags


def guard_answer(
    answer: str,
    tool_calls: list[dict],
    conversation_calls: list[dict] | None = None,
    *,
    literature_replay: bool = False,
    finish_reason: str | None = None,
    state: dict | None = None,
) -> dict:
    """Apply all guardrails. Returns {'answer': str, 'flags': [str]}."""
    evidence = [*(tool_calls or []), *(conversation_calls or [])]
    evidence_state = (state or {}).get("evidence_state")
    if answer_text.reply_withheld(finish_reason):
        retrieved = len(state.get("tool_calls") or []) if state else 0
        withheld = answer_text.empty_turn_sentence(
            finish_reason=finish_reason,
            records_retrieved=max(len(evidence), retrieved),
        )
        logger.warning(
            "reply withheld by the provider (%s); serving the withheld summary over %d "
            "tool call(s)",
            finish_reason, max(len(evidence), retrieved),
        )
        return {"answer": withheld, "flags": ["safety_withheld"]}
    passages, med_source = _passage_sections(evidence)
    flags: list[str] = []
    original = answer
    admission_context = (state or {}).get("admission_context") or ""
    record_items = [
        {"section": item.section or "", "text": item.text or ""}
        for item in (getattr(evidence_state, "items", {}) or {}).values()
    ]
    record_text = "\n".join(item["text"] for item in record_items if item["text"].strip())
    if getattr(evidence_state, "prediction", None):
        if not any(str(call.get("name")) == "predict_readmission"
                   for call in evidence):
            evidence = [*evidence, {"name": "predict_readmission", "args": {},
                                    "response": evidence_state.prediction}]
    full_text = "\n".join(
        part for part in (
            "\n".join(p.get("text") or "" for p in passages), record_text)
        if part.strip()
    )
    manifest_evidence = "\n".join(
        part for part in (full_text, admission_context) if part.strip()
    )

    corpus_passages = [*passages, *record_items]

    answer, f = verify_risk_numbers(answer, evidence, manifest_evidence,
                                    _literature_text(evidence), _lab_text(evidence))
    flags += f
    answer, f = redact_invented_age(answer, corpus_passages, admission_context)
    flags += f
    answer, f = verify_med_tokens(answer, full_text)
    flags += f
    answer, f = verify_med_freqs_per_med(answer, med_source or _record_med_source(
        record_items))
    flags += f
    answer, f = verify_dispositions(answer, manifest_evidence,
                                    _manifest_dispositions(admission_context))
    flags += f
    answer, f = verify_lab_values(answer, full_text, _lab_text(evidence),
                                  json.dumps(evidence, default=str)
                                  + "\n" + admission_context
                                  + "\n" + record_text
                                  + "\n" + _served_factor_text(evidence))
    flags += f
    answer, f = normalise_factor_values(answer, evidence)
    flags += f
    flags += flag_invented_dates(answer, corpus_passages)
    if not (state or {}).get("citations_settled"):
        answer, f = citations.enforce_citations(
            answer,
            citations.citation_bound(tool_calls, conversation_calls,
                                     evidence_state=evidence_state),
            citations.allowed_literature_pmids(
                tool_calls,
                conversation_calls=conversation_calls if literature_replay else None,
                replay=literature_replay,
                comparators=(state or {}).get("comparators"),
                fallback_literature=(state or {}).get("fallback_literature"),
                thread_literature=(state or {}).get("thread_literature"),
            ),
        )
        flags += f

    flags += citations.evidence_kind_mismatches(
        answer, tool_calls, conversation_calls, evidence_state=evidence_state,
        citation_display_map=(state or {}).get("citation_display_map"))

    if not answer.strip() and (original or "").strip():
        answer = answer_text.GUARDED_ABSTENTION
        flags.append("abstained_after_guard")

    return {"answer": answer, "flags": sorted(set(flags))}
