"""Deterministic post-hoc guardrails for the agent's free-text answer."""

from __future__ import annotations

import logging
import re
from typing import Any, Callable, Iterable

from services.agent.postprocess import answer as answer_text
from services.agent.postprocess import citations
from services.agent.postprocess import discharge_section
from services.agent.routing import routing
from services.mcp.retrieval import sections
from shared import labels

logger = logging.getLogger(__name__)


def _compile_ci(specs: Iterable[tuple[str, Any]]) -> list[tuple[re.Pattern[str], Any]]:
    """Compile `(pattern, target)` pairs case-insensitively."""
    return [(re.compile(pat, re.IGNORECASE), target) for pat, target in specs]


_REDACTED_AGE = re.compile(r"_{3,}\s*(?:y(?:ea)?o|yo|year[ -]?old|y)", re.IGNORECASE)
_ANSWER_AGE = re.compile(
    r"\b(?:a|an|the)?\s*(\d{1,3})(?:\s*-\s*|\s+)(?:year-old|y(?:ea)?o|year[ -]old)\b",
    re.IGNORECASE,
)

_DOSE_NUM = r"(\d+(?:,\d{3})*(?:\.\d+)?)"
_DOSE_UNIT = r"(mg|mcg|g|mEq|units?|mL|cc)"
_NOT_CONC = r"(?!\s*/\s*(?:dL|L|min|uL|\u00b5L|mm3|10\^?3)\b)"
_DOSE_RE = re.compile(rf"(?<![\d\-]){_DOSE_NUM}\s*{_DOSE_UNIT}\b{_NOT_CONC}(?![-])", re.IGNORECASE)
_DOSE_PAIR = re.compile(
    rf"(?<![\d.\-/]){_DOSE_NUM}\s*(?:-|\u2013|\u2014|to|/)\s*{_DOSE_NUM}\s*{_DOSE_UNIT}{_NOT_CONC}",
    re.IGNORECASE,
)
_DOSE_UNIT_ALIASES = {"cc": "ml"}
_DOSE_UNITS_LOWER = ("units", "unit", "meq", "mcg", "mg", "ml", "g")


def _dose_key(num: str, unit: str) -> str:
    canon = unit.lower().rstrip("s")
    return f"{num.replace(',', '')}{_DOSE_UNIT_ALIASES.get(canon, canon)}"


def _norm_doses(text: str) -> set[str]:
    """The STANDALONE dose tokens in this text — what `_DOSE_RE` can see on its own."""
    return {_dose_key(m.group(1), m.group(2)) for m in _DOSE_RE.finditer(text)}


def _source_doses(text: str) -> set[str]:
    """Every dose this EVIDENCE can state, in the forms an answer may write it."""
    doses = _norm_doses(text)
    for m in _DOSE_PAIR.finditer(text):
        doses.add(_dose_key(m.group(1), m.group(3)))
        doses.add(_dose_key(m.group(2), m.group(3)))
    return doses


_FREQ_PATTERNS = _compile_ci((
    (r"\b(?:2|two)\s*(?:x|times)?\s*(?:a\s*day|daily|per\s*day)\b|\btwice\s*(?:a\s*day|daily)\b|\bBID\b", "BID"),
    (r"\b(?:3|three)\s*(?:x|times)?\s*(?:a\s*day|daily|per\s*day)\b|\bTID\b", "TID"),
    (r"\b(?:4|four)\s*(?:x|times)?\s*(?:a\s*day|daily|per\s*day)\b|\bQID\b", "QID"),
    (r"\b(?:1|one)\s*(?:x|times)?\s*(?:a\s*day|daily|per\s*day)\b|\bonce\s*(?:a\s*day|daily)\b|\bevery\s*day\b|\bDAILY\b|\bQD\b|\bQAM\b", "DAILY"),
    (r"\bat\s*bedtime\b|\bHS\b|\bQHS\b", "HS"),
    (r"\bQ([1-9][0-9]?)H\b", lambda m: f"Q{m.group(1)}H"),
    (r"\bPRN\b|\bas[\s\-]*needed\b", "PRN"),
    (r"\b2X\s*/\s*WEEK\b|\b2\s*x\s*a\s*week\b|\btwice\s*a\s*week\b", "2X/WEEK"),
))
_DOTTED_ABBREVIATION = re.compile(r"(?<=[A-Za-z0-9])\.(?=[A-Za-z])|(?<=[A-Za-z])\.(?=[0-9])")
_FREQUENCY_EQUIVALENTS = {"Q12H": "BID", "Q8H": "TID", "Q6H": "QID", "Q24H": "DAILY"}


def _canon_freqs(text: str) -> set[str]:
    out: set[str] = set()
    work = _DOTTED_ABBREVIATION.sub("", text)
    for pat, repl in _FREQ_PATTERNS:
        if not (ms := list(pat.finditer(work))):
            continue
        chars = list(work)
        for m in ms:
            out.add(repl(m) if callable(repl) else repl)
            chars[m.start():m.end()] = [" "] * (m.end() - m.start())
        work = "".join(chars)
    return {_FREQUENCY_EQUIVALENTS.get(freq, freq) for freq in out}


_MEDICATION_FALLBACK_SECTIONS: tuple[str, ...] = (
    "discharge_instructions", "assessment_and_plan", "brief_hospital_course",
    "medications_on_admission", "medications_on_transfer",
    "history_of_present_illness", "discharge_summary",
)


def _select_med_text(entries: list[dict]) -> str:
    """Concatenate discharge_medications text, or fallback clinical sections if absent."""
    meds = [str(e.get("text") or "") for e in entries if (e.get("section") or "").lower() == "discharge_medications"]
    if not meds:
        meds = [str(e.get("text") or "") for e in entries if (e.get("section") or "").lower() in _MEDICATION_FALLBACK_SECTIONS]
    return "\n".join(meds)


def _passage_sections(tool_calls: list[dict]) -> tuple[list[dict], str]:
    """All (section, text) retrieved, plus concatenated medication text."""
    passages = [
        {"section": p.get("section") or ("discharge_medications" if name == "discharge_medications" else None),
         "text": p.get("text") or ""}
        for tc in tool_calls or [] if (name := tc.get("name")) in routing.PASSAGE_TOOLS
        for p in (tc.get("response") or {}).get("passages") or []
    ]
    return passages, _select_med_text(passages)


def redact_invented_age(answer: str, passages: list[dict], ground_truth_text: str = "") -> tuple[str, list[str]]:
    """Drop a specific age the agent invented if the source age is redacted."""
    if not any(_REDACTED_AGE.search(p.get("text", "")) for p in passages) or not _ANSWER_AGE.search(answer):
        return answer, []
    truth_nums = _numeric_tokens(ground_truth_text) if ground_truth_text else frozenset()
    cleaned = _ANSWER_AGE.sub(lambda m: m.group(0) if (truth_nums and m.group(1) in truth_nums) else " ", answer)
    if cleaned == answer:
        return answer, []
    normalized = "\n".join(" ".join(ln.split()) if ln.strip() else "" for ln in cleaned.split("\n")).strip()
    return normalized, ["redacted_age_filled"]


def verify_med_tokens(answer: str, evidence_text: str) -> tuple[str, list[str]]:
    """Drop the SENTENCES whose dose the evidence does not state."""
    if not evidence_text:
        return answer, []
    source_norm = _source_doses(evidence_text)
    flags = [f"med_freq_mismatch:{freq}" for freq in sorted(_canon_freqs(answer) - _canon_freqs(evidence_text))]
    cleaned, dropped = _drop_sentences(
        answer,
        lambda s: [f"med_dose_mismatch:{m.group(0)}" for m in _DOSE_RE.finditer(s)
                   if _dose_key(m.group(1), m.group(2)) not in source_norm],
    )
    return (cleaned, flags + dropped) if dropped else (answer, flags)


def _literature_text(tool_calls: list[dict]) -> str:
    """The text of every literature record this conversation retrieved."""
    return "\n".join(
        str(art.get(field) or "")
        for call in tool_calls or [] if call.get("name") in routing.LITERATURE_TOOLS
        for art in ((call.get("response") or {}).get("articles") or ())
        if isinstance(art, dict)
        for field in ("title", "abstract")
    )


def _lab_text(tool_calls: list[dict]) -> str:
    """The numeric content of every laboratory trajectory this conversation drew."""
    chunks: list[str] = []
    for call in tool_calls or []:
        if call.get("name") != "get_lab_trends" or not isinstance(resp := call.get("response") or {}, dict):
            continue
        for series in resp.get("trends") or ():
            if not isinstance(series, dict):
                continue
            unit = str(series.get("unit") or "")
            p = series.get("decimals")
            prec = p if isinstance(p, int) and not isinstance(p, bool) and p >= 0 else None
            for v in [*(pt.get("value") for pt in series.get("series") or () if isinstance(pt, dict)),
                      series.get("reference_low"), series.get("reference_high")]:
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    for txt in ({f"{v:g}"} | ({f"{float(v):.{prec}f}"} if prec is not None else set())):
                        chunks.extend((f"{txt}{unit}", f"{txt} {unit}"))
    return "\n".join(chunks)


_RISK_DECIMAL = re.compile(r"[+-]?\b0\.\d{2,6}\b")
_RISK_PERCENT = re.compile(r"\b(\d{1,2}(?:\.\d{1,2})?)\s*%")


def _has_unit_tail(tail: str) -> bool:
    s = tail.lstrip()
    if s.startswith("%"):
        return True
    low = s.lower()
    return any(
        low.startswith(u) and (len(low) == len(u) or not (low[len(u)].isalnum() or low[len(u)] == "_"))
        for u in _DOSE_UNITS_LOWER
    )


def _predict_responses(tool_calls: list[dict]) -> list[dict]:
    return [resp for tc in tool_calls or [] if tc.get("name") == "predict_readmission"
            and isinstance(resp := tc.get("response") or {}, dict) and not resp.get("error")]


def _factor_nums(tool_calls: list[dict], key: str) -> list[tuple[str, float]]:
    return [(str(f.get("feature") or ""), float(v))
            for resp in _predict_responses(tool_calls) for f in resp.get("top_factors") or []
            if isinstance(f, dict) and isinstance(v := f.get(key), (int, float)) and not isinstance(v, bool)]


def normalise_factor_values(answer: str, tool_calls: list[dict]) -> tuple[str, list[str]]:
    """Rewrite a raw served factor value into the number a clinician would write."""
    if not answer or "." not in answer:
        return answer, []
    targets = [
        (val, repr(val), labels.clinical_measure("", float(labels.clinical_value(feat, val))))
        for feat, val in _factor_nums(tool_calls, "value")
        if "." in repr(val) and "e" not in repr(val).lower() and not val.is_integer()
        and len(repr(val).partition(".")[2].rstrip("0")) >= 3
    ]
    if not targets:
        return answer, []
    flags, edits = [], []
    for match in _NUM_TOKEN_RE.finditer(answer):
        tok = match.group(0)
        if "," in tok or "." not in tok or tok.startswith(("+", "-")) or answer[match.end():].lstrip().startswith("%"):
            continue
        pre = answer[:match.start()].rstrip(" \t")
        if len(pre) < len(answer[:match.start()]) and pre.lower().endswith("day") and (
            len(pre) == 3 or not (pre[-4].isalnum() or pre[-4] == "_")
        ):
            continue
        written = float(tok)
        for val, raw, cleaned in targets:
            if abs(written - round(val, 2)) <= 0.005:
                if cleaned != tok:
                    flags.append(f"factor_value_rounded:{raw}")
                    edits.append((match.start(), match.end(), cleaned))
                break
    if not edits:
        return answer, []
    out, last = [], 0
    for start, end, rep in edits:
        out.extend((answer[last:start], rep))
        last = end
    return "".join([*out, answer[last:]]), list(dict.fromkeys(flags))


def verify_risk_numbers(
    answer: str, tool_calls: list[dict], evidence_text: str = "",
    literature_text: str = "", lab_text: str = "",
) -> tuple[str, list[str]]:
    """Strip risk-shaped numbers no `predict_readmission` response supports."""
    values = [float(v) for r in _predict_responses(tool_calls) for k in ("probability", "threshold")
              if isinstance(v := r.get(k), (int, float)) and not isinstance(v, bool)]
    contributions = [v for _, v in _factor_nums(tool_calls, "contribution")]
    measurements = [*(v for _, v in _factor_nums(tool_calls, "value")), *contributions]
    corpus = "\n".join(p for p in (evidence_text, literature_text, lab_text) if p)
    known_nums, known_pcts = _numeric_tokens(corpus), _percent_tokens(corpus)

    def _matches(x: float, tol: float, pool: list[float], *, abs_cmp: bool = False) -> bool:
        return any(abs((abs(x) if abs_cmp else x) - (abs(v) if abs_cmp else v)) <= tol + 1e-12 for v in pool)

    def unsupported(sentence: str) -> list[str]:
        found = [
            f"risk_number_unsupported:{tok}"
            for m in _RISK_DECIMAL.finditer(sentence)
            if not _has_unit_tail(sentence[m.end():]) and (tok := m.group(0)).replace(",", "") not in known_nums
            and (tol := 0.5 * 10 ** -len(tok.split(".")[1])) and (val := float(tok)) is not None
            and not (_matches(val, tol, values) or _matches(val, tol, measurements) or _matches(val, tol, contributions, abs_cmp=True))
        ]
        for m in _RISK_PERCENT.finditer(sentence):
            if (num := m.group(1)) not in known_pcts:
                tol = 0.5 * 10 ** -(len(num.split(".")[1]) if "." in num else 0)
                if not (_matches(float(num) / 100.0, tol / 100.0, values) or _matches(float(num), tol, measurements)):
                    found.append(f"risk_number_unsupported:{m.group(0)}")
        return found

    cleaned, flags = _drop_sentences(answer, unsupported)
    if not flags:
        return answer, flags
    cleaned, orphaned = _drop_orphaned_risk_disclaimer(cleaned)
    return cleaned, flags + orphaned


_RISK_ANCHOR = re.compile(r"\b(?:readmission|threshold)\b", re.IGNORECASE)


def _drop_orphaned_risk_disclaimer(answer: str) -> tuple[str, list[str]]:
    """Drop "this figure is a decision-support signal" when no figure is left to point at."""
    has_disc = lambda s: "decision support signal" in " ".join(s.lower().replace("-", " ").split())
    if not has_disc(answer) or any(
        (_RISK_DECIMAL.search(s) or _RISK_PERCENT.search(s) or "100%" in s) and _RISK_ANCHOR.search(s)
        for s in sections.split_sentences(answer)
    ):
        return answer, []
    return _drop_sentences(answer, lambda s: ["risk_disclaimer_orphaned"] if has_disc(s) else [])


_ANSWER_DATE = re.compile(
    r"\b(?:January|February|March|April|May|June|July|August|September|"
    r"October|November|December)\s+\d{1,2}(?:,\s*\d{4})?\b|\b\d{1,2}/\d{1,2}/\d{2,4}\b"
)


def flag_invented_dates(answer: str, passages: list[dict]) -> list[str]:
    """Flag concrete calendar dates the source cannot have supplied."""
    if not any("___" in (p.get("text") or "") for p in passages):
        return []
    source = "\n".join(p.get("text") or "" for p in passages)
    return [f"redacted_date_filled:{m.group(0)}" for m in _ANSWER_DATE.finditer(answer) if m.group(0) not in source]


def _med_name(chunk: str) -> str:
    """Leading med-name tokens up to the first digit."""
    words: list[str] = []
    for raw in chunk.split():
        if any(ch.isdigit() for ch in raw) or not (c := "".join(ch if ch.isalpha() else " " for ch in raw.lower()).strip()):
            break
        words.extend(c.split())
    return " ".join(words)


def _section_med_entries(med_text: str) -> list[dict]:
    """Per-med entries from the discharge_medications section: {name, doses, freqs}."""
    idx = med_text.find("Discharge Medications")
    body = med_text[idx:] if idx != -1 else med_text
    groups: list[list[str]] = []
    for line in body.splitlines():
        s, i = line.lstrip(), 0
        while i < len(s) and s[i].isdigit():
            i += 1
        if i and i + 1 < len(s) and s[i] in ".)" and s[i + 1].isspace():
            groups.append([s[i + 1:].strip()])
        elif groups and line.strip():
            groups[-1].append(line.strip())
    entries = []
    for lines in groups:
        if name := _med_name(lines[0]):
            txt = " ".join(lines)
            entries.append({"name": name, "doses": _source_doses(txt), "freqs": _canon_freqs(txt)})
    return entries


def _match_entry(chunk: str, doses: set[str], entries: list[dict]) -> dict | None:
    """Best section entry for an answer med-chunk."""
    cl = chunk.lower()
    matches = [e for e in entries if e["name"] and len(e["name"]) >= 4 and e["name"] in cl]
    if not matches or len({e["name"] for e in matches}) > 1:
        return None
    if doses:
        for e in matches:
            if e["doses"] & doses:
                return e
    return next((e for e in matches if e["freqs"]), None)


_DISCHARGE_PLAN_LABEL = discharge_section.DISCHARGE_LABEL


def _sentence_units(paragraph: str) -> list[str]:
    """A paragraph's sentences, with any bold section label kept whole."""
    units, cursor = [], 0
    for match in discharge_section.NEXT_HEADING.finditer(paragraph):
        units.extend(sections.split_sentences(paragraph[cursor:match.start()]))
        units.append(match.group(0))
        cursor = match.end()
    units.extend(sections.split_sentences(paragraph[cursor:]))
    return [u.strip() for u in units if u.strip()]


def _drop_sentences(answer: str, decide: Callable[[str], list[str]]) -> tuple[str, list[str]]:
    """Rebuild `answer` without the sentences `decide` rejects, keeping its headings."""
    flags: list[str] = []
    paragraphs: list[str] = []
    for paragraph in re.split(r"\n\s*\n", answer or ""):
        kept: list[str] = []
        heading = ""
        for sentence in _sentence_units(paragraph):
            label = discharge_section.NEXT_HEADING.match(sentence)
            head = label.group(0).strip() if label else ""
            body = sentence[label.end():] if label else sentence
            if head and not body.strip():
                heading = head
                continue
            if condemned := decide(body if head else sentence):
                flags.extend(condemned)
                if head:
                    heading = head
                continue
            kept.append(f"{heading} {sentence}".strip() if heading else sentence)
            heading = ""
        if kept:
            paragraphs.append(" ".join(kept))
        elif heading:
            flags.append("section_without_sentences")
    return ("\n\n".join(paragraphs).strip(), flags) if flags else (answer, [])


def _med_region(answer: str) -> tuple[int, str]:
    """`(offset, text)` of the part of an answer that states a discharge regimen."""
    if (label_at := answer.find(_DISCHARGE_PLAN_LABEL)) >= 0:
        base = label_at + len(_DISCHARGE_PLAN_LABEL)
        following = discharge_section.NEXT_HEADING.search(answer, base)
        return base, answer[base:following.start() if following else len(answer)]
    idx = answer.lower().find("discharge medication")
    base = idx if idx != -1 else 0
    region = answer[base:]
    for hdr in ("discharge instructions", "brief hospital course", "discharge diagnosis", "discharge disposition"):
        if (j := region.lower().find(hdr)) > 0:
            region = region[:j]
            break
    return base, region


def _is_med_joiner(gap: str) -> bool:
    if not gap.strip():
        return False
    s = gap.lower().replace("as well as", " and ")
    for ch in ",/&+":
        s = s.replace(ch, " and ")
    return bool(words := s.split()) and all(w in {"and", "plus", "with"} for w in words)


def _conjoined_med_groups(sentence: str, entries: list[dict]) -> list[tuple[int, int, list[dict]]]:
    """Runs of discharge medications this sentence names with only a joiner between them."""
    low, seen, hits = sentence.lower(), set(), []
    for entry in entries:
        if len(name := str(entry.get("name") or "")) >= 4 and name not in seen and (at := low.find(name)) >= 0:
            seen.add(name)
            hits.append((at, entry))
    hits.sort(key=lambda pair: pair[0])
    groups, start, end, members = [], 0, 0, []
    for at, entry in hits:
        if members and _is_med_joiner(low[end:at]):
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
    clause_start = max(sentence.rfind(";", 0, start), sentence.rfind(",", 0, start)) + 1
    tail = sentence[end:]
    stop = min((i for i in (tail.find(","), tail.find(";")) if i >= 0), default=-1)
    return _canon_freqs(f"{sentence[clause_start:start]} {tail if stop < 0 else tail[:stop]}")


def _is_held_chunk(chunk: str) -> bool:
    low = chunk.lower()
    return "not restart" in " ".join(low.split()) or any(
        w in {"held", "stop", "stopped"} or w.startswith("discontin")
        for w in "".join(c if c.isalnum() else " " for c in low).split()
    )


def verify_med_freqs_per_med(answer: str, med_text: str) -> tuple[str, list[str]]:
    """Drop the SENTENCES whose frequency contradicts the same med's discharge entry."""
    if not med_text or not answer or not (entries := _section_med_entries(med_text)):
        return answer, []

    def conjoined_offending(sentence: str) -> list[str]:
        for start, end, members in _conjoined_med_groups(sentence, entries):
            if shared := _shared_schedule(sentence, start, end):
                found = [f"med_freq_permed_mismatch:{e['name']}:{tok}"
                         for e in members if (stated := set(e.get("freqs") or ()))
                         for tok in sorted(shared - stated)]
                if found:
                    return found
        return []

    answer, flags = _drop_sentences(answer, conjoined_offending)
    base, region = _med_region(answer)
    if not region.strip():
        return answer, flags

    def chunk_offending(sentence: str) -> list[str]:
        found: list[str] = []
        for raw in sentence.replace("\n", ",").replace(";", ",").split(","):
            chunk = raw.strip()
            if (not chunk or not any(c.isdigit() for c in chunk) or _is_held_chunk(chunk)
                    or len(doses := _norm_doses(chunk)) != 1 or not (freqs := _canon_freqs(chunk))):
                continue
            if (entry := _match_entry(chunk, doses, entries)) is not None and entry["freqs"]:
                found.extend(f"med_freq_permed_mismatch:{entry['name']}:{tok}" for tok in sorted(freqs - entry["freqs"]))
        return found

    rebuilt, region_flags = _drop_sentences(region, chunk_offending)
    return (_splice_region(answer, base, len(region), rebuilt), flags + region_flags) if region_flags else (answer, flags)


def _splice_region(answer: str, base: int, width: int, body: str) -> str:
    """Put a rebuilt region back into the answer it came from, label and all."""
    label_at = answer.find(_DISCHARGE_PLAN_LABEL)
    head = answer[:label_at] if 0 <= label_at < base else answer[:base]
    prefix, tail, body = answer[len(head):base], answer[base + width:], body.strip()
    replaced = (f"{prefix} {body}" if prefix else body) if body else ""
    return "\n\n".join(part.strip() for part in (head, replaced, tail) if part.strip())


_DISPOSITIONS = {
    name: pat for pat, name in _compile_ci((
        (r"\bskilled nursing facilit(?:y|ies)\b|\bsnf\b", "skilled_nursing"),
        (r"\bdischarg\w*\s+to\s+(?:an?\s+|the\s+)?(?:inpatient\s+|acute\s+)?rehab(?:ilitation)?\b"
         r"|\brehabilitation\s+(?:program|facility|unit|center)\b|\binpatient rehab\b", "rehabilitation"),
        (r"\bdischarg\w*\s+to\s+(?:his\s+|her\s+|their\s+)?home\b|\bsent home\b|\bhome with (?:home )?health\b|\bhome health\b", "home"),
        (r"\bhospice\b|\bcomfort care\b", "hospice"),
        (r"\blong[- ]term acute care\b|\bltac\b", "long_term_acute"),
        (r"\bassisted living\b", "assisted_living"),
        (r"\b(?:patient )?(?:expired|died|deceased)\b|\bdeath\b", "expired"),
        (r"\bpsychiatric\s+(?:facility|unit|hospital|ward)\b", "psychiatric"),
    ))
}

_UNICODE_UNIT_FOLD = str.maketrans("×³⁶µμ", "x36uu")
_EXTRA_LAB_UNITS = (
    r"meq/l", r"ml/min(?:/1\.73\s*m2)?", r"mg/l", r"ng/ml",
    r"iu/l", r"u/l", r"units?/l", r"mmhg", r"x10\^?[36]/ul",
)
_CANONICAL_PANEL_UNITS = tuple(
    re.escape(unit.lower())
    for unit in dict.fromkeys(labels.unit_for(a, ascii=True) for a in labels.PANEL_ANALYTES)
    if unit and unit != "%" and "^" not in unit
)
_LAB_VALUE = re.compile(
    r"\b(\d{1,4}(?:\.\d{1,2})?)\s*(" + "|".join((*_CANONICAL_PANEL_UNITS, *_EXTRA_LAB_UNITS)) + r")\b",
    re.IGNORECASE,
)
_NUM_TOKEN_RE = re.compile(r"(?<![\d.])[+-]?\d+(?:,\d{3})*(?:\.\d+)?(?!\.\d)(?![\d])")
_NEGATION = re.compile(r"\b(?:not|never|no longer|wasn't|isn't|without)\b", re.IGNORECASE)


def _numeric_tokens(text: str) -> frozenset[str]:
    return frozenset(m.group(0).replace(",", "") for m in _NUM_TOKEN_RE.finditer(text)) if text else frozenset()


def _percent_tokens(text: str) -> frozenset[str]:
    return frozenset(m.group(1) for m in _RISK_PERCENT.finditer(text)) if text else frozenset()


def _asserted(category: str, sentence: str, pattern: Any) -> bool:
    """True when this sentence claims the disposition, rather than denying it."""
    del category
    for match in pattern.finditer(sentence):
        clause_start = max((sentence.rfind(sep, 0, match.start()) for sep in (",", ";", ".")), default=-1) + 1
        if not _NEGATION.search(sentence[clause_start:match.start()]):
            return True
    return False


def _manifest_field(admission_context: str, field: str) -> str:
    """One `- field: value` line of the `<admission_metadata>` block, or ""."""
    for line in (admission_context or "").splitlines():
        text = line.strip()
        if text.startswith("- ") and ":" in text:
            name, _, value = text[2:].partition(":")
            if name.strip() == field:
                return value.strip()
    return ""


def _manifest_dispositions(admission_context: str) -> set[str]:
    """The dispositions the pre-flight row STATES, read as a field rather than as prose."""
    if not (value := _manifest_field(admission_context, "discharge_location")):
        return set()
    phrase = f"discharged to {value}"
    return {name for name, pat in _DISPOSITIONS.items() if pat.search(phrase)}


def verify_dispositions(
    answer: str, evidence_text: str, supported_dispositions: set[str] | None = None,
) -> tuple[str, list[str]]:
    """Drop sentences that assert a disposition the record does not contain."""
    supported = {n for n, pat in _DISPOSITIONS.items() if pat.search(evidence_text or "")} | set(supported_dispositions or ())
    return _drop_sentences(
        answer,
        lambda s: next(([f"disposition_unsupported:{n}"] for n, pat in _DISPOSITIONS.items()
                        if n not in supported and _asserted(n, s, pat)), []),
    )


def _retrieved_record_count(calls: list[dict] | None) -> int:
    """Total retrieved passages, articles, and lab series across non-error tool calls."""
    return sum(
        len(items)
        for c in calls or []
        if isinstance(c, dict) and isinstance(resp := c.get("response"), dict) and not resp.get("error")
        for key in ("passages", "articles", "trends")
        if isinstance(items := resp.get(key), list)
    )


def verify_lab_values(
    answer: str, evidence_text: str, lab_text: str = "", payload_text: str = "",
) -> tuple[str, list[str]]:
    """Drop sentences that state a measurement the record does not contain."""
    haystack_nums = _numeric_tokens(f"{evidence_text or ''}\n{lab_text or ''}\n{payload_text or ''}")
    return _drop_sentences(
        answer,
        lambda s: next(([f"lab_value_unsupported:{s[m.start():m.end()].strip()}"]
                        for m in _LAB_VALUE.finditer(s.translate(_UNICODE_UNIT_FOLD))
                        if m.group(1).replace(",", "") not in haystack_nums), []),
    )


def guard_answer(
    answer: str, tool_calls: list[dict], conversation_calls: list[dict] | None = None,
    *, literature_replay: bool = False, finish_reason: str | None = None, state: dict | None = None,
) -> dict:
    """Apply all guardrails. Returns {'answer': str, 'flags': [str]}."""
    state_dict = state or {}
    evidence = [*(tool_calls or []), *(conversation_calls or [])]
    evidence_state = state_dict.get("evidence_state")
    if not state_dict.get("deterministic_answer") and answer_text.reply_withheld(finish_reason):
        retrieved = _retrieved_record_count(tool_calls or (state_dict.get("tool_calls") or []))
        withheld = answer_text.empty_turn_sentence(
            finish_reason=finish_reason, records_retrieved=retrieved, outpatient=bool(state_dict.get("is_outpatient")),
        )
        logger.warning("reply withheld by the provider (%s); serving the withheld summary over %d retrieved record(s)",
                       finish_reason, retrieved)
        return {"answer": withheld, "flags": ["safety_withheld"]}

    passages, med_source = _passage_sections(evidence)
    flags, original = [], answer
    admission_context = state_dict.get("admission_context") or ""
    record_items = [{"section": it.section or "", "text": it.text or ""}
                    for it in (getattr(evidence_state, "items", {}) or {}).values()]
    record_text = "\n".join(it["text"] for it in record_items if it["text"].strip())
    if getattr(evidence_state, "prediction", None) and not any(str(c.get("name")) == "predict_readmission" for c in evidence):
        evidence = [*evidence, {"name": "predict_readmission", "args": {}, "response": evidence_state.prediction}]
    full_text = "\n".join(p for p in ("\n".join(p.get("text") or "" for p in passages), record_text) if p.strip())
    manifest_evidence = "\n".join(p for p in (full_text, admission_context) if p.strip())
    lab_text, lit_text = _lab_text(evidence), _literature_text(evidence)
    corpus_passages = [*passages, *record_items]
    predict_payload = "\n".join(
        str(val).strip()
        for resp in _predict_responses(evidence)
        for src in (resp, *(f for f in resp.get("top_factors") or [] if isinstance(f, dict)))
        for k in ("probability_display", "threshold_display", "value", "display", "value_display", "formatted_value")
        if (val := src.get(k)) is not None and not isinstance(val, bool) and str(val).strip()
    )
    served_factors = "\n".join(labels.clinical_measure(f, v) for f, v in _factor_nums(evidence, "value"))
    payload_text = "\n".join(p for p in (predict_payload, lit_text, admission_context, record_text, served_factors) if p)

    for fn in (
        lambda a: verify_risk_numbers(a, evidence, manifest_evidence, lit_text, lab_text),
        lambda a: redact_invented_age(a, corpus_passages, admission_context),
        lambda a: verify_med_tokens(a, full_text),
        lambda a: verify_med_freqs_per_med(a, med_source or _select_med_text(record_items)),
        lambda a: verify_dispositions(a, manifest_evidence, _manifest_dispositions(admission_context)),
        lambda a: verify_lab_values(a, full_text, lab_text, payload_text),
        lambda a: normalise_factor_values(a, evidence),
    ):
        answer, f = fn(answer)
        flags += f
    flags += flag_invented_dates(answer, corpus_passages)

    command = state_dict.get("command")
    settled = bool(state_dict.get("citations_settled"))
    if command == "summarize" and state_dict.get("has_discharge_section") is False:
        answer = discharge_section.fold_unsupported_plan_heading(answer)

    if not settled:
        answer, f = citations.enforce_citations(
            answer,
            citations.citation_bound(tool_calls, conversation_calls, evidence_state=evidence_state),
            citations.allowed_literature_pmids(
                tool_calls, conversation_calls=conversation_calls if literature_replay else None,
                replay=literature_replay, comparators=state_dict.get("comparators"),
                fallback_literature=state_dict.get("fallback_literature"),
                thread_literature=state_dict.get("thread_literature"),
            ),
            literature_indices=set((state_dict.get("pmid_numbers") or {}).values()),
        )
        flags += f

    pmid_numbers: dict[str, int] = dict(state_dict.get("pmid_numbers") or {})
    if not settled or "pmid" in answer.lower():
        answer, pmid_numbers = answer_text.finalize_markers(
            answer, tool_calls=tool_calls, replayed_tool_calls=conversation_calls,
            wants_literature=literature_replay, comparators=state_dict.get("comparators"),
            thread_literature=state_dict.get("thread_literature"),
            fallback_literature=state_dict.get("fallback_literature"),
            evidence_state=evidence_state, command=command,
            question=str(state_dict.get("question") or ""),
            driver_question=bool(state_dict.get("risk_driver_question")),
            display=state_dict.get("citation_display_map"), pmid_numbers=state_dict.get("pmid_numbers"),
        )
        if pmid_numbers and isinstance(state, dict):
            state["pmid_numbers"] = pmid_numbers

    flags += citations.evidence_kind_mismatches(
        answer, tool_calls, conversation_calls, evidence_state=evidence_state,
        citation_display_map=state_dict.get("citation_display_map"), literature_indices=set(pmid_numbers.values()),
    )
    if not answer.strip() and (original or "").strip():
        answer = answer_text.GUARDED_ABSTENTION
        flags.append("abstained_after_guard")
    return {"answer": answer, "flags": sorted(set(flags)), "pmid_numbers": pmid_numbers}
