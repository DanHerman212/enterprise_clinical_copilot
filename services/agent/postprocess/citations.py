"""Citation reconciliation and discharge-note section resolution."""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from services.agent.routing import routing
from services.mcp.retrieval import sections

KNOWN_HEADINGS = sections.KNOWN_HEADINGS

_EXTRA_HEADINGS: dict[str, tuple[str, ...]] = {
    "unit_no": ("Unit No.", "Medical Record Number", "MRN"),
    "admission_date": ("Date of Admission",),
    "discharge_date": ("Date of Discharge",),
    "date_of_birth": ("DOB",),
    "allergies": ("Allergy", "Allergies to"),
    "activity": ("Activity",),
}
SECTION_ALIASES: dict[str, tuple[str, ...]] = {
    **{s: tuple(hs) + tuple(h for h in _EXTRA_HEADINGS.get(s, ()) if h not in hs) for s, hs in KNOWN_HEADINGS.items()},
    **{s: tuple(hs) for s, hs in _EXTRA_HEADINGS.items() if s not in KNOWN_HEADINGS},
}


def extract_section(note_text: str, section: str) -> str | None:
    """Extract a named section (heading through body) using `sections.parse_note`."""
    if not note_text or not section:
        return None
    normalised = note_text.replace("\r\n", "\n").replace("\r", "\n")
    sec = sections.parse_note(normalised, extra_headings=_EXTRA_HEADINGS).get(section)
    return normalised[sec.start:sec.end].strip() if sec is not None else None


MARKER_OPEN = r"\^\["
MARKER_CLOSE = r"\]"
_NUMERIC_BODY_PATTERN = r"\d+(?:\s*,\s*\d+)*|\d+\s*-\s*\d+"
_PMID_BODY_PATTERN = r"(?i:PMID\s*:?\s*\d+(?:\s*[,;]\s*(?:PMID\s*:?\s*)?\d+)*)"
_CARETLESS_PMID_RE = re.compile(rf"(?<!\^)\[\s*{_PMID_BODY_PATTERN}\s*\]")
_CARETLESS_NUMERIC_RE = re.compile(r"(?P<gap>[ \t]*[,;]?[ \t]*)\[\s*(?P<body>\d+(?:\s*,\s*\d+)*)\s*\]")


def _marker_re(body: str, flags: int = 0) -> re.Pattern[str]:
    return re.compile(MARKER_OPEN + body + MARKER_CLOSE, flags)


_CITATION_RE = _marker_re(rf"\s*({_NUMERIC_BODY_PATTERN})\s*")
_ANY_MARKER_RE = _marker_re(r"([^\]]*)")
MARKER_PATTERN = _ANY_MARKER_RE
_KNOWN_MARKER_RE = _marker_re(rf"\s*(?:{_NUMERIC_BODY_PATTERN}|{_PMID_BODY_PATTERN})\s*")
_NUMERIC_BODY_RE = re.compile(_NUMERIC_BODY_PATTERN)
_PMID_LIST_BODY_RE = re.compile(_PMID_BODY_PATTERN)
_MAX_RANGE_SPAN = 64
_PANEL_RUN_MIN = 4
PANEL_WIDE_LAB_RUN_FLAG = "citation_panel_wide_lab_run_stripped"
RETRIEVAL_TOOLS: frozenset[str] = routing.PASSAGE_TOOLS


def _splice_spans(text: str, edits: Iterable[tuple[int, int, str]]) -> str:
    """Apply sorted non-overlapping `(start, end, replacement)` edits to `text`."""
    out, last = [], 0
    for start, end, replacement in edits:
        out.extend((text[last:start], replacement))
        last = end
    out.append(text[last:])
    return "".join(out)


def _tidy_spacing(
    answer: str, *, punct: bool = False, collapse_newlines_before_markers: bool = False, strip_outer: bool = False,
) -> str:
    """Close up stranded whitespace or punctuation left by removed markers/constructs."""
    if not answer:
        return answer
    text = re.sub(r"[ \t]*(?:\n[ \t]*)+(?=" + MARKER_OPEN + r")", " ", answer) if collapse_newlines_before_markers else answer
    text = re.sub(r"(?<=\S)[ \t]{2,}", " ", text)
    if punct:
        text = re.sub(r"[ \t]+([.,;:])", r"\1", text)
        text = re.sub(r"[,;:](?:\s*[,;:])*\s*(?=[.,;:])", "", text)
    if collapse_newlines_before_markers:
        text = "\n".join(line.rstrip(" \t") for line in text.split("\n"))
        while "\n\n\n" in text:
            text = text.replace("\n\n\n", "\n\n")
    return text.strip() if strip_outer else text


def _pmid_tokens(body: str) -> list[str]:
    """Extract digit strings from a validated PMID marker body, preserving order."""
    return [tok for part in body.replace(";", ",").split(",")
            if (tok := "".join(ch for ch in part if ch.isdigit()))]


def _expand_citations(inner: str) -> list[int]:
    """Expand a ^[n] marker body ("3" / "1, 2" / "1-3") to a number list."""
    if "-" in inner:
        a, b = (int(x.strip()) for x in inner.split("-", 1))
        return [] if b < a or (b - a + 1) > _MAX_RANGE_SPAN else list(range(a, b + 1))
    return [int(x.strip()) for x in inner.split(",") if x.strip()]


def _rewrite_markers(
    answer: str,
    transform: Callable[[str, str], str | None],
    *,
    tidy: bool = True,
) -> str:
    """Rewrite or delete `^[...]` markers; `transform(full, body)` returns None to keep, '' to drop."""
    if "^[" not in (answer or ""):
        return answer
    edits: list[tuple[int, int, str]] = []
    prev_end = 0
    removed = False
    for match in _ANY_MARKER_RE.finditer(answer):
        replacement = transform(match.group(0), match.group(1).strip())
        if replacement is None:
            continue
        start = match.start()
        if not replacement:
            while start > prev_end and answer[start - 1] in " \t":
                start -= 1
            removed = True
        edits.append((start, match.end(), replacement))
        prev_end = match.end()
    if not edits:
        return answer
    joined = _splice_spans(answer, edits)
    return _tidy_spacing(joined, punct=True) if (tidy and removed) else joined


def normalise_carets(answer: str) -> str:
    """Put the caret back on a badge the model wrote without one."""
    if not answer or "[" not in answer:
        return answer
    repaired = _CARETLESS_PMID_RE.sub(lambda match: "^" + match.group(0), answer)
    edits: list[tuple[int, int, str]] = []
    index = 0
    while (marker := _ANY_MARKER_RE.search(repaired, index)) is not None:
        index = marker.end()
        while (tail := _CARETLESS_NUMERIC_RE.match(repaired, index)) is not None and tail.start() == index:
            edits.append((tail.start(), tail.end(), tail.group("gap") + "^[" + tail.group("body") + "]"))
            index = tail.end()
    return _splice_spans(repaired, edits) if edits else repaired


def first_citation(answer: str) -> int:
    """The first citation number in the answer prose (^[n]), or 1 if none."""
    for match in _CITATION_RE.finditer(answer or ""):
        if numbers := _expand_citations(match.group(1)):
            return numbers[0]
    return 1


def normalise_grouped_pmid_markers(answer: str) -> str:
    """One badge per record, from a badge that named several."""
    def _split(_full: str, body: str) -> str | None:
        if not _PMID_LIST_BODY_RE.fullmatch(body):
            return None
        ordered = list(dict.fromkeys(_pmid_tokens(body)))
        return " ".join(f"^[PMID: {p}]" for p in ordered) if len(ordered) > 1 else None

    return _rewrite_markers(str(answer or ""), _split, tidy=False) if answer else answer


def rewrite_pmid_markers(answer: str, pmid_to_number: Mapping[str, int]) -> str:
    """Point a `^[PMID: …]` badge at the number the record was published under."""
    if not answer or not pmid_to_number:
        return answer
    answer = normalise_carets(answer)
    wanted: dict[str, int] = {}
    for pmid, number in pmid_to_number.items():
        if (ident := str(pmid or "").strip()) and not isinstance(number, bool):
            try:
                if (idx := int(number or 0)) > 0:
                    wanted[ident] = idx
            except (TypeError, ValueError):
                pass
    if not wanted:
        return answer

    def _replace(_full: str, body: str) -> str | None:
        if not _PMID_LIST_BODY_RE.fullmatch(body) or len(tokens := _pmid_tokens(body)) != 1:
            return None
        return f"^[{idx}]" if (idx := wanted.get(tokens[0])) is not None else None

    return _rewrite_markers(answer, _replace, tidy=False)


def _conclude_pmids(body: str, allowed: set[str]) -> tuple[list[str], list[str]] | None:
    """Resolve a badge naming literature records, one or several."""
    found = _pmid_tokens(body)
    if len(found) == 1:
        return None if found[0] in allowed else ([], [f"citation_out_of_range:^{found[0]}"])
    unique = list(dict.fromkeys(found))
    return (
        [f"PMID: {n}" for n in unique if n in allowed],
        [f"citation_out_of_range:^{n}" for n in unique if n not in allowed],
    )


def _conclude(
    body: str, limit: int, allowed: set[str], lit_indices: frozenset[int] = frozenset(),
) -> tuple[list[int | str], list[str]] | None:
    """What to do with one marker body. None means leave the marker exactly as written."""
    if not body:
        return [], ["citation_out_of_range:^[]"]
    if _PMID_LIST_BODY_RE.fullmatch(body):
        return _conclude_pmids(body, allowed)
    if not _NUMERIC_BODY_RE.fullmatch(body):
        return None
    numbers = list(dict.fromkeys(_expand_citations(body)))
    if not numbers:
        return [], [f"citation_out_of_range:^{body}"]
    emitted: list[int | str] = []
    flags: list[str] = []
    for n in numbers:
        if 1 <= n <= limit or n in lit_indices:
            emitted.append(n)
        elif str(n) in allowed:
            emitted.append(f"PMID: {n}")
        else:
            flags.append(f"citation_out_of_range:^{n}")
    return None if (len(numbers) == 1 and emitted == numbers) else (emitted, flags)


def enforce_citations(
    answer: str, slots: int, pmids: Iterable[str] = (),
    *, lab_positions: frozenset[int] | None = None,
    literature_indices: frozenset[int] | set[int] | None = None,
) -> tuple[str, list[str]]:
    """Keep the markers that resolve; delete the ones that do not; report the latter."""
    normalised = normalise_carets(answer or "")
    if "^[" not in normalised:
        return answer, []
    limit = max(int(slots or 0), 0)
    allowed = {str(pmid) for pmid in pmids}
    lit_indices = frozenset(literature_indices or ())
    flags: list[str] = []

    def _apply(_full: str, body: str) -> str | None:
        if (conclusion := _conclude(body, limit, allowed, lit_indices)) is None:
            return None
        kept, found = conclusion
        flags.extend(found)
        return " ".join(f"^[{m}]" for m in kept) if kept else ""

    cleaned = _rewrite_markers(normalise_grouped_pmid_markers(normalised), _apply, tidy=True)
    kept_text, collapse_flags = collapse_repeated_citations(cleaned)
    flags.extend(collapse_flags)
    if lab_positions:
        kept_text, run_flags = strip_panel_wide_lab_runs(kept_text, lab_positions)
        flags.extend(run_flags)
    return kept_text, flags


def strip_panel_wide_lab_runs(answer: str, lab_positions: frozenset[int]) -> tuple[str, list[str]]:
    """Laboratory markers taken off a sentence that names no analyte."""
    if not answer or not lab_positions:
        return answer, []
    edits: list[tuple[int, int, str]] = []
    flags: list[str] = []
    cursor = 0
    for sentence in sections.split_sentences(answer):
        if (pos := answer.find(sentence, cursor)) < 0:
            continue
        cursor = pos + len(sentence)
        cited = cited_numbers(sentence)
        if len(cited) >= _PANEL_RUN_MIN and all(p in lab_positions for p in cited):
            edits.append((pos, cursor, remove_citations(sentence, cited)))
            flags.append(PANEL_WIDE_LAB_RUN_FLAG)
    return (_splice_spans(answer, edits), flags) if flags else (answer, [])


def collapse_repeated_citations(answer: str) -> tuple[str, list[str]]:
    """Remove a marker the model stamped twice in a row: `^[1]^[1]` -> `^[1]`."""
    if "^[" not in (answer or ""):
        return answer, []
    markers = [(m.start(), m.end(), ",".join(p.strip() for p in m.group(1).split(",")))
               for m in _ANY_MARKER_RE.finditer(answer)]
    if len(markers) < 2:
        return answer, []
    edits: list[tuple[int, int, str]] = []
    prev_end = 0
    previous: tuple[int, int, str] | None = None
    for start, end, body in markers:
        if previous is not None and previous[2] == body:
            gap = answer[previous[1]:start].strip(" \t")
            if len(gap) <= 1 and gap in ("", ",", ";"):
                cut = start
                while cut > prev_end and answer[cut - 1] in " \t":
                    cut -= 1
                edits.append((cut, end, ""))
                prev_end = end
        previous = (start, end, body)
    return (_tidy_spacing(_splice_spans(answer, edits), punct=True), []) if edits else (answer, [])


def strip_markers(answer: str) -> str:
    """Every citation marker removed, for a wire that publishes no citations at all."""
    return _rewrite_markers(answer, lambda _full, _body: "")


def restore_global_markers(answer: str, citation_map: dict[str, int] | None, cite_offset: int = 0) -> str:
    """A replayed answer's markers put back into the conversation's own numbering."""
    if "^[" not in (answer or ""):
        return answer
    mapping = {str(k): pos for k, pos in (citation_map or {}).items()
               if isinstance(pos, int) and not isinstance(pos, bool)}
    if not mapping:
        return strip_numeric_markers(answer)
    restored_any = False

    def _restore(_full: str, body: str) -> str | None:
        nonlocal restored_any
        if not _NUMERIC_BODY_RE.fullmatch(body):
            return None
        restored = list(dict.fromkeys(
            str(cite_offset + pos) for n in _expand_citations(body)
            if (pos := mapping.get(str(n))) is not None and cite_offset + pos >= 1
        ))
        if restored:
            restored_any = True
            return " ".join(f"^[{n}]" for n in restored)
        return ""

    result = _rewrite_markers(answer, _restore)
    return result if restored_any else strip_numeric_markers(answer)


def strip_numeric_markers(answer: str) -> str:
    """Numeric markers removed; `^[PMID: ...]` badges left exactly as written."""
    return _rewrite_markers(answer, lambda _full, body: "" if _NUMERIC_BODY_RE.fullmatch(body) else None)


def drop_unknown_markers(answer: str) -> str:
    """Remove `^[...]` markers that are neither a passage number nor a PMID badge."""
    return _rewrite_markers(answer, lambda full, _body: None if _KNOWN_MARKER_RE.fullmatch(full) else "")


_LIST_ITEM_RE = re.compile(r"^(\s*)(?:[-*+]|\d+[.)])\s+")
_TRAILING_MARKER_RE = re.compile(r"\s*" + MARKER_OPEN + r"\s*(\d+)\s*" + MARKER_CLOSE + r"(?P<tail>[.,;:]?)\s*$")


def dedupe_list_citations(answer: str) -> str:
    """Take one repeated marker off a list, and put it where it belongs."""
    if not answer or "^[" not in answer:
        return answer
    lines = answer.split("\n")
    out, index = list(lines), 0
    while index < len(lines):
        if not _LIST_ITEM_RE.match(lines[index]):
            index += 1
            continue
        start = index
        while index < len(lines) and _LIST_ITEM_RE.match(lines[index]):
            index += 1
        block = list(range(start, index))
        marks = [m for ln in block if (m := _TRAILING_MARKER_RE.search(lines[ln])) is not None]
        if len(block) < 2 or len(marks) != len(block) or len({m.group(1) for m in marks}) != 1:
            continue
        marker = f"^[{marks[0].group(1)}]"
        stripped = [(lines[ln][:m.start()] + m.group("tail")).rstrip() for ln, m in zip(block, marks)]
        if any(not _LIST_ITEM_RE.sub("", t, count=1).strip() for t in stripped):
            continue
        introduces = start > 0 and lines[start - 1].rstrip().endswith(":")
        keep_on = None if introduces else block[-1]
        for ln, text in zip(block, stripped):
            if ln != keep_on:
                out[ln] = text
        if introduces and marker not in lines[start - 1]:
            out[start - 1] = f"{lines[start - 1].rstrip()[:-1].rstrip()} {marker}:"
    return "\n".join(out)


def cited_numbers(answer: str) -> list[int]:
    """Distinct citation numbers in the answer prose, ascending."""
    return sorted({n for m in _CITATION_RE.finditer(answer or "") for n in _expand_citations(m.group(1))})


def remove_citations(answer: str, numbers: Iterable[int]) -> str:
    """Take the named positions out of every numeric marker, keeping the others."""
    drop = {int(n) for n in numbers or ()}
    if not drop:
        return answer

    def _drop(_full: str, body: str) -> str | None:
        if not _NUMERIC_BODY_RE.fullmatch(body):
            return None
        expanded = _expand_citations(body)
        kept = [n for n in expanded if n not in drop]
        if len(kept) == len(expanded):
            return None
        return " ".join(f"^[{n}]" for n in kept) if kept else ""

    return _rewrite_markers(answer, _drop)


def compact_display_numbers(answer: str, *, skip_numbers: Iterable[int] | None = None) -> tuple[str, dict[str, int]]:
    """Renumber the answer's note markers to `1..K`, leaving `skip_numbers` intact."""
    if not answer:
        return answer, {}
    reserved = {int(n) for n in (skip_numbers or ())}
    display: dict[str, int] = {}
    edits: list[tuple[int, int, str]] = []
    for match in _ANY_MARKER_RE.finditer(answer):
        if not _NUMERIC_BODY_RE.fullmatch(body := match.group(1).strip()):
            continue
        numbers = _expand_citations(body)
        if not numbers or all(n in reserved for n in numbers):
            continue
        shown: list[str] = []
        for number in numbers:
            if number in reserved:
                shown.append(str(number))
                continue
            if (key := next((k for k, orig in display.items() if orig == number), None)) is None:
                idx = len(display) + 1
                while idx in reserved:
                    idx += 1
                display[key := str(idx)] = number
            if key not in shown:
                shown.append(key)
        edits.append((match.start(), match.end(), " ".join(f"^[{n}]" for n in shown)))
    return (_splice_spans(answer, edits), display) if display else (answer, {})


_INTENT_SECTIONS: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
    (("discharge_medications", "discharge_instructions"), ("medication", "medications", "meds", "discharged on")),
    (("discharge_instructions",), ("instruction", "instructions")),
    (("discharge_diagnosis",), ("diagnosis", "diagnoses")),
    (("brief_hospital_course",), ("hospital course", "admission course")),
)


def intent_sections(question: str | None) -> tuple[str, ...]:
    """The discharge-note sections a question clearly targets, in preference order."""
    if not question:
        return ()
    q = question.lower()
    matched = [secs for secs, needles in _INTENT_SECTIONS if any(n in q for n in needles)]
    return matched[0] if len(matched) == 1 else ()


LAB_SECTION = "laboratory_trends"
LAB_SOURCE = "Laboratory trends"


def _format_reading(value: object, decimals: object) -> str:
    if isinstance(value, bool):
        return str(value)
    places = 2
    if decimals is not None and not isinstance(decimals, bool):
        try:
            places = max(0, min(int(decimals), 10))
        except (TypeError, ValueError):
            pass
    try:
        return f"{float(value):.{places}f}"
    except (TypeError, ValueError):
        return str(value)


def day_text(day: object) -> str:
    """A hospital day written whole, so a citation's passage reads like the answer does."""
    return str(day) if isinstance(day, bool) or not isinstance(day, (int, float)) else f"{float(day):g}"


def lab_passage(trend: dict) -> dict:
    """One analyte's trajectory, as a passage a citation can resolve to."""
    label = str(trend.get("label") or trend.get("key") or "Laboratory value").strip()
    unit, dec = str(trend.get("unit") or "").strip(), trend.get("decimals")
    readings: list[str] = []
    for pt in trend.get("series") or []:
        if not isinstance(pt, dict):
            continue
        day, flag = pt.get("day"), str(pt.get("flag") or "").strip()
        when = f"day {day_text(day)}" if isinstance(day, (int, float)) and not isinstance(day, bool) else "day unknown"
        readings.append(f"{_format_reading(pt.get('value'), dec)} ({when}{', ' + flag if flag and flag != 'normal' else ''})")
    low, high = trend.get("reference_low"), trend.get("reference_high")
    interval = ""
    if (isinstance(low, (int, float)) and not isinstance(low, bool)
            and isinstance(high, (int, float)) and not isinstance(high, bool)):
        interval = f" Reference interval {_format_reading(low, dec)}-{_format_reading(high, dec)}{' ' + unit if unit else ''}."
    trajectory = "; ".join(readings) if readings else "no values recorded"
    return {
        "section": LAB_SECTION,
        "text": f"{label}{' (' + unit + ')' if unit else ''} across this admission: {trajectory}.{interval}".strip(),
        "cite_source": LAB_SOURCE,
        "cite_title": f"{label} trajectory",
    }


def citable_passages(payload: object) -> list[dict]:
    """The citable units one tool result contributes, in the order it gave them."""
    if not isinstance(payload, dict):
        return []
    if isinstance(passages := payload.get("passages"), list):
        return [p for p in passages if isinstance(p, dict)]
    if isinstance(trends := payload.get("trends"), list):
        return [lab_passage(t) for t in trends if isinstance(t, dict)]
    return []


def passage_total(payload: object) -> int:
    return len(citable_passages(payload))


@dataclass(frozen=True)
class EvidenceLedger:
    """One turn's citable units, in the order the model was shown them."""

    calls: tuple[dict, ...] = ()
    units: tuple[dict, ...] = ()

    @classmethod
    def of(cls, *call_groups: list[dict] | None, evidence_state: Any = None) -> EvidenceLedger:
        calls = tuple(c for g in call_groups for c in (g or []) if isinstance(c, dict))
        units = (tuple(evidence_state.ordered_citable_units()) if evidence_state is not None
                 else tuple(u for c in calls for u in citable_passages(c.get("response"))))
        return cls(calls=calls, units=units)

    @classmethod
    def from_state(cls, evidence_state: Any, *call_groups: list[dict] | None) -> EvidenceLedger:
        return cls.of(*call_groups, evidence_state=evidence_state)

    @property
    def passage_count(self) -> int:
        return len(self.units)

    @property
    def literature_start(self) -> int:
        return self.passage_count + 1

    def unit(self, number: int) -> dict | None:
        return self.units[number - 1] if 1 <= number <= len(self.units) else None


_NOTE_CLAIM_RE = re.compile(r"(?i:\b(?:notes?|chart|record|documented|documentation|discharge summary)\b)")


def evidence_kind_mismatches(
    answer: str, tool_calls: list[dict] | None, conversation_calls: list[dict] | None = None,
    *, evidence_state: Any = None, citation_display_map: Mapping[str, int] | None = None,
    literature_indices: Iterable[int] | None = None,
) -> list[str]:
    """Markers that cite laboratory series beside a claim about the note."""
    if not answer or not (ledger := EvidenceLedger.of(conversation_calls, tool_calls, evidence_state=evidence_state)).units:
        return []
    display_to_pos: dict[int, int] = {}
    for disp, pos in (citation_display_map or {}).items():
        try:
            display_to_pos[int(disp)] = int(pos)
        except (TypeError, ValueError):
            pass
    lit_nums = {int(n) for n in (literature_indices or ())}
    flags: list[str] = []
    for sentence in sections.split_sentences(answer):
        cited = [n for m in _ANY_MARKER_RE.finditer(sentence)
                 if _NUMERIC_BODY_RE.fullmatch(body := m.group(1).strip())
                 for n in _expand_citations(body)
                 if n not in lit_nums or str(n) in (citation_display_map or {})]
        if cited and _NOTE_CLAIM_RE.search(sentence) and all(
            (u := ledger.unit(display_to_pos.get(n, n))) is not None and u.get("section") == LAB_SECTION for n in cited
        ):
            flags.extend(f"citation_kind_mismatch:^{n}" for n in cited)
    return flags


def citation_bound(
    tool_calls: list[dict] | None, conversation_calls: list[dict] | None = None, *, evidence_state: Any = None,
) -> int:
    """How many numbered citations this conversation's answer may address."""
    return EvidenceLedger.of(conversation_calls, tool_calls, evidence_state=evidence_state).passage_count or literature_slots(tool_calls)


def _searched_for_evidence(call: Mapping[str, Any]) -> bool:
    if not isinstance(call, Mapping):
        return False
    args = call.get("args")
    if isinstance(args, str) and args.strip():
        try:
            args = json.loads(args)
        except (ValueError, TypeError):
            args = None
    return str((args.get("scope") if isinstance(args, Mapping) else None) or "general").strip().lower() == "general"


def literature_calls(tool_calls: list[dict] | None, conversation_calls: list[dict] | None = None) -> list[dict]:
    """Every `search_literature` call this turn's answer may rest on, in call order."""
    found = [c for c in (tool_calls or [])
             if isinstance(c, dict) and c.get("name") in routing.LITERATURE_TOOLS and _searched_for_evidence(c)]
    if found:
        return found
    return [c for c in reversed(list(conversation_calls or []))
            if isinstance(c, dict) and c.get("name") in routing.LITERATURE_TOOLS and _searched_for_evidence(c)][:1]


def literature_call(tool_calls: list[dict] | None, conversation_calls: list[dict] | None = None) -> dict | None:
    """The first call `literature_calls` returns, or None."""
    calls = literature_calls(tool_calls, conversation_calls)
    return calls[0] if calls else None


def literature_articles(calls: list[dict] | None) -> list[dict]:
    """Every record those searches returned, once each, in the order first seen."""
    seen, articles = set(), []
    for call in calls or []:
        if isinstance(resp := (call or {}).get("response"), dict):
            for article in resp.get("articles") or []:
                if isinstance(article, dict) and (pmid := str(article.get("pmid") or "").strip()) and pmid not in seen:
                    seen.add(pmid)
                    articles.append(article)
    return articles


def literature_slots(tool_calls: list[dict] | None) -> int:
    return len(literature_articles(literature_calls(tool_calls)))


def literature_pmids(tool_calls: list[dict] | None, conversation_calls: list[dict] | None = None) -> frozenset[str]:
    return frozenset(str(a["pmid"]).strip() for a in literature_articles(literature_calls(tool_calls, conversation_calls)))


def literature_marker_rewrites(calls: list[dict] | None) -> dict[str, str]:
    """{display number: pmid} for the published records a turn's searches held."""
    markers: dict[str, str] = {}
    for call in calls or []:
        if not isinstance(call, dict) or str(call.get("name") or "") not in routing.LITERATURE_TOOLS:
            continue
        resp = call.get("response") if isinstance(call.get("response"), dict) else call.get("payload")
        if isinstance(resp, dict) and isinstance(pairs := resp.get("cited_markers"), Mapping):
            for number, pmid in pairs.items():
                if (k := str(number or "").strip()).isdigit() and (v := str(pmid or "").strip()):
                    markers.setdefault(k, v)
    return markers


def rewrite_literature_markers(answer: str, markers: Mapping[str, str]) -> str:
    """A replayed answer's published-record numbers put back as `^[PMID: <id>]`."""
    if not answer or not markers or "^[" not in answer:
        return answer

    def _rewrite(_full: str, body: str) -> str | None:
        if not _NUMERIC_BODY_RE.fullmatch(body) or not (numbers := _expand_citations(body)):
            return None
        return " ".join(dict.fromkeys(f"^[PMID: {markers[str(n)]}]" if str(n) in markers else f"^[{n}]" for n in numbers))

    return _rewrite_markers(normalise_carets(answer), _rewrite, tidy=False)


def record_pmids(rows: Iterable[dict] | None) -> frozenset[str]:
    return frozenset(p for r in rows or [] if isinstance(r, dict) and (p := str(r.get("pmid") or "").strip()))


def comparator_pmids(comparators: list[dict] | None) -> frozenset[str]:
    return record_pmids(comparators)


def published_literature_pmids(tool_calls: list[dict] | None) -> frozenset[str]:
    return frozenset(
        text for c in tool_calls or [] if isinstance(c, dict) and isinstance(resp := c.get("response"), dict)
        for pmid in resp.get("fallback_pmids") or () if (text := str(pmid or "").strip())
    )


def allowed_literature_pmids(
    tool_calls: list[dict] | None = None, *, conversation_calls: list[dict] | None = None,
    replay: bool = False, comparators: list[dict] | None = None,
    fallback_literature: list[dict] | None = None, thread_literature: list[dict] | None = None,
) -> frozenset[str]:
    """Every PMID a turn may write as `^[PMID: …]`, from every channel, in one place."""
    return (
        literature_pmids(tool_calls or [], (conversation_calls or None) if replay else None)
        | record_pmids(comparators) | record_pmids(fallback_literature)
        | published_literature_pmids(tool_calls) | record_pmids(thread_literature)
    )


def resolve_pmid_numbers(
    answer: str, tool_calls: list[dict] | None = None,
    *, replayed_calls: list[dict] | None = None, literature_replay: bool = False,
    comparators: list[dict] | None = None, fallback_literature: list[dict] | None = None,
    thread_literature: list[dict] | None = None, note_max: int = 0, note_count: int | None = None,
) -> dict[str, int]:
    """Assign sequential display citation numbers for all cited literature and comparator PMIDs."""
    cited = cited_pmids(answer)
    cited_set = set(cited)
    replayed = (replayed_calls or None) if literature_replay else None
    allowed = allowed_literature_pmids(
        tool_calls or [], conversation_calls=replayed, replay=literature_replay,
        comparators=comparators, fallback_literature=fallback_literature, thread_literature=thread_literature,
    )
    extra = [a for src in (thread_literature or (), fallback_literature or ())
             for a in src if isinstance(a, dict) and str(a.get("pmid") or "").strip() in cited_set]
    records, seen_pmids = [], set()
    for article in [*literature_articles(literature_calls(tool_calls or [], replayed)), *extra]:
        if (pmid := str(article.get("pmid") or "").strip()) and pmid not in seen_pmids and pmid in allowed:
            seen_pmids.add(pmid)
            records.append(article)
    visible = records if (literature_calls(tool_calls or []) or cited) else []
    pmid_numbers: dict[str, int] = {}
    published_count = 0
    for offset, article in enumerate(visible):
        if (pmid := str(article.get("pmid") or "").strip()) and (not cited_set or pmid in cited_set):
            pmid_numbers[pmid] = note_max + 1 + offset
            published_count += 1
    comp_index = (note_max if note_count is None else note_count) + published_count + 1
    for row in comparators or ():
        if isinstance(row, dict) and (pmid := str(row.get("pmid") or "").strip()) and pmid not in pmid_numbers:
            pmid_numbers[pmid] = comp_index
            comp_index += 1
    return pmid_numbers


def cited_pmids(answer: str) -> list[str]:
    """The PMIDs the ANSWER names, in the order it first names them."""
    return list(dict.fromkeys(
        n for m in _ANY_MARKER_RE.finditer(normalise_carets(answer or ""))
        if _PMID_LIST_BODY_RE.fullmatch(body := m.group(1).strip())
        for n in _pmid_tokens(body)
    ))


def cited_articles(payload: object, answer: str, *, call: dict[str, Any] | None = None) -> list[dict]:
    """The records one search returned that that turn's OWN answer addressed by PMID."""
    if (call is not None and not _searched_for_evidence(call)) or not isinstance(payload, dict):
        return []
    named = set(cited_pmids(answer))
    if isinstance(stamped := payload.get("cited_pmids"), list):
        named |= {str(v).strip() for v in stamped if str(v or "").strip()}
    return [a for a in payload.get("articles") or []
            if isinstance(a, dict) and str(a.get("pmid") or "").strip() in named] if named else []


def citation_header(number: int, modality: str) -> str:
    del modality
    return f"^[{number}]"


def citation_fields(number: int, modality: str) -> dict[str, Any]:
    return {"cite": number, "cite_modality": modality, "cite_header": citation_header(number, modality)}


ZERO_UNIT_NOTE = "this result publishes no citable unit; no sentence about it may carry a ^[n]"
PRINTED_FORMS = ("cite_header", "admission_metadata", "zero_unit_note")


def zero_unit_fields() -> dict[str, Any]:
    return {"cite": None, "citable": False, "cite_note": ZERO_UNIT_NOTE}
_WRAPPER_BRACKET_RE = re.compile(
    rf"(?i:\[(?:(?:\s*(?:citation|cite)\b)|(?:[^\[\]^]|\^(?!\[))*{MARKER_OPEN}[^{MARKER_CLOSE}]*{MARKER_CLOSE})"
    rf"(?:[^\[\]^]|\^(?!\[)|{MARKER_OPEN}[^{MARKER_CLOSE}]*{MARKER_CLOSE})*\])"
)
_EVIDENCE_SENTINEL_RE = re.compile(
    r"(?i:(?:```[A-Za-z0-9_-]*[ \t]*\r?\n?[ \t]*)?"
    r"\{[^{}]*\"evidence_found\"[^{}]*:[^{}]*(?:true|false)[^{}]*\}(?:[ \t]*\r?\n?[ \t]*```)?)"
)


def _strip_admission_metadata(text: str) -> tuple[str, bool]:
    tag, close_tag, lower, found, pos = "<admission_metadata", "</admission_metadata>", text.lower(), False, 0
    while (start := lower.find(tag, pos)) >= 0:
        after = start + len(tag)
        if after < len(text) and text[after] not in " \t\r\n/>":
            pos = after
            continue
        if (gt := text.find(">", after)) < 0:
            break
        end = (gt + 1) if text[gt - 1] == "/" else (
            close + len(close_tag) if (close := lower.find(close_tag, gt + 1)) >= 0 else gt + 1
        )
        text, lower, found = text[:start] + text[end:], (text[:start] + text[end:]).lower(), True
    return text, found


def strip_printed_constructs(answer: str) -> tuple[str, list[str]]:
    """Remove the constructs this package prints for the model from the served prose."""
    if not answer:
        return answer, []
    flags: list[str] = []
    text, sentinel_count = _EVIDENCE_SENTINEL_RE.subn("", answer)
    if sentinel_count:
        flags.append("citation_printed_construct:evidence_found")
    text, had_admission = _strip_admission_metadata(text)
    if had_admission:
        flags.append("citation_printed_construct:admission_metadata")
    if ZERO_UNIT_NOTE in text:
        text = text.replace(ZERO_UNIT_NOTE, "")
        flags.append("citation_printed_construct:zero_unit_note")
    spans = list(_WRAPPER_BRACKET_RE.finditer(text))
    if not spans:
        return (_tidy_spacing(text, collapse_newlines_before_markers=True, strip_outer=True), list(dict.fromkeys(flags))) if flags else (answer, [])
    edits, seen, last = [], set(), 0
    for span in spans:
        seen.update(m.group(1).strip() for m in _ANY_MARKER_RE.finditer(text[last:span.start()]))
        kept: list[str] = []
        for match in _ANY_MARKER_RE.finditer(span.group(0)):
            if (b := match.group(1).strip()) and b not in seen:
                seen.add(b)
                kept.append(match.group(0))
        edits.append((span.start(), span.end(), " ".join(kept)))
        flags.append("citation_printed_construct:cite_header")
        last = span.end()
    return _tidy_spacing(_splice_spans(text, edits), collapse_newlines_before_markers=True, strip_outer=True), list(dict.fromkeys(flags))


def note_modality(section: Any) -> str:
    return f"CLINICAL NOTE SECTION — {str(section or '').strip() or 'unrecorded section'}"


def lab_modality(trend: dict[str, Any]) -> str:
    return f"STRUCTURED LAB TREND — {str(trend.get('label') or trend.get('key') or '').strip() or 'laboratory value'}"


def literature_modality(article: dict[str, Any]) -> str:
    return "PUBLISHED RECORD"


def render_numbered(
    payload: Any, offset: int = 0, dress: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    *, ref_ids: Sequence[int] | None = None,
) -> Any:
    """Stamp the citation numbers onto the copy of a tool result the model reads."""
    if not isinstance(payload, dict):
        return payload
    for key, mod_fn in (("passages", lambda it: note_modality(it.get("section"))), ("trends", lab_modality)):
        if not isinstance(items := payload.get(key), list):
            continue
        if not any(isinstance(it, dict) for it in items):
            return {**payload, **zero_unit_fields()}
        numbered, slot = [], 0
        for item in items:
            if isinstance(item, dict):
                slot += 1
                num = int(ref_ids[slot - 1]) if ref_ids is not None and slot <= len(ref_ids) else offset + slot
                numbered.append({**(dress(item) if dress is not None else dict(item)), **citation_fields(num, mod_fn(item))})
            else:
                numbered.append(item)
        return dict(payload, **{key: numbered})
    articles = payload.get("articles")
    if isinstance(articles, list) and any(isinstance(a, dict) for a in articles):
        return dict(payload, articles=[
            {**a, **citation_fields(i, literature_modality(a))} if isinstance(a, dict) else a
            for i, a in enumerate(articles, start=1)
        ])
    return {**payload, **zero_unit_fields()} if ("passages" in payload or "trends" in payload) else payload
