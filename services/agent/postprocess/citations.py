"""Citation reconciliation and discharge-note section resolution."""

import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from services.agent.routing import routing
from services.mcp.retrieval.sections import KNOWN_HEADINGS

_EXTRA_HEADINGS: dict[str, tuple[str, ...]] = {
    "unit_no": ("Unit No.", "Medical Record Number", "MRN"),
    "admission_date": ("Date of Admission",),
    "discharge_date": ("Date of Discharge",),
    "date_of_birth": ("DOB",),
    "allergies": ("Allergy", "Allergies to"),
    "activity": ("Activity",),
}

SECTION_ALIASES: dict[str, tuple[str, ...]] = {}
for _section, _headings in KNOWN_HEADINGS.items():
    SECTION_ALIASES[_section] = tuple(_headings) + tuple(
        h for h in _EXTRA_HEADINGS.get(_section, ()) if h not in _headings
    )
for _section, _headings in _EXTRA_HEADINGS.items():
    SECTION_ALIASES.setdefault(_section, tuple(_headings))
del _section, _headings

_ALL_HEADERS = tuple(h for aliases in SECTION_ALIASES.values() for h in aliases)


def extract_section(note_text: str, section: str) -> str | None:
    """Extract a named section's body from a full note."""
    if not note_text:
        return None
    aliases = SECTION_ALIASES.get(section) or (str(section or "").replace("_", " "),)
    if not aliases[0]:
        return None
    start = None
    matched = None
    for alias in aliases:
        m = re.search(
            rf"(^|\n)\s*{re.escape(alias)}\b\s*:", note_text, re.IGNORECASE
        )
        if m:
            anchor = m.group(1)
            rest = m.group(0)[len(anchor):]
            ws = len(rest) - len(rest.lstrip())
            start = m.start() + len(anchor) + ws
            matched = rest[ws:]
            break
    if start is None or matched is None:
        return None
    end = len(note_text)
    for header in _ALL_HEADERS:
        hm = re.search(
            rf"\n\s*{re.escape(header)}\s*:",
            note_text[start + len(matched):],
            re.IGNORECASE,
        )
        if hm:
            candidate = start + len(matched) + hm.start()
            if candidate < end:
                end = candidate
    return note_text[start:end].strip()


MARKER_OPEN = r"\^\["
MARKER_CLOSE = r"\]"

MARKER_OPEN_OPTIONAL = r"\^?\["

_CARETLESS_PMID_RE = re.compile(
    r"(?<!\^)\[\s*+PMID\s*+(?::\s*+)?\d++"
    r"(?:\s*+[,;]\s*+(?:PMID\s*+(?::\s*+)?)?\d++)*+\s*+\]",
    re.IGNORECASE,
)

_CARETLESS_NUMERIC_RE = re.compile(
    r"(?P<gap>[ \t]{0,16}(?:[,;][ \t]{0,16})?)"
    r"\[\s{0,8}(?P<body>\d{1,12}(?:\s{0,8},\s{0,8}\d{1,12}){0,64})\s{0,8}\]"
)


def normalise_carets(answer: str) -> str:
    """Put the caret back on a badge the model wrote without one."""
    if not answer or "[" not in answer:
        return answer
    repaired = _CARETLESS_PMID_RE.sub(lambda match: "^" + match.group(0), answer)
    out: list[str] = []
    last = 0
    index = 0
    while True:
        marker = _ANY_MARKER_RE.search(repaired, index)
        if marker is None:
            break
        out.append(repaired[last:marker.end()])
        index = marker.end()
        last = index
        while True:
            tail = _CARETLESS_NUMERIC_RE.match(repaired, index)
            if tail is None or tail.start() != index:
                break
            out.append(tail.group("gap") + "^[" + tail.group("body") + "]")
            index = tail.end()
            last = index
    out.append(repaired[last:])
    return "".join(out)


def _marker_re(body: str, flags: int = 0) -> "re.Pattern[str]":
    """Compile a marker pattern from its BODY: everything between the two tokens."""
    return re.compile(MARKER_OPEN + body + MARKER_CLOSE, flags)


_FIRST_CITATION_RE = re.compile(MARKER_OPEN + r"(\d+)")


def first_citation(answer: str) -> int:
    """The first citation number in the answer prose (^[n]), or 1 if none."""
    m = _FIRST_CITATION_RE.search(answer or "")
    return int(m.group(1)) if m else 1


_CITATION_RE = _marker_re(r"(\d+(?:\s*,\s*\d+)*|\d+\s*-\s*\d+)")


def _expand_citations(inner: str) -> list[int]:
    """Expand a ^[n] marker body ("3" / "1, 2" / "1-3") to a number list."""
    if "-" in inner:
        a, b = (int(x.strip()) for x in inner.split("-", 1))
        return list(range(a, b + 1))
    return [int(x.strip()) for x in inner.split(",") if x.strip()]


_CLUSTER_GAP_RE = re.compile(r"\A[ \t]*+(?:[,;][ \t]*+)?+\Z")


def _renumber_citations(answer: str) -> tuple[str, dict[int, int]]:
    """Expand each citation cluster to one single-number marker per source."""
    if not answer:
        return answer, {}
    markers = list(_CITATION_RE.finditer(answer))
    if not markers:
        return answer, {}
    clusters: list[list[re.Match]] = [[markers[0]]]
    for m in markers[1:]:
        gap = answer[clusters[-1][-1].end():m.start()]
        if _CLUSTER_GAP_RE.fullmatch(gap):
            clusters[-1].append(m)
        else:
            clusters.append([m])
    numbers: dict[int, int] = {}
    out: list[str] = []
    last = 0
    for cl in clusters:
        out.append(answer[last:cl[0].start()])
        seen: list[int] = []
        for m in cl:
            for num in _expand_citations(m.group(1)):
                if num not in seen:
                    seen.append(num)
                    numbers[num] = num
        out.append(" ".join(f"^[{num}]" for num in seen))
        last = cl[-1].end()
    out.append(answer[last:])
    return "".join(out), numbers


RETRIEVAL_TOOLS: frozenset[str] = routing.PASSAGE_TOOLS


_ANY_MARKER_RE = _marker_re(r"([^\]]*)")

MARKER_PATTERN = _ANY_MARKER_RE

_KNOWN_MARKER_RE = _marker_re(
    r"\s*(?:\d+(?:\s*,\s*\d+)*|\d+\s*-\s*\d+|PMID:\s*\d+(?:\s*[,;]\s*(?:PMID\s*:?\s*)?\d+)*)\s*",
    re.IGNORECASE,
)

_NUMERIC_BODY_RE = re.compile(r"\d+(?:\s*,\s*\d+)*|\d+\s*-\s*\d+")

_PMID_BODY_RE = re.compile(r"PMID:?\s*(\d+)", re.IGNORECASE)

_PMID_LIST_BODY_RE = re.compile(r"PMID:?\s*\d+(?:\s*,\s*\d+)*", re.IGNORECASE)


_GROUPED_PMID_RE = _marker_re(
    r"\s*PMID\s*:?\s*\d+(?:\s*[,;]\s*(?:PMID\s*:?\s*)?\d+)+\s*",
    re.IGNORECASE,
)


def normalise_grouped_pmid_markers(answer: str) -> str:
    """One badge per record, from a badge that named several."""
    if not _GROUPED_PMID_RE.search(str(answer or "")):
        return answer

    def _split(match: "re.Match[str]") -> str:
        identifiers = re.findall(r"\d+", match.group(0))
        ordered = list(dict.fromkeys(identifiers))
        return " ".join(f"^[PMID: {pmid}]" for pmid in ordered)

    return _GROUPED_PMID_RE.sub(_split, answer)


_SINGLE_PMID_BODY_RE = re.compile(
    r"\A\s*+PMID\s*+(?::\s*+)?+(\d++)\s*+\Z", re.IGNORECASE
)


def rewrite_pmid_markers(answer: str, pmid_to_number: Mapping[str, int]) -> str:
    """Point a `^[PMID: …]` badge at the number the record was published under."""
    if not answer or not pmid_to_number:
        return answer
    answer = normalise_carets(answer)
    if "^[" not in answer:
        return answer
    wanted: dict[str, int] = {}
    for pmid, number in pmid_to_number.items():
        identifier = str(pmid or "").strip()
        try:
            index = int(number or 0)
        except (TypeError, ValueError):
            continue
        if identifier and index > 0:
            wanted[identifier] = index
    if not wanted:
        return answer

    def _replace(match: "re.Match[str]") -> str:
        found = _SINGLE_PMID_BODY_RE.fullmatch(match.group(1))
        if not found:
            return match.group(0)
        index = wanted.get(found.group(1))
        return match.group(0) if index is None else f"^[{index}]"

    return _ANY_MARKER_RE.sub(_replace, answer)


def enforce_citations(
    answer: str,
    slots: int,
    pmids: "Iterable[str]" = (),
    *,
    lab_positions: "frozenset[int] | None" = None,
) -> tuple[str, list[str]]:
    """Keep the markers that resolve; delete the ones that do not; report the latter."""
    if "^[" not in normalise_carets(answer or ""):
        return answer, []
    answer = normalise_carets(answer)
    answer = normalise_grouped_pmid_markers(answer)
    limit = max(int(slots or 0), 0)
    allowed = {str(pmid) for pmid in pmids}
    flags: list[str] = []
    out: list[str] = []
    last = 0

    for match in _ANY_MARKER_RE.finditer(answer):
        body = match.group(1).strip()
        conclusion = _conclude(body, limit, allowed)
        if conclusion is None:
            continue
        start = match.start()
        while start > last and answer[start - 1] in " \t":
            start -= 1
        lead = answer[start:match.start()]
        out.append(answer[last:start])
        kept, found = conclusion
        flags.extend(found)
        if kept:
            out.append(lead + " ".join(f"^[{marker}]" for marker in kept))
        last = match.end()
    out.append(answer[last:])
    kept, collapse_flags = collapse_repeated_citations(
        _tidy_removed_markers("".join(out)))
    flags.extend(collapse_flags)
    if lab_positions:
        kept, run_flags = strip_panel_wide_lab_runs(kept, lab_positions)
        flags.extend(run_flags)
    return kept, flags


def _marker_key(body: str) -> str:
    """One marker's identity, compared rather than printed: `1, 2` and `1,2` agree."""
    return ",".join(part.strip() for part in str(body or "").split(","))


_PANEL_RUN_MIN = 4

PANEL_WIDE_LAB_RUN_FLAG = "citation_panel_wide_lab_run_stripped"


def strip_panel_wide_lab_runs(
    answer: str,
    lab_positions: "frozenset[int]",
) -> tuple[str, list[str]]:
    """Laboratory markers taken off a sentence that names no analyte."""
    if not answer or not lab_positions:
        return answer, []
    pieces: list[str] = []
    flags: list[str] = []
    cursor = 0
    for match in _SENTENCE_RE.finditer(answer):
        sentence = match.group(0)
        cited = cited_numbers(sentence)
        if (len(cited) >= _PANEL_RUN_MIN
                and all(position in lab_positions for position in cited)):
            pieces.append(answer[cursor:match.start()])
            pieces.append(remove_citations(sentence, cited))
            cursor = match.end()
            flags.append(PANEL_WIDE_LAB_RUN_FLAG)
            continue
    if not flags:
        return answer, []
    pieces.append(answer[cursor:])
    return "".join(pieces), flags


def collapse_repeated_citations(answer: str) -> tuple[str, list[str]]:
    """Remove a marker the model stamped twice in a row: `^[1]^[1]` -> `^[1]`."""
    if "^[" not in (answer or ""):
        return answer, []
    markers = [
        (match.start(), match.end(), _marker_key(match.group(1)))
        for match in _ANY_MARKER_RE.finditer(answer)
    ]
    if len(markers) < 2:
        return answer, []

    removals: list[tuple[int, int]] = []
    previous: tuple[int, int, str] | None = None
    for start, end, body in markers:
        if (previous is not None and previous[2] == body
                and _CLUSTER_GAP_RE.fullmatch(answer[previous[1]:start])):
            removals.append((start, end))
        previous = (start, end, body)

    if not removals:
        return answer, []
    out: list[str] = []
    last = 0
    for start, end in removals:
        cut = start
        while cut > last and answer[cut - 1] in " \t":
            cut -= 1
        out.append(answer[last:cut])
        last = end
    out.append(answer[last:])
    return _tidy_removed_markers("".join(out)), []


def _conclude(
    body: str, limit: int, allowed: "set[str]",
) -> "tuple[list[int | str], list[str]] | None":
    """What to do with one marker body. None means leave the marker exactly as written."""
    if not body:
        return [], ["citation_out_of_range:^[]"]
    if _PMID_LIST_BODY_RE.fullmatch(body):
        return _conclude_pmids(body, allowed)
    if not _NUMERIC_BODY_RE.fullmatch(body):
        return None

    numbers = list(dict.fromkeys(_expand_citations(body)))
    emitted: list[int | str] = []
    flags: list[str] = []
    for number in numbers:
        if 1 <= number <= limit:
            emitted.append(number)
        elif str(number) in allowed:
            emitted.append(f"PMID: {number}")
        else:
            flags.append(f"citation_out_of_range:^{number}")
    if len(numbers) == 1 and emitted == numbers:
        return None
    return emitted, flags


def _conclude_pmids(body: str, allowed: "set[str]") -> "tuple[list[str], list[str]] | None":
    """Resolve a badge naming literature records, one or several."""
    found = re.findall(r"\d+", body)
    if len(found) == 1:
        if found[0] in allowed:
            return None
        return [], [f"citation_out_of_range:^{found[0]}"]
    unique = list(dict.fromkeys(found))
    kept = [f"PMID: {number}" for number in unique if number in allowed]
    flags = [
        f"citation_out_of_range:^{number}"
        for number in unique
        if number not in allowed
    ]
    return kept, flags


def _tidy_removed_markers(answer: str) -> str:
    """Close up the punctuation a deleted marker left stranded."""
    if not answer:
        return answer
    cleaned = re.sub(r"[ \t]{2,}", " ", answer)
    cleaned = re.sub(r"[ \t]([.,;:])", r"\1", cleaned)
    for _ in range(3):
        collapsed = re.sub(r"([,;:])\s*(?=[.,;:])", "", cleaned)
        if collapsed == cleaned:
            break
        cleaned = collapsed
    return cleaned


def _drop_unknown_markers(answer: str) -> str:
    """Remove `^[...]` markers that are neither a passage number nor a PMID badge."""
    if "^[" not in (answer or ""):
        return answer
    out: list[str] = []
    last = 0
    removed = False
    for match in _ANY_MARKER_RE.finditer(answer):
        if _KNOWN_MARKER_RE.fullmatch(match.group(0)):
            continue
        start = match.start()
        while start > last and answer[start - 1] in " \t":
            start -= 1
        out.append(answer[last:start])
        last = match.end()
        removed = True
    if not removed:
        return answer
    out.append(answer[last:])
    return _tidy_removed_markers("".join(out))


def strip_markers(answer: str) -> str:
    """Every citation marker removed, for a wire that publishes no citations at all."""
    if "^[" not in (answer or ""):
        return answer
    stripped = _ANY_MARKER_RE.sub("", answer)
    return _tidy_removed_markers(stripped)


def restore_global_markers(
    answer: str, citation_map: dict[str, int] | None, cite_offset: int = 0
) -> str:
    """A replayed answer's markers put back into the conversation's own numbering."""
    if "^[" not in (answer or ""):
        return answer
    mapping: dict[str, int] = {}
    for key, position in (citation_map or {}).items():
        if isinstance(position, int) and not isinstance(position, bool):
            mapping[str(key)] = position
    if not mapping:
        return strip_numeric_markers(answer)

    out: list[str] = []
    last = 0
    restored_any = False
    for match in _ANY_MARKER_RE.finditer(answer):
        body = match.group(1).strip()
        if not _NUMERIC_BODY_RE.fullmatch(body):
            continue
        restored: list[str] = []
        for number in _expand_citations(body):
            position = mapping.get(str(number))
            if position is None:
                continue
            absolute = cite_offset + position
            if absolute >= 1 and str(absolute) not in restored:
                restored.append(str(absolute))
        start = match.start()
        if not restored:
            while start > last and answer[start - 1] in " \t":
                start -= 1
        out.append(answer[last:start])
        if restored:
            out.append(" ".join(f"^[{number}]" for number in restored))
            restored_any = True
        last = match.end()
    out.append(answer[last:])
    if not restored_any:
        return strip_numeric_markers(answer)
    return _tidy_removed_markers("".join(out))


def strip_numeric_markers(answer: str) -> str:
    """Numeric markers removed; `^[PMID: ...]` badges left exactly as written."""
    if "^[" not in (answer or ""):
        return answer
    out: list[str] = []
    last = 0
    removed = False
    for match in _ANY_MARKER_RE.finditer(answer):
        body = match.group(1).strip()
        if not _NUMERIC_BODY_RE.fullmatch(body):
            continue
        start = match.start()
        while start > last and answer[start - 1] in " \t":
            start -= 1
        out.append(answer[last:start])
        last = match.end()
        removed = True
    if not removed:
        return answer
    out.append(answer[last:])
    return _tidy_removed_markers("".join(out))


def drop_unknown_markers(answer: str) -> str:
    """The vocabulary rule, for the settlement pass."""
    return _drop_unknown_markers(answer)


_LIST_ITEM_RE = re.compile(r"^(\s*)(?:[-*+]|\d+[.)])\s+")

_TRAILING_MARKER_RE = re.compile(
    r"\s*" + MARKER_OPEN + r"\s*(\d+)\s*" + MARKER_CLOSE + r"(?P<tail>[.,;:]?)\s*$"
)


def dedupe_list_citations(answer: str) -> str:
    """Take one repeated marker off a list, and put it where it belongs."""
    if not answer or "^[" not in answer:
        return answer

    lines = answer.split("\n")
    out = list(lines)
    index = 0
    while index < len(lines):
        if not _LIST_ITEM_RE.match(lines[index]):
            index += 1
            continue
        start = index
        while index < len(lines) and _LIST_ITEM_RE.match(lines[index]):
            index += 1
        block = list(range(start, index))
        if len(block) < 2:
            continue
        marks = {line: _TRAILING_MARKER_RE.search(lines[line]) for line in block}
        if any(marks[line] is None for line in block):
            continue
        if len({marks[line].group(1) for line in block}) != 1:
            continue

        marker = f"^[{marks[block[0]].group(1)}]"
        stripped = {}
        for line in block:
            mark = marks[line]
            text = (lines[line][: mark.start()] + mark.group("tail")).rstrip()
            if not _LIST_ITEM_RE.sub("", text, count=1).strip():
                stripped = None
                break
            stripped[line] = text
        if not stripped:
            continue

        lead_in = start - 1
        introduces = lead_in >= 0 and lines[lead_in].rstrip().endswith(":")
        keep_on = None if introduces else block[-1]
        for line in block:
            if line != keep_on:
                out[line] = stripped[line]
        if introduces and marker not in lines[lead_in]:
            opening = lines[lead_in].rstrip()
            out[lead_in] = f"{opening[:-1].rstrip()} {marker}:"
    return "\n".join(out)


def renumber_citations(answer: str) -> str:
    """Expand every citation marker to one single-number marker per source."""
    return _drop_unknown_markers(_renumber_citations(
        dedupe_list_citations(normalise_carets(answer)))[0])


def cited_numbers(answer: str) -> list[int]:
    """Distinct citation numbers in the answer prose, ascending."""
    return sorted({n for m in _CITATION_RE.finditer(answer or "")
                   for n in _expand_citations(m.group(1))})


def remove_citations(answer: str, numbers: "Iterable[int]") -> str:
    """Take the named positions out of every numeric marker, keeping the others."""
    drop = {int(number) for number in numbers or ()}
    if not answer or not drop or "^[" not in answer:
        return answer
    out: list[str] = []
    last = 0
    removed = False
    for match in _ANY_MARKER_RE.finditer(answer):
        body = match.group(1).strip()
        if not _NUMERIC_BODY_RE.fullmatch(body):
            continue
        expanded = _expand_citations(body)
        kept = [number for number in expanded if number not in drop]
        if len(kept) == len(expanded):
            continue
        start = match.start()
        if not kept:
            while start > last and answer[start - 1] in " \t":
                start -= 1
        out.append(answer[last:start])
        if kept:
            out.append(" ".join(f"^[{number}]" for number in kept))
        last = match.end()
        removed = True
    if not removed:
        return answer
    out.append(answer[last:])
    return _tidy_removed_markers("".join(out))


def citation_remap(answer: str) -> dict[str, int]:
    """{renumbered citation number: original passage number} for the client."""
    _, old_to_new = _renumber_citations(dedupe_list_citations(answer))
    return {str(new): old for old, new in old_to_new.items()}


def compact_display_numbers(answer: str) -> tuple[str, dict[str, int]]:
    """Renumber the answer's markers to the order they first appear: `1..K`."""
    if not answer:
        return answer, {}
    display: dict[str, int] = {}
    out: list[str] = []
    last = 0
    for match in _ANY_MARKER_RE.finditer(answer):
        body = match.group(1).strip()
        if not _NUMERIC_BODY_RE.fullmatch(body):
            continue
        numbers = _expand_citations(body)
        shown: list[str] = []
        for number in numbers:
            key = next((k for k, original in display.items() if original == number), None)
            if key is None:
                key = str(len(display) + 1)
                display[key] = number
            if key not in shown:
                shown.append(key)
        out.append(answer[last:match.start()])
        out.append(" ".join(f"^[{number}]" for number in shown))
        last = match.end()
    if not display:
        return answer, {}
    out.append(answer[last:])
    return "".join(out), display


_INTENT_SECTIONS: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
    (("discharge_medications", "discharge_instructions"),
     ("medication", "medications", "meds", "discharged on")),
    (("discharge_instructions",),
     ("instruction", "instructions")),
    (("discharge_diagnosis",),
     ("diagnosis", "diagnoses")),
    (("brief_hospital_course",),
     ("hospital course", "admission course")),
)


def intent_sections(question: str | None) -> tuple[str, ...]:
    """The discharge-note sections a question clearly targets, in preference order — or an empty tuple when the question has no single-section intent."""
    if not question:
        return ()
    q = question.lower()
    matched = [sections for sections, needles in _INTENT_SECTIONS
               if any(n in q for n in needles)]
    if len(matched) != 1:
        return ()
    return matched[0]


LAB_SECTION = "laboratory_trends"

LAB_SOURCE = "Laboratory trends"


def _format_reading(value: object, decimals: object) -> str:
    """One measured value, at the precision the panel reports it to."""
    try:
        places = int(decimals) if decimals is not None else 2
    except (TypeError, ValueError):
        places = 2
    try:
        return f"{float(value):.{places}f}"
    except (TypeError, ValueError):
        return str(value)


def _day_text(day: object) -> str:
    """A hospital day written whole, so a citation's passage reads like the answer does."""
    if isinstance(day, bool) or not isinstance(day, (int, float)):
        return str(day)
    return f"{float(day):g}"


def lab_passage(trend: dict) -> dict:
    """One analyte's trajectory, as a passage a citation can resolve to."""
    label = str(trend.get("label") or trend.get("key") or "Laboratory value").strip()
    unit = str(trend.get("unit") or "").strip()
    readings: list[str] = []
    for point in trend.get("series") or []:
        if not isinstance(point, dict):
            continue
        value = _format_reading(point.get("value"), trend.get("decimals"))
        day = point.get("day")
        flag = str(point.get("flag") or "").strip()
        when = f"day {_day_text(day)}" if isinstance(day, (int, float)) else "day unknown"
        readings.append(f"{value} ({when}{', ' + flag if flag and flag != 'normal' else ''})")
    low, high = trend.get("reference_low"), trend.get("reference_high")
    interval = ""
    if isinstance(low, (int, float)) and isinstance(high, (int, float)):
        interval = (
            f" Reference interval {_format_reading(low, trend.get('decimals'))}"
            f"-{_format_reading(high, trend.get('decimals'))}"
            f"{' ' + unit if unit else ''}."
        )
    trajectory = "; ".join(readings) if readings else "no values recorded"
    return {
        "section": LAB_SECTION,
        "text": (
            f"{label}{' (' + unit + ')' if unit else ''} across this admission: "
            f"{trajectory}.{interval}"
        ).strip(),
        "cite_source": LAB_SOURCE,
        "cite_title": f"{label} trajectory",
    }


def citable_passages(payload: object) -> list[dict]:
    """The citable units one tool result contributes, in the order it gave them."""
    if not isinstance(payload, dict):
        return []
    passages = payload.get("passages")
    if isinstance(passages, list):
        return [passage for passage in passages if isinstance(passage, dict)]
    trends = payload.get("trends")
    if isinstance(trends, list):
        return [lab_passage(trend) for trend in trends if isinstance(trend, dict)]
    return []


def passage_total(payload: object) -> int:
    """How many citation numbers one tool result consumes."""
    return len(citable_passages(payload))


@dataclass(frozen=True)
class EvidenceLedger:
    """One turn's citable units, in the order the model was shown them."""

    calls: tuple[dict, ...] = ()
    units: tuple[dict, ...] = ()

    @classmethod
    def of(cls, *call_groups: "list[dict] | None",
           evidence_state: Any = None) -> "EvidenceLedger":
        """Build a ledger from call groups, in the order the model was shown them."""
        calls = tuple(
            call for group in call_groups for call in (group or [])
            if isinstance(call, dict)
        )
        if evidence_state is not None:
            return cls(calls=calls,
                       units=tuple(evidence_state.ordered_citable_units()))
        return cls(
            calls=calls,
            units=tuple(
                unit for call in calls
                for unit in citable_passages(call.get("response"))
            ),
        )

    @classmethod
    def from_state(cls, evidence_state: Any,
                   *call_groups: "list[dict] | None") -> "EvidenceLedger":
        """The ledger of a session's record, with the calls it was built from."""
        return cls.of(*call_groups, evidence_state=evidence_state)

    @property
    def passage_count(self) -> int:
        """How many numbered positions the tool results consumed."""
        return len(self.units)

    @property
    def literature_start(self) -> int:
        """The number the first published record takes, after every citable unit."""
        return self.passage_count + 1

    def unit(self, number: int) -> dict | None:
        """The citable unit at a 1-based marker number, or None when it addresses nothing."""
        if 1 <= number <= len(self.units):
            return self.units[number - 1]
        return None


_NOTE_CLAIM_RE = re.compile(
    r"\b(?:notes?|chart|record|documented|documentation|discharge summary)\b",
    re.IGNORECASE,
)

_SENTENCE_RE = re.compile(r"[^.!?\n]+[.!?]?")


def evidence_kind_mismatches(
    answer: str,
    tool_calls: list[dict] | None,
    conversation_calls: list[dict] | None = None,
    *,
    evidence_state: Any = None,
    citation_display_map: Mapping[str, int] | None = None,
) -> list[str]:
    """Markers that cite laboratory series beside a claim about the note."""
    if not answer:
        return []
    display_to_position: dict[int, int] = {}
    for display, position in (citation_display_map or {}).items():
        try:
            display_to_position[int(display)] = int(position)
        except (TypeError, ValueError):
            continue
    ledger = EvidenceLedger.of(conversation_calls, tool_calls,
                               evidence_state=evidence_state)
    if not ledger.units:
        return []
    flags: list[str] = []
    for sentence in _SENTENCE_RE.findall(answer):
        cited: list[int] = []
        for match in _ANY_MARKER_RE.finditer(sentence):
            body = match.group(1).strip()
            if _NUMERIC_BODY_RE.fullmatch(body):
                cited.extend(_expand_citations(body))
        if not cited:
            continue
        units = [ledger.unit(display_to_position.get(number, number))
                 for number in cited]
        if not all(unit is not None and unit.get("section") == LAB_SECTION
                   for unit in units):
            continue
        if not _NOTE_CLAIM_RE.search(sentence):
            continue
        flags.extend(f"citation_kind_mismatch:^{number}" for number in cited)
    return flags


def citation_bound(
    tool_calls: list[dict] | None,
    conversation_calls: list[dict] | None = None,
    *,
    evidence_state: Any = None,
) -> int:
    """How many numbered citations this conversation's answer may address."""
    ledger = EvidenceLedger.of(conversation_calls, tool_calls,
                               evidence_state=evidence_state)
    return ledger.passage_count or literature_slots(tool_calls)


_EVIDENCE_SCOPE = "general"


def _searched_for_evidence(call: dict) -> bool:
    """Whether this search was made to answer the question rather than to serve another part of the pipeline."""
    scope = str((call.get("args") or {}).get("scope") or _EVIDENCE_SCOPE).strip().lower()
    return scope == _EVIDENCE_SCOPE


def literature_calls(
    tool_calls: list[dict] | None,
    conversation_calls: list[dict] | None = None,
) -> list[dict]:
    """Every `search_literature` call this turn's answer may rest on, in call order."""
    found = [
        call for call in (tool_calls or [])
        if isinstance(call, dict) and call.get("name") in routing.LITERATURE_TOOLS
        and _searched_for_evidence(call)
    ]
    if found:
        return found
    replayed = [
        call for call in reversed(list(conversation_calls or []))
        if isinstance(call, dict) and call.get("name") in routing.LITERATURE_TOOLS
        and _searched_for_evidence(call)
    ]
    return replayed[:1]


def literature_call(
    tool_calls: list[dict] | None,
    conversation_calls: list[dict] | None = None,
) -> dict | None:
    """The first call `literature_calls` returns, or None."""
    calls = literature_calls(tool_calls, conversation_calls)
    return calls[0] if calls else None


def literature_articles(calls: list[dict] | None) -> list[dict]:
    """Every record those searches returned, once each, in the order first seen."""
    seen: set[str] = set()
    articles: list[dict] = []
    for call in calls or []:
        response = (call or {}).get("response")
        if not isinstance(response, dict):
            continue
        for article in response.get("articles") or []:
            if not isinstance(article, dict):
                continue
            pmid = str(article.get("pmid") or "").strip()
            if not pmid or pmid in seen:
                continue
            seen.add(pmid)
            articles.append(article)
    return articles


def literature_slots(tool_calls: list[dict] | None) -> int:
    """How many articles a literature turn can cite: the records holding a PMID."""
    return len(literature_articles(literature_calls(tool_calls)))


def literature_pmids(
    tool_calls: list[dict] | None,
    conversation_calls: list[dict] | None = None,
) -> frozenset[str]:
    """The PMIDs a literature turn may name instead of a position."""
    return frozenset(
        str(article["pmid"]) for article in literature_articles(
            literature_calls(tool_calls, conversation_calls))
    )


def literature_marker_rewrites(calls: "list[dict] | None") -> dict[str, str]:
    """{display number: pmid} for the published records a turn's searches held."""
    markers: dict[str, str] = {}
    for call in calls or []:
        if not isinstance(call, dict):
            continue
        if str(call.get("name") or "") not in routing.LITERATURE_TOOLS:
            continue
        response = call.get("response")
        if not isinstance(response, dict):
            response = call.get("payload")
        if not isinstance(response, dict):
            continue
        pairs = response.get("cited_markers")
        if not isinstance(pairs, Mapping):
            continue
        for number, pmid in pairs.items():
            key = str(number or "").strip()
            value = str(pmid or "").strip()
            if key.isdigit() and value:
                markers.setdefault(key, value)
    return markers


def rewrite_literature_markers(answer: str, markers: Mapping[str, str]) -> str:
    """A replayed answer's published-record numbers put back as `^[PMID: <id>]`."""
    if not answer or not markers or "^[" not in answer:
        return answer
    text = normalise_carets(answer)
    out: list[str] = []
    last = 0
    for match in _ANY_MARKER_RE.finditer(text):
        body = match.group(1).strip()
        if not _NUMERIC_BODY_RE.fullmatch(body):
            continue
        rewritten: list[str] = []
        for number in _expand_citations(body):
            pmid = markers.get(str(number))
            token = f"^[PMID: {pmid}]" if pmid else f"^[{number}]"
            if token not in rewritten:
                rewritten.append(token)
        out.append(text[last:match.start()])
        out.append(" ".join(rewritten))
        last = match.end()
    out.append(text[last:])
    return "".join(out)


def record_pmids(rows: "Iterable[dict] | None") -> frozenset[str]:
    """The PMIDs of a list of verified records — published cohorts or articles."""
    return frozenset(
        str(row.get("pmid") or "").strip()
        for row in rows or []
        if isinstance(row, dict) and str(row.get("pmid") or "").strip()
    )


def comparator_pmids(comparators: "list[dict] | None") -> frozenset[str]:
    """The PMIDs of the published cohorts this turn verified and drew."""
    return record_pmids(comparators)


def published_literature_pmids(tool_calls: "list[dict] | None") -> frozenset[str]:
    """The records a command DECLARED it published to the narrative."""
    found: set[str] = set()
    for call in tool_calls or []:
        if not isinstance(call, dict):
            continue
        response = call.get("response")
        if not isinstance(response, dict):
            continue
        for pmid in response.get("fallback_pmids") or ():
            text = str(pmid or "").strip()
            if text:
                found.add(text)
    return frozenset(found)


def allowed_literature_pmids(
    tool_calls: "list[dict] | None" = None,
    *,
    conversation_calls: "list[dict] | None" = None,
    replay: bool = False,
    comparators: "list[dict] | None" = None,
    fallback_literature: "list[dict] | None" = None,
    thread_literature: "list[dict] | None" = None,
) -> frozenset[str]:
    """Every PMID a turn may write as `^[PMID: …]`, from every channel, in one place."""
    pmids = literature_pmids(
        tool_calls or [], (conversation_calls or None) if replay else None)
    return (pmids
            | comparator_pmids(comparators)
            | record_pmids(fallback_literature)
            | published_literature_pmids(tool_calls)
            | record_pmids(thread_literature))


def cited_pmids(answer: str) -> list[str]:
    """The PMIDs the ANSWER names, in the order it first names them."""
    found: list[str] = []
    for match in _ANY_MARKER_RE.finditer(normalise_carets(answer or "")):
        body = match.group(1).strip()
        if not _PMID_LIST_BODY_RE.fullmatch(body):
            continue
        for number in re.findall(r"\d+", body):
            if number not in found:
                found.append(number)
    return found


def is_evidence_literature_call(call: dict[str, Any]) -> bool:
    """Whether one `search_literature` call searched for the answer's evidence."""
    return _searched_for_evidence(call)


def cited_articles(payload: object, answer: str, *,
                   call: dict[str, Any] | None = None) -> list[dict]:
    """The records one search returned that that turn's OWN answer addressed by PMID."""
    if call is not None and not is_evidence_literature_call(call):
        return []
    if not isinstance(payload, dict):
        return []
    named = set(cited_pmids(answer))
    stamped = payload.get("cited_pmids")
    if isinstance(stamped, list):
        named |= {str(value).strip() for value in stamped if str(value or "").strip()}
    if not named:
        return []
    return [
        article for article in payload.get("articles") or []
        if isinstance(article, dict) and str(article.get("pmid") or "") in named
    ]


def citation_header(number: int, modality: str) -> str:
    """The token the model is asked to copy, printed beside the evidence: `^[6]`."""
    del modality  # carried by `cite_modality`; never interpolated into the token
    return f"^[{number}]"


def citation_fields(number: int, modality: str) -> dict[str, Any]:
    """The three fields every citable unit carries, built in one place."""
    return {
        "cite": number,
        "cite_modality": modality,
        "cite_header": citation_header(number, modality),
    }


ZERO_UNIT_NOTE = (
    "this result publishes no citable unit; no sentence about it may carry a ^[n]"
)


def zero_unit_fields() -> dict[str, Any]:
    """The annotation a citation-bearing payload carries when it contributes no number."""
    return {"cite": None, "citable": False, "cite_note": ZERO_UNIT_NOTE}


PRINTED_FORMS = ("cite_header", "admission_metadata", "zero_unit_note")

_PRINTED_SPAN_TAGS = ("citation", "cite")

_PRINTED_SPAN_RE = re.compile(
    r"\s*(?:" + "|".join(_PRINTED_SPAN_TAGS) + r")\b", re.IGNORECASE
)

_ADMISSION_BLOCK_RE = re.compile(
    r"<admission_metadata\b[^>]*>.*?</admission_metadata>|<admission_metadata\b[^>]*/?>",
    re.IGNORECASE | re.DOTALL,
)

_EVIDENCE_SENTINEL_RE = re.compile(
    r"(?:```[A-Za-z0-9_-]*[ \t]*\r?\n?[ \t]*)?"
    r"\{[^{}]*\"evidence_found\"[^{}]*:[^{}]*(?:true|false)[^{}]*\}"
    r"(?:[ \t]*\r?\n?[ \t]*```)?",
    re.IGNORECASE,
)


def _marker_mask(text: str) -> list[bool]:
    """Which characters of `text` belong to a citation marker."""
    mask = [False] * len(text)
    for match in _ANY_MARKER_RE.finditer(text):
        for index in range(match.start(), match.end()):
            mask[index] = True
    return mask


def _span_end(text: str, start: int, mask: list[bool]) -> int | None:
    """The index just past the `]` closing the bracket opened at `start`, or None."""
    depth = 0
    cursor = start
    while cursor < len(text):
        if mask[cursor]:
            cursor += 1
            continue
        if text[cursor] == "[":
            depth += 1
        elif text[cursor] == "]":
            depth -= 1
            if depth == 0:
                return cursor + 1
        cursor += 1
    return None


def _tidy_printed_constructs(answer: str) -> str:
    """Close up what a removed construct left behind."""
    text = re.sub(r"[ \t]*(?:\n[ \t]*)+(?=" + MARKER_OPEN + r")", " ", answer)
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"[ \t]+(?=\n)", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _find_printed_spans(text: str, mask: list[bool]) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    index = 0
    while index < len(text):
        if not mask[index] and text[index] == "[":
            end = _span_end(text, index, mask)
            if end is not None:
                inner = text[index + 1:end - 1]
                if _PRINTED_SPAN_RE.match(inner) or any(mask[index:end]):
                    spans.append((index, end))
                    index = end
                    continue
        index += 1
    return spans


def _strip_printed_spans(
    text: str, spans: list[tuple[int, int]], flags: list[str]
) -> str:
    out: list[str] = []
    seen: set[str] = set()
    last = 0
    for start, end in spans:
        plain = text[last:start]
        out.append(plain)
        for match in _ANY_MARKER_RE.finditer(plain):
            seen.add(match.group(1).strip())
        kept: list[str] = []
        for match in _ANY_MARKER_RE.finditer(text[start:end]):
            body = match.group(1).strip()
            if not body or body in seen:
                continue
            seen.add(body)
            kept.append(match.group(0))
        if kept:
            out.append(" ".join(kept))
        flags.append("citation_printed_construct:cite_header")
        last = end
    out.append(text[last:])
    return "".join(out)


def strip_printed_constructs(answer: str) -> tuple[str, list[str]]:
    """Remove the constructs this package prints for the model from the served prose."""
    if not answer:
        return answer, []

    flags: list[str] = []
    text = answer

    if _EVIDENCE_SENTINEL_RE.search(text):
        text = _EVIDENCE_SENTINEL_RE.sub("", text)
        flags.append("citation_printed_construct:evidence_found")

    if _ADMISSION_BLOCK_RE.search(text):
        text = _ADMISSION_BLOCK_RE.sub("", text)
        flags.append("citation_printed_construct:admission_metadata")
    if ZERO_UNIT_NOTE in text:
        text = text.replace(ZERO_UNIT_NOTE, "")
        flags.append("citation_printed_construct:zero_unit_note")

    spans = _find_printed_spans(text, _marker_mask(text))
    if not spans:
        if not flags:
            return answer, []
        return _tidy_printed_constructs(text), list(dict.fromkeys(flags))

    stripped = _strip_printed_spans(text, spans, flags)
    return _tidy_printed_constructs(stripped), list(dict.fromkeys(flags))


def note_modality(section: Any) -> str:
    """The modality label for one note passage, as the model reads it."""
    name = str(section or "").strip() or "unrecorded section"
    return f"CLINICAL NOTE SECTION — {name}"


def lab_modality(trend: dict[str, Any]) -> str:
    """The modality label for one analyte's series."""
    name = str(trend.get("label") or trend.get("key") or "").strip() or "laboratory value"
    return f"STRUCTURED LAB TREND — {name}"


def literature_modality(article: dict[str, Any]) -> str:
    """The modality label for one published record."""
    return "PUBLISHED RECORD"


def render_numbered(
    payload: Any,
    offset: int = 0,
    dress: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    *,
    ref_ids: Sequence[int] | None = None,
) -> Any:
    """Stamp the citation numbers onto the copy of a tool result the model reads."""
    if not isinstance(payload, dict):
        return payload

    def number_of(index: int) -> int:
        """The position of the `index`-th (1-based) unit of this payload."""
        if ref_ids is not None and 0 < index <= len(ref_ids):
            return int(ref_ids[index - 1])
        return offset + index

    def unit(item: dict[str, Any], number: int, modality: str) -> dict[str, Any]:
        shaped = dress(item) if dress is not None else dict(item)
        return {**shaped, **citation_fields(number, modality)}

    passages = payload.get("passages")
    if isinstance(passages, list):
        if not any(isinstance(passage, dict) for passage in passages):
            return {**payload, **zero_unit_fields()}
        return dict(payload, passages=[
            unit(passage, number_of(index), note_modality(passage.get("section")))
            if isinstance(passage, dict) else passage
            for index, passage in enumerate(passages, start=1)
        ])
    trends = payload.get("trends")
    if isinstance(trends, list):
        if not any(isinstance(trend, dict) for trend in trends):
            return {**payload, **zero_unit_fields()}
        return dict(payload, trends=[
            unit(trend, number_of(index), lab_modality(trend))
            if isinstance(trend, dict) else trend
            for index, trend in enumerate(trends, start=1)
        ])
    articles = payload.get("articles")
    if isinstance(articles, list) and any(isinstance(article, dict)
                                         for article in articles):
        return dict(payload, articles=[
            {**article, **citation_fields(index, literature_modality(article))}
            if isinstance(article, dict) else article
            for index, article in enumerate(articles, start=1)
        ])
    if "passages" in payload or "trends" in payload:
        return {**payload, **zero_unit_fields()}
    return payload
