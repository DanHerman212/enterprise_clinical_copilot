"""The `/ehr` discharge section, held to the sections that can state a discharge plan."""

from __future__ import annotations

import re
from typing import Any, Iterable, Mapping

from services.agent.postprocess import citations

DISCHARGE_LABEL = "**Discharge plan & medications.**"

DISCHARGE_SECTIONS: frozenset[str] = frozenset({
    "discharge_medications",
    "discharge_instructions",
    "followup_instructions",
    "discharge_disposition",
    "discharge_condition",
    "assessment_and_plan",
    "discharge_summary",
})

ARRIVAL_OPENER = re.compile(
    r"^\s*(?:medications?\s+)?on\s+(?:transfer|admission)\b", re.IGNORECASE)

_NEXT_HEADING = re.compile(r"\*\*[A-Z][^*\n]*\*\*")

_ABBREVIATIONS: frozenset[str] = frozenset({
    "mr.", "mrs.", "ms.", "dr.", "prof.", "sr.", "jr.", "st.",
    "p.o.", "p.r.n.", "b.i.d.", "t.i.d.", "q.i.d.", "q.d.", "i.v.", "i.m.", "s.c.",
    "q.h.", "q.12h.", "q.8h.", "q.6h.", "q.4h.", "q.24h.", "q.48h.",
    "e.g.", "i.e.", "vs.", "approx.", "no.", "fig.", "ref.",
})


def _looks_like_abbreviation(text: str, stop: int) -> bool:
    """Whether the token ending at `stop` is an abbreviation rather than a sentence end."""
    tail = text[:stop + 1]
    match = re.search(r"([A-Za-z](?:[A-Za-z.]*[A-Za-z])?)\.$", tail)
    if not match:
        return False
    token = match.group(1)
    if len(token) == 1 and token.isalpha():
        return True
    return f"{token.lower()}." in _ABBREVIATIONS


def split_sentences(text: str) -> list[str]:
    """Sentences, without splitting inside a decimal, an initial or a clinical shorthand."""
    sentences: list[str] = []
    start = 0
    index = 0
    length = len(text)
    while index < length:
        char = text[index]
        if char not in ".!?":
            index += 1
            continue
        if char == "." and 0 < index < length - 1 \
                and text[index - 1].isdigit() and text[index + 1].isdigit():
            index += 1
            continue
        following = index + 1
        while following < length and text[following] in " \t\n":
            following += 1
        if following >= length:
            break
        if not (text[following].isupper() or text[following] in "\"*'"):
            index += 1
            continue
        if char == "." and _looks_like_abbreviation(text, index):
            index += 1
            continue
        sentences.append(text[start:index + 1].strip())
        start = following
        index = following
    tail = text[start:].strip()
    if tail:
        sentences.append(tail)
    return [sentence for sentence in sentences if sentence]


def _paragraph(prose: str) -> tuple[int, int, str] | None:
    """`(start, end, body)` of the discharge paragraph, or None when there is not one."""
    label_at = prose.find(DISCHARGE_LABEL)
    if label_at < 0:
        return None
    body_at = label_at + len(DISCHARGE_LABEL)
    following = _NEXT_HEADING.search(prose, body_at)
    end = following.start() if following else len(prose)
    return label_at, end, prose[body_at:end]


def fold_unsupported_plan_heading(prose: str) -> str:
    """Drop the discharge-plan LABEL from an answer the record cannot support."""
    span = _paragraph(prose)
    if span is None:
        return prose
    start, end, body = span
    head = prose[:start].rstrip()
    tail = body.lstrip()
    rest = prose[end:]
    if not tail.strip():
        return f"{head}{rest}" if rest else head
    joiner = "\n\n" if head else ""
    return f"{head}{joiner}{tail}{rest}"


def _sections_by_position(units: Iterable[Mapping[str, Any]]) -> dict[int, str]:
    """Marker number -> section name, for the array a pre-compaction marker indexes."""
    return {position: str(unit.get("section") or "")
            for position, unit in enumerate(units, start=1)
            if isinstance(unit, Mapping)}


def _arrival_positions(units: Iterable[Mapping[str, Any]] | None) -> set[int]:
    """Positions of `discharge_medications` units whose text opens with an arrival header."""
    found: set[int] = set()
    for position, unit in enumerate(units or [], start=1):
        if not isinstance(unit, Mapping):
            continue
        if str(unit.get("section") or "") != "discharge_medications":
            continue
        if ARRIVAL_OPENER.match(str(unit.get("text") or "")):
            found.add(position)
    return found


def has_a_discharge_section(passages: Iterable[Mapping[str, Any]]) -> bool:
    """Whether this turn holds a section that can state a discharge plan."""
    for passage in passages:
        section = str(passage.get("section") or "")
        if section == "discharge_instructions":
            return True
        if section == "discharge_medications" \
                and not ARRIVAL_OPENER.match(str(passage.get("text") or "")):
            return True
    return False


def filter_discharge_section(
    prose: str,
    *,
    passages: Iterable[Mapping[str, Any]] | None = None,
    units: Iterable[Mapping[str, Any]] | None = None,
    discharge_location: str | None = None,
) -> tuple[str, tuple[str, ...]]:
    """The answer with unsupportable sentences removed from its discharge section."""
    passages = list(passages or [])
    if not has_a_discharge_section(passages):
        return prose, ()

    found = _paragraph(prose or "")
    if found is None:
        return prose, ()
    start, end, body = found

    by_position = _sections_by_position(units or [])
    unplaceable = _arrival_positions(units)

    kept: list[str] = []
    dropped: list[str] = []
    for sentence in split_sentences(body):
        positions = citations.cited_numbers(sentence)
        if not positions:
            kept.append(sentence)
            continue
        sections = [by_position.get(position, "") for position in positions]
        if all(section in DISCHARGE_SECTIONS and position not in unplaceable
               for section, position in zip(sections, positions)):
            kept.append(sentence)
            continue
        dropped.append(sentence)

    if not dropped:
        return prose, ()

    flags = tuple(f"discharge_section_dropped:{by_position.get(position, 'unresolved')}"
                  for sentence in dropped
                  for position in citations.cited_numbers(sentence)[:1])

    new_body = " ".join(kept).strip()
    if not new_body:
        tail = prose[end:]
        head = prose[:start]
        rejoined = (head.rstrip() + ("\n\n" + tail.lstrip() if tail.strip() else ""))
        return rejoined, flags + ("discharge_section_withheld",)

    if discharge_location and "discharg" not in new_body.lower() \
            and any("discharg" in sentence.lower() for sentence in dropped):
        new_body = f"{new_body} The patient was discharged {discharge_location}."

    tail = prose[end:]
    if not tail.strip():
        return f"{prose[:start]}{DISCHARGE_LABEL} {new_body}", flags
    return f"{prose[:start]}{DISCHARGE_LABEL} {new_body}\n\n{tail.lstrip()}", flags
