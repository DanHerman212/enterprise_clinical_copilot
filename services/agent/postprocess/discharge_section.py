"""The `/ehr` discharge section, held to the sections that can state a discharge plan."""

from __future__ import annotations

import re
from typing import Any, Iterable, Mapping

from services.agent.postprocess import citations
from services.mcp.retrieval import sections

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

NEXT_HEADING = re.compile(r"\*\*[A-Z][^*\n]*\*\*")


def _paragraph(prose: str) -> tuple[int, int, str] | None:
    """`(start, end, body)` of the discharge paragraph, or None when there is not one."""
    label_at = prose.find(DISCHARGE_LABEL)
    if label_at < 0:
        return None
    body_at = label_at + len(DISCHARGE_LABEL)
    following = NEXT_HEADING.search(prose, body_at)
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
    for sentence in sections.split_sentences(body):
        positions = citations.cited_numbers(sentence)
        if not positions:
            kept.append(sentence)
            continue
        unit_sections = [by_position.get(position, "") for position in positions]
        if all(section in DISCHARGE_SECTIONS and position not in unplaceable
               for section, position in zip(unit_sections, positions)):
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
