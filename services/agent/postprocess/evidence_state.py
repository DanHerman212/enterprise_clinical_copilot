"""The session's evidence, as a record rather than a transcript."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

from services.agent.routing import routing
from services.agent.postprocess import citations
from shared import labels

_LAB_TOOL = "get_lab_trends"
_PREDICTION_TOOL = "predict_readmission"

_MEDICATION_SECTIONS: tuple[str, str] = ("discharge_medications", "discharge_instructions")

_PREDICTION_KEYS: tuple[str, ...] = (
    "probability", "threshold", "decision", "base_value", "top_factors",
    "model_version", "feature_source", "probability_display", "threshold_display",
)

PRESENT = "present"
ABSENT = "absent"

_CANDIDATE_POOL_SCOPE = "readmission"

_RECORD_TAG_RE = re.compile(
    r"<\s*/?\s*(?:session_evidence_state|evidence_items|section_inventory"
    r"|readmission_risk|literature)\b",
    re.IGNORECASE,
)


def _escape(value: Any) -> str:
    """One value as it may be written inside the record."""
    return _RECORD_TAG_RE.sub(lambda match: "&lt;" + match.group(0)[1:], str(value))


def _is_candidate_pool(tool_args: Mapping[str, Any] | None) -> bool:
    """Whether this literature search served the comparison table rather than the answer."""
    scope = str((tool_args or {}).get("scope") or "").strip().lower()
    return scope == _CANDIDATE_POOL_SCOPE


def _digest(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


def recognized_tool(name: str) -> bool:
    """Whether `routing` advertises this tool at all."""
    return str(name or "") in routing.TOOL_LABELS


@dataclass(frozen=True, slots=True)
class EvidenceItem:
    """One registered piece of evidence."""

    ref_id: int | None
    hadm_id: int | None
    source_tool: str
    section: str | None
    text: str
    synthetic: bool
    pmid: str | None
    metadata: Mapping[str, Any]
    dedup_key: str
    citable: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class IngestResult:
    """What one tool call did to the state."""

    assigned: tuple[int, ...] = ()
    reused: tuple[int, ...] = ()
    slot_ids: tuple[int, ...] = ()
    refused: bool = False
    checked: tuple[str, ...] = ()
    lab_checked: tuple[str, ...] = ()


@dataclass
class SessionEvidenceState:
    """One conversation's evidence, bound to one admission, append-only."""

    hadm_id: int
    items: dict[int, EvidenceItem] = field(default_factory=dict)
    checked_sections: dict[str, str] = field(default_factory=dict)
    checked_labs: dict[str, str] = field(default_factory=dict)
    literature: dict[str, EvidenceItem] = field(default_factory=dict)
    prediction: dict[str, Any] | None = None
    _dedup_index: dict[str, int] = field(default_factory=dict, repr=False)
    _next_ref: int = 1


    def ingest_tool_output(
        self,
        tool_name: str,
        tool_args: Mapping[str, Any] | None,
        raw_output: Any,
    ) -> IngestResult:
        """Register one tool call's result, or refuse it."""
        if not recognized_tool(tool_name):
            return IngestResult(refused=True)
        if not isinstance(raw_output, Mapping):
            return IngestResult(refused=True)
        if raw_output.get("error"):
            return IngestResult(refused=True)
        if not self._same_admission(tool_args, raw_output):
            return IngestResult(refused=True)

        name = str(tool_name)
        if name in routing.LITERATURE_TOOLS:
            if _is_candidate_pool(tool_args):
                return IngestResult()
            return self._ingest_literature(name, raw_output)
        if name == _PREDICTION_TOOL:
            return self._ingest_prediction(name, raw_output)
        if name == _LAB_TOOL:
            return self._ingest_lab(name, raw_output, tool_args)
        if name in routing.PASSAGE_TOOLS:
            return self._ingest_passages(name, raw_output, tool_args)
        return IngestResult()

    def _same_admission(self, tool_args: Mapping[str, Any] | None,
                        raw_output: Mapping[str, Any]) -> bool:
        """Whether this payload belongs to the session's admission."""
        for source in (tool_args, raw_output):
            if not isinstance(source, Mapping):
                continue
            hadm = source.get("hadm_id")
            if hadm is None:
                continue
            try:
                if int(hadm) != int(self.hadm_id):
                    return False
            except (TypeError, ValueError):
                return False
        return True

    def _register(self, *, source_tool: str, section: str | None, text: str,
                  synthetic: bool, pmid: str | None,
                  metadata: Mapping[str, Any], dedup_key: str,
                  citable: Mapping[str, Any] | None = None,
                  positional: bool = True) -> tuple[int | None, bool]:
        """Assign or reuse the position for one unit. Returns `(ref_id, reused)`."""
        if not positional:
            item = EvidenceItem(
                ref_id=None, hadm_id=self.hadm_id, source_tool=source_tool,
                section=section, text=text, synthetic=synthetic, pmid=pmid,
                metadata=dict(metadata), dedup_key=dedup_key,
            )
            key = pmid or dedup_key
            self.literature[key] = item
            return None, False
        existing = self._dedup_index.get(dedup_key)
        if existing is not None:
            return existing, True
        ref_id = self._next_ref
        self._next_ref += 1
        self.items[ref_id] = EvidenceItem(
            ref_id=ref_id, hadm_id=self.hadm_id, source_tool=source_tool,
            section=section, text=text, synthetic=synthetic, pmid=pmid,
            metadata=dict(metadata), dedup_key=dedup_key,
            citable=dict(citable or {}),
        )
        self._dedup_index[dedup_key] = ref_id
        return ref_id, False

    def _ingest_passages(self, name: str, raw_output: Mapping[str, Any],
                         tool_args: Mapping[str, Any] | None) -> IngestResult:
        units = citations.citable_passages(raw_output)
        assigned: list[int] = []
        reused: list[int] = []
        slot_ids: list[int] = []
        sections_seen: list[str] = []
        for unit in units:
            section = str(unit.get("section") or "").strip() or None
            text = str(unit.get("text") or "")
            passage_id = str(unit.get("id") or "").strip()
            normalized_body = " ".join(text.split())
            body_digest = _digest(normalized_body)
            if passage_id:
                base_key = f"note:{passage_id}"
                existing_ref = self._dedup_index.get(base_key)
                if existing_ref is not None and " ".join(
                    self.items[existing_ref].text.split()
                ) != normalized_body:
                    key = f"{base_key}:{body_digest}"
                else:
                    key = base_key
            else:
                key = f"note:{self.hadm_id}:{section}:{body_digest}"
            metadata = {"section": section or ""}
            if passage_id:
                metadata["passage_id"] = passage_id
            for extra in ("retrieval", "granularity", "query", "medication_source"):
                value = unit.get(extra) if extra in unit else raw_output.get(extra)
                if isinstance(value, str) and value.strip():
                    metadata[extra] = value.strip()
            ref_id, was_reused = self._register(
                source_tool=name, section=section, text=text, synthetic=False,
                pmid=None, metadata=metadata, dedup_key=key, citable=unit,
            )
            if section:
                sections_seen.append(section)
            if ref_id is not None:
                (reused if was_reused else assigned).append(ref_id)
                slot_ids.append(ref_id)

        checked = self._settle_sections(name, sections_seen, tool_args)
        return IngestResult(assigned=tuple(assigned), reused=tuple(reused),
                            slot_ids=tuple(slot_ids), refused=False, checked=checked)

    def _ingest_lab(self, name: str, raw_output: Mapping[str, Any],
                    tool_args: Mapping[str, Any] | None) -> IngestResult:
        units = citations.citable_passages(raw_output)
        synthetic = bool(raw_output.get("synthetic", False))
        checked_labs: list[str] = []
        trends = [trend for trend in (raw_output.get("trends") or [])
                  if isinstance(trend, Mapping)]
        assigned: list[int] = []
        reused: list[int] = []
        slot_ids: list[int] = []
        for position, unit in enumerate(units):
            trend = trends[position] if position < len(trends) else {}
            analyte = str(trend.get("key") or "").strip() or None
            text = str(unit.get("text") or "")
            if analyte:
                key = f"lab:{self.hadm_id}:{analyte}"
            else:
                key = f"lab:{self.hadm_id}:{_digest(text)}"
            metadata: dict[str, Any] = {}
            for field_name in ("unit", "reference_low", "reference_high", "decimals"):
                if field_name in trend:
                    metadata[field_name] = trend[field_name]
            flags = sorted({
                str(point.get("flag") or "").strip()
                for point in (trend.get("series") or [])
                if isinstance(point, Mapping) and str(point.get("flag") or "").strip()
            })
            if flags:
                metadata["flags"] = ",".join(flags)
            ref_id, was_reused = self._register(
                source_tool=name, section=analyte, text=text, synthetic=synthetic,
                pmid=None, metadata=metadata, dedup_key=key, citable=unit,
            )
            if ref_id is not None:
                (reused if was_reused else assigned).append(ref_id)
                slot_ids.append(ref_id)
            if analyte:
                checked_labs.extend(self._mark_lab(analyte, PRESENT))
        requested = ""
        if isinstance(tool_args, Mapping):
            requested = str(tool_args.get("analyte") or "").strip()
        if requested and requested.lower() not in {
                key.lower() for key in self.checked_labs}:
            checked_labs.extend(self._mark_lab(requested, ABSENT))
        return IngestResult(assigned=tuple(assigned), reused=tuple(reused),
                            slot_ids=tuple(slot_ids), refused=False, checked=(),
                            lab_checked=tuple(checked_labs))

    def _ingest_literature(self, name: str,
                           raw_output: Mapping[str, Any]) -> IngestResult:
        """Published records. They take no position — a badge names a record, not a slot."""
        for article in raw_output.get("articles") or []:
            if not isinstance(article, Mapping):
                continue
            pmid = str(article.get("pmid") or "").strip()
            if not pmid:
                continue
            metadata = {
                key: str(article.get(key) or "").strip()
                for key in ("title", "journal", "pub_date", "url")
                if article.get(key)
            }
            self._register(
                source_tool=name, section=None,
                text=str(article.get("abstract") or ""), synthetic=False, pmid=pmid,
                metadata=metadata, dedup_key=f"lit:{pmid}", positional=False,
            )
        return IngestResult()

    def _ingest_prediction(self, name: str,
                           raw_output: Mapping[str, Any]) -> IngestResult:
        """The estimate, kept beside the units because it publishes none of them."""
        self.prediction = {
            key: raw_output[key] for key in _PREDICTION_KEYS if key in raw_output
        }
        self.checked_sections[name] = PRESENT
        return IngestResult(checked=(name,))


    def _mark(self, section: str, state: str) -> list[str]:
        """Record a section's state, never downgrading `present` to `absent`."""
        name = str(section or "").strip()
        if not name:
            return []
        current = self.checked_sections.get(name)
        if current == PRESENT:
            return []
        if current == state:
            return []
        self.checked_sections[name] = state
        return [f"{name}: {state}"]

    def _mark_lab(self, analyte: str, state: str) -> list[str]:
        """Record an analyte's state. Same monotonicity as `_mark`, for the same reason."""
        name = str(analyte or "").strip().lower()
        if not name:
            return []
        current = self.checked_labs.get(name)
        if current == PRESENT or current == state:
            return []
        self.checked_labs[name] = state
        return [f"{name}: {state}"]

    def _settle_sections(self, name: str, seen: Iterable[str],
                         tool_args: Mapping[str, Any] | None) -> tuple[str, ...]:
        returned = [section for section in seen if section]
        changed: list[str] = []
        for section in returned:
            changed.extend(self._mark(section, PRESENT))

        if name == "discharge_medications":
            for section in _MEDICATION_SECTIONS:
                if section not in returned:
                    changed.extend(self._mark(section, ABSENT))
            return tuple(changed)

        requested: list[str] = []
        if isinstance(tool_args, Mapping):
            raw = tool_args.get("sections")
            if isinstance(raw, (list, tuple)):
                requested.extend(str(entry) for entry in raw)
            single = tool_args.get("section")
            if isinstance(single, str):
                requested.extend(single.split(","))
        for section in requested:
            cleaned = str(section or "").strip()
            if cleaned and cleaned not in returned:
                changed.extend(self._mark(cleaned, ABSENT))
        return tuple(changed)


    @classmethod
    def hydrate_from_calls(
        cls,
        hadm_id: int,
        *call_groups: Iterable[Mapping[str, Any]],
    ) -> "SessionEvidenceState":
        """Build a state from call records, in the order the model was shown them."""
        state = cls(hadm_id=hadm_id)
        for group in call_groups:
            for call in group or []:
                if not isinstance(call, Mapping):
                    continue
                output = call.get("response")
                if output is None:
                    output = call.get("payload")
                args = call.get("args")
                state.ingest_tool_output(
                    str(call.get("name") or ""),
                    args if isinstance(args, Mapping) else None,
                    output,
                )
        return state


    def ordered_citable_units(self) -> list[dict[str, Any]]:
        """The positional units, in `1..K` `ref_id` order."""
        units: list[dict[str, Any]] = []
        for ref_id in range(1, self._next_ref):
            item = self.items.get(ref_id)
            if item is None:
                raise ValueError(
                    f"evidence position {ref_id} is missing from 1..{self._next_ref - 1}")
            units.append(dict(item.citable))
        return units

    def position_count(self) -> int:
        """`K` in `1..K`: how many positions this record has assigned."""
        return len(self.items)

    def position_of_note_passage(
        self, passage_id: str, *, text: str | None = None
    ) -> int | None:
        """The position a note passage holds, by the tool's own id, or None."""
        cleaned = str(passage_id or "").strip()
        if not cleaned:
            return None
        base_key = f"note:{cleaned}"
        if text is not None:
            digest = _digest(" ".join(str(text).split()))
            specific = self._dedup_index.get(f"{base_key}:{digest}")
            if specific is not None:
                return specific
            return self._dedup_index.get(base_key)
        matches = [
            item for item in self.items.values()
            if item.ref_id is not None and item.metadata.get("passage_id") == cleaned
        ]
        if len(matches) > 1:
            return max(matches, key=lambda item: (len(item.text), item.ref_id or 0)).ref_id
        return self._dedup_index.get(base_key)


    def render_for_prompt(self, administrative: Mapping[str, str] | None = None) -> str:
        """The state as the model reads it. Deterministic for a given state."""
        lines = ["<session_evidence_state>"]
        lines.append("<evidence_items>")
        for ref_id in sorted(self.items):
            item = self.items[ref_id]
            lines.append(self._item_header(item))
            if item.text.strip():
                lines.append(_escape(item.text.strip()))
        lines.append("</evidence_items>")

        lines.append("<section_inventory>")
        for section in sorted(self.checked_sections):
            lines.append(
                f"{_escape(section)}: {_escape(self.checked_sections[section])}")
        lines.append("</section_inventory>")

        if self.checked_labs:
            lines.append("<lab_inventory>")
            for analyte in sorted(self.checked_labs):
                lines.append(f"{_escape(analyte)}: {_escape(self.checked_labs[analyte])}")
            lines.append("</lab_inventory>")

        risk = self._render_prediction(administrative)
        if risk:
            lines.append(risk)
        literature = self._render_literature()
        if literature:
            lines.append(literature)
        lines.append("</session_evidence_state>")
        return "\n".join(lines)

    @staticmethod
    def _item_header(item: EvidenceItem) -> str:
        """`[^[k] | tool=… | section=…]` — the provenance a marker resolves through."""
        parts = [f"[^[{item.ref_id}]", f"tool={_escape(item.source_tool)}"]
        if item.section:
            parts.append(f"section={_escape(item.section)}")
        provenance = item.metadata.get("medication_source")
        if isinstance(provenance, str) and provenance.strip():
            parts.append(f"medication_source={_escape(provenance.strip())}")
        if item.synthetic:
            parts.append("synthetic=true")
        return " | ".join(parts) + "]"

    def _render_prediction(self, administrative: Mapping[str, str] | None = None) -> str:
        if not self.prediction:
            return ""
        lines = ["<readmission_risk>"]
        for key in ("probability", "probability_display", "threshold",
                    "threshold_display", "decision"):
            if key in self.prediction:
                lines.append(f"{key}: {_escape(self.prediction[key])}")
        factors = self.prediction.get("top_factors")
        if isinstance(factors, list) and factors:
            lines.append("top_factors:")
            for factor in factors:
                if not isinstance(factor, Mapping):
                    continue
                feature = str(factor.get("feature") or "")
                parts = [f"feature={_escape(factor.get('feature'))}"]
                for key in ("direction", "value"):
                    if key in factor:
                        value = factor[key]
                        if key == "value" and isinstance(value, (int, float)) \
                                and not isinstance(value, bool):
                            value = labels.clinical_measure(
                                feature, float(value))
                        shown = "null" if value is None else _escape(value)
                        parts.append(f"{key}={shown}")
                if "value" not in factor and administrative \
                        and administrative.get(feature):
                    parts.append(f"value={_escape(administrative[feature])}")
                lines.append("  " + " | ".join(parts))
        lines.append("</readmission_risk>")
        return "\n".join(lines)

    def _render_literature(self) -> str:
        if not self.literature:
            return ""
        lines = ["<literature>"]
        for pmid in sorted(self.literature):
            item = self.literature[pmid]
            header = [f"[PMID: {_escape(pmid)}"]
            for key in ("title", "journal", "pub_date"):
                value = item.metadata.get(key)
                if value:
                    header.append(f"{key}={_escape(value)}")
            lines.append(" | ".join(header) + "]")
            if item.text.strip():
                lines.append(_escape(item.text.strip()))
        lines.append("</literature>")
        return "\n".join(lines)


    def to_dict(self) -> dict[str, Any]:
        """A pure JSON-able view of the state, positions included."""
        return {
            "hadm_id": self.hadm_id,
            "next_ref": self._next_ref,
            "items": {str(ref_id): _item_to_dict(item)
                      for ref_id, item in sorted(self.items.items())},
            "checked_sections": dict(sorted(self.checked_sections.items())),
            "checked_labs": dict(sorted(self.checked_labs.items())),
            "literature": {pmid: _item_to_dict(item)
                           for pmid, item in sorted(self.literature.items())},
            "prediction": self.prediction,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SessionEvidenceState":
        """Rebuild a state, refusing anything that is not one."""
        if not isinstance(data, Mapping):
            raise ValueError("evidence state must be an object")
        hadm_id = data.get("hadm_id")
        if not isinstance(hadm_id, int) or isinstance(hadm_id, bool):
            raise ValueError("evidence state has no valid hadm_id")
        next_ref = data.get("next_ref")
        if not isinstance(next_ref, int) or isinstance(next_ref, bool) or next_ref < 1:
            raise ValueError("evidence state has no valid next_ref")

        state = cls(hadm_id=hadm_id, _next_ref=next_ref)

        raw_items = data.get("items") or {}
        if not isinstance(raw_items, Mapping):
            raise ValueError("evidence state items must be an object")
        for key, raw in raw_items.items():
            try:
                ref_id = int(key)
            except (TypeError, ValueError):
                raise ValueError(f"evidence item key {key!r} is not a number") from None
            item = _item_from_dict(raw)
            if item.ref_id != ref_id:
                raise ValueError(
                    f"evidence item key {key!r} does not match its ref_id {item.ref_id}")
            if ref_id < 1 or ref_id >= next_ref:
                raise ValueError(
                    f"evidence item {ref_id} is outside 1..{next_ref - 1}")
            if item.dedup_key in state._dedup_index:
                raise ValueError(f"duplicate dedup_key {item.dedup_key!r}")
            state.items[ref_id] = item
            state._dedup_index[item.dedup_key] = ref_id

        raw_sections = data.get("checked_sections") or {}
        if not isinstance(raw_sections, Mapping):
            raise ValueError("checked_sections must be an object")
        for section, value in raw_sections.items():
            if value not in (PRESENT, ABSENT):
                raise ValueError(
                    f"checked_sections[{section!r}] must be 'present' or 'absent'")
            state.checked_sections[str(section)] = value

        raw_labs = data.get("checked_labs") or {}
        if not isinstance(raw_labs, Mapping):
            raise ValueError("checked_labs must be an object")
        for analyte, value in raw_labs.items():
            if value not in (PRESENT, ABSENT):
                raise ValueError(
                    f"checked_labs[{analyte!r}] must be 'present' or 'absent'")
            state.checked_labs[str(analyte)] = value

        raw_literature = data.get("literature") or {}
        if not isinstance(raw_literature, Mapping):
            raise ValueError("literature must be an object")
        for pmid, raw in raw_literature.items():
            item = _item_from_dict(raw)
            if item.ref_id is not None:
                raise ValueError(f"published record {pmid!r} must not carry a ref_id")
            state.literature[str(pmid)] = item

        prediction = data.get("prediction")
        if prediction is not None and not isinstance(prediction, Mapping):
            raise ValueError("prediction must be an object or null")
        state.prediction = dict(prediction) if prediction is not None else None
        return state


def _item_to_dict(item: EvidenceItem) -> dict[str, Any]:
    return {
        "ref_id": item.ref_id,
        "hadm_id": item.hadm_id,
        "source_tool": item.source_tool,
        "section": item.section,
        "text": item.text,
        "synthetic": item.synthetic,
        "pmid": item.pmid,
        "metadata": dict(item.metadata),
        "dedup_key": item.dedup_key,
        "citable": dict(item.citable),
    }


def _item_from_dict(raw: Any) -> EvidenceItem:
    if not isinstance(raw, Mapping):
        raise ValueError("evidence item must be an object")
    ref_id = raw.get("ref_id")
    if ref_id is not None and (not isinstance(ref_id, int) or isinstance(ref_id, bool)):
        raise ValueError("evidence item ref_id must be a whole number or null")
    metadata = raw.get("metadata") or {}
    if not isinstance(metadata, Mapping):
        raise ValueError("evidence item metadata must be an object")
    dedup_key = raw.get("dedup_key")
    if not isinstance(dedup_key, str) or not dedup_key:
        raise ValueError("evidence item has no dedup_key")
    source_tool = raw.get("source_tool")
    if not isinstance(source_tool, str) or not source_tool:
        raise ValueError("evidence item has no source_tool")
    citable = raw.get("citable") or {}
    if not isinstance(citable, Mapping):
        raise ValueError("evidence item citable unit must be an object")
    return EvidenceItem(
        ref_id=ref_id,
        hadm_id=raw.get("hadm_id"),
        source_tool=source_tool,
        section=raw.get("section"),
        text=str(raw.get("text") or ""),
        synthetic=bool(raw.get("synthetic", False)),
        pmid=raw.get("pmid"),
        metadata=dict(metadata),
        dedup_key=dedup_key,
        citable=dict(citable),
    )


def _latest_tool_response(
    state: Mapping[str, Any],
    tool_name: str,
    *,
    include_replayed: bool = False,
) -> dict[str, Any] | None:
    calls = list(state.get("tool_calls") or [])
    if include_replayed:
        calls = [*(state.get("replayed_tool_calls") or []), *calls]
    for call in reversed(calls):
        if isinstance(call, Mapping) and call.get("name") == tool_name:
            response = call.get("response")
            if isinstance(response, dict) and not response.get("error"):
                return response
    return None


def resolve_settlement_inputs(
    state: Mapping[str, Any],
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Resolve `(labs_for_settlement, prediction_for_settlement)` from turn state."""
    explicit_labs = state.get("labs")
    labs = (
        explicit_labs
        if isinstance(explicit_labs, dict)
        else _latest_tool_response(
            state,
            _LAB_TOOL,
            include_replayed=bool(
                state.get("risk_driver_question") or state.get("driver_question")
            ),
        )
    )
    explicit_pred = state.get("prediction") or state.get("risk_section_data")
    if isinstance(explicit_pred, dict):
        prediction: dict[str, Any] | None = explicit_pred
    else:
        found = _latest_tool_response(state, _PREDICTION_TOOL)
        if found is not None:
            prediction = found
        else:
            pred = getattr(state.get("evidence_state"), "prediction", None)
            prediction = pred if isinstance(pred, dict) else None
    return labs, prediction
