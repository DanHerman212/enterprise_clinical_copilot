"""MCP tool execution, budget/repeat enforcement, session isolation, and payload projection."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from typing import Any, Callable, Mapping, Sequence, TypedDict, TypeGuard, cast

from langchain_core.messages import BaseMessage, ToolMessage
from langchain_core.tools import BaseTool

from services.agent.postprocess import citations
from services.agent.postprocess import evidence_state as session_evidence
from services.agent.routing import admission_context, routing
from services.agent.telemetry import observability, stages
from services.agent.telemetry.stages import emit as _emit
from shared.errors import AgentResponseError
from shared.labels import humanize

logger = logging.getLogger(__name__)

MAX_PASSAGE_CHARS = 12000
MAX_TOOL_CALLS_PER_TURN = 5
PER_TOOL_CALL_LIMIT = 2
ONCE_PER_TURN: frozenset[str] = routing.ONCE_PER_TURN_TOOLS

_DELIMITER_RE = re.compile(r"<\s*(?:/\s*)?tool_result", re.IGNORECASE)
_BINARY_FEATURES = frozenset({"has_procedure"})
_GENDER_WORDS: dict[int, str] = {1: "Male", 0: "Female"}
_OMIT = object()


class _MCPTool(BaseTool):
    """Schema carrier exposing one MCP tool to LangChain `bind_tools`."""

    box: Any

    def _run(self, **kwargs: Any) -> Any:
        raise NotImplementedError("MCP tools are async-only")

    async def _arun(self, **kwargs: Any) -> Any:
        return await self.box.call(self.name, dict(kwargs))


def _escape_delimiter(text: str) -> str:
    if _DELIMITER_RE.search(text):
        logger.warning("tool result carries wrapper delimiter; escaping it")
    return _DELIMITER_RE.sub(lambda match: "&lt;" + match.group(0)[1:], text)


def _call_key(name: str, arguments: dict[str, Any]) -> str:
    return f"{name}:{json.dumps(arguments, sort_keys=True, default=str)}"


def _with_session_admission(
    name: str, arguments: dict[str, Any], hadm_id: int | None
) -> dict[str, Any]:
    if hadm_id is None or name in routing.LITERATURE_TOOLS:
        return arguments
    if arguments.get("hadm_id") is not None:
        return arguments
    return {**arguments, "hadm_id": hadm_id}


def _canonical_analyte(analyte: str) -> str:
    cleaned = " ".join(str(analyte or "").strip().lower().split())
    if cleaned in admission_context.PANEL_ANALYTES:
        return cleaned
    for suffix in admission_context.ANCHOR_SUFFIXES:
        stem = cleaned[: -len(suffix)] if cleaned.endswith(suffix) else ""
        if stem in admission_context.PANEL_ANALYTES:
            return stem
    return analyte


def normalise_lab_analyte(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    """Translate feature-anchor column names (e.g. `rdw_max`) to lab analyte keys."""
    if name != "get_lab_trends" or not isinstance(arguments, dict):
        return arguments
    analyte = arguments.get("analyte")
    if not isinstance(analyte, str):
        return arguments
    canonical = _canonical_analyte(analyte)
    if canonical == analyte:
        return arguments
    return {**arguments, "analyte": canonical}


def _passage_total(payload: Any) -> int:
    return citations.passage_total(payload)


def _render_passage(passage: dict[str, Any], *, keep_id: bool = False) -> dict[str, Any]:
    rendered = dict(passage)
    if not keep_id:
        rendered.pop("id", None)
    text = passage.get("text")
    if not isinstance(text, str) or len(text) <= MAX_PASSAGE_CHARS:
        return rendered
    logger.warning(
        "refusing passage %s: %d characters, over %d-character ceiling",
        passage.get("id"), len(text), MAX_PASSAGE_CHARS,
    )
    return {
        **rendered,
        "text": (
            f"[refused: {len(text)} characters, over the "
            f"{MAX_PASSAGE_CHARS}-character ceiling for one passage]"
        ),
    }


def _render_tool_result(
    payload: Any, *, offset: int = 0, ref_ids: Sequence[int] | None = None
) -> str:
    if isinstance(payload, str):
        return _escape_delimiter(payload)
    rendered = citations.render_numbered(
        payload, offset, dress=_render_passage, ref_ids=ref_ids
    )
    return _escape_delimiter(json.dumps(rendered, ensure_ascii=False))


class RecordedToolCall(TypedDict):
    name: str
    args: dict[str, Any]
    response: dict[str, Any]


def validate_recorded_tool_call(payload: Any) -> RecordedToolCall:
    """Validate the internal trace record before it enters agent state."""
    if not isinstance(payload, dict):
        raise AgentResponseError("Recorded tool call is malformed.")
    if not isinstance(payload.get("name"), str):
        raise AgentResponseError("Recorded tool call name is invalid.")
    if not isinstance(payload.get("args"), dict):
        raise AgentResponseError("Recorded tool call arguments are invalid.")
    if not isinstance(payload.get("response"), dict):
        raise AgentResponseError("Recorded tool call response is invalid.")
    return cast(RecordedToolCall, payload)


def _is_number(value: Any) -> TypeGuard[int | float]:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_binary_feature(feature: str) -> bool:
    name = str(feature or "")
    return name.endswith("_flag") or name in _BINARY_FEATURES


def _presented_value(
    feature: str, value: Any, administrative: Mapping[str, str] | None = None
) -> Any:
    if value is None:
        return _OMIT
    if isinstance(value, bool):
        return "present" if value else "not present"
    if _is_number(value) and _is_binary_feature(feature):
        return "present" if value else "not present"
    if feature == "gender" and _is_number(value):
        stated = (administrative or {}).get("gender")
        return stated if stated else _GENDER_WORDS.get(int(value), value)
    if _is_number(value):
        key = str(feature or "")
        if admission_context.unit_for(key):
            return admission_context.clinical_measure(key, float(value))
        return admission_context.clinical_value(key, float(value))
    return value


def _presented_factor(
    factor: Any, administrative: Mapping[str, str] | None = None
) -> Any:
    if not isinstance(factor, dict):
        return factor
    feature = str(factor.get("feature") or "")
    presented: dict[str, Any] = {"feature": humanize(feature)}
    if isinstance(factor.get("direction"), str):
        presented["direction"] = factor["direction"]
    if "value" in factor:
        shown = _presented_value(feature, factor["value"], administrative)
        if shown is not _OMIT:
            presented["value"] = shown
    elif administrative and administrative.get(feature):
        presented["value"] = administrative[feature]
    return presented


def _presented_prediction(
    name: str, payload: Any, administrative: Mapping[str, str] | None = None
) -> Any:
    if name != "predict_readmission" or not isinstance(payload, dict):
        return payload
    projected = dict(payload)
    for field, display in (("probability", "probability_display"), ("threshold", "threshold_display")):
        value = payload.get(field)
        if _is_number(value):
            projected[display] = f"{float(value) * 100:.1f}%"
    for field in ("probability", "threshold", "base_value"):
        projected.pop(field, None)
    factors = payload.get("top_factors")
    if isinstance(factors, list):
        projected["top_factors"] = [_presented_factor(factor, administrative) for factor in factors]
    return projected


def _presented_lab_trends(name: str, payload: Any) -> Any:
    if name != "get_lab_trends" or not isinstance(payload, dict):
        return payload
    trends = payload.get("trends")
    if not isinstance(trends, list) or not any(isinstance(t, dict) and "anchored" in t for t in trends):
        return payload
    anchored: list[str] = []
    unanchored: list[str] = []
    for trend in trends:
        if not isinstance(trend, dict):
            continue
        label = str(trend.get("label") or trend.get("key") or "").strip()
        if not label:
            continue
        (anchored if trend.get("anchored") else unanchored).append(label)
    projected = dict(payload)
    projected["anchored_analytes"] = anchored
    projected["unanchored_analytes"] = unanchored
    return projected


def _presented_for_model(
    name: str, payload: Any, administrative: Mapping[str, str] | None = None
) -> Any:
    if name == "get_lab_trends":
        return _presented_lab_trends(name, payload)
    return _presented_prediction(name, payload, administrative)


def _presented_call(
    call: Mapping[str, Any], administrative: Mapping[str, str] | None = None
) -> dict[str, Any]:
    return {
        **call,
        "response": _record_text(
            _presented_for_model(str(call.get("name") or ""), call.get("response"), administrative)
        ),
    }


def _record_text(payload: Any) -> Any:
    if not isinstance(payload, dict):
        return payload
    passages = payload.get("passages")
    if not isinstance(passages, list):
        return payload
    return {
        **payload,
        "passages": [
            _render_passage(passage, keep_id=True) if isinstance(passage, dict) else passage
            for passage in passages
        ],
    }


def _refusal_payload(
    name: str,
    asked_for: dict[str, Any],
    *,
    raw_name: Any,
    key: str,
    spent_count: int,
    spent: set[str],
    per_tool: dict[str, int],
    done: set[str],
    guard: Callable[[str, dict], dict | None] | None,
    allowed_tools: frozenset[str] | None = None,
) -> dict[str, Any] | None:
    if allowed_tools is not None and name not in allowed_tools:
        logger.warning(
            "refusing disallowed tool call %r (allowed=%s)",
            raw_name,
            sorted(allowed_tools),
        )
        return {
            "error": "tool_not_allowed",
            "message": (
                f"{raw_name} is not an allowed tool for this turn and was not run. "
                "Use only the tools currently available for this question, or answer "
                "from the evidence already present in the session."
            ),
        }
    if raw_name in spent:
        return {
            "error": "tool_already_spent",
            "message": (
                f"{raw_name} has already been used for this question and will "
                "not run again. Its result is above: answer from it, and say what it "
                "does and does not cover."
            ),
        }
    if spent_count >= MAX_TOOL_CALLS_PER_TURN:
        return {
            "error": "tool_call_limit",
            "message": (
                f"This turn has already made {spent_count} tool calls and its budget is "
                f"{MAX_TOOL_CALLS_PER_TURN}. Answer from the results you have, or say "
                "plainly what you could not determine."
            ),
        }
    if per_tool.get(name, 0) >= PER_TOOL_CALL_LIMIT:
        return {
            "error": "tool_call_limit_per_tool",
            "message": (
                f"{name} has already been called {per_tool.get(name, 0)} times for "
                f"this question and its limit is {PER_TOOL_CALL_LIMIT}. Its results "
                "are above: answer from them, and if they do not cover the question, "
                "say plainly what you could not determine rather than searching "
                "again in different words."
            ),
        }
    if key in done:
        return {
            "error": "repeated_tool_call",
            "message": (
                f"{raw_name} has already been called in this turn with these "
                "exact arguments, and its result is above. Use that result, or call "
                "with different arguments — do not call it again unchanged."
            ),
        }
    return guard(raw_name, asked_for) if guard is not None else None


def _plan_tool_calls(
    toolbox: Any,
    calls: Sequence[Mapping[str, Any]],
    *,
    prior: Sequence[Mapping[str, Any]],
    used_up: frozenset[str],
    hadm_id: int | None,
    attempted: int,
    guard: Callable[[str, dict], dict | None] | None,
    on_event: Callable[[dict[str, Any]], None] | None,
    allowed_tools: frozenset[str] | None = None,
) -> list[dict[str, Any]]:
    done = {_call_key(str(call.get("name")), dict(call.get("args") or {})) for call in prior}
    spent = set(used_up)
    per_tool: dict[str, int] = {}
    for made in prior:
        made_name = str(made.get("name"))
        per_tool[made_name] = per_tool.get(made_name, 0) + 1

    plans: list[dict[str, Any]] = []
    argument_filter = getattr(toolbox, "model_arguments", None)
    for index, call in enumerate(calls):
        name = str(call["name"])
        asked_for = dict(call.get("args") or {})
        offered = (
            argument_filter(name, asked_for)
            if argument_filter is not None and hadm_id is not None
            else asked_for
        )
        arguments = normalise_lab_analyte(name, _with_session_admission(name, offered, hadm_id))
        key = _call_key(name, arguments)
        spent_count = max(len(prior), attempted) + index

        payload: dict[str, Any] | None = _refusal_payload(
            name,
            asked_for,
            raw_name=call["name"],
            key=key,
            spent_count=spent_count,
            spent=spent,
            per_tool=per_tool,
            done=done,
            guard=guard,
            allowed_tools=allowed_tools,
        )
        refused = payload is not None
        if not refused:
            _emit(on_event, stages.tool_event(call["name"]))
            per_tool[name] = per_tool.get(name, 0) + 1
            if name in ONCE_PER_TURN and routing.spends_turn_allowance(name, arguments):
                spent.add(name)
        done.add(key)
        plans.append({
            "call": call,
            "name": name,
            "arguments": arguments,
            "payload": payload,
            "refused": refused,
        })
    return plans


async def _dispatch_tool_plan(
    toolbox: Any, plan: dict[str, Any], *, traced: bool
) -> Any:
    if not traced:
        return await toolbox.call(plan["name"], plan["arguments"])
    with observability.observation(f"tool.{plan['name']}", input=plan["arguments"]) as tool_span:
        result = await toolbox.call(plan["name"], plan["arguments"])
        observability.record_span_output(
            tool_span,
            result,
            is_error=bool(isinstance(result, dict) and result.get("error")),
        )
        return result


def _settle_tool_plan(
    plan: dict[str, Any],
    *,
    numbered: int,
    on_event: Callable[[dict[str, Any]], None] | None,
    order: Callable[[str, dict], dict] | None,
    project: Callable[[str, Any], Any] | None,
    evidence_state: session_evidence.SessionEvidenceState | None,
    recorded: list[RecordedToolCall],
) -> tuple[ToolMessage, int]:
    call = plan["call"]
    name = plan["name"]
    arguments = plan["arguments"]
    payload = plan["payload"]
    refused = plan["refused"]
    if isinstance(payload, BaseException):
        raise payload
    if not refused:
        _emit(on_event, stages.result_event(name, payload))
    if order is not None and isinstance(payload, dict):
        payload = order(call["name"], payload)
    shown = project(call["name"], payload) if project is not None else payload
    executed = not refused
    if executed:
        recorded.append(validate_recorded_tool_call({
            "name": call["name"],
            "args": arguments,
            "response": payload,
        }))
    slot_ids: tuple[int, ...] = ()
    if evidence_state is not None and executed:
        slot_ids = evidence_state.ingest_tool_output(
            str(call["name"]), arguments, _record_text(shown),
        ).slot_ids
    use_ref_ids = (
        slot_ids
        if slot_ids and len(slot_ids) == citations.passage_total(shown)
        else None
    )
    body = _render_tool_result(shown, offset=numbered, ref_ids=use_ref_ids)
    next_numbered = (
        evidence_state.position_count()
        if evidence_state is not None
        else numbered + _passage_total(shown)
    )
    message = ToolMessage(
        content=f'<tool_result name="{call["name"]}">\n{body}\n</tool_result>',
        tool_call_id=call.get("id", ""),
        name=call["name"],
    )
    return message, next_numbered


async def _execute_tool_calls(
    toolbox: Any,
    calls: Sequence[Mapping[str, Any]],
    on_event: Callable[[dict[str, Any]], None] | None = None,
    project: Callable[[str, Any], Any] | None = None,
    guard: Callable[[str, dict], dict | None] | None = None,
    already_called: Sequence[Mapping[str, Any]] | None = None,
    traced: bool = False,
    order: Callable[[str, dict], dict] | None = None,
    cite_offset: int = 0,
    used_up: frozenset[str] = frozenset(),
    evidence_state: session_evidence.SessionEvidenceState | None = None,
    hadm_id: int | None = None,
    attempted: int = 0,
    allowed_tools: frozenset[str] | None = None,
) -> tuple[list[BaseMessage], list[RecordedToolCall]]:
    """Adjudicate, concurrently dispatch, and deterministically settle one batch of tool calls."""
    messages: list[BaseMessage] = []
    recorded: list[RecordedToolCall] = []
    numbered = cite_offset
    plans = _plan_tool_calls(
        toolbox,
        calls,
        prior=list(already_called or []),
        used_up=used_up,
        hadm_id=hadm_id,
        attempted=attempted,
        guard=guard,
        on_event=on_event,
        allowed_tools=allowed_tools,
    )

    dispatched = [plan for plan in plans if not plan["refused"]]
    if dispatched:
        outcomes = await asyncio.gather(
            *(_dispatch_tool_plan(toolbox, plan, traced=traced) for plan in dispatched),
            return_exceptions=True,
        )
        for plan, outcome in zip(dispatched, outcomes):
            plan["payload"] = outcome

    for plan in plans:
        message, numbered = _settle_tool_plan(
            plan,
            numbered=numbered,
            on_event=on_event,
            order=order,
            project=project,
            evidence_state=evidence_state,
            recorded=recorded,
        )
        messages.append(message)
    return messages, recorded
