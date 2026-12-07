"""LangChain-native agent: START -> agent -> tools -> agent -> END."""

import asyncio
import contextlib
import inspect
import json
import logging
import operator
import re
from dataclasses import dataclass
from typing import Annotated, Any, Callable, Mapping, NotRequired, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from services.agent.engine import model as model_gateway
from services.agent.engine import prompts
from services.agent.engine.deterministic import run_command
from services.agent.engine.mcp_client import MCPToolbox, _tools, cached_read
from services.agent.engine.model import has_tool_call as _has_tool_call, streamed_turn as _streamed_turn, text_of
from services.agent.engine.prompts import SYSTEM_PROMPT
from services.agent.engine.tool_executor import (
    MAX_TOOL_CALLS_PER_TURN,
    ONCE_PER_TURN,
    RecordedToolCall,
    execute_tool_calls as _execute_tool_calls,
    passage_total,
    presented_for_model,
    record_text,
)
from services.agent.postprocess import answer as answer_text, citations, evidence_state as session_evidence
from services.agent.routing import encounter, routing
from services.agent.routing.admission_context import OUTPATIENT_LINE, administrative_values
from services.agent.telemetry import observability, stages
from services.agent.telemetry.observability import MODEL_ID
from shared.labels import analytes_canonical, cite_labels_from, label_for

logger = logging.getLogger(__name__)


class AgentState(TypedDict):
    """`operator.add` makes each node append to the transcript."""

    messages: Annotated[list[BaseMessage], operator.add]
    tool_calls: Annotated[list[RecordedToolCall], operator.add]
    tool_attempts: Annotated[int, operator.add]
    replayed_tool_calls: list[RecordedToolCall]
    thread_literature: list[dict]
    retrieval_demanded: bool
    wants_literature: bool
    replay_positions: int
    question: str
    allowed_tools: frozenset[str]
    follow_up_declared: bool
    risk_driver_question: bool
    hadm_id: int | None
    admission_context: str
    encounter_type: str | None
    is_outpatient: bool | None
    evidence_state: Any
    turn_overlay: NotRequired[str]


RECURSION_LIMIT = 25
BUDGET_EXHAUSTED_ANSWER = (
    "I've reached the limit on how much I can look up in one turn, and I don't "
    "have enough to answer this reliably. Ask a narrower question — about one "
    "part of the record, or one thing at a time — and I'll answer from that."
)
EVIDENCE_FLAG_KEY = "evidence_found"
EVIDENCE_TEXT_KEYS = ("narrative_text", "answer", "text")
_FENCED_REPLY_RE = re.compile(r"\A```[A-Za-z0-9_-]*[ \t]*\r?\n(?P<body>.*?)\r?\n?```\Z", re.DOTALL)


@dataclass(frozen=True)
class EvidenceReply:
    """The model's final message, once read as a contract rather than as text."""

    declined: bool
    text: str


def read_evidence_reply(text: str) -> EvidenceReply:
    """Read the model's final message for the decline, and for prose either way."""
    stripped = text.strip()
    if not stripped:
        return EvidenceReply(declined=True, text="")
    fenced = _FENCED_REPLY_RE.match(stripped)
    if fenced is not None:
        stripped = fenced.group("body").strip()
    if not stripped.startswith("{"):
        return EvidenceReply(declined=False, text=text)
    try:
        parsed = json.loads(stripped)
    except ValueError:
        return EvidenceReply(declined=False, text=text)
    if not isinstance(parsed, dict) or EVIDENCE_FLAG_KEY not in parsed:
        return EvidenceReply(declined=False, text=text)
    if not parsed[EVIDENCE_FLAG_KEY]:
        return EvidenceReply(declined=True, text="")
    val = next((parsed.get(k).strip() for k in EVIDENCE_TEXT_KEYS if isinstance(parsed.get(k), str) and parsed.get(k).strip()), "")
    return EvidenceReply(declined=not bool(val), text=val)


def _outbound_patient_identifier(name: str, args: dict, hadm_id: int | None) -> dict | None:
    """Refuse a call that reaches for an admission this turn is not about."""
    requested = args.get("hadm_id")
    if requested is not None and str(requested) != str(hadm_id):
        about = f"admission {hadm_id}" if hadm_id is not None else "no admission"
        target = hadm_id if hadm_id is not None else "no admission"
        return {"error": "patient_scope_refused", "message": (
            f"The call was not run: it asked for admission {requested}, and this turn is about {about}. "
            f"A turn answers for one patient only, and that admission is fixed by the request. Use {target} "
            "— or say plainly that the question is about a different patient and cannot be answered here."
        )}
    if name != "search_literature":
        return None if hadm_id is not None else {"error": "patient_scope_refused", "message": (
            f"The call was not run: this turn is about no admission, and {name} reads one admission's record. "
            "Ask a question that names the patient's stay, or use a command instead."
        )}
    if hadm_id is None:
        return None
    needle, raw_syn = str(hadm_id), args.get("synonyms")
    synonym_items = raw_syn if isinstance(raw_syn, (list, tuple)) else ((raw_syn,) if raw_syn else ())
    if not any(needle in str(t or "") for t in (args.get("query"), *synonym_items)):
        return None
    return {"error": "patient_identifier_refused", "message": (
        "The search was not run: the search terms contained this admission's identifier. "
        "A literature search takes de-identified clinical terms only — no admission id, "
        "no patient details. Rewrite the terms without them."
    )}


def turn_is_about_literature(question: str, question_kind: str | None) -> bool:
    """Whether this turn is about published records: asked once, stamped, then read."""
    return routing.asks_for_literature(question) or question_kind == "literature"


def _freetext_allowed(
    risk_driver_question: bool, wants_literature: bool,
    lab_driver_question: bool = False, declared_follow_up: bool = False,
    risk_score_question: bool = False, *,
    question: str = "", intent: str | None = None, domains: frozenset[str] | None = None,
) -> frozenset[str]:
    """The tools the reasoning loop may call on this turn."""
    domains = (routing.question_domains(question, intent=intent) if question else frozenset()) if domains is None else domains
    use_lit_tools = wants_literature and (
        not declared_follow_up
        or not (domains & {routing.DOMAIN_MEDICATIONS, routing.DOMAIN_LABS})
    )
    allowed = set(routing.LITERATURE_QUESTION_TOOLS if use_lit_tools else routing.FREETEXT_TOOLS)
    if wants_literature and declared_follow_up:
        allowed.add("search_literature")
    if (risk_driver_question or risk_score_question) and not declared_follow_up:
        allowed.add("predict_readmission")
    if risk_driver_question and not lab_driver_question and not _open_driver_question(intent, question):
        allowed.discard("get_lab_trends")
    if routing.asks_for_the_whole_panel(question):
        allowed.add("get_lab_trends")
    return routing.narrow_to_domains(frozenset(allowed), domains)


def _open_driver_question(intent: str | None, question: str) -> bool:
    """Whether this driver turn asks what drives the risk without naming one factor."""
    return intent != "risk_driver" and bool((question or "").strip()) and not routing.names_one_driver(question)


def _budget_exhausted_turn(response: AIMessage) -> AIMessage:
    """The turn's answer, with a lookup request that cannot be honoured removed."""
    return AIMessage(
        content=text_of(response.content).strip() or BUDGET_EXHAUSTED_ANSWER,
        response_metadata=dict(response.response_metadata or {}),
        usage_metadata=response.usage_metadata, id=response.id,
    )


def _fulfilled_by_replay(name: str, replayed: list[dict]) -> bool:
    """Whether the replayed turns already hold what a call to `name` would return."""
    made = [c for c in replayed if str(c.get("name") or "") == name]
    if not made:
        return False
    return True if name not in routing.FULL_FETCH_UNFILTERED_TOOLS else any(not _arguments_of(c).get("analyte") for c in made)


def _redundant_on_declared_turn(name: str, state: AgentState) -> bool:
    """Whether the record already answers what a call to `name` would go and fetch."""
    record = state.get("evidence_state")
    if record is None:
        return False
    items = (getattr(record, "items", {}) or {}).values()
    if name == "discharge_medications":
        return any(str(getattr(i, "source_tool", "")) == "discharge_medications" for i in items)
    if name == "get_lab_trends":
        return _lab_analyte_already_read(state, record)
    if name == "predict_readmission":
        return getattr(record, "prediction", None) is not None
    if name in routing.NOTE_SEARCH_TOOLS:
        wanted = set(routing.NOTE_SEARCH_TOOLS)
        return any(str(getattr(i, "source_tool", "")) in wanted for i in items)
    return False


def _lab_analyte_already_read(state: AgentState, record: Any) -> bool:
    """Whether the record already holds the analyte THIS question asks about."""
    named = analytes_canonical(str(state.get("question") or ""))
    held = {str(a).strip().lower() for a in (getattr(record, "checked_labs", {}) or {})}
    if named:
        return all(a in held for a in named)
    return bool(held) or any(str(getattr(i, "source_tool", "")) == "get_lab_trends" for i in (getattr(record, "items", {}) or {}).values())


def _arguments_of(call: dict) -> dict:
    """A replayed call's arguments, whether stored as a mapping or as JSON text."""
    raw = call.get("args")
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = json.loads(raw)
        except ValueError:
            return {}
        return parsed if isinstance(parsed, dict) else {}
    return {}


async def _prefetch_labs(
    toolbox: Any, session: Any, *, question: str, hadm_id: int | None,
    on_event: Any, cite_offset: int, replayed: list[dict], include_named_analytes: bool = False,
) -> list[dict]:
    """Prefetch named driver analytes and/or whole blood-count panel before the model runs."""
    if session is None or hadm_id is None:
        return []
    guard = lambda name, args: _outbound_patient_identifier(name, args, hadm_id)
    recorded: list[dict] = []
    if include_named_analytes:
        held = {str(a).strip().lower() for a in (getattr(session, "checked_labs", {}) or {})}
        wanted = [a for a in analytes_canonical(question) if a not in held]
        if wanted:
            calls = [{"name": "get_lab_trends", "args": {"analyte": a}, "id": ""} for a in wanted]
            _, batch = await _execute_tool_calls(toolbox, calls, on_event=on_event, guard=guard, cite_offset=cite_offset, evidence_state=session, hadm_id=hadm_id)
            recorded.extend(batch)
    if routing.asks_for_the_whole_panel(question) and not _fulfilled_by_replay("get_lab_trends", [*(replayed or []), *recorded]):
        offset = session.position_count() if session is not None else cite_offset
        _, panel = await _execute_tool_calls(toolbox, [{"name": "get_lab_trends", "args": {}, "id": ""}], on_event=on_event, guard=guard, cite_offset=offset, evidence_state=session, hadm_id=hadm_id)
        recorded.extend(panel)
    return recorded


_ADDITIONAL_LITERATURE_CUES: tuple[str, ...] = (
    "what else",
    "anything else",
    "other stud",
    "more stud",
    "additional stud",
    "additional literature",
    "more literature",
    "beyond",
    "further stud",
    "new search",
)


def _asks_for_additional_literature(question: str) -> bool:
    """Whether the question explicitly asks to search for further studies beyond session records."""
    text = " ".join(str(question or "").lower().split())
    return any(cue in text for cue in _ADDITIONAL_LITERATURE_CUES)


def _call_succeeded(call: Mapping[str, Any]) -> bool:
    """Whether a recorded tool call completed without an error payload."""
    response = call.get("response")
    return not (isinstance(response, dict) and response.get("error"))


def _still_bound(allowed: frozenset[str], state: AgentState) -> frozenset[str]:
    """The tools still worth binding, given what this turn and its replay have run."""
    spent = {
        str(c.get("name"))
        for c in state.get("tool_calls") or []
        if routing.spends_turn_allowance(str(c.get("name")), c.get("args") or {})
        or (str(c.get("name")) == "search_literature" and _call_succeeded(c))
    }
    replayed = [c for c in state.get("replayed_tool_calls") or [] if isinstance(c, dict)]
    declared = bool(state.get("follow_up_declared") or state.get("risk_driver_question"))
    return frozenset(
        name for name in allowed
        if not ((name in ONCE_PER_TURN or name == "search_literature") and name in spent)
        and not (name in routing.ONCE_PER_TRANSCRIPT_TOOLS and _fulfilled_by_replay(name, replayed))
        and not (declared and _redundant_on_declared_turn(name, state))
    )


def _session_holds_evidence(
    state: AgentState, *, wants_literature: bool = False,
    risk_driver_question: bool = False, risk_score_question: bool = False,
) -> bool:
    """Whether the session already holds the evidence THIS question needs."""
    record, replayed = state.get("evidence_state"), state.get("replayed_tool_calls") or []
    if record is None:
        if risk_driver_question or risk_score_question:
            return any(c.get("name") == "predict_readmission" for c in replayed)
        if wants_literature:
            return bool(state.get("thread_literature")) or any(str(c.get("name")) in routing.LITERATURE_TOOLS for c in replayed)
        return bool(replayed)
    if risk_driver_question or risk_score_question:
        return record.prediction is not None
    if wants_literature:
        return bool(record.literature) or bool(state.get("thread_literature"))
    return bool(record.position_count() or record.checked_sections or record.checked_labs or record.prediction is not None)


def _record_has_content(record: Any) -> bool:
    """Whether this record says anything a model needs to be told."""
    return bool(record.position_count() or record.checked_sections or record.checked_labs or record.prediction or record.literature)


def _working_context_block(admission_context: str, encounter_type: str | None) -> str:
    """Format explicit admission metadata and outpatient notice without hidden `ContextVar`s."""
    parts = [(admission_context or "").strip()]
    if encounter.is_outpatient(encounter_type) is True:
        parts.append(prompts.encounter_notice_block())
    return "\n\n".join(part for part in parts if part)


def _working_memory(state: AgentState, allowed: frozenset[str]) -> str:
    """The overlay a model round reads: what the session holds, and what it cannot ask for."""
    parts: list[str] = []
    record = state.get("evidence_state")
    if record is not None and _record_has_content(record):
        parts.append(record.render_for_prompt(administrative_values(state.get("admission_context") or "")))
    unread = _unqueried_analytes(state)
    if unread:
        parts.append(prompts.UNQUERIED_ANALYTES_NOTICE.format(analytes=", ".join(unread)))
    withdrawn = sorted(allowed - _still_bound(allowed, state))
    if withdrawn:
        parts.append(prompts.TRANSCRIPT_NOTICE.format(
            contents=", ".join(routing.RESULT_NOUNS.get(n, n) for n in withdrawn).lower(),
        ))
    context = _working_context_block(state.get("admission_context") or "", state.get("encounter_type"))
    return "\n\n".join([*parts, context] if context else parts)


def _held_analyte_vocabulary(record: Any) -> str:
    """Every analyte word the session already has a statement about, as one haystack."""
    parts: list[str] = []
    for factor in (getattr(record, "prediction", None) or {}).get("top_factors") or []:
        feature = str(factor.get("feature") or "").strip() if isinstance(factor, dict) else ""
        if feature:
            parts.extend((feature.replace("_", " "), label_for(feature)))
    for item in (getattr(record, "items", {}) or {}).values():
        parts.extend((str(getattr(item, "section", "") or "").strip().replace("_", " "), str(getattr(item, "text", "") or "")))
    parts.extend(str(a) for a in (getattr(record, "checked_labs", {}) or {}))
    return " ".join(parts).lower()


def _unqueried_analytes(state: AgentState) -> list[str]:
    """The analytes this question names that the session has not read or refused."""
    named = analytes_canonical(str(state.get("question") or ""))
    if not named or "get_lab_trends" not in (state.get("allowed_tools") or routing.FREETEXT_TOOLS):
        return []
    record = state.get("evidence_state")
    read = {str(k).strip().lower() for k in (getattr(record, "checked_labs", {}) or {})} if record is not None else set()
    unread = [a for a in named if a not in read]
    haystack = _held_analyte_vocabulary(record) if unread and record is not None else ""
    if not haystack:
        return unread
    return [
        a for a in unread
        if a.rstrip("s") not in haystack and not any(len(w) > 3 and w.rstrip("s") in haystack for w in a.replace("_", " ").split())
    ]


def _with_overlay(conversation: list[BaseMessage], overlay: str) -> list[BaseMessage]:
    """Place the overlay immediately before the current turn's `HumanMessage`."""
    message = HumanMessage(content=overlay)
    for idx in range(len(conversation) - 1, -1, -1):
        if isinstance(conversation[idx], HumanMessage):
            return [*conversation[:idx], message, *conversation[idx:]]
    return [*conversation, message]


@dataclass(frozen=True)
class GraphConfig:
    """Typed configuration for compiling one free-text LangGraph turn."""

    model: str = MODEL_ID
    on_event: Callable[[dict[str, Any]], None] | None = None
    question_kind: str | None = None
    guard: Callable[[str, dict], dict | None] | None = None
    prose_stream: bool = False
    manifest_answers_question: bool = False
    risk_driver_question: bool = False
    wants_literature: bool = False
    lab_driver_question: bool = False
    follow_up_declared: bool = False
    risk_score_question: bool = False
    question: str = ""
    domains: frozenset[str] | None = None
    administrative: Mapping[str, str] | None = None
    intent: str | None = None
    allowed_tools: frozenset[str] | None = None


@dataclass(frozen=True)
class TurnSpec:
    """Packaged request inputs shared across `ask`, `_ask_command`, and free-text setup."""

    question: str
    model: str = MODEL_ID
    on_event: Callable[[dict[str, Any]], None] | None = None
    question_kind: str | None = None
    hadm_id: int | None = None
    topic: str | None = None
    turns: list[dict[str, str]] | None = None
    prose_stream: bool = False
    admission_context: str = ""
    run_tag: str | None = None
    intent: str | None = None
    context_task: Any = None
    encounter_type: str | None = None


@dataclass(frozen=True)
class _GraphRuntime:
    toolbox: MCPToolbox
    cfg: GraphConfig
    allowed: frozenset[str]
    chat_model: Any
    llm: Any
    llm_retrieving: Any


def _session_covers_question(state: AgentState, cfg: GraphConfig) -> bool:
    """Whether replayed session evidence already covers every domain this question asks about."""
    if not state.get("replayed_tool_calls") or not (cfg.question or "").strip():
        return False
    record = state.get("evidence_state")
    if record is None:
        return False
    if not _session_holds_evidence(
        state,
        wants_literature=cfg.wants_literature,
        risk_driver_question=cfg.risk_driver_question,
        risk_score_question=cfg.risk_score_question,
    ):
        return False
    domains = cfg.domains if cfg.domains is not None else routing.question_domains(cfg.question, intent=cfg.intent)
    if cfg.wants_literature or routing.DOMAIN_LITERATURE in domains:
        if _asks_for_additional_literature(cfg.question):
            return False
        if not (getattr(record, "literature", None) or state.get("thread_literature")):
            return False
    if cfg.risk_score_question or cfg.risk_driver_question or routing.DOMAIN_RISK in domains or routing.mentions_readmission(cfg.question):
        if getattr(record, "prediction", None) is None:
            return False
        if cfg.risk_driver_question and not cfg.lab_driver_question and not getattr(record, "checked_sections", None):
            return False
    if routing.DOMAIN_MEDICATIONS in domains:
        items = list((getattr(record, "items", {}) or {}).values())
        has_meds = any(str(getattr(i, "source_tool", "")) == "discharge_medications" for i in items)
        has_notes = any(str(getattr(i, "source_tool", "")) in routing.NOTE_SEARCH_TOOLS for i in items)
        if not (has_meds and has_notes):
            return False
    if routing.DOMAIN_LABS in domains or cfg.lab_driver_question:
        if not getattr(record, "checked_labs", None):
            return False
        if routing.asks_for_the_whole_panel(cfg.question) and not _fulfilled_by_replay(
            "get_lab_trends", state.get("replayed_tool_calls") or []
        ):
            return False
    if routing.DOMAIN_CHART in domains or routing.DOMAIN_CARE_PLAN in domains:
        if not getattr(record, "checked_sections", None):
            return False
    if not domains and not cfg.wants_literature and not cfg.risk_score_question and not cfg.risk_driver_question:
        if not cfg.follow_up_declared:
            return False
    return True


def _ready_for_direct_answer(state: AgentState, cfg: GraphConfig) -> bool:
    """Whether tools can be unbound so the model streams prose live."""
    if cfg.manifest_answers_question:
        return True
    calls = state.get("tool_calls") or []
    if (state.get("retrieval_demanded") and not calls) or _unqueried_analytes(state):
        return False
    if calls:
        if cfg.wants_literature:
            if any(c.get("name") in routing.LITERATURE_TOOLS and _call_succeeded(c) for c in calls):
                return True
            if _asks_for_additional_literature(cfg.question) or not _session_holds_evidence(state, wants_literature=True):
                return False
        return any(
            c.get("name") in routing.FREETEXT_TOOLS
            and _call_succeeded(c)
            and (c.get("name") != "rag_search_sections" or bool((c.get("response") or {}).get("passages")))
            for c in calls
        )
    return False


def _is_pre_tool_hop(state: AgentState, cfg: GraphConfig, remaining: frozenset[str]) -> bool:
    """Whether `_route_after_agent` requires a tool call before accepting a prose reply."""
    if not remaining:
        return False
    if state.get("retrieval_demanded") and not state.get("tool_calls"):
        return True
    if state.get("tool_calls") or cfg.manifest_answers_question:
        return False
    if cfg.wants_literature and _asks_for_additional_literature(cfg.question):
        return True
    return not _session_holds_evidence(
        state,
        wants_literature=cfg.wants_literature,
        risk_driver_question=cfg.risk_driver_question,
        risk_score_question=cfg.risk_score_question,
    )


def _bound_for(state: AgentState, rt: _GraphRuntime) -> Any:
    """The model, bound to what this turn may still call."""
    if _ready_for_direct_answer(state, rt.cfg):
        return rt.chat_model
    remaining = _still_bound(rt.allowed, state)
    if not remaining:
        return rt.chat_model
    force_tool = bool(state.get("retrieval_demanded")) and not state.get("tool_calls")
    if remaining == rt.allowed:
        return rt.llm_retrieving if force_tool else rt.llm
    tools = _tools(rt.toolbox, allowed=remaining)
    if not tools:
        return rt.chat_model
    return rt.chat_model.bind_tools(tools, tool_choice="any") if force_tool else rt.chat_model.bind_tools(tools)


def _is_malformed_tool_call(msg: Any) -> bool:
    return (
        model_gateway.finish_reason(msg) == "MALFORMED_FUNCTION_CALL"
        and not getattr(msg, "tool_calls", None)
        and not _has_tool_call(msg)
        and not text_of(getattr(msg, "content", "")).strip()
    )


async def _call_model(
    client: Any,
    msgs: list[BaseMessage],
    cfg: GraphConfig,
    *,
    immediate: bool,
    emit_deltas: bool = True,
) -> AIMessage:
    if cfg.prose_stream and cfg.on_event is not None:
        if not emit_deltas:
            try:
                sig = inspect.signature(_streamed_turn)
                accepts_emit_deltas = (
                    "emit_deltas" in sig.parameters
                    or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
                )
            except (TypeError, ValueError):
                accepts_emit_deltas = True
            if accepts_emit_deltas:
                return await _streamed_turn(
                    client, msgs, cfg.on_event, immediate=immediate, emit_deltas=False,
                )

            def _filtered_on_event(event: dict[str, Any]) -> None:
                if isinstance(event, dict) and event.get("stage") == stages.STAGE_ANSWER_DELTA:
                    return
                cfg.on_event(event)

            return await _streamed_turn(client, msgs, _filtered_on_event, immediate=immediate)
        return await _streamed_turn(client, msgs, cfg.on_event, immediate=immediate)
    failover = getattr(model_gateway, "ainvoke_with_failover", None)
    if callable(failover):
        return await failover(client, msgs)
    return await client.ainvoke(msgs)


def _route_after_agent(state: AgentState, cfg: GraphConfig, allowed: frozenset[str]) -> str:
    last = state["messages"][-1]
    if isinstance(last, AIMessage) and last.tool_calls:
        spent = max(len(state.get("tool_calls") or []), state.get("tool_attempts") or 0)
        return END if spent >= MAX_TOOL_CALLS_PER_TURN else "tools"
    if state["tool_calls"] or state["retrieval_demanded"] or not text_of(getattr(last, "content", "")).strip() or cfg.manifest_answers_question:
        return END
    if _session_holds_evidence(
        state, wants_literature=cfg.wants_literature,
        risk_driver_question=cfg.risk_driver_question, risk_score_question=cfg.risk_score_question,
    ):
        return END
    return "demand_retrieval" if _still_bound(allowed, state) else END


def _saw_current_turn_model_step(state: AgentState) -> bool:
    """Whether this turn has already run a model round or prefetched/demanded retrieval."""
    if state.get("tool_calls") or state.get("retrieval_demanded"):
        return True
    for message in reversed(state.get("messages") or []):
        if isinstance(message, AIMessage):
            return True
        if isinstance(message, HumanMessage) and message.content != prompts.RETRIEVAL_DEMAND:
            return False
    return False


async def _run_agent_step(state: AgentState, rt: _GraphRuntime) -> dict:
    spent = max(len(state.get("tool_calls") or []), state.get("tool_attempts") or 0)
    answering_llm = rt.chat_model if spent >= MAX_TOOL_CALLS_PER_TURN else _bound_for(state, rt)
    remaining = _still_bound(rt.allowed, state)
    pre_tool_hop = (
        spent < MAX_TOOL_CALLS_PER_TURN
        and not _ready_for_direct_answer(state, rt.cfg)
        and bool(_tools(rt.toolbox, allowed=remaining))
        and _is_pre_tool_hop(state, rt.cfg, remaining)
    )
    cites = cite_labels_from(state.get("evidence_state"), state.get("tool_calls"))
    if _saw_current_turn_model_step(state):
        stage_event = stages.reviewing_event(cite_labels=cites)
    elif any(isinstance(m, AIMessage) for m in state["messages"]):
        stage_event = stages.reviewing_event(
            cite_labels=cites,
            label="Planning Clinical Lookup" if pre_tool_hop else "Checking Session Evidence",
        )
    else:
        stage_event = stages.planning_event(rt.cfg.question_kind)
    stages.emit(rt.cfg.on_event, stage_event)
    force_tool = bool(state.get("retrieval_demanded")) and not state.get("tool_calls")
    can_stream_prose = (not force_tool) and not pre_tool_hop
    conversation = list(state["messages"])
    has_frozen_overlay = "turn_overlay" in state and state["turn_overlay"] is not None
    overlay = state["turn_overlay"] if has_frozen_overlay else _working_memory(state, rt.allowed)
    if overlay:
        conversation = _with_overlay(conversation, overlay)
    response = await _call_model(
        answering_llm, conversation, rt.cfg,
        immediate=can_stream_prose, emit_deltas=not pre_tool_hop,
    )
    if _is_malformed_tool_call(response) and answering_llm is not rt.chat_model:
        logger.warning("agent_node hit MALFORMED_FUNCTION_CALL; retrying once with valid-JSON tool guidance")
        response = await _call_model(
            answering_llm, [*conversation, HumanMessage(content=prompts.MALFORMED_TOOL_CALL_RETRY)],
            rt.cfg, immediate=can_stream_prose, emit_deltas=not pre_tool_hop,
        )
    if _is_malformed_tool_call(response):
        logger.warning("agent_node falling back to unbound model after MALFORMED_FUNCTION_CALL")
        response = await _call_model(
            rt.chat_model, [*conversation, HumanMessage(content=prompts.UNBOUND_FALLBACK_RETRY)],
            rt.cfg, immediate=True, emit_deltas=True,
        )
    if spent >= MAX_TOOL_CALLS_PER_TURN:
        response = _budget_exhausted_turn(response)
    result: dict[str, Any] = {"messages": [response], "tool_calls": [], "tool_attempts": 0}
    if not has_frozen_overlay:
        result["turn_overlay"] = overlay
    return result


async def _run_tool_step(state: AgentState, rt: _GraphRuntime) -> dict:
    last = state["messages"][-1]
    calls = last.tool_calls if isinstance(last, AIMessage) else []
    messages, recorded = await _execute_tool_calls(
        rt.toolbox, calls, rt.cfg.on_event, guard=rt.cfg.guard,
        project=lambda name, payload: presented_for_model(name, payload, rt.cfg.administrative),
        already_called=list(state.get("tool_calls") or []),
        used_up=rt.allowed - _still_bound(rt.allowed, state),
        cite_offset=citations.citation_bound(
            state.get("tool_calls") or [], state.get("replayed_tool_calls") or [],
            evidence_state=state.get("evidence_state"),
        ),
        evidence_state=state.get("evidence_state"), hadm_id=state.get("hadm_id"),
        attempted=state.get("tool_attempts") or 0,
    )
    return {"messages": messages, "tool_calls": recorded, "tool_attempts": len(calls), "evidence_state": state.get("evidence_state")}


def build_graph(toolbox: MCPToolbox, config: GraphConfig | None = None):
    """Compile the graph. `config.on_event` receives progress stages; None disables them."""
    cfg = config or GraphConfig()
    allowed = cfg.allowed_tools if cfg.allowed_tools is not None else _freetext_allowed(
        cfg.risk_driver_question, cfg.wants_literature, cfg.lab_driver_question,
        cfg.follow_up_declared, cfg.risk_score_question,
        question=cfg.question, domains=cfg.domains, intent=cfg.intent,
    )
    freetext_tools = _tools(toolbox, allowed=allowed)
    chat_model = model_gateway.build_llm(cfg.model, call_profile=model_gateway.CALL_PROFILE_LOW)
    llm = chat_model.bind_tools(freetext_tools)
    llm_retrieving = chat_model.bind_tools(freetext_tools, tool_choice="any")
    rt = _GraphRuntime(toolbox, cfg, allowed, chat_model, llm, llm_retrieving)

    async def agent_node(state: AgentState) -> dict:
        return await _run_agent_step(state, rt)

    async def tool_node(state: AgentState) -> dict:
        return await _run_tool_step(state, rt)

    async def demand_retrieval_node(_state: AgentState) -> dict:
        return {"messages": [HumanMessage(content=prompts.RETRIEVAL_DEMAND)], "retrieval_demanded": True}

    async def route_after_agent(state: AgentState) -> str:
        return _route_after_agent(state, cfg, allowed)

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tool_node)
    graph.add_node("demand_retrieval", demand_retrieval_node)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", route_after_agent, {"tools": "tools", "demand_retrieval": "demand_retrieval", END: END})
    graph.add_edge("tools", "agent")
    graph.add_edge("demand_retrieval", "agent")
    return graph.compile()


def _call_profile_for(question_kind: str | None, model: str | None = None) -> str:
    """Which call profile a turn's model work runs on, from its route and model."""
    return model_gateway.formatting_profile(question_kind, model=model) if routing.is_command(question_kind) else model_gateway.CALL_PROFILE_LOW


def _trace_metadata(
    hadm_id: int | None, question_kind: str | None, run_tag: str | None = None,
    turns: list[dict[str, str]] | None = None, intent: str | None = None,
    *, allowed_tools: frozenset[str] | None = None, predicates: dict[str, bool] | None = None,
    call_profile: str | None = None, model: str | None = None,
) -> dict:
    """What a Langfuse trace needs in order to be found again by patient or by run."""
    run_tag = run_tag or observability.current_run_tag()
    turn_index = 1 + len(turns or [])
    tags, meta = [f"turn:{turn_index}"], {"turn": turn_index}
    for key, prefix, val in (("hadm_id", "hadm", hadm_id), ("command", "command", question_kind), ("code_revision", "rev", observability.CODE_REVISION), ("intent", "intent", intent), ("run_tag", "run", run_tag)):
        if val is not None and val != "":
            tags.append(f"{prefix}:{val}")
            meta[key] = str(val)
    if run_tag and hadm_id is not None:
        meta["langfuse_session_id"] = f"{run_tag}:hadm_{hadm_id}"
    resolved_model, default_profile = model_gateway.command_model_and_profile(question_kind, model or MODEL_ID) if routing.is_command(question_kind) else (model or MODEL_ID, model_gateway.CALL_PROFILE_LOW)
    profile_name = call_profile or default_profile
    meta.update({"model": resolved_model, "llm_profile": profile_name, "thinking_level": model_gateway.resolved_thinking_level(profile_name), "allowed_tools": sorted(allowed_tools or ())})
    if predicates is None and routing.is_command(question_kind):
        predicates = {"wants_literature": turn_is_about_literature("", question_kind)}
    for name, value in (predicates or {}).items():
        meta[name] = bool(value)
    meta["langfuse_tags"] = tags
    return meta


def turn_scope(
    question_kind: str | None, hadm_id: int | None = None, turns: list[dict[str, str]] | None = None,
    run_tag: str | None = None, intent: str | None = None, *, model: str | None = None,
) -> tuple[str, dict]:
    """The trace's name and metadata for one turn — one definition, both routes."""
    metadata = _trace_metadata(hadm_id, question_kind, run_tag, turns, intent, model=model)
    return (f"command.{question_kind}" if routing.is_command(question_kind) else f"free_text.turn{metadata.get('turn', 1)}"), metadata


async def _correct_invalid_decline(
    state: dict, *, model: str, allowed: frozenset[str],
    on_event: Callable[[dict[str, Any]], None] | None = None, callbacks: list[Any] | None = None,
) -> str | None:
    """Ask once more when a decline contradicts evidence the session already holds."""
    conversation = list(state.get("messages") or [])
    overlay = _working_memory(state, allowed)
    if overlay:
        conversation = _with_overlay(conversation, overlay)
    conversation.append(HumanMessage(content=prompts.INVALID_DECLINE_CORRECTION))
    stages.emit(on_event, stages.reviewing_event())
    llm = model_gateway.build_llm(model, call_profile=model_gateway.CALL_PROFILE_LOW)
    response = await (llm.ainvoke(conversation, config={"callbacks": callbacks}) if callbacks else llm.ainvoke(conversation))
    answer = read_evidence_reply(text_of(getattr(response, "content", "")).strip())
    if answer.declined or not answer.text:
        return None
    state["messages"] = [*(state.get("messages") or [])[:-1], response]
    return answer.text


def _foreign_admission_turn(question: str, hadm_id: int, trace_id: str = "") -> dict:
    """A question about another admission, answered without asking the model anything."""
    return {
        "messages": [SystemMessage(content=SYSTEM_PROMPT), HumanMessage(content=question)],
        "tool_calls": [], "replayed_tool_calls": [], "command": None, "hadm_id": hadm_id,
        "evidence_state": session_evidence.SessionEvidenceState(hadm_id=hadm_id), "replay_positions": 0,
        "question": question, "allowed_tools": frozenset(), "wants_literature": False, "retrieval_demanded": False,
        "deterministic_answer": answer_text.foreign_admission_refusal(), "zero_llm": True, "langfuse_trace_id": trace_id,
    }


def _effective_encounter_type(encounter_type: str | None, admission_context: str) -> str | None:
    """Resolve explicit encounter classification, inferring outpatient from rendered manifest if needed."""
    return encounter_type if encounter_type is not None else (encounter.OUTPATIENT if (admission_context and OUTPATIENT_LINE in admission_context) else None)


@contextlib.contextmanager
def _turn_span_with_id(name: str, metadata: dict):
    """Open `name` span (or reuse active turn span) and yield `(span, trace_id)`."""
    turn_root = observability.current_turn_span()
    if turn_root is not None and metadata and callable(getattr(turn_root, "update", None)):
        clean_meta = {k: v for k, v in metadata.items() if not k.startswith("langfuse_")}
        if clean_meta:
            try:
                turn_root.update(metadata=clean_meta)
            except Exception:  # noqa: BLE001 — tracing never fails a turn
                logger.debug("could not update active turn_root metadata", exc_info=True)
    cm = observability.observation(name, trace_metadata=metadata) if turn_root is None else contextlib.nullcontext(turn_root)
    with cm as span:
        yield span, (observability.span_trace_id(span) or observability.span_trace_id(turn_root) or observability.current_trace_id())


def _build_freetext_run_config(graph_cfg: GraphConfig, spec: TurnSpec, allowed: frozenset[str]) -> tuple[dict, dict]:
    """Construct LangGraph `config` and trace metadata for one free-text turn."""
    trace_meta = _trace_metadata(
        spec.hadm_id, spec.question_kind, spec.run_tag, spec.turns, spec.intent, allowed_tools=allowed,
        predicates={"risk_driver": graph_cfg.risk_driver_question, "wants_literature": graph_cfg.wants_literature, "lab_driver": graph_cfg.lab_driver_question, "follow_up_declared": graph_cfg.follow_up_declared, "risk_score": graph_cfg.risk_score_question},
        call_profile=model_gateway.CALL_PROFILE_LOW, model=graph_cfg.model,
    )
    run_config: dict[str, Any] = {"recursion_limit": RECURSION_LIMIT}
    if trace_meta:
        run_config["metadata"] = trace_meta
    if (tracing := observability.handler()) is not None:
        run_config["callbacks"] = [tracing]
    return trace_meta, run_config


async def _resolve_freetext_reply(
    state: dict, graph_cfg: GraphConfig, allowed: frozenset[str], callbacks: list[Any] | None,
) -> None:
    """Apply evidence-reply contract, invalid-decline recovery, and postprocess settlement."""
    raw_text = final_text(state)
    reply = read_evidence_reply(raw_text)
    fallback = answer_text.no_evidence_answer(graph_cfg.question, state.get("tool_calls") or [], declined=reply.declined, evidence_state=state.get("evidence_state"))
    if fallback is not None:
        if reply.text != raw_text:
            answer_text.apply_model_reply(state, reply.text)
        state["deterministic_answer"] = fallback
    elif reply.declined:
        record = state.get("evidence_state")
        corrected = await _correct_invalid_decline(state, model=graph_cfg.model, allowed=allowed, on_event=graph_cfg.on_event, callbacks=callbacks) if (raw_text and record is not None and _record_has_content(record)) else None
        if corrected is not None:
            answer_text.apply_model_reply(state, corrected)
        else:
            logger.warning("model declined with no absence to report; calls: %s", ",".join(c.get("name") or "?" for c in state.get("tool_calls") or []) or "none")
            answer_text.reject_model_reply(state)
    elif reply.text != raw_text:
        answer_text.apply_model_reply(state, reply.text)
    _settle(state, prose=final_text(state))


def _stamp_turn_outcome(
    state: dict, root_span: Any, meta: dict, trace_id: str,
    *, encounter_type: str | None, served: str | None, thinking: str | None, zero_llm: bool = False,
) -> None:
    state["served_model"], state["thinking_level"] = served, thinking
    if "encounter_type" not in state and encounter_type is not None:
        state["encounter_type"] = encounter_type
    if "is_outpatient" not in state:
        state["is_outpatient"] = encounter.is_outpatient(state.get("encounter_type", encounter_type))
    observability.stamp_trace_tags(root_span, [*meta.get("langfuse_tags", []), f"tools:{len(state.get('tool_calls') or [])}"])
    observability.stamp_span_model_metadata(root_span, model=served, thinking_level=thinking, zero_llm=zero_llm)
    state["langfuse_trace_id"] = trace_id


async def _ask_command(toolbox: MCPToolbox, spec: TurnSpec) -> dict:
    """Execute one slash-command turn inside a root trace span and settle its state."""
    tracing = observability.handler()
    command_name, command_meta = turn_scope(spec.question_kind, spec.hadm_id, spec.turns, spec.run_tag, spec.intent, model=spec.model)
    with _turn_span_with_id(command_name, command_meta) as (root_span, trace_id):
        replay_state: dict = {}
        replay_kwargs: dict[str, Any] = {
            "hadm_id": spec.hadm_id,
            "record_sink": replay_state,
            "administrative": administrative_values(spec.admission_context),
        }
        try:
            replay_params = inspect.signature(replay_messages).parameters
            if "hydrate_missing" in replay_params or any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in replay_params.values()
            ):
                replay_kwargs["hydrate_missing"] = spec.question_kind != "literature"
        except (TypeError, ValueError):
            pass
        _, replayed_calls, _ = await replay_messages(toolbox, spec.turns, **replay_kwargs)
        command_state = await run_command(
            toolbox, routing.command_for(spec.question_kind), spec.hadm_id,
            topic=spec.topic, question=spec.question, model=spec.model, on_event=spec.on_event,
            callbacks=[tracing] if tracing is not None else None, prose_stream=spec.prose_stream,
            trace_metadata=command_meta, admission_context=spec.admission_context,
            context_task=spec.context_task, encounter_type=spec.encounter_type,
            replayed_calls=replayed_calls, evidence_state=replay_state.get("record"),
        )
        command_state["wants_literature"] = turn_is_about_literature(spec.question, spec.question_kind)
        zero_llm = bool(command_state.get("zero_llm"))
        if zero_llm:
            served, thinking = None, None
            command_meta.update({"model": None, "thinking_level": None, "llm_profile": None})
        else:
            served = command_state.get("served_model") or model_gateway.served_model(final_message(command_state)) or str(command_meta.get("model") or spec.model)
            thinking = command_state.get("thinking_level") or command_meta.get("thinking_level")
            command_meta["model"], command_meta["thinking_level"] = served, thinking
        if "encounter_type" not in command_state and spec.encounter_type is not None:
            command_state["encounter_type"] = spec.encounter_type
        if "is_outpatient" not in command_state:
            command_state["is_outpatient"] = encounter.is_outpatient(command_state.get("encounter_type", spec.encounter_type))
        _settle(command_state, prose=final_text(command_state))
        _stamp_turn_outcome(command_state, root_span, command_meta, trace_id, encounter_type=spec.encounter_type, served=served, thinking=thinking, zero_llm=zero_llm)
    return command_state


def _ask_foreign_admission(spec: TurnSpec) -> dict:
    """Refuse a turn asking about an admission other than `spec.hadm_id`."""
    refusal_name, refusal_meta = turn_scope(spec.question_kind, spec.hadm_id, spec.turns, spec.run_tag, spec.intent, model=spec.model)
    with _turn_span_with_id(refusal_name, refusal_meta) as (refusal_span, trace_id):
        observability.stamp_trace_tags(refusal_span, [*refusal_meta.get("langfuse_tags", []), "tools:0", "foreign_admission_refused"])
        return _foreign_admission_turn(spec.question, spec.hadm_id, trace_id=trace_id)


async def ask(
    toolbox: MCPToolbox, question: str, model: str = MODEL_ID,
    on_event: Callable[[dict[str, Any]], None] | None = None,
    question_kind: str | None = None, hadm_id: int | None = None,
    topic: str | None = None, turns: list[dict[str, str]] | None = None,
    prose_stream: bool = False, admission_context: str = "",
    run_tag: str | None = None, intent: str | None = None,
    context_task: Any = None, encounter_type: str | None = None,
) -> dict:
    """Run one question to completion. Returns the final state."""
    effective_enc = _effective_encounter_type(encounter_type, admission_context)
    spec = TurnSpec(
        question=question, model=model, on_event=on_event, question_kind=question_kind,
        hadm_id=hadm_id, topic=topic, turns=turns, prose_stream=prose_stream,
        admission_context=admission_context, run_tag=run_tag, intent=intent,
        context_task=context_task, encounter_type=effective_enc,
    )
    if routing.is_command(question_kind):
        return await _ask_command(toolbox, spec)
    if routing.requests_foreign_admission(question, hadm_id):
        return _ask_foreign_admission(spec)

    administrative = administrative_values(admission_context)
    replay_state: dict = {}
    replayed, replayed_calls, thread_literature = await replay_messages(toolbox, turns, hadm_id=hadm_id, record_sink=replay_state, administrative=administrative)
    session = replay_state.get("record")
    replayed_positions = session.position_count() if session is not None else citations.citation_bound([], replayed_calls)
    wants_lit = turn_is_about_literature(question, question_kind)
    risk_driver, risk_score = routing.wants_risk_driver(question, intent), routing.asks_for_risk_score(question)
    lab_driver, follow_up = routing.asks_about_a_lab_analyte(question), intent == "follow_up"
    domains = routing.question_domains(question, intent=intent)
    allowed = _freetext_allowed(risk_driver, wants_lit, lab_driver, follow_up, risk_score, question=question, intent=intent, domains=domains)
    graph_cfg = GraphConfig(
        model=model, on_event=on_event, question_kind=question_kind,
        guard=lambda tool_name, args: _outbound_patient_identifier(tool_name, args, hadm_id),
        prose_stream=prose_stream, manifest_answers_question=bool(admission_context) and routing.asks_for_administrative_detail(question),
        risk_driver_question=risk_driver, wants_literature=wants_lit, lab_driver_question=lab_driver,
        follow_up_declared=follow_up, risk_score_question=risk_score, question=question,
        domains=domains, administrative=administrative, intent=intent, allowed_tools=allowed,
    )
    graph = build_graph(toolbox, graph_cfg)
    trace_meta, config = _build_freetext_run_config(graph_cfg, spec, allowed)
    with _turn_span_with_id(f"free_text.turn{trace_meta.get('turn', 1)}", trace_meta) as (root_span, trace_id):
        prefetched = await _prefetch_labs(toolbox, session, question=question, hadm_id=hadm_id, on_event=on_event, cite_offset=replayed_positions, replayed=replayed_calls, include_named_analytes=risk_driver and lab_driver)
        system_prompt = prompts.compose_system_prompt(
            allowed_tools=allowed, wants_literature=wants_lit,
            has_literature=bool((session.literature if session is not None else None) or thread_literature),
            risk_driver_question=risk_driver, risk_score_question=risk_score, lab_driver_question=lab_driver,
            has_prediction=(session is not None and session.prediction is not None),
            has_labs=(session is not None and any(i.source_tool == "get_lab_trends" for i in session.items.values())),
            domains=domains,
        )
        graph_payload = {
            "messages": [SystemMessage(content=system_prompt), *replayed, HumanMessage(content=routing.strip_admission_suffix(question, hadm_id))],
            "tool_calls": list(prefetched), "tool_attempts": 0, "replayed_tool_calls": replayed_calls,
            "thread_literature": thread_literature, "retrieval_demanded": False, "wants_literature": wants_lit,
            "hadm_id": hadm_id, "admission_context": admission_context, "encounter_type": effective_enc,
            "is_outpatient": encounter.is_outpatient(effective_enc), "evidence_state": session,
            "replay_positions": replayed_positions, "question": question, "allowed_tools": allowed,
            "follow_up_declared": follow_up, "risk_driver_question": risk_driver,
        }
        initial_overlay = _working_memory(graph_payload, allowed)
        graph_payload["turn_overlay"] = initial_overlay
        state = await graph.ainvoke(graph_payload, config=config)
        served = model_gateway.served_model(final_message(state)) or model
        _stamp_turn_outcome(state, root_span, trace_meta, trace_id, encounter_type=effective_enc, served=served, thinking=trace_meta.get("thinking_level"))
        state["manifest_answered"] = graph_cfg.manifest_answers_question

    await _resolve_freetext_reply(state, graph_cfg, allowed, config.get("callbacks"))
    tracing_callbacks = config.get("callbacks") or []
    state["langfuse_trace_id"] = state.get("langfuse_trace_id") or observability.trace_id(tracing_callbacks[0] if tracing_callbacks else None)
    return state


async def replay_messages(
    toolbox: MCPToolbox, turns: list[dict[str, Any]] | None, hadm_id: int | None = None,
    *, record_sink: dict | None = None, administrative: Mapping[str, str] | None = None,
    hydrate_missing: bool = True,
) -> tuple[list[BaseMessage], list[RecordedToolCall], list[dict]]:
    """The earlier conversation, as the messages the model would have seen."""
    messages, calls, thread_articles, seen_pmids = [], [], [], set()
    record = session_evidence.SessionEvidenceState(hadm_id=hadm_id) if hadm_id is not None else None
    pending = [((ti, ci), c) for ti, t in enumerate(turns or []) for ci, c in enumerate(t.get("tool_calls") or []) if isinstance(c, dict) and c.get("payload") is None]
    resolved: dict[tuple[int, int], Any] = {}
    if pending and hydrate_missing:
        for (ti, _ci), call in pending:
            logger.info("re-resolving %r for replayed turn %d from deterministic corpus", call.get("name"), ti)
        payloads = await asyncio.gather(*(cached_read(toolbox, str(c.get("name") or ""), dict(c.get("args") or {}), hadm_id=hadm_id) for _k, c in pending))
        resolved = dict(zip((k for k, _c in pending), payloads))
    offset = 0
    for turn_index, turn in enumerate(turns or []):
        turn_offset = record.position_count() if record is not None else offset
        messages.append(HumanMessage(content=routing.strip_admission_suffix(turn["question"], hadm_id)))
        turn_markers: dict[str, str] = {}
        for call_index, call in enumerate(turn.get("tool_calls") or []):
            if not isinstance(call, dict):
                continue
            name, call_args = str(call.get("name") or ""), dict(call.get("args") or {})
            payload = resolved.get((turn_index, call_index), call.get("payload"))
            if name in routing.LITERATURE_TOOLS:
                for number, pmid in citations.literature_marker_rewrites([{"name": name, "response": payload}]).items():
                    turn_markers.setdefault(number, pmid)
                cited = citations.cited_articles(payload, turn.get("answer") or "")
                if not cited:
                    continue
                payload = {**payload, "articles": list(cited), "returned": len(cited)}
                call_args.pop("scope", None)
                for article in cited:
                    pmid = str(article.get("pmid") or "")
                    if pmid and pmid not in seen_pmids:
                        seen_pmids.add(pmid)
                        thread_articles.append(article)
            if record is not None:
                record.ingest_tool_output(name, call_args, record_text(presented_for_model(name, payload, administrative)))
            else:
                offset += passage_total(payload)
            calls.append({"name": name, "args": call_args, "response": payload if isinstance(payload, dict) else {"result": payload}})
        replayed_answer = citations.rewrite_literature_markers(turn.get("answer") or "", turn_markers)
        messages.append(AIMessage(content=citations.restore_global_markers(replayed_answer, turn.get("citation_map"), turn_offset)))
    if record_sink is not None:
        record_sink["record"] = record
    return messages, calls, thread_articles


def _settle(state: dict, *, prose: str | None) -> None:
    """Apply settlement to this state — the engine's half of the boundary."""
    labs, prediction = session_evidence.resolve_settlement_inputs(state)
    settled = answer_text.settle_answer(
        prose=prose, deterministic=state.get("deterministic_answer"),
        tool_calls=state.get("tool_calls") or [], replayed_tool_calls=state.get("replayed_tool_calls") or [],
        wants_literature=bool(state.get("wants_literature")), comparators=state.get("comparators") or [],
        fallback_literature=state.get("fallback_literature") or [], thread_literature=state.get("thread_literature") or [],
        evidence_state=state.get("evidence_state"), command=state.get("command"),
        question=str(state.get("question") or ""), has_discharge_section=state.get("has_discharge_section"),
        driver_question=bool(state.get("risk_driver_question") or state.get("driver_question")),
        labs=labs, prediction=prediction, pmid_numbers=state.get("pmid_numbers"),
    )
    message = final_message(state)
    if message is not None and settled.prose is not None:
        message.content = settled.prose
    if settled.deterministic is not None:
        state["deterministic_answer"] = settled.deterministic
    if settled.display:
        state["citation_display_map"] = dict(settled.display)
    if settled.pmid_numbers:
        state["pmid_numbers"] = dict(settled.pmid_numbers)
    if settled.flags:
        state["guardrail_flags"] = [*(state.get("guardrail_flags") or []), *settled.flags]
    state["citations_settled"] = True


def final_message(state: dict) -> AIMessage | None:
    """The last message, when it is the model's — the turn the answer comes from."""
    messages = state.get("messages") or []
    return messages[-1] if messages and isinstance(messages[-1], AIMessage) else None


def final_text(state: dict) -> str:
    """Text of the FINAL assistant message — never an earlier one."""
    message = final_message(state)
    return text_of(message.content).strip() if message is not None else ""


def command_trace_output(state: dict) -> str:
    """What the trace table shows as a command turn's output."""
    if (answer := str(state.get("deterministic_answer") or "").strip()):
        return answer
    if (prose := final_text(state)):
        return prose
    payload = state.get("command_payload")
    return json.dumps(payload, default=str)[:4000] if isinstance(payload, dict) and payload else ""
