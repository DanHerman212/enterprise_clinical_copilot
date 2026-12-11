"""LangChain-native agent: START -> agent -> tools -> agent -> END."""

import asyncio
import contextlib
import functools
import json
import logging
import operator
import re
from dataclasses import dataclass
from typing import Annotated, Any, Callable, Mapping, Sequence, TypedDict, cast

from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
)
from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph

from services.agent.engine import model as model_gateway
from services.agent.engine import prompts
from services.agent.engine.deterministic import (
    _context_block,
    run_command,
)
from services.agent.engine.mcp_client import (  # noqa: F401 — re-exported
    _DELIMITER_RE,
    MAX_PASSAGE_CHARS,
    MAX_TOOL_CALLS_PER_TURN,
    ONCE_PER_TURN,
    MCPToolbox,
    RecordedToolCall,
    _call_key,
    _clean_schema,
    _escape_delimiter,
    _execute_tool_calls,
    _is_number,
    _MCPTool,
    _passage_total,
    _presented_call,
    _presented_factor,
    _presented_for_model,
    _record_text,
    _render_passage,
    _render_tool_result,
    _tools,
    validate_recorded_tool_call,
)
from services.agent.engine.model import (
    MODEL_TIMEOUT_SECONDS,  # noqa: F401 — read by test_model_bounds
    text_of,
)
from services.agent.engine.model import (
    build_llm as _build_llm,  # noqa: F401 — re-exported for tests
)
from services.agent.engine.model import (
    has_tool_call as _has_tool_call,
)
from services.agent.engine.model import (
    streamed_turn as _streamed_turn,  #    `model_runtime.streamed_turn`.
)
from services.agent.engine.prompts import SYSTEM_PROMPT
from services.agent.postprocess import answer as answer_text
from services.agent.postprocess import citations
from services.agent.postprocess import evidence_state as session_evidence
from services.agent.routing import routing
from services.agent.routing.admission_context import administrative_values, cached_read
from services.agent.telemetry import observability, stages
from services.agent.telemetry.observability import MODEL_ID
from services.agent.telemetry.stages import emit as _emit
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
    evidence_state: Any
    is_outpatient: bool | None


RECURSION_LIMIT = 25

ONCE_PER_TRANSCRIPT: frozenset[str] = routing.ONCE_PER_TRANSCRIPT_TOOLS

FULL_FETCH_UNFILTERED: frozenset[str] = routing.FULL_FETCH_UNFILTERED_TOOLS

CACHE_STABLE_TOOL_ALLOWLIST: frozenset[str] = frozenset(
    routing.FREETEXT_TOOLS | routing.LITERATURE_TOOLS | {"predict_readmission"}
)

BUDGET_EXHAUSTED_ANSWER = (
    "I've reached the limit on how much I can look up in one turn, and I don't "
    "have enough to answer this reliably. Ask a narrower question — about one "
    "part of the record, or one thing at a time — and I'll answer from that."
)


EVIDENCE_FLAG_KEY = "evidence_found"

EVIDENCE_TEXT_KEYS = ("narrative_text", "answer", "text")

_FENCED_REPLY_RE = re.compile(
    r"\A```[A-Za-z0-9_-]*[ \t]*\r?\n(?P<body>.*?)\r?\n?```\Z", re.DOTALL)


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
    for key in EVIDENCE_TEXT_KEYS:
        value = parsed.get(key)
        if isinstance(value, str) and value.strip():
            return EvidenceReply(declined=False, text=value.strip())
    return EvidenceReply(declined=True, text="")


def _outbound_patient_identifier(
    name: str, args: dict, hadm_id: int | None
) -> dict | None:
    """Refuse a call that reaches for an admission this turn is not about."""
    requested = args.get("hadm_id")
    if requested is not None and str(requested) != str(hadm_id):
        about = f"admission {hadm_id}" if hadm_id is not None else "no admission"
        return {
            "error": "patient_scope_refused",
            "message": (
                f"The call was not run: it asked for admission {requested}, and this "
                f"turn is about {about}. A turn answers for one patient only, and "
                "that admission is fixed by the request. Use "
                f"{hadm_id if hadm_id is not None else 'no admission'} — or say "
                "plainly that the question is about a different patient and cannot "
                "be answered here."
            ),
        }
    if name != "search_literature":
        if hadm_id is None:
            return {
                "error": "patient_scope_refused",
                "message": (
                    "The call was not run: this turn is about no admission, and "
                    f"{name} reads one admission's record. Ask a question that names "
                    "the patient's stay, or use a command instead."
                ),
            }
        return None
    if hadm_id is None:
        return None
    if str(hadm_id) not in str(args.get("query") or ""):
        return None
    return {
        "error": "patient_identifier_refused",
        "message": (
            "The search was not run: the search terms contained this admission's "
            "identifier. A literature search takes de-identified clinical terms "
            "only — no admission id, no patient details. Rewrite the terms "
            "without them."
        ),
    }


def turn_is_about_literature(question: str, question_kind: str | None) -> bool:
    """Whether this turn is about published records: asked once, stamped, then read."""
    return routing.asks_for_literature(question) or question_kind == "literature"


def _freetext_allowed(risk_driver_question: bool,
                      wants_literature: bool,
                      lab_driver_question: bool = False,
                      declared_follow_up: bool = False,
                      risk_score_question: bool = False,
                      *,
                      question: str = "",
                      intent: str | None = None,
                      domains: frozenset[str] | None = None) -> frozenset[str]:
    """The tools the reasoning loop may call on this turn."""
    allowed = set(routing.FREETEXT_TOOLS)
    if wants_literature and not declared_follow_up:
        allowed = set(routing.LITERATURE_QUESTION_TOOLS)
    elif wants_literature:
        allowed.add("search_literature")
    if (risk_driver_question or risk_score_question) and not declared_follow_up:
        allowed.add("predict_readmission")
    if risk_driver_question and not lab_driver_question:
        if not _open_driver_question(intent, question):
            allowed.discard("get_lab_trends")
    if routing.asks_for_the_whole_panel(question):
        allowed.add("get_lab_trends")
    if domains is None:
        domains = (routing.question_domains(question, intent=intent)
                   if question else frozenset())
    return routing.narrow_to_domains(frozenset(allowed), domains)


def _open_driver_question(intent: str | None, question: str) -> bool:
    """Whether this driver turn asks what drives the risk without naming one factor."""
    if intent == "risk_driver":
        return False          # a clicked bar names the factor it was drawn for
    if not (question or "").strip():
        return False          # nothing to classify, so nothing is relaxed
    return not routing.names_one_driver(question)


def _spent(state: AgentState) -> int:
    """How much of the tool budget this turn has used."""
    return max(len(state.get("tool_calls") or []), state.get("tool_attempts") or 0)


def _budget_exhausted_turn(response: AIMessage) -> AIMessage:
    """The turn's answer, with a lookup request that cannot be honoured removed."""
    text = text_of(response.content).strip()
    return AIMessage(
        content=text or BUDGET_EXHAUSTED_ANSWER,
        response_metadata=dict(response.response_metadata or {}),
        usage_metadata=response.usage_metadata,
        id=response.id,
    )


def _fulfilled_by_replay(name: str, replayed: Sequence[Mapping[str, Any]]) -> bool:
    """Whether the replayed turns already hold what a call to `name` would return."""
    made = [call for call in replayed if str(call.get("name")) == name]
    if not made:
        return False
    if name not in FULL_FETCH_UNFILTERED:
        return True
    return any(not (call.get("args") or {}).get("analyte") for call in made)


def _record_holds(record: Any, *source_tools: str) -> bool:
    """Whether the session record already holds a passage one of these tools returned."""
    wanted = set(source_tools)
    return any(
        str(getattr(item, "source_tool", "")) in wanted
        for item in (getattr(record, "items", {}) or {}).values()
    )


def _redundant_on_declared_turn(name: str, state: AgentState | Mapping[str, Any]) -> bool:
    """Whether the record already answers what a call to `name` would go and fetch."""
    record = state.get("evidence_state")
    if record is None:
        return False
    if name == "discharge_medications":
        return _record_holds(record, "discharge_medications")
    if name == "get_lab_trends":
        return _lab_analyte_already_read(state, record)
    if name == "predict_readmission":
        return getattr(record, "prediction", None) is not None
    if name == "search_literature":
        return False
    if name in routing.NOTE_SEARCH_TOOLS:
        return _record_holds(record, *routing.NOTE_SEARCH_TOOLS)
    return False


def _lab_analyte_already_read(state: AgentState | Mapping[str, Any], record: Any) -> bool:
    """Whether the record already holds the analyte THIS question asks about."""
    named = analytes_canonical(str(state.get("question") or ""))
    held = {str(analyte).strip().lower()
            for analyte in (getattr(record, "checked_labs", {}) or {})}
    if named:
        return all(analyte in held for analyte in named)
    return _record_holds(record, "get_lab_trends") or bool(held)


async def _prefetch_full_panel(
    toolbox: Any, session: Any, *, question: str, hadm_id: int | None,
    on_event: Any, cite_offset: int, replayed: Sequence[Mapping[str, Any]],
) -> list[RecordedToolCall]:
    """Read the WHOLE panel when the question asks for blood counts as a set."""
    if session is None or hadm_id is None:
        return []
    if not routing.asks_for_the_whole_panel(question):
        return []
    for call in replayed or []:
        if str(call.get("name") or "") != "get_lab_trends":
            continue
        if not _arguments_of(call).get("analyte"):
            return []
    _messages, recorded = await _execute_tool_calls(
        toolbox,
        [{"name": "get_lab_trends", "args": {}, "id": ""}],
        on_event=on_event,
        guard=lambda name, args: _outbound_patient_identifier(name, args, hadm_id),
        cite_offset=cite_offset,
        evidence_state=session,
        hadm_id=hadm_id,
    )
    return recorded


def _arguments_of(call: Mapping[str, Any]) -> dict[str, Any]:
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


async def _prefetch_lab_series(
    toolbox: Any, session: Any, *, question: str, hadm_id: int | None,
    on_event: Any, cite_offset: int,
) -> list[RecordedToolCall]:
    """Read the analyte a driver question names, before the model runs."""
    if session is None or hadm_id is None:
        return []
    held = {str(analyte).strip().lower()
            for analyte in (getattr(session, "checked_labs", {}) or {})}
    wanted = [analyte for analyte in analytes_canonical(question)
              if analyte not in held]
    if not wanted:
        return []
    _messages, recorded = await _execute_tool_calls(
        toolbox,
        [{"name": "get_lab_trends", "args": {"analyte": analyte}, "id": ""}
         for analyte in wanted],
        on_event=on_event,
        guard=lambda name, args: _outbound_patient_identifier(name, args, hadm_id),
        cite_offset=cite_offset,
        evidence_state=session,
        hadm_id=hadm_id,
    )
    return recorded


def _still_bound(allowed: frozenset[str], state: AgentState | Mapping[str, Any]) -> frozenset[str]:
    """The tools still worth binding, given what this turn and its replay have run."""
    spent = {
        str(call.get("name"))
        for call in state.get("tool_calls") or []
        if routing.spends_turn_allowance(
            str(call.get("name")), call.get("args") or {})
    }
    replayed = [
        call for call in state.get("replayed_tool_calls") or [] if isinstance(call, dict)
    ]
    declared = bool(state.get("follow_up_declared") or state.get("risk_driver_question"))
    return frozenset(
        name for name in allowed
        if not (name in ONCE_PER_TURN and name in spent)
        and not (name in ONCE_PER_TRANSCRIPT and _fulfilled_by_replay(name, replayed))
        and not (declared and _redundant_on_declared_turn(name, state))
    )


def _transcript_carries_attribution(state: AgentState) -> bool:
    """Whether the session already holds the model's risk attribution."""
    record = state.get("evidence_state")
    if record is not None:
        return record.prediction is not None
    return any(
        call.get("name") == "predict_readmission"
        for call in state.get("replayed_tool_calls") or []
    )


def _session_holds_evidence(
    state: AgentState,
    *,
    wants_literature: bool = False,
    risk_driver_question: bool = False,
    risk_score_question: bool = False,
) -> bool:
    """Whether the session already holds the evidence THIS question needs."""
    record = state.get("evidence_state")
    if record is None:
        if risk_driver_question or risk_score_question:
            return _transcript_carries_attribution(state)
        if wants_literature:
            return bool(state.get("thread_literature")) or any(
                str(call.get("name")) in routing.LITERATURE_TOOLS
                for call in state.get("replayed_tool_calls") or []
            )
        return bool(state.get("replayed_tool_calls"))
    if risk_driver_question or risk_score_question:
        return record.prediction is not None
    if wants_literature:
        return bool(record.literature) or bool(state.get("thread_literature"))
    return bool(
        record.position_count()
        or record.checked_sections
        or record.checked_labs
        or record.prediction is not None
    )


def _record_has_content(record: Any) -> bool:
    """Whether this record says anything a model needs to be told."""
    return bool(
        record.position_count()
        or record.checked_sections
        or record.checked_labs
        or record.prediction
        or record.literature
    )


def _turn_tool_policy(
    allowed: frozenset[str], state: AgentState | Mapping[str, Any]
) -> str:
    """Tail directive naming active vs inactive tools so bound schemas stay cache-stable."""
    active = sorted(_still_bound(allowed, state))
    inactive = sorted(CACHE_STABLE_TOOL_ALLOWLIST - set(active))
    if not inactive:
        return ""
    active_text = ", ".join(active) if active else "none (answer directly from session evidence)"
    inactive_text = ", ".join(inactive)
    return (
        "<turn_tool_policy>\n"
        f"Active tools for this turn: {active_text}.\n"
        f"Inactive tools for this turn (do NOT call): {inactive_text}.\n"
        "</turn_tool_policy>"
    )


def _working_memory(state: AgentState | Mapping[str, Any], allowed: frozenset[str]) -> str:
    """The overlay a model round reads: what the session holds, and what it cannot ask for."""
    parts: list[str] = []
    record = state.get("evidence_state")
    if record is not None and _record_has_content(record):
        parts.append(record.render_for_prompt(
            administrative_values(state.get("admission_context") or "")))
    unread = _unqueried_analytes(state)
    if unread:
        parts.append(prompts.UNQUERIED_ANALYTES_NOTICE.format(
            analytes=", ".join(unread)))
    withdrawn = sorted(allowed - _still_bound(allowed, state))
    if withdrawn:
        parts.append(prompts.TRANSCRIPT_NOTICE.format(
            contents=", ".join(
                routing.RESULT_NOUNS.get(name, name) for name in withdrawn
            ).lower(),
        ))
    policy = _turn_tool_policy(allowed, state)
    if policy:
        parts.append(policy)
    context = _context_block(
        state.get("admission_context") or "",
        state.get("hadm_id"),
        is_outpatient=state.get("is_outpatient"),
    ).strip()
    if context:
        parts.append(context)
    return "\n\n".join(parts)


def _held_analyte_vocabulary(record: Any) -> str:
    """Every analyte word the session already has a statement about, as one haystack."""
    parts: list[str] = []
    prediction = getattr(record, "prediction", None) or {}
    for factor in prediction.get("top_factors") or []:
        if not isinstance(factor, dict):
            continue
        feature = str(factor.get("feature") or "").strip()
        if feature:
            parts.append(feature.replace("_", " "))
            parts.append(label_for(feature))
    for item in (getattr(record, "items", {}) or {}).values():
        section = str(getattr(item, "section", "") or "").strip()
        if section:
            parts.append(section.replace("_", " "))
        text = str(getattr(item, "text", "") or "")
        if text:
            parts.append(text)
    for analyte in (getattr(record, "checked_labs", {}) or {}):
        parts.append(str(analyte))
    return " ".join(parts).lower()


def _session_names_analyte(analyte: str, record: Any) -> bool:
    """Whether the session can already speak to this analyte."""
    stem = str(analyte or "").strip().lower()
    if not stem:
        return False
    haystack = _held_analyte_vocabulary(record)
    if not haystack:
        return False
    if stem.rstrip("s") in haystack:
        return True
    for word in stem.replace("_", " ").split():
        if len(word) > 3 and word.rstrip("s") in haystack:
            return True
    return False


def _unqueried_analytes(state: AgentState | Mapping[str, Any]) -> list[str]:
    """The analytes this question names that the session has not read or refused."""
    question = str(state.get("question") or "")
    named = routing.lab_analytes_named(question)
    if not named:
        return []
    allowed = state.get("allowed_tools") or routing.FREETEXT_TOOLS
    if "get_lab_trends" not in allowed:
        return []
    record = state.get("evidence_state")
    read = set(getattr(record, "checked_labs", {}) or {}) if record is not None else set()
    return [
        analyte for analyte in named
        if analyte not in read
        and not (record is not None and _session_names_analyte(analyte, record))
    ]


def _with_overlay(conversation: list[BaseMessage], overlay: str) -> list[BaseMessage]:
    """Place the overlay immediately before the message the model is answering."""
    message = HumanMessage(content=overlay)
    if conversation and isinstance(conversation[-1], HumanMessage):
        return [*conversation[:-1], message, conversation[-1]]
    return [*conversation, message]


_UNBOUND_RETRY_MSG = (
    "No tools are available for this response. Do not attempt a function or tool call; "
    "answer directly in plain clinical prose using only the evidence already present "
    "in the session."
)

_MALFORMED_TOOL_RETRY_MSG = (
    "Your previous tool call was rejected as a malformed function call. "
    "Retry using simple, valid JSON arguments matching the tool schema "
    '(for search_literature, pass only {"query": "<2 to 5 clinical keywords>", '
    '"max_results": 5}), or answer directly from the session evidence if no '
    "new tool call is needed."
)


def _is_malformed_tool_call(msg: Any) -> bool:
    return (
        model_gateway.finish_reason(msg) == "MALFORMED_FUNCTION_CALL"
        and not getattr(msg, "tool_calls", None)
        and not _has_tool_call(msg)
        and not text_of(getattr(msg, "content", "")).strip()
    )


def _is_direct_answer_call(call: Mapping[str, Any]) -> bool:
    name = call.get("name")
    if name not in routing.FREETEXT_TOOLS:
        return False
    response = call.get("response")
    if isinstance(response, dict) and response.get("error"):
        return False
    if name == "rag_search_sections":
        return bool((response or {}).get("passages"))
    return True


def _build_backup_client(
    backup_model: str,
    backup_profile: str,
    tools: tuple[Any, ...],
    bind_mode: str,
) -> Any:
    """Construct and bind a regional backup model runnable for `_streamed_turn` failover."""
    backup = model_gateway.build_llm(backup_model, call_profile=backup_profile)
    tool_list = list(tools)
    if not tool_list or bind_mode == "unbound":
        return backup
    if bind_mode == "any":
        return backup.bind_tools(tool_list, tool_choice="any")
    if bind_mode == "none":
        return backup.bind_tools(tool_list, tool_choice="none")
    return backup.bind_tools(tool_list)


@dataclass(frozen=True)
class _GraphRuntime:
    toolbox: MCPToolbox
    allowed: frozenset[str]
    chat_model: Any
    llm: Any
    llm_retrieving: Any
    llm_no_tools: Any
    canonical_tools: tuple[Any, ...]
    failover_spec: tuple[str, str] | None
    on_event: Callable[[dict[str, Any]], None] | None
    question_kind: str | None
    guard: Callable[[str, dict], dict | None] | None
    prose_stream: bool
    manifest_answers_question: bool
    risk_driver_question: bool
    wants_literature: bool
    risk_score_question: bool
    administrative: Mapping[str, str] | None

    def ready_for_direct_answer(self, state: AgentState) -> bool:
        """Whether tools can be withheld via `tool_choice='none'` so prose streams live."""
        if self.manifest_answers_question:
            return True
        if state.get("retrieval_demanded") or _unqueried_analytes(state):
            return False
        calls = state.get("tool_calls") or []
        if not calls or self.wants_literature:
            return False
        return any(_is_direct_answer_call(c) for c in calls)

    def _selected_binding(self, state: AgentState) -> tuple[Any, str, bool]:
        """Return `(runnable, bind_mode, immediate)` for the current graph round."""
        if _spent(state) >= MAX_TOOL_CALLS_PER_TURN:
            return (self.chat_model, "unbound", True)
        if self.ready_for_direct_answer(state) or not _still_bound(self.allowed, state):
            return (self.llm_no_tools, "none", True)
        if state["retrieval_demanded"]:
            return (self.llm_retrieving, "any", False)
        return (self.llm, "auto", False)

    def bound_for(self, state: AgentState) -> Any:
        """The model runnable bound for this round under cache-stable schemas."""
        if self.ready_for_direct_answer(state) or not _still_bound(self.allowed, state):
            return self.llm_no_tools
        return self.llm_retrieving if state["retrieval_demanded"] else self.llm

    def _failover_factory(self, bind_mode: str) -> Callable[[], Any] | None:
        """Return a lazy regional backup builder when configured for the primary model."""
        if self.failover_spec is None:
            return None
        backup_model, backup_profile = self.failover_spec
        return functools.partial(
            _build_backup_client,
            backup_model,
            backup_profile,
            self.canonical_tools,
            bind_mode,
        )

    async def _call_model(
        self,
        client: Any,
        msgs: list[BaseMessage],
        *,
        immediate: bool = False,
        bind_mode: str = "unbound",
    ) -> AIMessage:
        if self.prose_stream and self.on_event is not None:
            return await _streamed_turn(
                client,
                msgs,
                self.on_event,
                immediate=immediate,
                failover_factory=self._failover_factory(bind_mode),
            )
        return await client.ainvoke(msgs)

    async def _recover_malformed_tool_call(
        self,
        answering_llm: Any,
        conversation: list[BaseMessage],
        *,
        bind_mode: str = "unbound",
    ) -> AIMessage:
        if answering_llm is self.chat_model or answering_llm is self.llm_no_tools:
            logger.warning(
                "agent_node hit MALFORMED_FUNCTION_CALL without active tools; retrying with prose-only guidance"
            )
            return await self._call_model(
                answering_llm,
                [*conversation, HumanMessage(content=_UNBOUND_RETRY_MSG)],
                immediate=True,
                bind_mode=bind_mode,
            )
        logger.warning(
            "agent_node hit MALFORMED_FUNCTION_CALL; retrying once with valid-JSON tool guidance"
        )
        retry_conversation = [
            *conversation,
            HumanMessage(content=_MALFORMED_TOOL_RETRY_MSG),
        ]
        response = await self._call_model(
            answering_llm, retry_conversation, immediate=False, bind_mode=bind_mode
        )
        if _is_malformed_tool_call(response):
            logger.warning(
                "agent_node retry still hit MALFORMED_FUNCTION_CALL; falling back to unbound model"
            )
            return await self._call_model(
                self.chat_model,
                [*conversation, HumanMessage(content=_UNBOUND_RETRY_MSG)],
                immediate=True,
                bind_mode="unbound",
            )
        return response

    async def agent_node(self, state: AgentState) -> dict:
        seen_a_model_turn = any(
            isinstance(m, AIMessage) for m in state["messages"]
        )
        _emit(
            self.on_event,
            stages.reviewing_event(
                cite_labels=cite_labels_from(
                    state.get("evidence_state"), state.get("tool_calls"),
                ),
            )
            if seen_a_model_turn
            else stages.planning_event(self.question_kind),
        )
        spent = _spent(state)
        answering_llm, bind_mode, immediate = self._selected_binding(state)
        conversation = list(state["messages"])
        overlay = _working_memory(state, self.allowed)
        if overlay:
            conversation = _with_overlay(conversation, overlay)
        response = await self._call_model(
            answering_llm, conversation, immediate=immediate, bind_mode=bind_mode
        )
        if _is_malformed_tool_call(response):
            response = await self._recover_malformed_tool_call(
                answering_llm, conversation, bind_mode=bind_mode
            )
        if spent >= MAX_TOOL_CALLS_PER_TURN:
            response = _budget_exhausted_turn(response)
        return {
            "messages": [response],
            "tool_calls": [],
            "tool_attempts": 0,
        }

    async def tool_node(self, state: AgentState) -> dict:
        last = state["messages"][-1]
        calls = last.tool_calls if isinstance(last, AIMessage) else []
        toolbox, on_event, guard = self.toolbox, self.on_event, self.guard

        messages, recorded = await _execute_tool_calls(
            toolbox, calls, on_event, guard=guard,
            project=lambda name, payload: _presented_for_model(
                name, payload, self.administrative),
            already_called=list(state.get("tool_calls") or []),
            used_up=self.allowed - _still_bound(self.allowed, state),
            allowed_tools=self.allowed,
            cite_offset=citations.citation_bound(
                cast(list[dict], state.get("tool_calls") or []),
                cast(list[dict], state.get("replayed_tool_calls") or []),
                evidence_state=state.get("evidence_state"),
            ),
            evidence_state=state.get("evidence_state"),
            hadm_id=state.get("hadm_id"),
            attempted=state.get("tool_attempts") or 0,
        )
        return {"messages": messages, "tool_calls": recorded,
                "tool_attempts": len(calls),
                "evidence_state": state.get("evidence_state")}

    async def demand_retrieval_node(self, state: AgentState) -> dict:
        return {
            "messages": [HumanMessage(content=prompts.RETRIEVAL_DEMAND)],
            "retrieval_demanded": True,
        }

    def route(self, state: AgentState) -> str:
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and last.tool_calls:
            if _spent(state) >= MAX_TOOL_CALLS_PER_TURN:
                return END
            return "tools"
        if (
            state["tool_calls"]
            or state["retrieval_demanded"]
            or _spent(state) >= MAX_TOOL_CALLS_PER_TURN
        ):
            return END
        answer = text_of(getattr(last, "content", ""))
        if not answer.strip() or self.manifest_answers_question:
            return END
        if _session_holds_evidence(
            state,
            wants_literature=self.wants_literature,
            risk_driver_question=self.risk_driver_question,
            risk_score_question=self.risk_score_question,
        ):
            return END
        if not _still_bound(self.allowed, state):
            return END
        return "demand_retrieval"


def build_graph(
    toolbox: MCPToolbox,
    model: str = MODEL_ID,
    on_event: Callable[[dict[str, Any]], None] | None = None,
    question_kind: str | None = None,
    guard: Callable[[str, dict], dict | None] | None = None,
    prose_stream: bool = False,
    manifest_answers_question: bool = False,
    risk_driver_question: bool = False,
    wants_literature: bool = False,
    lab_driver_question: bool = False,
    follow_up_declared: bool = False,
    risk_score_question: bool = False,
    question: str = "",
    domains: frozenset[str] | None = None,
    administrative: Mapping[str, str] | None = None,
    intent: str | None = None,
):
    """Compile the graph. `on_event` receives progress stages; None disables them."""
    allowed = _freetext_allowed(risk_driver_question, wants_literature,
                               lab_driver_question, follow_up_declared,
                               risk_score_question, question=question, domains=domains)
    canonical_tools = tuple(_tools(toolbox, allowed=CACHE_STABLE_TOOL_ALLOWLIST))
    chat_model = model_gateway.build_llm(
        model, call_profile=model_gateway.CALL_PROFILE_LOW)
    llm = chat_model.bind_tools(list(canonical_tools))
    llm_retrieving = (
        chat_model.bind_tools(list(canonical_tools), tool_choice="any")
        if canonical_tools
        else llm
    )
    llm_no_tools = (
        chat_model.bind_tools(list(canonical_tools), tool_choice="none")
        if canonical_tools
        else chat_model
    )
    runtime = _GraphRuntime(
        toolbox=toolbox,
        allowed=allowed,
        chat_model=chat_model,
        llm=llm,
        llm_retrieving=llm_retrieving,
        llm_no_tools=llm_no_tools,
        canonical_tools=canonical_tools,
        failover_spec=model_gateway.failover_target(model),
        on_event=on_event,
        question_kind=question_kind,
        guard=guard,
        prose_stream=prose_stream,
        manifest_answers_question=manifest_answers_question,
        risk_driver_question=risk_driver_question,
        wants_literature=wants_literature,
        risk_score_question=risk_score_question,
        administrative=administrative,
    )

    graph = StateGraph(AgentState)
    graph.add_node("agent", runtime.agent_node)
    graph.add_node("tools", runtime.tool_node)
    graph.add_node("demand_retrieval", runtime.demand_retrieval_node)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges(
        "agent",
        runtime.route,
        {"tools": "tools", "demand_retrieval": "demand_retrieval", END: END},
    )
    graph.add_edge("tools", "agent")
    graph.add_edge("demand_retrieval", "agent")
    return graph.compile()


def _call_profile_for(question_kind: str | None) -> str:
    """Which call profile a turn's model work runs on, from its route alone."""
    if not routing.is_command(question_kind):
        return model_gateway.CALL_PROFILE_LOW
    return model_gateway.formatting_profile(question_kind)


def _trace_metadata(
    hadm_id: int | None, question_kind: str | None, run_tag: str | None = None,
    turns: list[dict[str, str]] | None = None, intent: str | None = None,
    *,
    allowed_tools: frozenset[str] | None = None,
    predicates: dict[str, bool] | None = None,
    call_profile: str | None = None,
) -> dict:
    """What a Langfuse trace needs in order to be found again by patient or by run."""
    tags: list[str] = []
    meta: dict[str, object] = {}
    run_tag = run_tag or observability.current_run_tag()

    turn_index = 1 + len(turns or [])
    tags.append(f"turn:{turn_index}")
    meta["turn"] = turn_index

    if hadm_id is not None:
        tags.append(f"hadm:{hadm_id}")
        meta["hadm_id"] = str(hadm_id)
    if question_kind:
        tags.append(f"command:{question_kind}")
        meta["command"] = str(question_kind)
    if observability.CODE_REVISION:
        tags.append(f"rev:{observability.CODE_REVISION}")
        meta["code_revision"] = str(observability.CODE_REVISION)
    if intent:
        tags.append(f"intent:{intent}")
        meta["intent"] = str(intent)
    if run_tag:
        tags.append(f"run:{run_tag}")
        meta["run_tag"] = str(run_tag)
        if hadm_id is not None:
            meta["langfuse_session_id"] = f"{run_tag}:hadm_{hadm_id}"
    profile_name = call_profile or _call_profile_for(question_kind)
    meta["llm_profile"] = profile_name
    meta["thinking_level"] = model_gateway.resolved_thinking_level(profile_name)
    meta["allowed_tools"] = sorted(allowed_tools or ())
    if predicates is None and routing.is_command(question_kind):
        predicates = {"wants_literature": turn_is_about_literature("", question_kind)}
    for name, value in (predicates or {}).items():
        meta[name] = bool(value)
    meta["langfuse_tags"] = tags
    return meta


def turn_scope(question_kind: str | None, hadm_id: int | None = None,
               turns: list[dict[str, str]] | None = None,
               run_tag: str | None = None, intent: str | None = None,
               ) -> tuple[str, dict]:
    """The trace's name and metadata for one turn — one definition, both routes."""
    metadata = _trace_metadata(hadm_id, question_kind, run_tag, turns, intent)
    if routing.is_command(question_kind):
        return f"command.{question_kind}", metadata
    return f"free_text.turn{metadata.get('turn', 1)}", metadata


INVALID_DECLINE_CORRECTION = """\
Your last message was `{"evidence_found": false}`. That is not available to you here: this
session has already retrieved evidence for this admission, and the evidence block above
states what it holds. The application reads that object as "the chart does not cover the
question" and tells the clinician exactly that, which would be untrue.

Answer the question now, in prose, from the evidence you already have. If the evidence
answers only part of it, answer that part and say plainly what it does not cover. Do not
return the object again, and do not ask for another search: the retrieval for this turn has
already run.
"""


async def _correct_invalid_decline(
    state: dict,
    *,
    model: str,
    allowed: frozenset[str],
    on_event: Callable[[dict[str, Any]], None] | None = None,
) -> str | None:
    """Ask once more when a decline contradicts evidence the session already holds."""
    conversation = list(state.get("messages") or [])
    overlay = _working_memory(state, allowed)
    if overlay:
        conversation = _with_overlay(conversation, overlay)
    conversation.append(HumanMessage(content=INVALID_DECLINE_CORRECTION))
    _emit(on_event, stages.reviewing_event())
    response = await model_gateway.build_llm(
        model, call_profile=model_gateway.CALL_PROFILE_LOW).ainvoke(conversation)
    answer = read_evidence_reply(text_of(getattr(response, "content", "")).strip())
    if answer.declined or not answer.text:
        return None
    state["messages"] = [*(state.get("messages") or [])[:-1], response]
    return answer.text


def _foreign_admission_turn(
    question: str,
    hadm_id: int,
    trace_id: str = "",
    *,
    is_outpatient: bool | None = None,
) -> dict:
    """A question about another admission, answered without asking the model anything."""
    return {
        "messages": [SystemMessage(content=SYSTEM_PROMPT),
                     HumanMessage(content=question)],
        "tool_calls": [],
        "replayed_tool_calls": [],
        "command": None,
        "hadm_id": hadm_id,
        "evidence_state": session_evidence.SessionEvidenceState(hadm_id=hadm_id),
        "replay_positions": 0,
        "question": question,
        "allowed_tools": frozenset(),
        "wants_literature": False,
        "retrieval_demanded": False,
        "deterministic_answer": answer_text.foreign_admission_refusal(),
        "zero_llm": True,
        "is_outpatient": is_outpatient,
        "langfuse_trace_id": trace_id,
    }


def _turn_trace_id(root_span, turn_root) -> str:
    """The trace this turn belongs to, resolved while the span is still OPEN."""
    return (
        observability.span_trace_id(root_span)
        or observability.span_trace_id(turn_root)
        or observability.current_trace_id()
    )


async def ask(
    toolbox: MCPToolbox,
    question: str,
    model: str = MODEL_ID,
    name: str | None = None,
    tags: list[str] | None = None,
    on_event: Callable[[dict[str, Any]], None] | None = None,
    question_kind: str | None = None,
    hadm_id: int | None = None,
    topic: str | None = None,
    turns: list[dict[str, str]] | None = None,
    prose_stream: bool = False,
    admission_context: str = "",
    run_tag: str | None = None,
    intent: str | None = None,
    context_task: Any = None,
    is_outpatient: bool | None = None,
) -> dict:
    """Run one question to completion. Returns the final state."""
    if routing.is_command(question_kind):
        tracing = observability.handler()
        turn_root = observability.current_turn_span()
        command_name, command_meta = turn_scope(
            question_kind, hadm_id, turns, run_tag, intent)
        span = (
            observability.observation(command_name, trace_metadata=command_meta)
            if turn_root is None
            else contextlib.nullcontext(turn_root)
        )
        with span as root_span:
            trace_id = _turn_trace_id(root_span, turn_root)
            replay_state: dict = {}
            _, replayed_calls, _thread_published = await replay_messages(
                toolbox, turns, hadm_id=hadm_id, record_sink=replay_state,
                administrative=administrative_values(admission_context))
            command_state = await run_command(
                toolbox,
                routing.command_for(str(question_kind)),
                hadm_id,
                topic=topic,
                question=question,
                model=model,
                on_event=on_event,
                callbacks=[tracing] if tracing is not None else None,
                prose_stream=prose_stream,
                trace_metadata=command_meta,
                admission_context=admission_context,
                context_task=context_task,
                replayed_calls=replayed_calls,
                evidence_state=replay_state.get("record"),
                is_outpatient=is_outpatient,
            )
            command_state["wants_literature"] = turn_is_about_literature(
                question, question_kind)
            observability.stamp_trace_tags(
                turn_root if turn_root is not None else root_span,
                [*command_meta.get("langfuse_tags", []),
                 f"tools:{len(command_state.get('tool_calls') or [])}"],
            )
            command_state["langfuse_trace_id"] = trace_id
        return command_state

    if hadm_id is not None and routing.requests_foreign_admission(question, hadm_id):
        turn_root = observability.current_turn_span()
        refusal_name, refusal_meta = turn_scope(
            question_kind, hadm_id, turns, run_tag, intent)
        refusal_tags = [*refusal_meta.get("langfuse_tags", []), "tools:0",
                        "foreign_admission_refused"]
        trace = observability.span_trace_id(turn_root) or observability.current_trace_id()
        if turn_root is None:
            with observability.observation(
                refusal_name, trace_metadata=refusal_meta,
            ) as refusal_span:
                observability.stamp_trace_tags(refusal_span, refusal_tags)
                return _foreign_admission_turn(
                    question, hadm_id,
                    trace_id=observability.span_trace_id(refusal_span) or trace,
                    is_outpatient=is_outpatient,
                )
        observability.stamp_trace_tags(turn_root, refusal_tags)
        return _foreign_admission_turn(
            question, hadm_id, trace_id=trace, is_outpatient=is_outpatient
        )

    manifest_answers_question = bool(admission_context) and (
        routing.asks_for_administrative_detail(question)
    )

    wants_literature = turn_is_about_literature(question, question_kind)

    replay_state: dict = {}
    replayed, replayed_calls, thread_literature = await replay_messages(
        toolbox, turns, hadm_id=hadm_id, record_sink=replay_state,
        administrative=administrative_values(admission_context))
    session = replay_state.get("record") if hadm_id is not None else None
    replayed_positions = (
        session.position_count() if session is not None
        else citations.citation_bound([], cast(list[dict], replayed_calls))
    )

    risk_driver_question = routing.wants_risk_driver(question, intent)
    risk_score_question = routing.asks_for_risk_score(question)
    lab_driver_question = routing.asks_about_a_lab_analyte(question)
    follow_up_declared = intent == "follow_up"
    question_domains = routing.question_domains(question, intent=intent)

    graph = build_graph(
        toolbox, model=model, on_event=on_event, question_kind=question_kind,
        guard=lambda name, args: _outbound_patient_identifier(name, args, hadm_id),
        prose_stream=prose_stream,
        manifest_answers_question=manifest_answers_question,
        risk_driver_question=risk_driver_question,
        risk_score_question=risk_score_question,
        intent=intent,
        follow_up_declared=follow_up_declared,
        wants_literature=wants_literature,
        lab_driver_question=lab_driver_question,
        question=question,
        domains=question_domains,
        administrative=administrative_values(admission_context),
    )

    config: RunnableConfig = {"recursion_limit": RECURSION_LIMIT}
    allowed_for_prompt = _freetext_allowed(
        risk_driver_question,
        wants_literature,
        lab_driver_question,
        follow_up_declared,
        risk_score_question,
        question=question,
        intent=intent,
        domains=question_domains,
    )
    trace_meta = _trace_metadata(
        hadm_id, question_kind, run_tag, turns, intent,
        allowed_tools=allowed_for_prompt,
        predicates={
            "risk_driver": risk_driver_question,
            "wants_literature": wants_literature,
            "lab_driver": lab_driver_question,
            "follow_up_declared": follow_up_declared,
            "risk_score": risk_score_question,
        },
        call_profile=model_gateway.CALL_PROFILE_LOW,
    )
    if trace_meta:
        config["metadata"] = trace_meta
    if name is not None:
        config["run_name"] = name
    if tags:
        config["tags"] = list(tags)

    tracing = observability.handler()
    if tracing is not None:
        config["callbacks"] = [tracing]

    turn_root = observability.current_turn_span()
    inner_name = f"free_text.turn{trace_meta.get('turn', 1)}"
    span = (
        observability.observation(inner_name, trace_metadata=trace_meta)
        if turn_root is None
        else contextlib.nullcontext(turn_root)
    )
    with span as root_span:
        trace_id = _turn_trace_id(root_span, turn_root)
        prefetched = (
            await _prefetch_lab_series(
                toolbox, session, question=question, hadm_id=hadm_id,
                on_event=on_event, cite_offset=replayed_positions,
            )
            if risk_driver_question and lab_driver_question else []
        )
        prefetched += await _prefetch_full_panel(
            toolbox, session, question=question, hadm_id=hadm_id,
            on_event=on_event, cite_offset=replayed_positions,
            replayed=cast(Sequence[Mapping[str, Any]], [*(replayed_calls or []), *prefetched]),
        )
        graph_payload: AgentState = {
            "messages": [
                SystemMessage(content=SYSTEM_PROMPT),
                *replayed,
                HumanMessage(content=routing.strip_admission_suffix(question, hadm_id)),
            ],
            "tool_calls": list(prefetched),
            "tool_attempts": 0,
            "replayed_tool_calls": replayed_calls,
            "thread_literature": thread_literature,
            "retrieval_demanded": False,
            "wants_literature": wants_literature,
            "hadm_id": hadm_id,
            "admission_context": admission_context,
            "evidence_state": session,
            "is_outpatient": is_outpatient,
            "replay_positions": replayed_positions,
            "question": question,
            "allowed_tools": allowed_for_prompt,
            "follow_up_declared": follow_up_declared,
            "risk_driver_question": risk_driver_question,
        }
        state = await graph.ainvoke(graph_payload, config=config)
        observability.stamp_trace_tags(
            turn_root if turn_root is not None else root_span,
            [*trace_meta.get("langfuse_tags", []),
             f"tools:{len(state.get('tool_calls') or [])}"],
        )
        state["langfuse_trace_id"] = trace_id
        state["manifest_answered"] = manifest_answers_question

    reply = read_evidence_reply(final_text(state))
    if reply.text != final_text(state):
        answer_text.apply_model_reply(state, reply.text)

    fallback = answer_text.no_evidence_answer(
        question,
        state.get("tool_calls") or [],
        declined=reply.declined,
        evidence_state=state.get("evidence_state"),
    )
    if fallback is not None:
        state["deterministic_answer"] = fallback
    elif reply.declined:
        corrected = None
        record = state.get("evidence_state")
        if final_text(state) and record is not None and _record_has_content(record):
            corrected = await _correct_invalid_decline(
                state, model=model, allowed=allowed_for_prompt, on_event=on_event)
        if corrected is not None:
            answer_text.apply_model_reply(state, corrected)
        else:
            logger.warning(
                "model declined with no absence to report; calls: %s",
                ",".join(call.get("name") or "?" for call in state.get("tool_calls") or [])
                or "none",
            )
            answer_text.reject_model_reply(state)

    state["langfuse_trace_id"] = state.get("langfuse_trace_id") or observability.trace_id(tracing)
    return state


def replayed_turns(turns: list[dict[str, str]] | None) -> list[BaseMessage]:
    """Earlier turns as messages, in order, oldest first."""
    messages: list[BaseMessage] = []
    for turn in turns or []:
        messages.append(HumanMessage(
            content=routing.strip_admission_suffix(turn["question"])))
        messages.append(AIMessage(content=turn["answer"]))
    return messages


def _pruned_literature_payload(payload: dict, cited: list[dict]) -> dict:
    """A search's payload reduced to the records its turn actually rested on."""
    pruned = dict(payload)
    pruned["articles"] = list(cited)
    pruned["returned"] = len(cited)
    return pruned


async def _resolve_pending_replay_payloads(
    toolbox: MCPToolbox,
    turns: list[dict[str, Any]],
    hadm_id: int | None,
) -> dict[tuple[int, int], Any]:
    pending: list[tuple[tuple[int, int], dict]] = [
        ((turn_index, call_index), call)
        for turn_index, turn in enumerate(turns)
        for call_index, call in enumerate(turn.get("tool_calls") or [])
        if isinstance(call, dict) and call.get("payload") is None
    ]
    if not pending:
        return {}
    for (turn_index, _call_index), call in pending:
        logger.info(
            "re-resolving %r for replayed turn %d: its payload is not "
            "stored, and the corpus it reads is deterministic",
            call.get("name"), turn_index,
        )
    payloads = await asyncio.gather(*(
        cached_read(toolbox, str(call.get("name") or ""),
                    dict(call.get("args") or {}), hadm_id=hadm_id)
        for _key, call in pending
    ))
    return {key: payload for (key, _call), payload in zip(pending, payloads)}


def _apply_replayed_literature_call(
    call: dict[str, Any],
    payload: Any,
    call_args: dict[str, Any],
    answer: str,
    turn_markers: dict[str, str],
    seen_pmids: set[str],
    thread_articles: list[dict],
) -> Any | None:
    for number, pmid in citations.literature_marker_rewrites(
            [{"name": call.get("name"), "response": payload}]).items():
        turn_markers.setdefault(number, pmid)
    cited = citations.cited_articles(payload, answer)
    if not cited:
        return None
    pruned = _pruned_literature_payload(payload, cited)
    call_args.pop("scope", None)
    for article in cited:
        pmid = str(article.get("pmid") or "")
        if pmid and pmid not in seen_pmids:
            seen_pmids.add(pmid)
            thread_articles.append(article)
    return pruned


def _replay_turn_calls(
    turn: dict[str, Any],
    turn_index: int,
    resolved: dict[tuple[int, int], Any],
    *,
    record: Any,
    administrative: Mapping[str, str] | None,
    calls: list[RecordedToolCall],
    seen_pmids: set[str],
    thread_articles: list[dict],
) -> tuple[dict[str, str], int]:
    turn_markers: dict[str, str] = {}
    offset_delta = 0
    for call_index, call in enumerate(turn.get("tool_calls") or []):
        payload = resolved.get((turn_index, call_index), call.get("payload"))
        call_args = dict(call.get("args") or {})
        if str(call.get("name")) in routing.LITERATURE_TOOLS:
            payload = _apply_replayed_literature_call(
                call,
                payload,
                call_args,
                turn.get("answer") or "",
                turn_markers,
                seen_pmids,
                thread_articles,
            )
            if payload is None:
                continue
        if record is not None:
            record.ingest_tool_output(
                str(call.get("name") or ""),
                call_args,
                _record_text(_presented_for_model(
                    str(call.get("name") or ""), payload, administrative)),
            )
        else:
            offset_delta += _passage_total(payload)
        calls.append({
            "name": call["name"],
            "args": call_args,
            "response": payload if isinstance(payload, dict) else {"result": payload},
        })
    return turn_markers, offset_delta


async def replay_messages(
    toolbox: MCPToolbox, turns: list[dict[str, Any]] | None,
    hadm_id: int | None = None,
    *,
    record_sink: dict | None = None,
    administrative: Mapping[str, str] | None = None,
) -> tuple[list[BaseMessage], list[RecordedToolCall], list[dict]]:
    """The earlier conversation, as the messages the model would have seen."""
    messages: list[BaseMessage] = []
    calls: list[RecordedToolCall] = []
    thread_articles: list[dict] = []
    seen_pmids: set[str] = set()
    record = (
        session_evidence.SessionEvidenceState(hadm_id=hadm_id)
        if hadm_id is not None else None
    )
    turn_list = turns or []
    resolved = await _resolve_pending_replay_payloads(toolbox, turn_list, hadm_id)
    offset = 0
    for turn_index, turn in enumerate(turn_list):
        turn_offset = record.position_count() if record is not None else offset
        messages.append(HumanMessage(
            content=routing.strip_admission_suffix(turn["question"], hadm_id)))
        turn_markers, offset_delta = _replay_turn_calls(
            turn,
            turn_index,
            resolved,
            record=record,
            administrative=administrative,
            calls=calls,
            seen_pmids=seen_pmids,
            thread_articles=thread_articles,
        )
        offset += offset_delta
        replayed_answer = citations.rewrite_literature_markers(
            turn.get("answer") or "", turn_markers)
        messages.append(AIMessage(
            content=citations.restore_global_markers(
                replayed_answer, turn.get("citation_map"), turn_offset)))
    if record_sink is not None:
        record_sink["record"] = record
    return messages, calls, thread_articles


def final_message(state: dict) -> AIMessage | None:
    """The last message, when it is the model's — the turn the answer comes from."""
    messages = state.get("messages") or []
    last = messages[-1] if messages else None
    return last if isinstance(last, AIMessage) else None


def final_text(state: dict) -> str:
    """Text of the FINAL assistant message — never an earlier one."""
    message = final_message(state)
    if message is None:
        return ""
    return text_of(message.content).strip()


def command_trace_output(state: dict) -> str:
    """What the trace table shows as a command turn's output."""
    answer = str(state.get("deterministic_answer") or "").strip()
    if answer:
        return answer
    prose = final_text(state)
    if prose:
        return prose
    payload = state.get("command_payload")
    if isinstance(payload, dict) and payload:
        return json.dumps(payload, default=str)[:4000]
    return ""
