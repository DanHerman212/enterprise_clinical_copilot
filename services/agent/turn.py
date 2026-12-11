"""One turn: run the graph, verify the answer, compose what it ships."""


import asyncio
import logging
import time
from collections.abc import Callable, Sequence
from typing import Any

from services.agent.engine import model as model_turn
from services.agent.engine.graph import (
    ask,  # noqa: F401 — re-exported for ingress
    command_trace_output,
    final_message,
    final_text,
    turn_scope,
)
from services.agent.engine.graph import (
    ask as _REAL_ASK,
)
from services.agent.engine.mcp_client import (
    MCP_TRANSPORT,
    MCP_URL,  # noqa: F401 — re-exported for ingress
    close_http_pools,
    toolbox,  # noqa: F401 — re-exported for ingress
)
from services.agent.engine.model import finish_reason
from services.agent.ingress.contracts import (
    RE_DERIVABLE_TOOLS,
    AgentResponseError,
    is_served,
    validate_agent_success,
)
from services.agent.postprocess import answer as answer_text
from services.agent.postprocess import citations, followups
from services.agent.postprocess.guardrail import guard_answer
from services.agent.presentation.a2ui import compose_presentation
from services.agent.routing import admission_context, encounter, routing
from services.agent.telemetry import observability, stages

logger = logging.getLogger(__name__)
chain = observability


def turn_trace(parsed: dict):
    """Open the root span for one request: question in at the top, served answer out."""
    name, metadata = turn_scope(
        parsed.get("kind"), parsed.get("hadm_id"), parsed.get("turns"),
        parsed.get("run_tag"), parsed.get("intent"),
    )
    return observability.turn_span(name, trace_metadata=metadata)


ADMISSION_NOT_FOUND = (
    "Admission not found. This deployment can only answer for the admissions it "
    "serves, and that admission is not one of them, so nothing was retrieved and "
    "no estimate was produced."
)


def refusal_trace_metadata(parsed: dict) -> dict:
    """Trace attributes for a turn that was refused before any work ran."""
    run_tag = (parsed.get("run_tag") or "").strip()
    hadm = parsed.get("hadm_id")
    tags = [f"run:{run_tag}", "turn:1"] if run_tag else ["turn:1"]
    if hadm is not None:
        tags.insert(1, f"hadm:{hadm}")
    tags.append(f"rev:{observability.CODE_REVISION}")
    return {
        "langfuse_session_id": (f"{run_tag}:hadm_{hadm}" if run_tag and hadm else None),
        "langfuse_tags": tags,
        "hadm_id": hadm,
        "code_revision": str(observability.CODE_REVISION),
        "outcome": "refused",
    }


class AgentAnswerUnavailable(Exception):
    """The chain finished but produced nothing shippable."""

    def __init__(
        self,
        message: str,
        code: str = "answer_unavailable",
        finish_reason: str | None = None,
    ):
        super().__init__(message)
        self.code = code
        self.finish_reason = finish_reason


def _tool_error_codes(state: dict) -> list[str]:
    """The stable codes of the tool calls that failed, in call order."""
    return [
        call["response"]["error"]
        for call in state.get("tool_calls") or []
        if isinstance(call.get("response"), dict) and call["response"].get("error")
    ]


def _response_fields(state: dict) -> dict:
    """What the response reported, in the shape the record carries."""
    message = final_message(state)
    return {
        "tokens": model_turn.token_usage(state),
        "served_model": model_turn.served_model(message),
        "filtered": model_turn.filtered_categories(message),
        "tool_errors": _tool_error_codes(state),
        "comparator_outcome": state.get("comparator_outcome"),
        "meds_dropped_count": len(
            (state.get("command_payload") or {}).get("dropped") or []),
    }


def _turn_start(state: dict) -> int:
    """Where this turn's own units begin in the conversation's numbering."""
    stamped = state.get("replay_positions")
    if isinstance(stamped, int) and not isinstance(stamped, bool):
        return stamped
    return citations.citation_bound([], state.get("replayed_tool_calls") or [])


def _turn_signals(state: dict, guarded: dict, presentation: dict) -> dict:
    """The three safety and extraction facts about this turn, computed once."""
    flags = list(guarded["flags"])
    for flag in state.get("guardrail_flags") or []:
        if flag not in flags:
            flags.append(flag)
    if presentation.get("scope_suppressed"):
        flags.append("chart_synthesis_without_citations")
    return {
        "flags": flags,
        "comparator_outcome": state.get("comparator_outcome"),
        "meds_dropped_count": len(
            (state.get("command_payload") or {}).get("dropped") or []),
        "deterministic_turn": bool(
            state.get("zero_llm") or state.get("answer_in_surface")),
    }


def _signal_tags(signals: dict) -> list[str]:
    """The trace markers a non-clean turn carries, and nothing for a clean one."""
    tags: list[str] = []
    if signals["flags"]:
        tags.append("guardrail:rescued")
    if signals["comparator_outcome"] == routing.OUTCOME_EXTRACTION_DEGRADED:
        tags.append("comparator:degraded")
    if signals["meds_dropped_count"] > 0:
        tags.append("meds:dropped")
    return tags


def settle_state(state: dict[str, Any], *, prose: str | None = None) -> None:
    """Apply postprocess citation settlement onto turn state at the orchestrator boundary."""
    if state.get("citations_settled") or state.get("citation_display_map"):
        return
    resolved_prose = final_text(state) if prose is None else prose
    settled = answer_text.settle_answer(
        prose=resolved_prose,
        deterministic=state.get("deterministic_answer"),
        tool_calls=state.get("tool_calls") or [],
        replayed_tool_calls=state.get("replayed_tool_calls") or [],
        wants_literature=bool(state.get("wants_literature")),
        comparators=state.get("comparators") or [],
        fallback_literature=state.get("fallback_literature") or [],
        thread_literature=state.get("thread_literature") or [],
        evidence_state=state.get("evidence_state"),
        command=state.get("command"),
    )
    message = final_message(state)
    if message is not None and settled.prose is not None:
        message.content = settled.prose
    if settled.deterministic is not None:
        state["deterministic_answer"] = settled.deterministic
    if settled.display:
        state["citation_display_map"] = dict(settled.display)
    if settled.flags:
        state["guardrail_flags"] = [
            *(state.get("guardrail_flags") or []),
            *settled.flags,
        ]
    state["citations_settled"] = True


async def compose_success(
    question: str, state: dict, trace: str, *, want_follow_ups: bool = False,
    outpatient: bool = False, asked: Sequence[str] = (),
    steps: Sequence[str] = (),
) -> dict:
    """Guard the answer, compose the presentation, validate the payload."""
    is_outpatient = (
        state["is_outpatient"]
        if "is_outpatient" in state
        else encounter.current_is_outpatient()
    )
    effective_outpatient = outpatient or (is_outpatient is True)
    settle_state(state)
    text = state.get("deterministic_answer") or final_text(state)
    if not text and not state.get("answer_in_surface"):
        message = final_message(state)
        silent = model_turn.silent_refusal(message, outpatient=effective_outpatient)
        if silent is not None:
            logger.warning(
                "agent finished without text; serving an abstention trace=%s", trace,
            )
            text = silent
        else:
            code, sentence, reason = model_turn.classify(message)
            logger.error(
                "agent produced no final answer text trace=%s code=%s finish_reason=%s",
                trace, code, reason,
            )
            raise AgentAnswerUnavailable(sentence, code=code, finish_reason=reason)

    guarded = guard_answer(
        text, state["tool_calls"], state.get("replayed_tool_calls") or [],
        literature_replay=bool(state.get("wants_literature")),
        finish_reason=finish_reason(final_message(state)) if final_message(state) else None,
        state=state,
    )


    trimmed_calls = [
        {
            "name": tc["name"],
            "args": tc.get("args") or {},
            "response": tc["response"],
            "derivable": tc["name"] in RE_DERIVABLE_TOOLS,
        }
        for tc in state["tool_calls"]
    ]

    presentation = compose_presentation(
        question, guarded["answer"], trimmed_calls, state.get("command_payload"),
        state.get("command"),
        context_grounded=bool(state.get("manifest_answered")) or any(
            call.get("name") not in routing.LITERATURE_TOOLS
            for call in (state.get("replayed_tool_calls") or [])
        ),
        evidence=[*(state.get("replayed_tool_calls") or []),
                  *(state.get("tool_calls") or [])],
        evidence_state=state.get("evidence_state"),
        is_outpatient=is_outpatient,
        literature_replay=bool(state.get("wants_literature")),
        citation_map=state.get("citation_display_map") or {},
        comparators=state.get("comparators") or [],
        thread_literature=state.get("thread_literature") or [],
        comparison_degraded=(
            state.get("comparator_outcome") == routing.OUTCOME_EXTRACTION_DEGRADED
        ),
        fallback_literature=state.get("fallback_literature") or [],
        driver_question=bool(state.get("risk_driver_question")),
    )

    cited_records = [str(row.get("pmid") or "").strip()
                     for row in presentation.get("references") or []
                     if str(row.get("pmid") or "").strip()]
    cited_markers = {
        str(row["index"]): str(row["pmid"]).strip()
        for row in presentation.get("references") or []
        if str(row.get("pmid") or "").strip()
        and isinstance(row.get("index"), int)
        and not isinstance(row.get("index"), bool)
    }
    if cited_records:
        for call in trimmed_calls:
            if call["name"] not in routing.LITERATURE_TOOLS:
                continue
            response = call.get("response")
            if isinstance(response, dict) and "cited_pmids" not in response:
                stamped: dict[str, Any] = {"cited_pmids": cited_records}
                if cited_markers:
                    stamped["cited_markers"] = dict(cited_markers)
                call["response"] = {**response, **stamped}

    signals = _turn_signals(state, guarded, presentation)
    observability.set_trace_io(
        question,
        (presentation["answer"] or "").strip() or command_trace_output(state),
    )
    observability.record_turn_tools(
        state.get("tool_calls") or [],
        replayed=len(state.get("replayed_tool_calls") or []),
    )
    observability.record_presentation(presentation)
    observability.record_turn_signals(
        guardrail_flags=signals["flags"],
        comparator_outcome=signals["comparator_outcome"],
        meds_dropped_count=signals["meds_dropped_count"],
        deterministic_turn=signals["deterministic_turn"],
    )
    observability.stamp_trace_tags(
        observability.current_turn_span(), _signal_tags(signals))

    follow_ups = (
        followups.suggest(
            question,
            presentation["answer"],
            model=observability.MODEL_ID,
            scope=presentation.get("scope"),
            literature=bool(presentation.get("literature")),
            state=state,
            outpatient=effective_outpatient,
            asked=asked,
        )
        if want_follow_ups
        else []
    )
    if want_follow_ups:
        state["follow_ups"] = list(follow_ups)

    flags = signals["flags"]

    turn_start = _turn_start(state)
    display_map = (presentation.get("citation_map")
                   or state.get("citation_display_map") or {})
    replay_citation_map = {
        str(key): position - turn_start
        for key, position in display_map.items()
        if isinstance(position, int) and not isinstance(position, bool)
    }

    payload = {
        "question": question,
        "answer": presentation["answer"],
        "verified": bool(presentation["verified"])
        and "abstained_after_guard" not in flags,
        "guardrail_flags": flags,
        "tool_calls": trimmed_calls,
        "a2ui": presentation["a2ui"],
        "command": state.get("command"),
        "routed_to": None,
        "sources": presentation["sources"],
        "citation_map": replay_citation_map,
        "literature": presentation["literature"],
        "model": observability.MODEL_ID,
        "code_revision": observability.CODE_REVISION,
        "langfuse_trace_id": state.get("langfuse_trace_id") or "",
        "mcp_transport": MCP_TRANSPORT,
        "follow_ups": follow_ups,
        "scope": presentation.get("scope"),
        "references": presentation.get("references") or [],
        "steps": [str(step) for step in steps if str(step or "").strip()],
    }
    try:
        validate_agent_success(payload)
    except AgentResponseError:
        logger.error("agent produced a payload outside its success contract trace=%s", trace)
        raise AgentAnswerUnavailable(
            "The agent did not produce an answer. Please retry.",
            finish_reason=model_turn.finish_reason(final_message(state)),
        )

    return payload


class StageLog:
    """Collects the stages a chain run emitted, and when each one started."""

    def __init__(self, sink: Callable[[dict], None] | None = None,
                 intent: str | None = None):
        self.stages: list[dict] = []
        self._steps: list[str] = []
        self._sink = sink
        self._started = time.monotonic()
        self.intent = intent

    def __call__(self, event: dict) -> None:
        self.stages.append({
            "stage": event["stage"],
            "tool": event.get("tool"),
            "ms": self.duration_ms,
        })
        self._note_label(str(event.get("label") or ""))
        if self._sink is not None:
            self._sink(event)

    def _note_label(self, label: str) -> None:
        """Add one step, unless it repeats the one before it."""
        label = label.strip()
        if label and (not self._steps or self._steps[-1] != label):
            self._steps.append(label)

    def note(self, event: dict) -> None:
        """Record a step the route announces on the chain's behalf."""
        self._note_label(str(event.get("label") or ""))

    @property
    def steps(self) -> list[str]:
        """The ordered labels this run announced, as a fresh list."""
        return list(self._steps)

    @property
    def duration_ms(self) -> int:
        return int((time.monotonic() - self._started) * 1000)

    def record(self, trace: str, question: str, outcome: str, **kwargs) -> dict:
        """Emit the one record for this execution."""
        if not kwargs.get("langfuse_trace_id"):
            kwargs["langfuse_trace_id"] = observability.current_trace_id()
        record = observability.record_execution(
            trace=trace,
            question=question,
            stages=self.stages,
            duration_ms=self.duration_ms,
            outcome=outcome,
            intent=self.intent,
            **kwargs,
        )
        observability.record_turn_timing(
            ttft_ms=record.get("ttft_ms"),
            pre_llm_ms=record.get("pre_llm_ms"),
            llm_ttft_ms=record.get("llm_ttft_ms"),
            duration_ms=record.get("duration_ms"),
            trace_id=str(record.get("langfuse_trace_id") or ""),
        )
        return record


async def shutdown() -> None:
    """Release pooled HTTP transport clients and flush telemetry before worker exit."""
    await close_http_pools()
    observability.flush()


async def unserved_admission(parsed: dict, trace: str) -> dict | None:
    """Return a deterministic refusal envelope when `hadm_id` is not in the served cohort."""
    hadm = parsed.get("hadm_id")
    if hadm is None or is_served(hadm):
        return None
    with observability.observation(
        "turn.refused", trace_metadata=refusal_trace_metadata(parsed),
    ) as span:
        StageLog(intent=parsed.get("intent")).record(
            trace, parsed.get("question") or "", "refused",
            error="admission_not_found")
        payload = await compose_success(
            parsed.get("question") or "",
            {"deterministic_answer": ADMISSION_NOT_FOUND, "tool_calls": [],
             "command": None, "zero_llm": True},
            trace,
        )
        observability.set_trace_io(
            parsed.get("question") or "", ADMISSION_NOT_FOUND, span=span,
        )
        payload["langfuse_trace_id"] = (
            observability.span_trace_id(span) or observability.current_trace_id()
        )
    payload["guardrail_flags"] = list(payload.get("guardrail_flags") or []) + [
        "admission_not_found"
    ]
    payload["routed_to"] = "abstain"
    return payload


async def run_chain(
    parsed: dict,
    on_event=None,
    *,
    ask_fn,
    toolbox_fn,
    deadline: float,
) -> dict:
    """Run the graph under the wall-clock deadline, inside one MCP session."""
    forwarded_event = on_event
    if ask_fn is _REAL_ASK and on_event is not None:
        stages.emit(on_event, stages.planning_event(parsed.get("kind")))
        suppressed_initial_planning = False

        def _dedup_planning(event: dict) -> None:
            nonlocal suppressed_initial_planning
            if not suppressed_initial_planning and event.get("stage") == stages.STAGE_PLANNING:
                suppressed_initial_planning = True
                return
            on_event(event)

        forwarded_event = _dedup_planning

    async with asyncio.timeout(deadline):
        async with toolbox_fn() as box:
            observability.set_run_tag(parsed.get("run_tag"))
            context = ""
            is_outpatient: bool | None = None
            context_task: asyncio.Task[tuple[str, str | None]] | None = None
            turns = parsed["turns"]
            if parsed["kind"] == "literature":
                is_outpatient = None
            elif (
                ask_fn is _REAL_ASK
                and routing.is_command(parsed.get("kind"))
                and parsed.get("hadm_id") is not None
                and not turns
            ):
                context_task = asyncio.create_task(
                    admission_context.hydrate_with_encounter(box, parsed.get("hadm_id"))
                )
            else:
                context, enc_type = await admission_context.hydrate_with_encounter(
                    box, parsed.get("hadm_id")
                )
                is_outpatient = encounter.is_outpatient(enc_type)
            options: dict[str, Any] = {
                "question_kind": parsed["kind"],
                "hadm_id": parsed["hadm_id"],
                "topic": parsed["topic"],
                "on_event": forwarded_event,
                "turns": turns,
                "prose_stream": parsed["stream_prose"],
                "is_outpatient": is_outpatient,
            }
            if parsed.get("intent"):
                options["intent"] = parsed["intent"]
            if context:
                options["admission_context"] = context
            if context_task is not None:
                options["context_task"] = context_task

            try:
                state = await ask_fn(box, parsed["question"], **options)
            finally:
                if context_task is not None and not context_task.done():
                    context_task.cancel()
            if isinstance(state, dict):
                if context and not state.get("admission_context"):
                    state["admission_context"] = context
                if "is_outpatient" not in state:
                    state["is_outpatient"] = is_outpatient
            return state
