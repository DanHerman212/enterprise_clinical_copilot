"""The model client and the streaming turn that reads it back."""


import asyncio
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from langchain_core.messages import AIMessage, AIMessageChunk

from services.agent.engine import gateway
from services.agent.postprocess import answer
from services.agent.telemetry import stages
from services.agent.telemetry.stages import emit
from services.mcp.config import GEMINI_REASONING_EFFORT  # noqa: F401
from shared import model_outcomes

logger = logging.getLogger(__name__)

EGRESS_BUDGETS = gateway.EGRESS_BUDGETS

MODEL_TIMEOUT_SECONDS = EGRESS_BUDGETS.model_timeout_s

MODEL_MAX_RETRIES = EGRESS_BUDGETS.model_max_retries
MODEL_MAX_ATTEMPTS = gateway.MODEL_MAX_ATTEMPTS

CALL_PROFILE_DEFAULT = gateway.CALL_PROFILE_DEFAULT
CALL_PROFILE_LOW = gateway.CALL_PROFILE_LOW
CALL_PROFILE_MINIMAL = gateway.CALL_PROFILE_MINIMAL
CALL_PROFILE_ZERO = gateway.CALL_PROFILE_ZERO
CALL_PROFILE_FAILOVER = gateway.CALL_PROFILE_FAILOVER
CALL_PROFILES = gateway.CALL_PROFILES
call_profile = gateway.call_profile
failover_target = gateway.failover_target
resolved_thinking_level = gateway.resolved_thinking_level

FORMATTING_PROFILES: dict[str, str] = {
    "summarize": CALL_PROFILE_LOW,
    "meds": CALL_PROFILE_LOW,
    "labs": CALL_PROFILE_LOW,
    "literature": CALL_PROFILE_LOW,
}


def formatting_profile(wire: str | None) -> str:
    """The call profile this command's model work runs on; the default when it names none."""
    return FORMATTING_PROFILES.get(str(wire or ""), CALL_PROFILE_DEFAULT)


def build_llm(model: str, *, call_profile: str = CALL_PROFILE_DEFAULT):
    """The chat model for the served path, from the adapter."""
    return gateway.chat_model(
        model, safety_profile=gateway.SAFETY_SERVED, effort=gateway.EFFORT_SERVED,
        call_profile_name=call_profile,
    )


CLINICAL_SAFETY_SETTINGS = gateway.CLINICAL_SAFETY_SETTINGS


EXTRACTION_REASONING_EFFORT = gateway.EXTRACTION_REASONING_EFFORT


def build_extraction_llm(model: str, *, call_profile: str = CALL_PROFILE_DEFAULT):
    """The chat model for structured extraction over clinical text."""
    return gateway.chat_model(
        model, safety_profile=gateway.SAFETY_EXTRACTION,
        effort=gateway.EFFORT_EXTRACTION, call_profile_name=call_profile,
    )


def has_tool_call(chunk: AIMessageChunk) -> bool:
    """Whether this chunk carries any part of a tool call."""
    return bool(getattr(chunk, "tool_call_chunks", None))


STREAM_HEDGE_DELAY_S = EGRESS_BUDGETS.stream_hedge_delay_s
STREAM_FIRST_TOKEN_TIMEOUT_S = EGRESS_BUDGETS.stream_first_token_timeout_s
STREAM_HEARTBEAT_INTERVAL_S = EGRESS_BUDGETS.stream_heartbeat_interval_s
STREAM_CHUNK_TIMEOUT_S = EGRESS_BUDGETS.stream_chunk_timeout_s
FALLBACK_AINVOKE_TIMEOUT_S = EGRESS_BUDGETS.fallback_ainvoke_timeout_s
_DECLINE_PREFIX_BUFFER_CHARS = 32
LABEL_DELIBERATING_HEARTBEAT = "Still Reasoning on the Clinical Evidence"
LABEL_FALLBACK_RETRY = "Retrying Model Response"
LABEL_REGIONAL_FAILOVER = "Switching to Regional Backup Model"


class ModelTimeoutError(TimeoutError):
    """Bounded model-egress timeout carrying its source, budget, and elapsed time."""

    def __init__(
        self,
        message: str,
        *,
        timeout_source: str,
        budget_seconds: float,
        elapsed_seconds: float | None = None,
    ) -> None:
        super().__init__(message)
        self.timeout_source = timeout_source
        self.budget_seconds = budget_seconds
        self.elapsed_seconds = elapsed_seconds


def has_deliberation(chunk: Any) -> bool:
    """Whether `chunk` carries model reasoning/thought content (stream liveness)."""
    return bool(deliberation_text(chunk))


def deliberation_text(chunk: Any) -> str:
    """Extract concatenated model thought/reasoning text from a streamed chunk."""
    content = getattr(chunk, "content", None)
    if not isinstance(content, list):
        return ""
    parts: list[str] = []
    for block in content:
        if isinstance(block, dict) and (_is_deliberation(block) or block.get("thought") is True):
            for key in ("thinking", "text", "reasoning", "reasoning_content", "thought"):
                val = block.get(key)
                if isinstance(val, str) and val:
                    parts.append(val)
                    break
    return "".join(parts)


_HEADLINE_RE = re.compile(r"\*\*([^*]{4,60})\*\*")
_META_HEADLINE_WORDS = frozenset({
    "prompt", "instruction", "instructions", "guideline", "guidelines",
    "constraint", "constraints", "formatting", "rule", "rules", "system",
    "compliance", "adherence", "citation", "citations", "deliberation",
})


class ThoughtHeadlineExtractor:
    """Incremental extractor surfacing clean clinical thought headlines during reasoning."""

    def __init__(self) -> None:
        self._buffer: str = ""
        self._seen: set[str] = set()

    def feed(self, fragment: str) -> list[str]:
        if not fragment:
            return []
        self._buffer += fragment
        emitted: list[str] = []
        last_end = 0
        for match in _HEADLINE_RE.finditer(self._buffer):
            last_end = match.end()
            title = " ".join(match.group(1).split()).strip(" .:-")
            if not (4 <= len(title) <= 60):
                continue
            words = {w.lower().strip(".,:-()") for w in title.split()}
            if words & _META_HEADLINE_WORDS:
                continue
            key = title.lower()
            if key in self._seen:
                continue
            self._seen.add(key)
            emitted.append(title)
        if last_end:
            self._buffer = self._buffer[last_end:]
        elif len(self._buffer) > 256:
            # Keep only a tail that could hold an unclosed `**heading`
            idx = self._buffer.rfind("**")
            self._buffer = self._buffer[idx:] if idx != -1 else self._buffer[-64:]
        return emitted


@dataclass
class _StreamAttemptState:
    pieces: list[str] = field(default_factory=list)
    turn: AIMessageChunk | None = None
    seen_output: bool = False
    seen_thought: bool = False
    emitted_heartbeat: bool = False
    prefix_buf: list[str] = field(default_factory=list)
    decided_streaming: bool = False
    headlines: ThoughtHeadlineExtractor = field(default_factory=ThoughtHeadlineExtractor)


def _flush_immediate_piece(piece: str, state: _StreamAttemptState, on_event: Any) -> None:
    if state.decided_streaming:
        emit(on_event, stages.answer_delta_event(piece))
        return
    state.prefix_buf.append(piece)
    joined = "".join(state.prefix_buf)
    lstrip = joined.lstrip()
    if not lstrip:
        return
    safe_prefix = not lstrip.startswith(("{", "`")) or (
        len(lstrip) >= _DECLINE_PREFIX_BUFFER_CHARS and "evidence_found" not in lstrip
    )
    if safe_prefix:
        state.decided_streaming = True
        emit(on_event, stages.answer_delta_event(joined))
        state.prefix_buf.clear()


async def _close_stream_quietly(stream: Any) -> None:
    aclose = getattr(stream, "aclose", None)
    if not callable(aclose):
        return
    try:
        coro: Any = aclose()
        await coro
    except Exception as exc:  # noqa: BLE001 — ignore stream close errors
        logger.debug("Ignoring stream close error: %s", exc)


def _consume_deliberation_chunk(chunk: Any, state: _StreamAttemptState, on_event: Any) -> None:
    thought = deliberation_text(chunk)
    if not thought:
        return
    state.seen_thought = True
    if on_event is None or state.seen_output:
        return
    for title in state.headlines.feed(thought):
        emit(on_event, stages.reviewing_event(label=title))


def _consume_stream_chunk(
    chunk: Any,
    state: _StreamAttemptState,
    on_event: Any,
    *,
    immediate: bool,
) -> None:
    state.turn = chunk if state.turn is None else state.turn + chunk
    piece = text_of(chunk.content)
    if piece or has_tool_call(chunk) or bool(getattr(chunk, "tool_calls", None)):
        state.seen_output = True
    else:
        _consume_deliberation_chunk(chunk, state, on_event)
    if piece:
        state.pieces.append(piece)
        if immediate:
            _flush_immediate_piece(piece, state, on_event)


async def _cancel_task_quietly(task: asyncio.Task[Any]) -> None:
    if task.done():
        return
    task.cancel()
    try:
        await task
    except (asyncio.CancelledError, StopAsyncIteration):
        pass
    except Exception as exc:  # noqa: BLE001 — ignore cleanup errors on cancelled stream
        logger.debug("Ignoring cancelled stream task error: %s", exc)


def _first_token_timeout_error(
    source: str,
    timeout: float,
    elapsed: float,
) -> ModelTimeoutError:
    return ModelTimeoutError(
        f"model stream timed out ({source}) after {elapsed:.1f}s (budget {timeout:.0f}s)",
        timeout_source=source,
        budget_seconds=timeout,
        elapsed_seconds=elapsed,
    )


async def _wait_for_task_with_heartbeat(
    task: asyncio.Task[Any],
    *,
    wait_limit_s: float,
    heartbeat_interval_s: float,
    on_heartbeat: Callable[[], None] | None,
) -> bool:
    """Wait up to `wait_limit_s` for `task`, firing `on_heartbeat` after `heartbeat_interval_s`."""
    if on_heartbeat is not None and 0 < heartbeat_interval_s < wait_limit_s:
        started = time.monotonic()
        done, _ = await asyncio.wait({task}, timeout=heartbeat_interval_s)
        if task in done:
            return False
        on_heartbeat()
        remaining = max(wait_limit_s - (time.monotonic() - started), 0.001)
        await asyncio.wait({task}, timeout=remaining)
        return True
    await asyncio.wait({task}, timeout=wait_limit_s)
    return False


async def _acquire_single_stream(
    stream: Any,
    first_task: asyncio.Task[Any],
    *,
    started: float,
    first_token_timeout_s: float,
    heartbeat_interval_s: float,
    on_heartbeat: Callable[[], None] | None,
    timeout_source: str,
) -> tuple[Any, Any]:
    remaining = first_token_timeout_s
    if on_heartbeat is not None and 0 < heartbeat_interval_s < first_token_timeout_s:
        done, _ = await asyncio.wait({first_task}, timeout=heartbeat_interval_s)
        if first_task in done:
            try:
                return stream, first_task.result()
            except BaseException:
                await _close_stream_quietly(stream)
                raise
        on_heartbeat()
        remaining = max(first_token_timeout_s - (time.monotonic() - started), 0.001)
    try:
        chunk = await asyncio.wait_for(first_task, timeout=remaining)
        return stream, chunk
    except TimeoutError as exc:
        await _cancel_task_quietly(first_task)
        await _close_stream_quietly(stream)
        raise _first_token_timeout_error(
            timeout_source, first_token_timeout_s, time.monotonic() - started
        ) from exc
    except BaseException:
        await _close_stream_quietly(stream)
        raise


async def _finish_hedged_winner(
    winner_task: asyncio.Task[Any],
    winner_stream: Any,
    loser_task: asyncio.Task[Any],
    loser_stream: Any,
    *,
    started: float,
    hedge_won: bool,
) -> tuple[Any, Any]:
    await _cancel_task_quietly(loser_task)
    await _close_stream_quietly(loser_stream)
    if hedge_won:
        logger.info(
            "speculative same-model hedge won first-chunk race in %.2fs",
            time.monotonic() - started,
        )
    return winner_stream, winner_task.result()


async def _race_hedged_streams(
    primary_stream: Any,
    primary_task: asyncio.Task[Any],
    hedge_stream: Any,
    hedge_task: asyncio.Task[Any],
    *,
    started: float,
    first_token_timeout_s: float,
    timeout_source: str,
) -> tuple[Any, Any]:
    deadline = started + first_token_timeout_s
    legs: dict[asyncio.Task[Any], tuple[Any, bool]] = {
        primary_task: (primary_stream, False),
        hedge_task: (hedge_stream, True),
    }
    last_exc: BaseException | None = None
    while legs:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        done, _ = await asyncio.wait(
            set(legs), timeout=remaining, return_when=asyncio.FIRST_COMPLETED
        )
        if not done:
            break
        for task in done:
            stream, is_hedge = legs.pop(task)
            exc = task.exception()
            if exc is None:
                loser_task, (loser_stream, _) = next(iter(legs.items()), (None, (None, False)))
                if loser_task is not None:
                    return await _finish_hedged_winner(
                        task, stream, loser_task, loser_stream,
                        started=started, hedge_won=is_hedge,
                    )
                if is_hedge:
                    logger.info(
                        "speculative same-model hedge won first-chunk race in %.2fs",
                        time.monotonic() - started,
                    )
                return stream, task.result()
            await _close_stream_quietly(stream)
            last_exc = exc

    for task, (stream, _) in legs.items():
        await _cancel_task_quietly(task)
        await _close_stream_quietly(stream)
    if last_exc is not None and not legs:
        raise last_exc
    raise _first_token_timeout_error(
        timeout_source, first_token_timeout_s, time.monotonic() - started
    )


async def acquire_first_chunk_hedged(
    open_stream: Callable[[], Any],
    *,
    first_token_timeout_s: float,
    hedge_delay_s: float,
    heartbeat_interval_s: float = 0.0,
    on_heartbeat: Callable[[], None] | None = None,
    enable_hedge: bool = True,
    timeout_source: str = "stream_first_token_timeout",
) -> tuple[Any, Any]:
    """Open `open_stream()` and acquire its first chunk, launching one speculative hedge on 0-byte stall."""
    started = time.monotonic()
    primary_stream = open_stream()
    primary_task: asyncio.Task[Any] = asyncio.ensure_future(primary_stream.__anext__())
    if not (enable_hedge and 0 < hedge_delay_s < first_token_timeout_s):
        return await _acquire_single_stream(
            primary_stream,
            primary_task,
            started=started,
            first_token_timeout_s=first_token_timeout_s,
            heartbeat_interval_s=heartbeat_interval_s,
            on_heartbeat=on_heartbeat,
            timeout_source=timeout_source,
        )

    emitted_heartbeat = await _wait_for_task_with_heartbeat(
        primary_task,
        wait_limit_s=hedge_delay_s,
        heartbeat_interval_s=heartbeat_interval_s,
        on_heartbeat=on_heartbeat,
    )
    if primary_task.done():
        exc = primary_task.exception()
        if exc is None:
            return primary_stream, primary_task.result()
        await _close_stream_quietly(primary_stream)
        raise exc

    if not emitted_heartbeat and on_heartbeat is not None and 0 < heartbeat_interval_s <= hedge_delay_s:
        on_heartbeat()
    logger.warning(
        "stream 0-byte stall after %.1fs; launching speculative same-model hedge",
        time.monotonic() - started,
    )
    hedge_stream = open_stream()
    hedge_task: asyncio.Task[Any] = asyncio.ensure_future(hedge_stream.__anext__())
    return await _race_hedged_streams(
        primary_stream,
        primary_task,
        hedge_stream,
        hedge_task,
        started=started,
        first_token_timeout_s=first_token_timeout_s,
        timeout_source=timeout_source,
    )


async def _await_stream_chunk(
    stream: Any,
    timeout: float,
    state: _StreamAttemptState,
    on_event: Any,
) -> Any:
    started = time.monotonic()
    waiting_first = not (state.seen_output or state.seen_thought)
    source = "stream_first_token_timeout" if waiting_first else "stream_chunk_timeout"
    next_task: asyncio.Task[Any] = asyncio.ensure_future(stream.__anext__())
    remaining = timeout
    if (
        waiting_first
        and not state.emitted_heartbeat
        and 0 < STREAM_HEARTBEAT_INTERVAL_S < timeout
    ):
        done, _ = await asyncio.wait({next_task}, timeout=STREAM_HEARTBEAT_INTERVAL_S)
        if next_task in done:
            return next_task.result()
        state.emitted_heartbeat = True
        emit(on_event, stages.reviewing_event(label=LABEL_DELIBERATING_HEARTBEAT))
        remaining = max(timeout - (time.monotonic() - started), 0.001)
    try:
        return await asyncio.wait_for(next_task, timeout=remaining)
    except TimeoutError as exc:
        await _cancel_task_quietly(next_task)
        elapsed = time.monotonic() - started
        raise _first_token_timeout_error(source, timeout, elapsed) from exc


async def _read_stream_attempt(
    llm: Any,
    messages: Any,
    state: _StreamAttemptState,
    on_event: Any,
    *,
    immediate: bool,
    enable_hedge: bool = True,
) -> None:
    def _emit_heartbeat() -> None:
        state.emitted_heartbeat = True
        emit(on_event, stages.reviewing_event(label=LABEL_DELIBERATING_HEARTBEAT))

    stream = None
    try:
        try:
            stream, first_chunk = await acquire_first_chunk_hedged(
                lambda: llm.astream(messages).__aiter__(),
                first_token_timeout_s=STREAM_FIRST_TOKEN_TIMEOUT_S,
                hedge_delay_s=STREAM_HEDGE_DELAY_S,
                heartbeat_interval_s=STREAM_HEARTBEAT_INTERVAL_S,
                on_heartbeat=_emit_heartbeat,
                enable_hedge=enable_hedge,
            )
        except StopAsyncIteration:
            return
        _consume_stream_chunk(first_chunk, state, on_event, immediate=immediate)
        while True:
            timeout = (
                STREAM_FIRST_TOKEN_TIMEOUT_S
                if not (state.seen_output or state.seen_thought)
                else STREAM_CHUNK_TIMEOUT_S
            )
            try:
                chunk = await _await_stream_chunk(stream, timeout, state, on_event)
            except StopAsyncIteration:
                break
            _consume_stream_chunk(chunk, state, on_event, immediate=immediate)
    finally:
        if stream is not None:
            await _close_stream_quietly(stream)


async def _bounded_ainvoke(
    llm: Any,
    messages: Any,
    on_event: Any,
    *,
    timeout_source: str,
    timeout_label: str,
) -> AIMessage:
    started = time.monotonic()
    try:
        reply = await asyncio.wait_for(
            llm.ainvoke(messages), timeout=FALLBACK_AINVOKE_TIMEOUT_S
        )
    except TimeoutError as timeout_exc:
        elapsed = time.monotonic() - started
        raise ModelTimeoutError(
            f"{timeout_label} timed out after {elapsed:.1f}s "
            f"(budget {FALLBACK_AINVOKE_TIMEOUT_S:.0f}s)",
            timeout_source=timeout_source,
            budget_seconds=FALLBACK_AINVOKE_TIMEOUT_S,
            elapsed_seconds=elapsed,
        ) from timeout_exc
    gateway.stamp(reply)
    if not (has_tool_call(reply) or bool(getattr(reply, "tool_calls", None))):
        piece = text_of(getattr(reply, "content", None))
        if piece and '"evidence_found"' not in piece:
            emit(on_event, stages.answer_delta_event(piece))
    return reply


async def _fallback_ainvoke(
    llm: Any,
    messages: Any,
    on_event: Any,
    kind: str,
    exc: Exception,
) -> AIMessage:
    logger.warning(
        "streamed_turn stalled or failed (%s) before visible output (%s); "
        "falling back once to bounded ainvoke",
        kind,
        exc,
    )
    emit(on_event, stages.reviewing_event(label=LABEL_FALLBACK_RETRY))
    return await _bounded_ainvoke(
        llm,
        messages,
        on_event,
        timeout_source="fallback_ainvoke_timeout",
        timeout_label="fallback ainvoke",
    )


async def _run_regional_failover(
    failover_factory: Callable[[], Any],
    messages: Any,
    on_event: Any,
    kind: str,
    exc: Exception,
    *,
    immediate: bool,
) -> AIMessage:
    elapsed_primary = getattr(exc, "elapsed_seconds", None)
    logger.warning(
        "streamed_turn failing over to regional backup (trigger=%s elapsed=%s error=%s)",
        kind,
        f"{elapsed_primary:.1f}s" if isinstance(elapsed_primary, (int, float)) else "n/a",
        exc,
    )
    emit(on_event, stages.reviewing_event(label=LABEL_REGIONAL_FAILOVER))
    backup_llm = failover_factory()
    if not callable(getattr(backup_llm, "astream", None)):
        return await _bounded_ainvoke(
            backup_llm,
            messages,
            on_event,
            timeout_source="regional_failover_timeout",
            timeout_label="regional failover ainvoke",
        )
    started = time.monotonic()
    state = _StreamAttemptState()
    try:
        await asyncio.wait_for(
            _read_stream_attempt(
                backup_llm,
                messages,
                state,
                on_event,
                immediate=immediate,
                enable_hedge=False,
            ),
            timeout=FALLBACK_AINVOKE_TIMEOUT_S,
        )
    except TimeoutError as timeout_exc:
        elapsed = time.monotonic() - started
        raise ModelTimeoutError(
            f"regional failover stream timed out after {elapsed:.1f}s "
            f"(budget {FALLBACK_AINVOKE_TIMEOUT_S:.0f}s)",
            timeout_source="regional_failover_timeout",
            budget_seconds=FALLBACK_AINVOKE_TIMEOUT_S,
            elapsed_seconds=elapsed,
        ) from timeout_exc
    if state.turn is None:
        raise RuntimeError("the regional failover model returned no chunks")
    gateway.stamp(state.turn)
    _emit_buffered_prose(state, on_event, immediate=immediate)
    return state.turn


async def _recover_stream_error(
    llm: Any,
    messages: Any,
    on_event: Any,
    exc: Exception,
    *,
    attempt: int,
    seen_output: bool,
    immediate: bool = False,
    failover_factory: Callable[[], Any] | None = None,
) -> AIMessage | None:
    if seen_output:
        raise exc
    kind = gateway.classify_error(exc)
    timed_out = isinstance(exc, (TimeoutError, asyncio.TimeoutError))
    transient = kind in (gateway.TRANSPORT, gateway.CAPACITY)
    if failover_factory is not None and (timed_out or transient):
        return await _run_regional_failover(
            failover_factory,
            messages,
            on_event,
            kind,
            exc,
            immediate=immediate,
        )
    if attempt == 0 and not timed_out and transient:
        logger.warning(
            "streamed_turn hit transient %s before visible output; retrying once: %s",
            kind,
            exc,
        )
        await asyncio.sleep(2.0)
        return None
    if (timed_out or transient) and callable(getattr(llm, "ainvoke", None)):
        return await _fallback_ainvoke(llm, messages, on_event, kind, exc)
    raise exc


def _emit_buffered_prose(
    state: _StreamAttemptState,
    on_event: Any,
    *,
    immediate: bool,
) -> None:
    if state.turn is None or has_tool_call(state.turn):
        return
    if immediate and state.prefix_buf:
        leftover = "".join(state.prefix_buf)
        if "evidence_found" not in leftover:
            emit(on_event, stages.answer_delta_event(leftover))
        return
    if not immediate:
        for piece in state.pieces:
            emit(on_event, stages.answer_delta_event(piece))


async def streamed_turn(
    llm,
    messages,
    on_event,
    *,
    immediate: bool = False,
    failover_factory: Callable[[], Any] | None = None,
) -> AIMessage:
    """Stream one model turn, holding prose until completion unless `immediate=True`."""
    state = _StreamAttemptState()
    for attempt in range(2):
        state = _StreamAttemptState()
        try:
            await _read_stream_attempt(llm, messages, state, on_event, immediate=immediate)
            break
        except Exception as exc:  # noqa: BLE001 — _recover_stream_error classifies, retries, or re-raises
            fallback = await _recover_stream_error(
                llm,
                messages,
                on_event,
                exc,
                attempt=attempt,
                seen_output=state.seen_output,
                immediate=immediate,
                failover_factory=failover_factory,
            )
            if fallback is not None:
                return fallback

    if state.turn is None:
        raise RuntimeError("the model returned no chunks")

    gateway.stamp(state.turn)
    _emit_buffered_prose(state, on_event, immediate=immediate)
    return state.turn


OK = "ok"
TRUNCATED = "truncated"
REFUSED = "refused"
UNKNOWN = "unknown"

UNKNOWN_SENTENCE = "The agent did not produce an answer. Please retry."
TRUNCATED_SENTENCE = (
    "The answer was cut off before it was complete. Please retry."
)


def metadata(message: Any) -> dict:
    """The response metadata of a message, or an empty mapping."""
    return dict(getattr(message, "response_metadata", None) or {})


def finish_reason(message: Any) -> str | None:
    """The model's own reason for stopping, upper-cased, or None if unreported."""
    return model_outcomes.native_reason(message)


def blocked_reason(message: Any) -> str | None:
    """Why the prompt was blocked, or None when the prompt reached the model."""
    return model_outcomes.prompt_block_reason(message)


def safety_ratings(message: Any) -> list[dict]:
    """The per-category scores the provider returned, when it returned any."""
    return model_outcomes.safety_ratings(message)


def filtered_categories(message: Any) -> list[str] | None:
    """Which content-filter categories this response was flagged for."""
    return list(model_outcomes.blocked_categories(message)) or None


def served_model(message: Any) -> str | None:
    """The model version that answered, as opposed to the one we asked for."""
    name = metadata(message).get("model_name")
    return str(name) if name else None


def token_usage(state: dict) -> dict[str, int | None] | None:
    """The tokens this execution was billed for, summed over its model turns."""
    totals = {"input": 0, "output": 0, "total": 0}
    reported = False
    thinking = 0
    cached = 0
    thinking_reported = False
    cached_reported = False
    for message in state.get("messages") or []:
        usage = getattr(message, "usage_metadata", None)
        if not usage:
            continue
        reported = True
        totals["input"] += usage.get("input_tokens") or 0
        totals["output"] += usage.get("output_tokens") or 0
        totals["total"] += usage.get("total_tokens") or 0
        output_details = usage.get("output_token_details")
        if isinstance(output_details, dict):
            thinking_reported = True
            thinking += output_details.get("reasoning") or 0
        input_details = usage.get("input_token_details")
        if isinstance(input_details, dict):
            cached_reported = True
            cached += input_details.get("cache_read") or 0
    if not reported:
        return None
    return {
        **totals,
        "thinking": thinking if thinking_reported else None,
        "cached": cached if cached_reported else None,
    }


def outcome(message: Any) -> str:
    """What happened to this turn: ok, truncated, refused or unknown."""
    result = model_outcomes.read(message)
    if result.refused:
        return REFUSED
    if result.truncated:
        return TRUNCATED
    if result.outcome == model_outcomes.STOP:
        return OK
    return UNKNOWN


def refusal_sentence(message: Any) -> str:
    """What to tell a caller whose request was refused."""
    reason = blocked_reason(message) or finish_reason(message) or "unspecified"
    return (
        f"The model declined to answer this request ({reason}). "
        "Asking it again in the same way will not change the outcome."
    )


def silent_refusal(message: Any, *, outpatient: bool = False) -> str | None:
    """The sentence to serve when the model finished cleanly without speaking."""
    if finish_reason(message) != "STOP":
        return None
    if blocked_reason(message) is not None:
        return None
    return answer.silent_turn_sentence(outpatient=outpatient)


def classify(message: Any) -> tuple[str, str, str | None]:
    """Describe a turn that produced no answer."""
    reason = finish_reason(message)
    kind = outcome(message)
    if kind == REFUSED:
        return "answer_refused", refusal_sentence(message), reason
    if kind == TRUNCATED:
        return "answer_truncated", TRUNCATED_SENTENCE, reason
    return "answer_unavailable", UNKNOWN_SENTENCE, reason


def text_of(content: Any) -> str:
    """The text in a message's `content`, whether it is a string or blocks."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        pieces: list[str] = []
        for block in content:
            if isinstance(block, str):
                pieces.append(block)
            elif isinstance(block, dict):
                if _is_deliberation(block):
                    continue
                text = block.get("text")
                if isinstance(text, str):
                    pieces.append(text)
            else:
                pieces.append(str(block))
        return "".join(pieces)
    return ""


_DELIBERATION_BLOCK_TYPES = frozenset({
    "thinking", "reasoning", "reasoning_content", "redacted_thinking", "thought",
    "thought_signature", "analysis",
})


def _is_deliberation(block: dict) -> bool:
    return str(block.get("type") or "").strip().lower() in _DELIBERATION_BLOCK_TYPES
