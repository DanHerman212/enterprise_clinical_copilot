"""The model client and the streaming turn that reads it back."""


import asyncio
from collections.abc import Mapping
from dataclasses import dataclass
import inspect
import logging
import random
import re
from typing import Any, Callable

from langchain_core.messages import AIMessage, AIMessageChunk

from services.agent.engine import gateway
from services.agent.postprocess import answer
from services.agent.telemetry import observability, stages
from services.agent.telemetry.stages import emit
from shared import model_outcomes

logger = logging.getLogger(__name__)

GEMINI_MODEL = gateway.GEMINI_MODEL
HELPER_MODEL = gateway.HELPER_MODEL
FAST_COMMAND_MODEL = gateway.FAST_COMMAND_MODEL
AGENT_MODEL = gateway.AGENT_MODEL
GEMINI_MAX_OUTPUT_TOKENS = gateway.GEMINI_MAX_OUTPUT_TOKENS
GEMINI_REASONING_EFFORT = gateway.GEMINI_REASONING_EFFORT

MODEL_TIMEOUT_SECONDS = gateway.MODEL_TIMEOUT_SECONDS

MODEL_MAX_RETRIES = gateway.MODEL_MAX_RETRIES
MODEL_MAX_ATTEMPTS = gateway.MODEL_MAX_ATTEMPTS

CALL_PROFILE_DEFAULT = gateway.CALL_PROFILE_DEFAULT
CALL_PROFILE_LOW = gateway.CALL_PROFILE_LOW
CALL_PROFILE_MINIMAL = gateway.CALL_PROFILE_MINIMAL
CALL_PROFILE_ZERO = gateway.CALL_PROFILE_ZERO
resolved_thinking_level = gateway.resolved_thinking_level

FAST_COMMANDS: frozenset[str] = frozenset({"summarize", "meds", "labs"})

FORMATTING_PROFILES: dict[str, str] = {
    "summarize": CALL_PROFILE_LOW,
    "meds": CALL_PROFILE_LOW,
    "labs": CALL_PROFILE_LOW,
    "literature": CALL_PROFILE_LOW,
}


def command_model_and_profile(
    wire: str | None, model: str | None = None
) -> tuple[str, str]:
    """Return `(effective_model, call_profile)` for a command route."""
    key = str(wire or "")
    target = model or GEMINI_MODEL
    if key in FAST_COMMANDS and target == GEMINI_MODEL:
        return FAST_COMMAND_MODEL, CALL_PROFILE_ZERO
    return target, FORMATTING_PROFILES.get(key, CALL_PROFILE_DEFAULT)


def formatting_profile(wire: str | None, *, model: str | None = None) -> str:
    """The call profile this command's model work runs on; the default when it names none."""
    _effective_model, profile = command_model_and_profile(wire, model=model)
    return profile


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


STREAM_FIRST_TOKEN_TIMEOUT_S = 18.0
STREAM_CHUNK_TIMEOUT_S = 25.0
FALLBACK_AINVOKE_TIMEOUT_S = 30.0
_RETRY_BASE_SECONDS = 1.5
_RETRY_MAX_SECONDS = 20.0
_DECLINE_PREFIX_BUFFER_CHARS = 32


def _invoke_retry_hook(on_retry: Any, attempt: int, exc: BaseException, delay: float) -> Any:
    try:
        params = list(inspect.signature(on_retry).parameters.values())
    except (TypeError, ValueError):
        return on_retry(attempt, exc, delay)
    if any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params):
        return on_retry(attempt, exc, delay)
    positional = [
        p for p in params
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    if len(positional) == 0:
        return on_retry()
    if len(positional) == 1:
        return on_retry(attempt)
    if len(positional) == 2:
        return on_retry(attempt, delay)
    return on_retry(attempt, exc, delay)


async def ainvoke_with_retry(
    llm: Any,
    messages: Any,
    *,
    config: dict[str, Any] | None = None,
    timeout_s: float | None = None,
    on_retry: Any = None,
    max_attempts: int = 3,
) -> Any:
    """Invoke `llm.ainvoke` with capacity-backoff retry and optional per-attempt timeout."""
    attempts = max(1, int(max_attempts))
    for attempt in range(1, attempts + 1):
        try:
            coro = (
                llm.ainvoke(messages)
                if config is None
                else llm.ainvoke(messages, config=config)
            )
            if timeout_s is not None:
                return await asyncio.wait_for(coro, timeout=timeout_s)
            return await coro
        except Exception as exc:
            if attempt >= attempts or gateway.classify_error(exc) != gateway.CAPACITY:
                raise
            ceiling = min(_RETRY_BASE_SECONDS * (2 ** (attempt - 1)), _RETRY_MAX_SECONDS)
            delay = ceiling * (0.5 + random.random())
            if on_retry is not None:
                maybe = _invoke_retry_hook(on_retry, attempt, exc, delay)
                if inspect.isawaitable(maybe):
                    await maybe
            logger.warning(
                "model ainvoke hit capacity (attempt %d/%d); retrying in %.1fs: %s",
                attempt, attempts, delay, exc,
            )
            await asyncio.sleep(delay)
    raise AssertionError("unreachable: loop returns or raises")


def _primary_model_name(llm: Any) -> str | None:
    gp = getattr(llm, "gateway_profile", None)
    return getattr(gp, "name", None) or gateway._declared_model(llm)


def _build_backup_llm(llm: Any) -> Any | None:
    """Return a backup `HELPER_MODEL` client with matching tool bindings, or None if ineligible."""
    primary_name = _primary_model_name(llm)
    if not primary_name or primary_name != GEMINI_MODEL or primary_name == HELPER_MODEL:
        return None
    backup = build_llm(HELPER_MODEL, call_profile=CALL_PROFILE_LOW)
    bound_tools = getattr(llm, "_bound_tools", None)
    if bound_tools is not None:
        tools_seq, tool_kwargs = bound_tools
        backup = backup.bind_tools(list(tools_seq), **tool_kwargs)
    else:
        kwargs = getattr(llm, "kwargs", None)
        if isinstance(kwargs, dict) and "tools" in kwargs:
            backup = backup.bind(
                **{k: v for k, v in kwargs.items() if k in ("tools", "tool_choice")}
            )
    return backup


async def ainvoke_with_failover(
    llm: Any,
    messages: Any,
    *,
    config: dict[str, Any] | None = None,
    timeout_s: float = FALLBACK_AINVOKE_TIMEOUT_S,
    max_attempts: int = 2,
    on_event: Any = None,
) -> Any:
    """Invoke `llm` with capacity retry, failing over to `HELPER_MODEL` on timeout/capacity/transport."""
    primary_name = _primary_model_name(llm)
    attempts = 1 if not primary_name else max_attempts
    try:
        return await ainvoke_with_retry(
            llm,
            messages,
            config=config,
            timeout_s=timeout_s,
            max_attempts=attempts,
        )
    except Exception as exc:
        kind = gateway.classify_error(exc)
        timed_out = isinstance(exc, (TimeoutError, asyncio.TimeoutError))
        if not (timed_out or kind in (gateway.CAPACITY, gateway.TRANSPORT)):
            raise
        backup = _build_backup_llm(llm)
        if backup is None:
            raise
        logger.warning(
            "Primary model %s failed (%s); failing over to %s: %s",
            GEMINI_MODEL,
            "timeout" if timed_out else kind,
            HELPER_MODEL,
            exc,
        )
        if on_event is not None:
            emit(on_event, stages.reviewing_event(label="Finalizing Clinical Synthesis"))
        reply = await ainvoke_with_retry(
            backup,
            messages,
            config=config,
            timeout_s=timeout_s,
            max_attempts=2,
        )
        meta = getattr(reply, "response_metadata", None)
        if not isinstance(meta, dict):
            meta = dict(meta) if isinstance(meta, Mapping) else {}
            try:
                reply.response_metadata = meta
            except Exception:  # noqa: BLE001
                meta = None
        if isinstance(meta, dict):
            meta.setdefault("model_name", HELPER_MODEL)
            meta["fallback_from"] = GEMINI_MODEL
        try:
            observability.stamp_trace_tags(
                observability.current_turn_span(),
                [f"model_failover:{HELPER_MODEL}"],
            )
        except Exception:  # noqa: BLE001 — tracing never breaks failover
            pass
        return reply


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


_HEADLINE_RE = re.compile(
    r"\*\*([^*]{4,80})\*\*|^[ \t]*#{2,3}[ \t]+(.{4,80})$",
    re.MULTILINE,
)
_META_HEADLINE_WORDS = frozenset({
    "prompt", "instruction", "instructions",
    "constraint", "constraints", "formatting",
    "compliance", "adherence", "deliberation",
})
_THOUGHT_MILESTONES: tuple[tuple[int, int, str], ...] = (
    (80, 0, "Analyzing Clinical Evidence"),
    (300, 1, "Synthesizing Clinical Findings"),
    (650, 2, "Drafting Grounded Response"),
)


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
            raw = match.group(1) or match.group(2) or ""
            title = " ".join(raw.split()).strip(" .:-*")
            if not (4 <= len(title) <= 80):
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
            # Keep only a tail that could hold an unclosed `**heading` or `#` heading
            idx = max(self._buffer.rfind("**"), self._buffer.rfind("\n#"))
            self._buffer = self._buffer[idx:] if idx != -1 else self._buffer[-64:]
        return emitted


@dataclass
class StreamProgress:
    """Mutable progress state updated in place as `consume_stream` reads chunks."""

    seen_output: bool = False
    seen_thought: bool = False


async def consume_stream(
    llm: Any,
    messages: list[Any],
    *,
    config: dict[str, Any] | None = None,
    first_token_timeout: float = STREAM_FIRST_TOKEN_TIMEOUT_S,
    chunk_timeout: float = STREAM_CHUNK_TIMEOUT_S,
    on_text: Callable[[str], None] | None = None,
    on_thought: Callable[[str], None] | None = None,
    track_tool_calls: bool = False,
    progress: StreamProgress | None = None,
) -> Any:
    """Drain `llm.astream`, invoking `on_text`/`on_thought` while tracking liveness timeouts."""
    state = progress if progress is not None else StreamProgress()
    turn: Any = None
    headlines = ThoughtHeadlineExtractor()
    thought_chars = 0
    headlines_count = 0
    emitted_milestones: set[str] = set()
    raw_stream = llm.astream(messages) if config is None else llm.astream(messages, config=config)
    stream = raw_stream.__aiter__()
    try:
        while True:
            try:
                timeout = (
                    first_token_timeout
                    if not (state.seen_output or state.seen_thought)
                    else chunk_timeout
                )
                chunk = await asyncio.wait_for(stream.__anext__(), timeout=timeout)
            except StopAsyncIteration:
                break
            turn = chunk if turn is None else turn + chunk
            piece = text_of(chunk.content)
            has_tools = track_tool_calls and (
                has_tool_call(chunk) or bool(getattr(chunk, "tool_calls", None))
            )
            if piece or has_tools:
                state.seen_output = True
            else:
                thought = deliberation_text(chunk)
                if thought:
                    state.seen_thought = True
                    thought_chars += len(thought)
                    if on_thought is not None and not state.seen_output:
                        new_headlines = headlines.feed(thought)
                        for title in new_headlines:
                            headlines_count += 1
                            on_thought(title)
                        if not new_headlines:
                            for min_chars, max_headlines, label in _THOUGHT_MILESTONES:
                                if (
                                    thought_chars >= min_chars
                                    and headlines_count <= max_headlines
                                    and label not in emitted_milestones
                                ):
                                    emitted_milestones.add(label)
                                    on_thought(label)
            if piece and on_text is not None:
                on_text(piece)
    finally:
        aclose = getattr(stream, "aclose", None)
        if callable(aclose):
            try:
                await aclose()
            except Exception:  # noqa: BLE001 — ignore stream close errors
                pass
    return turn


async def streamed_turn(
    llm,
    messages,
    on_event,
    *,
    immediate: bool = False,
    emit_deltas: bool = True,
    config: dict[str, Any] | None = None,
) -> AIMessage:
    """Stream one model turn, holding prose until completion unless `immediate=True`."""
    pieces: list[str] = []
    turn: AIMessageChunk | None = None
    prefix_buf: list[str] = []
    decided_streaming = False

    def _flush_immediate(piece: str) -> None:
        nonlocal decided_streaming
        if not emit_deltas:
            return
        if decided_streaming:
            emit(on_event, stages.answer_delta_event(piece))
            return
        prefix_buf.append(piece)
        joined = "".join(prefix_buf)
        lstrip = joined.lstrip()
        if not lstrip:
            return
        if not lstrip.startswith(("{", "`")):
            decided_streaming = True
            emit(on_event, stages.answer_delta_event(joined))
            prefix_buf.clear()
        elif len(lstrip) >= _DECLINE_PREFIX_BUFFER_CHARS and "evidence_found" not in lstrip:
            decided_streaming = True
            emit(on_event, stages.answer_delta_event(joined))
            prefix_buf.clear()

    def _turn_has_tools() -> bool:
        return turn is not None and (
            has_tool_call(turn) or bool(getattr(turn, "tool_calls", None))
        )

    def _on_text(piece: str) -> None:
        pieces.append(piece)
        if emit_deltas and immediate and not _turn_has_tools():
            _flush_immediate(piece)

    def _on_thought(title: str) -> None:
        if on_event is not None:
            emit(on_event, stages.reviewing_event(label=title))

    for attempt in range(2):
        pieces = []
        turn = None
        prefix_buf.clear()
        decided_streaming = False
        progress = StreamProgress()
        try:
            turn = await consume_stream(
                llm,
                messages,
                config=config,
                first_token_timeout=STREAM_FIRST_TOKEN_TIMEOUT_S,
                chunk_timeout=STREAM_CHUNK_TIMEOUT_S,
                on_text=_on_text,
                on_thought=_on_thought if on_event is not None else None,
                track_tool_calls=True,
                progress=progress,
            )
            break
        except Exception as exc:  # noqa: BLE001 — fallback only before visible output/tool calls
            if progress.seen_output:
                raise
            kind = gateway.classify_error(exc)
            timed_out = isinstance(exc, (TimeoutError, asyncio.TimeoutError))
            transient = kind in (gateway.TRANSPORT, gateway.CAPACITY)
            if attempt == 0 and not timed_out and transient:
                logger.warning(
                    "streamed_turn hit transient %s before visible output; retrying fresh stream once: %s",
                    kind,
                    exc,
                )
                emit(
                    on_event,
                    stages.reviewing_event(label="Refreshing Clinical Reasoning Stream"),
                )
                await asyncio.sleep(2.0)
                continue
            if (timed_out or transient) and callable(getattr(llm, "ainvoke", None)):
                logger.warning(
                    "streamed_turn stalled or failed (%s) before visible output (%s); "
                    "falling back once to bounded ainvoke",
                    kind,
                    exc,
                )
                emit(
                    on_event,
                    stages.reviewing_event(label="Finalizing Clinical Synthesis"),
                )
                reply = await ainvoke_with_failover(
                    llm,
                    messages,
                    config=config,
                    timeout_s=FALLBACK_AINVOKE_TIMEOUT_S,
                    max_attempts=2,
                )
                gateway.stamp(reply)
                if emit_deltas and not (has_tool_call(reply) or bool(getattr(reply, "tool_calls", None))):
                    piece = text_of(getattr(reply, "content", None))
                    if piece and '"evidence_found"' not in piece:
                        emit(on_event, stages.answer_delta_event(piece))
                return reply
            raise

    if turn is None:
        raise RuntimeError("the model returned no chunks")

    gateway.stamp(turn)
    if emit_deltas and not (has_tool_call(turn) or bool(getattr(turn, "tool_calls", None))):
        if immediate and prefix_buf:
            leftover = "".join(prefix_buf)
            if "evidence_found" not in leftover:
                emit(on_event, stages.answer_delta_event(leftover))
        elif not immediate:
            for piece in pieces:
                emit(on_event, stages.answer_delta_event(piece))

    return turn


OK = "ok"
TRUNCATED = "truncated"
REFUSED = "refused"
UNKNOWN = "unknown"

UNKNOWN_SENTENCE = "The agent did not produce an answer. Please retry."
TRUNCATED_SENTENCE = (
    "The answer was cut off before it was complete. Please retry."
)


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
    meta = getattr(message, "response_metadata", None)
    name = meta.get("model_name") if isinstance(meta, dict) else None
    return str(name) if name else None


def token_usage(state: dict) -> dict | None:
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
    totals["thinking"] = thinking if thinking_reported else None
    totals["cached"] = cached if cached_reported else None
    return totals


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
