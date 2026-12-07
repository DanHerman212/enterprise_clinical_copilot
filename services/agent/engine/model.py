"""The model client and the streaming turn that reads it back."""


import asyncio
import logging
import re
from typing import Any

from langchain_core.messages import AIMessage, AIMessageChunk

from services.agent.engine import gateway
from services.agent.postprocess import answer
from services.agent.telemetry import stages
from services.agent.telemetry.stages import emit
from services.mcp.config import GEMINI_REASONING_EFFORT  # noqa: F401
from shared import model_outcomes

logger = logging.getLogger(__name__)

MODEL_TIMEOUT_SECONDS = gateway.MODEL_TIMEOUT_SECONDS

MODEL_MAX_RETRIES = gateway.MODEL_MAX_RETRIES
MODEL_MAX_ATTEMPTS = gateway.MODEL_MAX_ATTEMPTS

CALL_PROFILE_DEFAULT = gateway.CALL_PROFILE_DEFAULT
CALL_PROFILE_LOW = gateway.CALL_PROFILE_LOW
CALL_PROFILE_MINIMAL = gateway.CALL_PROFILE_MINIMAL
CALL_PROFILE_ZERO = gateway.CALL_PROFILE_ZERO
CALL_PROFILES = gateway.CALL_PROFILES
call_profile = gateway.call_profile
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


STREAM_FIRST_TOKEN_TIMEOUT_S = 30.0
STREAM_CHUNK_TIMEOUT_S = 30.0
FALLBACK_AINVOKE_TIMEOUT_S = 35.0
_DECLINE_PREFIX_BUFFER_CHARS = 32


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


async def streamed_turn(llm, messages, on_event, *, immediate: bool = False) -> AIMessage:
    """Stream one model turn, holding prose until completion unless `immediate=True`."""
    pieces: list[str] = []
    turn: AIMessageChunk | None = None
    seen_output = False
    seen_thought = False
    prefix_buf: list[str] = []
    decided_streaming = False

    def _flush_immediate(piece: str) -> None:
        nonlocal decided_streaming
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

    for attempt in range(2):
        pieces = []
        turn = None
        seen_output = False
        seen_thought = False
        prefix_buf.clear()
        decided_streaming = False
        headlines = ThoughtHeadlineExtractor()
        try:
            stream = llm.astream(messages).__aiter__()
            try:
                while True:
                    try:
                        timeout = (
                            STREAM_FIRST_TOKEN_TIMEOUT_S
                            if not (seen_output or seen_thought)
                            else STREAM_CHUNK_TIMEOUT_S
                        )
                        chunk = await asyncio.wait_for(stream.__anext__(), timeout=timeout)
                    except StopAsyncIteration:
                        break
                    turn = chunk if turn is None else turn + chunk
                    piece = text_of(chunk.content)
                    if (
                        piece
                        or has_tool_call(chunk)
                        or bool(getattr(chunk, "tool_calls", None))
                    ):
                        seen_output = True
                    else:
                        thought = deliberation_text(chunk)
                        if thought:
                            seen_thought = True
                            if on_event is not None and not seen_output:
                                for title in headlines.feed(thought):
                                    emit(on_event, stages.reviewing_event(label=title))
                    if piece:
                        pieces.append(piece)
                        if immediate:
                            _flush_immediate(piece)
            finally:
                aclose = getattr(stream, "aclose", None)
                if callable(aclose):
                    try:
                        await aclose()
                    except Exception:  # noqa: BLE001 — ignore stream close errors
                        pass
            break
        except Exception as exc:  # noqa: BLE001 — fallback only before visible output/tool calls
            if seen_output:
                raise
            kind = gateway.classify_error(exc)
            timed_out = isinstance(exc, (TimeoutError, asyncio.TimeoutError))
            if attempt == 0 and not timed_out and kind in (gateway.TRANSPORT, gateway.CAPACITY):
                logger.warning(
                    "streamed_turn hit transient %s before visible output; retrying once: %s",
                    kind,
                    exc,
                )
                await asyncio.sleep(2.0)
                continue
            if (
                (timed_out or kind in (gateway.TRANSPORT, gateway.CAPACITY))
                and callable(getattr(llm, "ainvoke", None))
            ):
                logger.warning(
                    "streamed_turn stalled or failed (%s) before visible output (%s); "
                    "falling back once to bounded ainvoke",
                    kind,
                    exc,
                )
                reply = await asyncio.wait_for(
                    llm.ainvoke(messages), timeout=FALLBACK_AINVOKE_TIMEOUT_S
                )
                gateway.stamp(reply)
                if not (has_tool_call(reply) or bool(getattr(reply, "tool_calls", None))):
                    piece = text_of(getattr(reply, "content", None))
                    if piece and '"evidence_found"' not in piece:
                        emit(on_event, stages.answer_delta_event(piece))
                return reply
            raise

    if turn is None:
        raise RuntimeError("the model returned no chunks")

    gateway.stamp(turn)
    if not has_tool_call(turn):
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
