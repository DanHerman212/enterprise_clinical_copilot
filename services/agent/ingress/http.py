"""HTTP surface for the agent, for Django to proxy to."""

import asyncio
import json
import logging
import os
import re
import uuid
from contextlib import asynccontextmanager
from typing import Any

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from services.agent import turn
from services.agent.ingress import safety
from services.agent.ingress.contracts import AgentRequestError, parse_agent_request
from services.agent.routing import encounter, routing
from services.agent.telemetry import observability, stages
from services.agent.turn import (
    MCP_TRANSPORT,
    AgentAnswerUnavailable,
    _response_fields,
    ask,
    final_message,
    toolbox,
)
from services.agent.turn import (
    StageLog as _StageLog,
)
from services.agent.turn import (
    compose_success as _compose_success,
)
from services.agent.turn import (
    finish_reason as _finish_reason,
)
from services.agent.turn import (
    unserved_admission as _unserved_admission,
)
from services.mcp.runtime import requires_cloud_run_auth, timeout_chain

chain = observability
questions = routing

logger = logging.getLogger(__name__)

MAX_QUESTION_CHARS = 2000

ASK_TIMEOUT_SECONDS = timeout_chain().ask


STREAM_KEEPALIVE_SECONDS = 15

REQUIRE_AUTH_HEADER = requires_cloud_run_auth()


def _auth_error(request: Request) -> JSONResponse | None:
    """The 401 response, or None when the request may proceed."""
    if REQUIRE_AUTH_HEADER and "authorization" not in request.headers:
        return JSONResponse(
            {"error": "unauthenticated",
             "message": "This service requires an identity token."},
            status_code=401,
        )
    return None


def _trace(request: Request) -> str:
    """The Cloud Trace id, or '-' when the request did not come via Cloud Run."""
    return request.headers.get("x-cloud-trace-context", "").split("/", 1)[0] or "-"


async def _question_or_error(
    request: Request,
) -> tuple[dict[str, Any] | None, JSONResponse | None]:
    """The validated request, or the response that refuses it."""
    try:
        body = await request.json()
    except Exception:
        return None, JSONResponse(
            {"error": "invalid_json"}, status_code=400
        )

    try:
        parsed = parse_agent_request(body, max_question_chars=MAX_QUESTION_CHARS)
    except AgentRequestError as exc:
        return None, JSONResponse(
            {"error": exc.code, "message": exc.message},
            status_code=exc.status_code,
        )
    parsed_dict: dict[str, Any] = dict(parsed)
    refused = _unknown_command(parsed_dict)
    if refused is not None:
        return None, refused
    return parsed_dict, None


_SLASH_TOKEN = re.compile(r"^/([A-Za-z0-9_-]+)")


def _asked_questions(parsed: dict[str, Any]) -> list[str]:
    """Every question this thread has already put to the service, in order."""
    asked = [questions.words_of(str(turn.get("question") or ""))
             for turn in parsed.get("turns") or [] if isinstance(turn, dict)]
    asked.append(str(parsed.get("own_words")
                     or questions.words_of(parsed.get("question") or "")))
    return [question for question in asked if question.strip()]


def _unknown_command(parsed: dict[str, Any]) -> JSONResponse | None:
    """Refuse a command-shaped question that names no command, before the chain runs."""
    if parsed.get("kind"):
        return None
    question = (parsed.get("question") or "").strip()
    if not question.startswith("/"):
        return None
    match = _SLASH_TOKEN.match(question)
    token = ("/" + match.group(1).lower()) if match else "/"
    if routing.command_for_slash(token) is not None:
        return None
    available = ", ".join(sorted(c.slash for c in routing.COMMANDS))
    with observability.observation(
        "command.unknown", trace_metadata=turn.refusal_trace_metadata(parsed),
    ) as span:
        trace_id = (observability.span_trace_id(span)
                    or observability.current_trace_id())
    return JSONResponse(
        {"error": "unknown_command",
         "message": f"There is no {token} command. Available commands: {available}.",
         "langfuse_trace_id": trace_id},
        status_code=400,
    )


async def _run_chain(
    parsed: dict[str, Any],
    on_event=None,
) -> dict:
    """The seam the route tests stub through."""
    return await turn.run_chain(
        parsed, on_event=on_event, ask_fn=ask, toolbox_fn=toolbox,
        deadline=ASK_TIMEOUT_SECONDS,
    )


async def health(request: Request) -> JSONResponse:
    """Shallow by design: no Vertex, no MCP, no BigQuery."""
    return JSONResponse(
        {
            "status": "ok",
            "model": chain.MODEL_ID,
            "code_revision": chain.CODE_REVISION,
            "mcp_transport": MCP_TRANSPORT,
        }
    )


def _is_outpatient(state: dict | Any) -> bool:
    """Resolve encounter outpatient flag from explicit turn state (ContextVar fallback only for legacy unit tests)."""
    if isinstance(state, dict) and "is_outpatient" in state:
        return state["is_outpatient"] is True
    return encounter.current_is_outpatient() is True


_TIMEOUT_MESSAGES: dict[str, str] = {
    "fallback_ainvoke_timeout": (
        "The model fallback timed out after {elapsed:.0f}s "
        "(limit {budget:.0f}s). Please retry."
    ),
    "stream_first_token_timeout": (
        "The model stream stalled before its first token after {elapsed:.0f}s "
        "(limit {budget:.0f}s). Please retry."
    ),
    "stream_chunk_timeout": (
        "The model stream stalled mid-response after {elapsed:.0f}s "
        "(limit {budget:.0f}s). Please retry."
    ),
    "upstream_deadline_exceeded": (
        "The upstream model provider timed out (504 DEADLINE_EXCEEDED) "
        "after {elapsed:.0f}s. Please retry."
    ),
    "inner_timeout": "The request timed out after {elapsed:.0f}s. Please retry.",
}


def _is_upstream_504(exc: BaseException) -> bool:
    detail = f"{type(exc).__name__} {exc} {getattr(exc, '__cause__', None) or ''}".lower()
    return "504" in detail or "deadline_exceeded" in detail or "deadlineexceeded" in detail


def _classify_timeout(exc: TimeoutError, elapsed_s: float) -> tuple[str, float]:
    explicit_source = getattr(exc, "timeout_source", None)
    explicit_budget = getattr(exc, "budget_seconds", None)
    budget = (
        float(explicit_budget)
        if isinstance(explicit_budget, (int, float))
        and not isinstance(explicit_budget, bool)
        else elapsed_s
    )
    if _is_upstream_504(exc):
        return "upstream_deadline_exceeded", budget
    if isinstance(explicit_source, str) and explicit_source:
        return explicit_source, budget
    if elapsed_s >= ASK_TIMEOUT_SECONDS * 0.85:
        return "ask_deadline", float(ASK_TIMEOUT_SECONDS)
    return "inner_timeout", elapsed_s


def _timeout_caller_message(source: str, elapsed_s: float, budget_s: float) -> str:
    if source == "ask_deadline":
        return f"The agent did not answer within {ASK_TIMEOUT_SECONDS:.0f}s."
    template = _TIMEOUT_MESSAGES.get(source, _TIMEOUT_MESSAGES["inner_timeout"])
    return template.format(elapsed=elapsed_s, budget=budget_s)


def _record_chain_failure(
    exc: BaseException,
    route_path: str,
    parsed: dict[str, Any],
    trace: str,
    log: _StageLog,
) -> tuple[str, str, str | None, int]:
    """Unwrap, log, and record timeout or infrastructure errors for `/ask` and `/ask/stream`."""
    if isinstance(exc, TimeoutError):
        wall_s = log.duration_ms / 1000.0
        exc_elapsed = getattr(exc, "elapsed_seconds", None)
        elapsed_s = (
            max(wall_s, float(exc_elapsed))
            if isinstance(exc_elapsed, (int, float)) and not isinstance(exc_elapsed, bool)
            else wall_s
        )
        source, budget_s = _classify_timeout(exc, elapsed_s)
        logger.error(
            "agent %s timed out after %.1fs (source=%s budget=%.0fs) trace=%s",
            route_path,
            elapsed_s,
            source,
            budget_s,
            trace,
        )
        log.record(trace, parsed["question"], "timeout", error="timeout")
        return (
            "timeout",
            _timeout_caller_message(source, elapsed_s, budget_s),
            None,
            504,
        )
    cause = exc
    if isinstance(exc, BaseExceptionGroup):
        detail = " | ".join(str(e) for e in exc.exceptions)
        cause = RuntimeError(f"{type(exc).__name__}: {detail}")
        cause.__cause__ = exc
    correlation_id = uuid.uuid4().hex[:12]
    source_note = " source=upstream_deadline_exceeded" if _is_upstream_504(cause) else ""
    logger.error(
        "agent %s failed [%s]%s trace=%s",
        route_path,
        correlation_id,
        source_note,
        trace,
        exc_info=cause,
    )
    log.record(trace, parsed["question"], "error", error="agent_failed")
    return (
        "agent_failed",
        "The agent failed to answer. Please retry.",
        correlation_id,
        502,
    )


async def _ingress_safety_error(
    parsed: dict[str, Any], trace: str
) -> JSONResponse | None:
    """Enforce Client-to-Agent ingress safety before executing the turn."""
    question = str(parsed.get("question") or "")
    verdict = await safety.inspect_ingress(question, trace=trace)
    if verdict.allowed:
        return None
    code = verdict.code or safety.INGRESS_POLICY_REFUSED
    message = verdict.reason or "The request was refused by ingress safety policy."
    with observability.observation(
        "turn.refused", trace_metadata=turn.refusal_trace_metadata(parsed),
    ) as span:
        _StageLog(intent=parsed.get("intent")).record(
            trace, question, "refused", error=code,
        )
        trace_id = (
            observability.span_trace_id(span) or observability.current_trace_id()
        )
    return JSONResponse(
        {"error": code, "message": message, "langfuse_trace_id": trace_id},
        status_code=400,
    )


async def ask_route(request: Request) -> JSONResponse:
    error = _auth_error(request)
    if error is not None:
        return error
    trace = _trace(request)
    parsed, error = await _question_or_error(request)
    if error is not None or parsed is None:
        return error or JSONResponse({"error": "invalid_request"}, status_code=400)

    safety_error = await _ingress_safety_error(parsed, trace)
    if safety_error is not None:
        return safety_error

    log = _StageLog(intent=parsed.get("intent"))
    refusal = await _unserved_admission(parsed, trace)
    if refusal is not None:
        return JSONResponse(refusal)
    with turn.turn_trace(parsed):
        try:
            state = await _run_chain(parsed, on_event=log)
        except Exception as exc:
            code, message, correlation_id, status_code = _record_chain_failure(
                exc, "/ask", parsed, trace, log
            )
            body: dict[str, Any] = {"error": code, "message": message}
            if correlation_id:
                body["correlation_id"] = correlation_id
            return JSONResponse(body, status_code=status_code)

        try:
            payload = await _compose_success(
                parsed["question"], state, trace,
                want_follow_ups=parsed.get("follow_ups") is True,
                outpatient=_is_outpatient(state),
                asked=_asked_questions(parsed),
                steps=log.steps,
            )
        except AgentAnswerUnavailable as exc:
            log.record(
                trace, parsed["question"], "error",
                error=exc.code, finish_reason=exc.finish_reason,
                **_response_fields(state),
            )
            return JSONResponse(
                {"error": exc.code, "message": str(exc)},
                status_code=502,
            )
        log.record(
            trace, parsed["question"], "ok",
            finish_reason=_finish_reason(final_message(state)),
            **_response_fields(state),
            tool_calls=[call["name"] for call in payload["tool_calls"]],
            guardrail_flags=payload["guardrail_flags"],
            langfuse_trace_id=state.get("langfuse_trace_id") or "",
            follow_ups=state.get("follow_ups") or [],
        )
        if parsed.get("routed_to"):
            payload["routed_to"] = parsed["routed_to"]
        return JSONResponse(payload)


def _sse(event: str, data: dict) -> str:
    """One server-sent event: a named event, one JSON data line, a blank line."""
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


_CHAIN_DONE = object()


def _error_frame(code: str, message: str, correlation_id: str | None = None) -> str:
    """The terminal frame for a failure that happened after the stream opened."""
    body = {"error": code, "message": message}
    if correlation_id:
        body["correlation_id"] = correlation_id
    return _sse(stages.STAGE_ERROR, body)


async def ask_stream_route(request: Request) -> Response:
    """`/ask`, with the chain's stages streamed ahead of the answer."""
    error = _auth_error(request)
    if error is not None:
        return error
    trace = _trace(request)
    parsed, error = await _question_or_error(request)
    if error is not None or parsed is None:
        return error or JSONResponse({"error": "invalid_request"}, status_code=400)

    safety_error = await _ingress_safety_error(parsed, trace)
    if safety_error is not None:
        return safety_error

    refusal = await _unserved_admission(parsed, trace)
    if refusal is not None:
        async def _refusal_stream():
            yield _sse(stages.STAGE_ANSWER, refusal)
        return StreamingResponse(
            _refusal_stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    return StreamingResponse(
        _stream_chain(parsed, trace),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


def _keeps_the_announcement(stage: str) -> bool:
    """Whether prose announced so far still belongs to the answer that will be served."""
    return stage in (stages.STAGE_ANSWER_DELTA, stages.STAGE_VERIFY)


def _prose_settled(announced: list[str], payload: dict, trace: str) -> str | None:
    """Whether the prose a caller watched arrive survived into the served answer."""
    if not announced:
        return None
    watched = "".join(announced).strip()
    served = (payload.get("answer") or "").strip()
    if watched == served:
        return None

    swap = "visible" if payload.get("guardrail_flags") else "silent"
    logger.info(
        "streamed prose settled as a %s swap trace=%s (announced=%r served=%r)",
        swap, trace, watched[:160], served[:160],
    )
    return swap


async def _stream_chain(
    parsed: dict[str, Any],
    trace: str,
):
    """The whole streamed turn, under one trace span."""
    with turn.turn_trace(parsed):
        async for frame in _stream_frames(parsed, trace):
            yield frame


async def _stream_frames(
    parsed: dict[str, Any],
    trace: str,
):
    """Yield stage frames as they happen, then exactly one terminal frame."""
    queue: asyncio.Queue = asyncio.Queue()

    log = _StageLog(sink=queue.put_nowait, intent=parsed.get("intent"))
    task = asyncio.create_task(_run_chain(parsed, on_event=log))

    def _finished(finished: asyncio.Task) -> None:
        if not finished.cancelled():
            finished.exception()
        queue.put_nowait(_CHAIN_DONE)

    task.add_done_callback(_finished)

    announced: list[str] = []

    try:
        while True:
            try:
                event = await asyncio.wait_for(
                    queue.get(), timeout=STREAM_KEEPALIVE_SECONDS
                )
            except asyncio.TimeoutError:
                yield ": keepalive\n\n"
                continue
            if event is _CHAIN_DONE:
                break
            if event.get("stage") == stages.STAGE_ANSWER_DELTA:
                announced.append(event.get("text") or "")
            elif not _keeps_the_announcement(event.get("stage")):
                announced.clear()
            yield _sse(event["stage"], event)

        try:
            state = task.result()
        except Exception as exc:
            code, message, correlation_id, _status = _record_chain_failure(
                exc, "/ask/stream", parsed, trace, log
            )
            yield _error_frame(code, message, correlation_id)
            return

        verify = stages.verify_event()
        log.note(verify)
        yield _sse(stages.STAGE_VERIFY, verify)

        try:
            payload = await _compose_success(
                parsed["question"], state, trace,
                want_follow_ups=parsed.get("follow_ups") is True,
                outpatient=_is_outpatient(state),
                asked=_asked_questions(parsed),
                steps=log.steps,
            )
        except AgentAnswerUnavailable as exc:
            log.record(
                trace, parsed["question"], "error",
                error=exc.code, finish_reason=exc.finish_reason,
                **_response_fields(state),
            )
            yield _error_frame(exc.code, str(exc))
            return

        swap = _prose_settled(announced, payload, trace)
        if swap is not None:
            yield _sse(stages.STAGE_PROSE_SETTLED, stages.prose_settled_event(swap))

        if parsed.get("routed_to"):
            payload["routed_to"] = parsed["routed_to"]
        log.record(
            trace, parsed["question"], "ok",
            finish_reason=_finish_reason(final_message(state)),
            **_response_fields(state),
            tool_calls=[call["name"] for call in payload["tool_calls"]],
            guardrail_flags=payload["guardrail_flags"],
            langfuse_trace_id=state.get("langfuse_trace_id") or "",
            follow_ups=state.get("follow_ups") or [],
        )
        yield _sse(stages.STAGE_ANSWER, payload)
    finally:
        if not task.done():
            task.cancel()


def _configure_logging() -> None:
    """Ensure INFO telemetry logs emit in worker processes without disturbing pytest caplog."""
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return
    root = logging.getLogger()
    if not root.handlers:
        logging.basicConfig(
            level=logging.INFO,
            format="%(levelname)s %(asctime)s %(name)s %(message)s",
        )
    else:
        if root.level == logging.NOTSET or root.level > logging.INFO:
            root.setLevel(logging.INFO)
    logging.getLogger("services.agent").setLevel(logging.INFO)


@asynccontextmanager
async def _lifespan(_app: Starlette):
    _configure_logging()
    try:
        yield
    finally:
        await turn.shutdown()


app = Starlette(
    routes=[
        Route("/health", health, methods=["GET"]),
        Route("/ask", ask_route, methods=["POST"]),
        Route("/ask/stream", ask_stream_route, methods=["POST"]),
    ],
    lifespan=_lifespan,
)


if __name__ == "__main__":
    import uvicorn

    _configure_logging()

    uvicorn.run(
        "services.agent.ingress.http:app",
        host="0.0.0.0",
        port=int(os.environ.get("PORT", "8080")),
        workers=int(os.environ.get("WEB_CONCURRENCY", "1")),
    )
