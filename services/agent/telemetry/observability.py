"""Langfuse tracing for the agent — a sink, never a dependency."""
from __future__ import annotations

import contextlib
import contextvars
import json
import logging
import os
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

AGENT_MODEL = (os.environ.get("AGENT_MODEL") or "").strip() or "gemini-4-hydrogen"

logger = logging.getLogger(__name__)

_ENV_VARS = ("LANGFUSE_HOST", "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY")

_RUN_TAG: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "run_tag", default=None
)


def set_run_tag(tag: str | None) -> None:
    """Label the current turn. Called once per request, before any span opens."""
    _RUN_TAG.set(tag or None)


def current_run_tag() -> str | None:
    return _RUN_TAG.get()


def configured() -> bool:
    """True when tracing has everything it needs. Says nothing about reachability."""
    return all((os.environ.get(name) or "").strip() for name in _ENV_VARS)


def handler():
    """A LangGraph callback handler, or None when tracing is off."""
    if not configured():
        return None
    try:
        from langfuse.langchain import CallbackHandler

        return CallbackHandler()
    except Exception:  # noqa: BLE001 — see rule 1: tracing may not fail a run
        logger.warning(
            "langfuse tracing is configured but the callback handler could not be "
            "built; continuing without tracing",
            exc_info=True,
        )
        return None


@contextlib.contextmanager
def observation(name: str, *, as_type: str = "span",
                trace_metadata: dict | None = None, input: Any = None):
    """A span to hold work that LangChain does not already trace."""
    manager = None
    propagate = None
    if configured():
        try:
            import langfuse

            client = langfuse.get_client()
            manager = client.start_as_current_observation(
                as_type=as_type, name=name, input=input,
            )
            if trace_metadata:
                attrs = {
                    "trace_name": name,
                    "session_id": trace_metadata.get("langfuse_session_id"),
                    "tags": list(trace_metadata.get("langfuse_tags") or []) or None,
                    "metadata": {k: v for k, v in trace_metadata.items()
                                 if not k.startswith("langfuse_")} or None,
                }
                propagate = langfuse.propagate_attributes(
                    **{k: v for k, v in attrs.items() if v}
                )
        except Exception:  # noqa: BLE001 — rule 1
            logger.warning("could not open the langfuse span %r", name, exc_info=True)
            manager = None
            propagate = None
    if manager is None:
        yield None
        return
    with (propagate or contextlib.nullcontext()):
        with manager as span:
            yield span


_TURN_SPAN: contextvars.ContextVar[Any] = contextvars.ContextVar(
    "turn_span", default=None
)


def current_turn_span() -> Any:
    """The root span of the turn being served, or None (tracing off, or no turn)."""
    return _TURN_SPAN.get()


@contextlib.contextmanager
def turn_span(name: str, *, trace_metadata: dict | None = None):
    """The root span for one request: question in at the top, answer out at the bottom."""
    with observation(name, trace_metadata=trace_metadata) as span:
        token = _TURN_SPAN.set(span)
        try:
            yield span
        finally:
            _TURN_SPAN.reset(token)


def stamp_trace_tags(span, tags: list[str]) -> None:
    """Record the turn's outcome on the trace, best-effort."""
    if span is None:
        return
    try:
        metadata: dict[str, Any] = {}
        counts = [t for t in tags if t.startswith("tools:")]
        if counts:
            metadata["tools"] = counts[-1].split(":", 1)[1]
        markers = [t for t in tags if not t.startswith("tools:")]
        if markers:
            metadata["tags"] = markers
        if metadata:
            span.update(metadata=metadata)
    except Exception:  # noqa: BLE001 — rule 1
        logger.warning("could not append turn outcome to the langfuse span",
                       exc_info=True)


def stamp_span_model_metadata(
    root_span: Any,
    *,
    model: str | None,
    thinking_level: str | None,
    zero_llm: bool = False,
) -> None:
    """Record actual served model and thinking level (or zero-LLM clearance) on a span."""
    if root_span is None or not callable(getattr(root_span, "update", None)):
        return
    if zero_llm:
        meta: dict[str, Any] = {
            "model": None,
            "served_model": None,
            "thinking_level": None,
            "llm_profile": None,
            "zero_llm": True,
        }
    else:
        meta = {
            k: v
            for k, v in (("served_model", model), ("thinking_level", thinking_level))
            if v
        }
    if not meta:
        return
    try:
        root_span.update(metadata=meta)
    except Exception:  # noqa: BLE001 — rule 1
        logger.warning("could not stamp model metadata on trace span", exc_info=True)


def record_turn_signals(
    *,
    guardrail_flags: Sequence[str] = (),
    comparator_outcome: str | None = None,
    meds_dropped_count: int = 0,
    deterministic_turn: bool = False,
    span=None,
) -> None:
    """Record what the SAFETY nets and the extraction did, on the root span's metadata."""
    span = span or current_turn_span()
    if span is None:
        return
    try:
        span.update(metadata={
            "guardrail_flags": sorted(str(flag) for flag in guardrail_flags),
            "comparator_outcome": comparator_outcome,
            "meds_dropped_count": int(meds_dropped_count or 0),
            "deterministic_turn": bool(deterministic_turn),
        })
    except Exception:  # noqa: BLE001 — rule 1
        logger.warning("could not record the turn's safety signals", exc_info=True)


def _score_numeric(span: Any, trace_id: str, name: str, value: float | None) -> None:
    """Attach one numeric score to a Langfuse trace/span best-effort."""
    if value is None:
        return
    try:
        score_trace = getattr(span, "score_trace", None) if span is not None else None
        if callable(score_trace):
            score_trace(name=name, value=value, data_type="NUMERIC")
        elif configured() and trace_id:
            import langfuse

            langfuse.get_client().create_score(
                trace_id=trace_id,
                name=name,
                value=value,
                data_type="NUMERIC",
            )
    except Exception:  # noqa: BLE001 — rule 1
        logger.warning("could not record %s score on langfuse trace", name, exc_info=True)


def record_turn_timing(
    *,
    ttfs_s: float | None = None,
    ttft_s: float | None = None,
    pre_llm_s: float | None = None,
    llm_ttft_s: float | None = None,
    duration_s: float | None = None,
    trace_id: str = "",
    span=None,
) -> None:
    """Stamp seconds-based turn timing metadata on the root span and score ttfs_s/ttft_s."""
    span = span or current_turn_span()
    if span is not None:
        try:
            span.update(metadata={
                "ttfs_s": ttfs_s,
                "ttft_s": ttft_s,
                "pre_llm_s": pre_llm_s,
                "llm_ttft_s": llm_ttft_s,
                "duration_s": duration_s,
            })
        except Exception:  # noqa: BLE001 — rule 1
            logger.warning("could not record turn timing metadata", exc_info=True)

    _score_numeric(span, trace_id, "ttfs_s", ttfs_s)
    _score_numeric(span, trace_id, "ttft_s", ttft_s)


def record_turn_tools(tool_calls: list[dict] | None, *, replayed: int = 0,
                      span=None) -> None:
    """Record what this turn ASKED the tools for, on the root span's metadata."""
    span = span or current_turn_span()
    if span is None or not tool_calls:
        return
    try:
        summary = []
        for call in tool_calls:
            if not isinstance(call, dict):
                continue
            response = call.get("response")
            entry = {"name": call.get("name"), "args": call.get("args") or {}}
            if isinstance(response, dict):
                if response.get("error"):
                    entry["error"] = str(response.get("error"))[:80]
                elif isinstance(response.get("returned"), int):
                    entry["returned"] = response["returned"]
                elif isinstance(response.get("passages"), list):
                    entry["returned"] = len(response["passages"])
                elif isinstance(response.get("trends"), list):
                    entry["returned"] = len(response["trends"])
            summary.append(entry)
        span.update(metadata={"tool_calls": summary, "replayed_calls": replayed})
    except Exception:  # noqa: BLE001 — rule 1
        logger.warning("could not record the turn's tool calls", exc_info=True)


def record_presentation(presentation: dict | None, span=None) -> None:
    """Record what this turn RENDERED, on the root span's metadata."""
    span = span or current_turn_span()
    if span is None or not isinstance(presentation, dict):
        return
    try:
        span.update(metadata={
            "presentation": {
                "components": _canvas_components(presentation.get("a2ui")),
                "matrix": _comparative_matrix(presentation.get("a2ui")),
                "sources": _source_index(presentation.get("sources")),
                "references": _reference_index(presentation.get("references")),
                "scope": presentation.get("scope"),
                "verified": bool(presentation.get("verified")),
            },
        })
    except Exception:  # noqa: BLE001 — rule 1
        logger.warning("could not record the turn's presentation", exc_info=True)


def _canvas_components(a2ui: Any) -> list[str]:
    """The component names the surface drew, in composition order."""
    names: list[str] = []
    for message in (a2ui or {}).get("messages") or []:
        update = (message or {}).get("updateComponents") or {}
        for component in update.get("components") or []:
            name = (component or {}).get("component")
            if isinstance(name, str) and name:
                names.append(name)
    return names


def _comparative_matrix(a2ui: Any) -> dict | None:
    """The cohort table exactly as the renderer was handed it, or None."""
    for message in (a2ui or {}).get("messages") or []:
        update = (message or {}).get("updateComponents") or {}
        for component in update.get("components") or []:
            if (component or {}).get("component") != "ComparativeRiskMatrix":
                continue
            return {
                "baseline": component.get("baseline"),
                "rows": [
                    {
                        "pmid": row.get("pmid"),
                        "source": row.get("source"),
                        "reported_rate": row.get("reported_rate"),
                        "rate_kind": row.get("rate_kind"),
                        "cohort_summary": row.get("cohort_summary"),
                        "evidence_tier": row.get("evidence_tier"),
                        "excerpt": row.get("excerpt"),
                    }
                    for row in component.get("rows") or [] if isinstance(row, dict)
                ],
                "baseline_note": component.get("baseline_note") or "",
            }
    return None


def _source_index(sources: Any) -> list[dict]:
    """The numbered channel, as the marker addresses it: number, kind, label."""
    return [
        {
            "cite": source.get("cite"),
            "kind": source.get("kind"),
            "label": source.get("label") or source.get("section") or source.get("pmid"),
        }
        for source in sources or [] if isinstance(source, dict)
    ]


def _reference_index(references: Any) -> list[dict]:
    """The drawer's rows, by number and identity — not their passages."""
    return [
        {
            "index": reference.get("index"),
            "source": reference.get("source"),
            "pmid": reference.get("pmid"),
        }
        for reference in references or [] if isinstance(reference, dict)
    ]


def set_trace_io(user_input: str | None, output: str | None, span=None) -> None:
    """Put the question and the answer on the trace, and on the root span too."""
    if not configured():
        return
    try:
        import langfuse

        langfuse.get_client().set_current_trace_io(
            input=(user_input or None), output=(output or None),
        )
    except Exception:  # noqa: BLE001 — rule 1
        logger.warning("could not set the langfuse trace input/output", exc_info=True)
    span = span or current_turn_span()
    if span is None:
        return
    try:
        span.update(input=(user_input or None), output=(output or None))
    except Exception:  # noqa: BLE001 — rule 1
        logger.warning("could not set the langfuse span input/output", exc_info=True)


def record_span_output(span, output, *, is_error: bool = False) -> None:
    """Record what a span produced, and whether it produced a failure."""
    if span is None:
        return
    try:
        fields: dict[str, Any] = {"output": output}
        if is_error:
            fields["level"] = "ERROR"
        span.update(**fields)
    except Exception:  # noqa: BLE001 — rule 1
        logger.warning("could not record the langfuse span output", exc_info=True)


def current_trace_id() -> str:
    """The id of the trace active in this context, or "" when there is none."""
    if not configured():
        return ""
    try:
        import langfuse

        return str(langfuse.get_client().get_current_trace_id() or "")
    except Exception:  # noqa: BLE001 — rule 1
        return ""


def span_trace_id(span) -> str:
    """The trace id of a span we opened ourselves, or "" if it has none."""
    try:
        return str(getattr(span, "trace_id", "") or "")
    except Exception:  # noqa: BLE001 — rule 1
        return ""


def trace_id(handler=None) -> str:
    """The id of the trace this run produced, or "" when there is none."""
    if not configured():
        return ""
    try:
        found = getattr(handler, "last_trace_id", "") or ""
        if found:
            return str(found)
        import langfuse

        return str(langfuse.get_client().get_current_trace_id() or "")
    except Exception:  # noqa: BLE001 — rule 1
        logger.warning("could not read the langfuse trace id", exc_info=True)
        return ""


def flush() -> None:
    """Deliver anything buffered. For short-lived processes, not for requests."""
    if not configured():
        return
    try:
        import langfuse

        langfuse.get_client().flush()
    except Exception:  # noqa: BLE001 — rule 1
        logger.warning("langfuse flush failed; some traces may not have shipped",
                       exc_info=True)


MODEL_ID = AGENT_MODEL


def resolve_code_revision(env: Mapping[str, str] | None = None) -> str:
    """The identifier of the code that is running."""
    values = os.environ if env is None else env
    for name in ("CODE_REVISION", "K_REVISION"):
        value = (values.get(name) or "").strip()
        if value and not value.startswith("$"):
            return value
    return "local"


CODE_REVISION = resolve_code_revision()

RECORD_FIELDS = (
    "event",
    "trace",
    "code_revision",
    "model",
    "served_model",
    "outcome",
    "finish_reason",
    "filtered",
    "tokens",
    "question_chars",
    "duration_s",
    "ttfs_s",
    "ttft_s",
    "pre_llm_s",
    "llm_ttft_s",
    "stages",
    "tool_calls",
    "tool_errors",
    "guardrail_flags",
    "comparator_outcome",
    "meds_dropped_count",
    "langfuse_trace_id",
    "follow_ups",
    "intent",
)


def _ms_to_s(value: int | float | None) -> float | None:
    """Convert milliseconds to seconds rounded to 3 decimal places."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return round(float(value) / 1000.0, 3)


def _stage_ms(stage: Any) -> float | None:
    if not isinstance(stage, dict):
        return None
    ms = stage.get("ms")
    if not isinstance(ms, bool) and isinstance(ms, (int, float)):
        return float(ms)
    sec = stage.get("s")
    if not isinstance(sec, bool) and isinstance(sec, (int, float)):
        return float(sec) * 1000.0
    return None


def _stage_latencies(
    stages: list[dict],
) -> tuple[float | None, float | None, float | None, float | None]:
    """Extract (ttfs_s, ttft_s, pre_llm_s, llm_ttft_s) in seconds from recorded stages."""
    ttfs_ms = next(
        (
            ms
            for s in stages
            if isinstance(s, dict)
            and s.get("stage") != "answer_delta"
            and (ms := _stage_ms(s)) is not None
        ),
        None,
    )
    ttft_ms = next(
        (
            ms
            for s in stages
            if isinstance(s, dict)
            and s.get("stage") == "answer_delta"
            and (ms := _stage_ms(s)) is not None
        ),
        None,
    )
    pre_llm_ms = next(
        (
            ms
            for s in stages
            if isinstance(s, dict)
            and s.get("stage") == "reviewing"
            and (ms := _stage_ms(s)) is not None
        ),
        None,
    )
    if pre_llm_ms is None:
        pre_llm_ms = next(
            (
                ms
                for s in stages
                if isinstance(s, dict)
                and s.get("stage") == "planning"
                and (ms := _stage_ms(s)) is not None
            ),
            None,
        )
    llm_ttft_ms = (
        ttft_ms - pre_llm_ms
        if ttft_ms is not None and pre_llm_ms is not None and ttft_ms >= pre_llm_ms
        else None
    )
    return (
        _ms_to_s(ttfs_ms),
        _ms_to_s(ttft_ms),
        _ms_to_s(pre_llm_ms),
        _ms_to_s(llm_ttft_ms),
    )


def record_execution(
    *,
    trace: str,
    question: str,
    stages: list[dict],
    duration_ms: int | None = None,
    duration_s: float | None = None,
    outcome: str,
    finish_reason: str | None = None,
    filtered: list[str] | None = None,
    served_model: str | None = None,
    tokens: dict | None = None,
    tool_calls=(),
    tool_errors=(),
    guardrail_flags: Iterable[str] = (),
    comparator_outcome: str | None = None,
    meds_dropped_count: int = 0,
    langfuse_trace_id: str = "",
    follow_ups: Sequence[str] = (),
    intent: str | None = None,
    error: str | None = None,
    model: str = MODEL_ID,
    code_revision: str = CODE_REVISION,
) -> dict:
    """Log one execution as a single structured line, and return the record."""
    stage_list = list(stages)
    ttfs_s, ttft_s, pre_llm_s, llm_ttft_s = _stage_latencies(stage_list)
    resolved_duration_s = (
        round(float(duration_s), 3)
        if duration_s is not None and not isinstance(duration_s, bool)
        else _ms_to_s(duration_ms)
    )
    record = {
        "event": "agent_execution",
        "trace": trace,
        "code_revision": code_revision,
        "model": model,
        "served_model": served_model,
        "outcome": outcome,
        "finish_reason": finish_reason,
        "filtered": filtered,
        "tokens": tokens,
        "question_chars": len(question or ""),
        "duration_s": resolved_duration_s,
        "ttfs_s": ttfs_s,
        "ttft_s": ttft_s,
        "pre_llm_s": pre_llm_s,
        "llm_ttft_s": llm_ttft_s,
        "stages": stage_list,
        "tool_calls": [name for name in tool_calls],
        "tool_errors": list(tool_errors),
        "guardrail_flags": sorted(guardrail_flags),
        "comparator_outcome": comparator_outcome,
        "meds_dropped_count": int(meds_dropped_count or 0),
        "langfuse_trace_id": langfuse_trace_id,
        "follow_ups": list(follow_ups),
        "intent": intent,
    }
    if error:
        record["error"] = error

    logger.info(json.dumps(record, separators=(",", ":"), default=str))
    return record
