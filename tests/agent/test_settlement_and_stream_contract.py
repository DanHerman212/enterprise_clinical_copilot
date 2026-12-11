"""Checkpoint 2D contract tests: settlement boundary, trace-ID preservation, and SSE framing."""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager, contextmanager
from typing import Any
from unittest.mock import patch

from langchain_core.messages import AIMessage
from starlette.testclient import TestClient

from services.agent import turn
from services.agent.engine import graph
from services.agent.ingress import http as srv
from services.agent.telemetry import stages


def _parse_sse(raw_text: str) -> list[tuple[str, dict[str, Any]]]:
    frames: list[tuple[str, dict[str, Any]]] = []
    current_event: str | None = None
    for line in raw_text.splitlines():
        if line.startswith("event: "):
            current_event = line[len("event: "):].strip()
        elif line.startswith("data: ") and current_event is not None:
            frames.append((current_event, json.loads(line[len("data: "):])))
            current_event = None
    return frames


class _DummyToolbox:
    session = None
    _tools: dict[str, Any] = {}

    async def __aenter__(self) -> "_DummyToolbox":
        return self

    async def __aexit__(self, *_args: Any) -> bool:
        return False

    async def call(self, _name: str, _args: dict[str, Any]) -> dict[str, Any]:
        return {}


def test_graph_ask_preserves_langfuse_trace_id_when_post_span_trace_id_is_empty() -> None:
    """`graph.ask()` must not clobber a captured span trace ID when `observability.trace_id` returns empty."""
    @contextmanager
    def _fake_observation(_name: str, **_kwargs: Any):
        yield object()

    class _StubGraph:
        async def ainvoke(self, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
            return {
                "messages": [AIMessage(content="Stable recovery noted.^[1]")],
                "tool_calls": [
                    {
                        "name": "rag_search",
                        "args": {},
                        "response": {"passages": [{"section": "Hospital Course", "text": "Stable recovery."}]},
                    }
                ],
                "replayed_tool_calls": [],
            }

    with (
        patch.object(graph, "build_graph", lambda *_a, **_k: _StubGraph()),
        patch.object(graph.observability, "current_turn_span", return_value=None),
        patch.object(graph.observability, "observation", _fake_observation),
        patch.object(graph.observability, "span_trace_id", return_value="trace-inside-span"),
        patch.object(graph.observability, "trace_id", return_value=""),
        patch.object(graph.observability, "handler", return_value=object()),
    ):
        state = asyncio.run(graph.ask(_DummyToolbox(), "What was the hospital course?"))  # type: ignore[arg-type]

    assert state["langfuse_trace_id"] == "trace-inside-span"


def test_settlement_lives_in_turn_not_engine_graph() -> None:
    """`engine/graph.py` keeps raw prose unsettled; `turn.compose_success` owns settlement."""
    assert not hasattr(graph, "_settle")

    class _StubGraph:
        async def ainvoke(self, *_args: Any, **_kwargs: Any) -> dict[str, Any]:
            return {
                "messages": [AIMessage(content="Claim ^[1] and spurious ^[99].")],
                "tool_calls": [
                    {
                        "name": "rag_search",
                        "args": {},
                        "response": {"passages": [{"section": "History", "text": "Claim evidence."}]},
                    }
                ],
                "replayed_tool_calls": [],
            }

    with patch.object(graph, "build_graph", lambda *_a, **_k: _StubGraph()):
        state = asyncio.run(graph.ask(_DummyToolbox(), "Summarize history"))  # type: ignore[arg-type]

    assert not state.get("citations_settled")
    assert state["messages"][-1].content == "Claim ^[1] and spurious ^[99]."

    payload = asyncio.run(turn.compose_success("Summarize history", state, "trace-2d"))
    assert state.get("citations_settled") is True
    assert payload["citation_map"] == {"1": 1}
    assert "^[99]" not in payload["answer"]
    assert "citation_out_of_range:^99" in payload["guardrail_flags"]


def test_ask_stream_provisional_delta_emits_verify_visible_prose_settled_and_answer() -> None:
    """`/ask/stream` tags `answer_delta` as provisional and settles with `verify` -> `prose_settled` -> `answer`."""
    raw_prose = "Course summary ^[1] with unsupported ref ^[99]."

    @asynccontextmanager
    async def _toolbox_factory():
        yield _DummyToolbox()

    async def _streaming_ask(
        _box: Any,
        _question: str,
        *,
        on_event: Any = None,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        if on_event is not None:
            on_event(stages.answer_delta_event(raw_prose))
        return {
            "messages": [AIMessage(content=raw_prose)],
            "tool_calls": [
                {
                    "name": "rag_search",
                    "args": {},
                    "response": {"passages": [{"section": "Course", "text": "Course details."}]},
                }
            ],
            "replayed_tool_calls": [],
            "command": None,
            "is_outpatient": False,
        }

    with (
        patch.object(srv, "REQUIRE_AUTH_HEADER", False),
        patch.object(srv, "toolbox", _toolbox_factory),
        patch.object(srv, "ask", _streaming_ask),
        patch.object(srv, "_unserved_admission", return_value=None),
    ):
        client = TestClient(srv.app)
        resp = client.post(
            "/ask/stream",
            json={"question": "Summarize the hospital course", "stream_prose": True},
        )

    assert resp.status_code == 200
    frames = _parse_sse(resp.text)
    event_names = [name for name, _ in frames]
    assert event_names[-3:] == [
        stages.STAGE_VERIFY,
        stages.STAGE_PROSE_SETTLED,
        stages.STAGE_ANSWER,
    ]
    deltas = [data for name, data in frames if name == stages.STAGE_ANSWER_DELTA]
    assert len(deltas) == 1
    assert deltas[0]["provisional"] is True
    assert deltas[0]["text"] == raw_prose

    settled_frame = next(data for name, data in frames if name == stages.STAGE_PROSE_SETTLED)
    assert settled_frame["swap"] == "visible"

    answer_frame = frames[-1][1]
    assert answer_frame["guardrail_flags"]
    assert "^[99]" not in answer_frame["answer"]


def test_ask_stream_terminates_on_error_frame_after_provisional_delta_on_failure() -> None:
    """`/ask/stream` emits terminal `error` and never terminates on raw `answer_delta`."""
    @asynccontextmanager
    async def _toolbox_factory():
        yield _DummyToolbox()

    async def _failing_streaming_ask(
        _box: Any,
        _question: str,
        *,
        on_event: Any = None,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        if on_event is not None:
            on_event(stages.answer_delta_event("Partial draft "))
        raise RuntimeError("mid-stream failure")

    with (
        patch.object(srv, "REQUIRE_AUTH_HEADER", False),
        patch.object(srv, "toolbox", _toolbox_factory),
        patch.object(srv, "ask", _failing_streaming_ask),
        patch.object(srv, "_unserved_admission", return_value=None),
    ):
        client = TestClient(srv.app)
        resp = client.post(
            "/ask/stream",
            json={"question": "Summarize the hospital course", "stream_prose": True},
        )

    assert resp.status_code == 200
    frames = _parse_sse(resp.text)
    deltas = [data for name, data in frames if name == stages.STAGE_ANSWER_DELTA]
    assert len(deltas) == 1
    assert deltas[0]["provisional"] is True
    assert frames[-1][0] == stages.STAGE_ERROR
    assert frames[-1][1]["error"] == "agent_failed"
