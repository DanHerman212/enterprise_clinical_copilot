"""Structural TTFT remediation tests (Workstreams 1-5)."""

from __future__ import annotations

import asyncio
import json
import logging
from types import SimpleNamespace
from unittest.mock import patch

from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, SystemMessage
import pytest

from services.agent import turn
from services.agent.engine import deterministic, gateway, graph, mcp_client, model as model_turn
from services.agent.ingress import http
from services.agent.routing import admission_context, routing
from services.agent.telemetry import observability, stages
from services.mcp.dependencies.features import bigquery_source


def test_record_execution_computes_ttft_pre_llm_and_llm_ttft(caplog):
    """`record_execution` computes exact TTFT stage deltas and matches `RECORD_FIELDS`."""
    with caplog.at_level("INFO", logger="services.agent.telemetry.observability"):
        record = observability.record_execution(
            trace="t-ttft",
            question="Summarize admission",
            stages=[
                {"stage": "planning", "tool": None, "ms": 2},
                {"stage": "tool", "tool": "rag_search_sections", "ms": 40},
                {"stage": "reviewing", "tool": None, "ms": 450},
                {"stage": "answer_delta", "tool": None, "ms": 2950},
                {"stage": "answer_delta", "tool": None, "ms": 3100},
            ],
            duration_ms=3400,
            outcome="ok",
        )

    assert record["pre_llm_ms"] == 450
    assert record["ttft_ms"] == 2950
    assert record["llm_ttft_ms"] == 2500
    assert set(record) == set(observability.RECORD_FIELDS)
    assert json.loads(caplog.records[0].getMessage()) == record


def test_configure_logging_restores_info_outside_pytest(monkeypatch):
    """Worker startup enables INFO logging for `services.agent` when not under pytest."""
    monkeypatch.delenv("PYTEST_CURRENT_TEST", raising=False)
    agent_logger = logging.getLogger("services.agent")
    original_level = agent_logger.level
    try:
        agent_logger.setLevel(logging.WARNING)
        http._configure_logging()
        assert agent_logger.level == logging.INFO
    finally:
        agent_logger.setLevel(original_level)


def test_bigquery_warm_cohort_cache_loads_all_and_falls_back_gracefully(monkeypatch):
    """`warm_cohort_cache` populates rows in one JOIN query and survives query failures."""

    class _Row(dict):
        def items(self):
            return super().items()

    class _Job:
        def __init__(self, rows):
            self._rows = rows

        def result(self):
            return self._rows

    queries: list[str] = []

    class _Client:
        def query(self, sql, *args, **kwargs):
            queries.append(sql)
            return _Job([
                _Row({"hadm_id": 90000015, "anchor_age": 61, "gender": 0, "index_los_days": 8.0}),
                _Row({"hadm_id": 90000078, "anchor_age": 79, "gender": 1, "index_los_days": 5.0}),
            ])

    source = bigquery_source.BigQueryFeatureSource(
        project="test", table=bigquery_source.TABLE
    )
    source._client = _Client()
    monkeypatch.setattr(bigquery_source, "feature_order", lambda: ["index_los_days"])

    loaded = source.warm_cohort_cache()
    assert loaded == 2
    assert len(queries) == 1
    assert "INNER JOIN" in queries[0]
    assert source.fetch(90000015) == {"index_los_days": 8.0}
    assert source.fetch(90000078) == {"index_los_days": 5.0}
    assert source.exists(90000078) is True
    assert len(queries) == 1

    # Graceful fallback on warm error
    class _BrokenWarmClient:
        def query(self, sql, *args, **kwargs):
            if "INNER JOIN" in sql:
                raise RuntimeError("cohort table absent")
            return _Job([_Row({"hadm_id": 90000090, "index_los_days": 3.0})])

    source2 = bigquery_source.BigQueryFeatureSource(
        project="test", table=bigquery_source.TABLE
    )
    source2._client = _BrokenWarmClient()
    assert source2.warm_cohort_cache() == 0
    assert source2.fetch(90000090) == {"index_los_days": 3.0}


def test_persistent_mcp_session_reused_and_cleaned_up(monkeypatch):
    """Unpatched HTTP transport reuses one initialized ClientSession per loop and closes it."""
    opened = {"stream": 0, "init": 0, "closed": 0, "reconnect_tools": 0}

    class _FakeSession:
        def __init__(self, read, write):
            self.closed = False

        async def __aenter__(self):
            return self

        async def __aexit__(self, exc_type, exc, tb):
            opened["closed"] += 1

        async def initialize(self):
            opened["init"] += 1

        async def list_tools(self):
            opened["reconnect_tools"] += 1
            return SimpleNamespace(tools=[
                SimpleNamespace(
                    name="rag_search",
                    description="Search notes",
                    input_schema={"type": "object", "properties": {}},
                )
            ])

    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def _fake_stream(url, http_client=None, terminate_on_close=False):
        opened["stream"] += 1
        yield ("r", "w")

    class _FakeHttpClient:
        def __init__(self, *args, **kwargs):
            self.headers = {}
            self.is_closed = False

        async def aclose(self):
            self.is_closed = True

    monkeypatch.setattr(mcp_client, "_cached_id_token", lambda _base: "tok")
    monkeypatch.setattr(mcp_client, "_ORIGINAL_HTTPX2_CLIENT", _FakeHttpClient)
    monkeypatch.setattr(mcp_client.httpx2, "AsyncClient", _FakeHttpClient)
    monkeypatch.setattr(mcp_client, "_ORIGINAL_STREAMABLE_HTTP_CLIENT", _fake_stream)
    monkeypatch.setattr(mcp_client, "streamable_http_client", _fake_stream)
    monkeypatch.setattr(mcp_client, "_ORIGINAL_CLIENT_SESSION", _FakeSession)
    monkeypatch.setattr(mcp_client, "ClientSession", _FakeSession)
    mcp_client.clear_pool()

    async def _run():
        async with mcp_client.http_toolbox("https://mcp.example.test") as b1:
            assert b1.names == ["rag_search"]
        async with mcp_client.http_toolbox("https://mcp.example.test") as b2:
            assert b2.names == ["rag_search"]
            assert b1.session is b2.session
            # Simulate reconnect on transient drop
            await b2._try_reconnect()
            assert b2.session is not b1.session
        await mcp_client.close_http_pools()

    try:
        asyncio.run(_run())
    finally:
        mcp_client.clear_pool()

    assert opened["stream"] == 2
    assert opened["init"] == 2
    assert opened["closed"] == 2


def test_system_message_keeps_patient_metadata_out_for_prefix_caching(monkeypatch):
    """Free-text SystemMessage stays patient-invariant; metadata travels in the overlay message."""
    seen_prompts: list[list[Any]] = []

    class _FakeLLM:
        def bind_tools(self, tools, **kwargs):
            return self

        async def ainvoke(self, messages, config=None):
            seen_prompts.append(list(messages))
            return AIMessage(content="The length of stay was 5 days.")

    class _Tool:
        description = "Search"
        input_schema = {"type": "object", "properties": {}}

    box = mcp_client.MCPToolbox(session=None)
    box._tools = {"rag_search": _Tool()}

    with patch.object(model_turn, "build_llm", lambda *_a, **_kw: _FakeLLM()):
        asyncio.run(graph.ask(
            box,
            "What was the length of stay?",
            hadm_id=90000015,
            admission_context="<admission_metadata>\n- length_of_stay_days: 5\n</admission_metadata>",
        ))

    assert len(seen_prompts) == 1
    msgs = seen_prompts[0]
    assert isinstance(msgs[0], SystemMessage)
    assert "- length_of_stay_days: 5" not in msgs[0].content
    assert any(
        isinstance(m, HumanMessage) and "- length_of_stay_days: 5" in m.content
        for m in msgs[1:]
    )


def test_freetext_post_tool_turn_streams_immediately_and_buffers_decline_prefix():
    """Post-tool free-text synthesis streams live while JSON declines never flash."""
    calls_seen: list[list[dict]] = []

    class _FakeClient:
        def __init__(self, has_tools: bool):
            self._has_tools = has_tools
            self.used: list[str] = []

        def bind_tools(self, _tools, **_kwargs):
            return _FakeClient(has_tools=True)

        async def astream(self, _messages, config=None):
            self.used.append("stream")
            if self._has_tools:
                yield AIMessageChunk(
                    content="",
                    tool_call_chunks=[{"name": "rag_search", "args": '{"query":"course"}', "id": "c1", "index": 0}],
                )
            else:
                yield AIMessageChunk(content="The patient ")
                yield AIMessageChunk(content="recovered well.")

    events: list[dict] = []

    class _Tool:
        description = "Search"
        input_schema = {"type": "object", "properties": {}}

    box = mcp_client.MCPToolbox(session=None)
    box._tools = {"rag_search": _Tool()}

    async def _call(name, args):
        return {"hadm_id": 90000015, "returned": 1, "passages": [{"section": "brief_hospital_course", "text": "Recovered."}]}

    box.call = _call
    base = _FakeClient(has_tools=False)

    with patch.object(model_turn, "build_llm", lambda *_a, **_kw: base):
        state = asyncio.run(graph.ask(
            box,
            "How did she recover?",
            hadm_id=90000015,
            on_event=events.append,
            prose_stream=True,
        ))

    deltas = [e["text"] for e in events if e["stage"] == stages.STAGE_ANSWER_DELTA]
    assert deltas == ["The patient ", "recovered well."]
    assert "recovered well" in graph.final_text(state)

    # Decline prefix guard: JSON decline must NOT emit answer_delta
    class _DecliningClient:
        async def astream(self, _messages):
            yield AIMessageChunk(content='{"evidence_found":')
            yield AIMessageChunk(content=" false}")

    decline_events: list[dict] = []
    asyncio.run(model_turn.streamed_turn(_DecliningClient(), [], decline_events.append, immediate=True))
    assert not [e for e in decline_events if e["stage"] == stages.STAGE_ANSWER_DELTA]


def test_stream_deliberation_chunk_extends_first_token_deadline_and_bounds_fallback(monkeypatch):
    """Thought chunks switch timeout to STREAM_CHUNK_TIMEOUT_S; stalled fallback times out fast."""

    class _ThinkingThenTextLLM:
        async def astream(self, _messages):
            await asyncio.sleep(0.03)
            yield AIMessageChunk(content=[{"type": "thinking", "thinking": "Checking chart..."}])
            await asyncio.sleep(0.05)
            yield AIMessageChunk(content="Visible prose.")

    events: list[dict] = []
    with (
        patch.object(model_turn, "STREAM_FIRST_TOKEN_TIMEOUT_S", 0.04),
        patch.object(model_turn, "STREAM_CHUNK_TIMEOUT_S", 0.2),
    ):
        reply = asyncio.run(model_turn.streamed_turn(
            _ThinkingThenTextLLM(), [], events.append, immediate=True
        ))
    assert model_turn.text_of(reply.content) == "Visible prose."
    assert [e["text"] for e in events if e["stage"] == stages.STAGE_ANSWER_DELTA] == ["Visible prose."]

    class _HangingFallbackLLM:
        async def astream(self, _messages):
            if False:
                yield AIMessageChunk(content="")
            raise TimeoutError("stream hung")

        async def ainvoke(self, _messages):
            await asyncio.sleep(1.0)
            return AIMessage(content="too late")

    with (
        patch.object(model_turn, "FALLBACK_AINVOKE_TIMEOUT_S", 0.04),
        pytest.raises(asyncio.TimeoutError),
    ):
        asyncio.run(model_turn.streamed_turn(_HangingFallbackLLM(), [], lambda _e: None, immediate=True))


def test_ehr_post_format_grace_does_not_hang_on_slow_comparators(monkeypatch):
    """`/ehr` serves chart prose shortly after format_task even if comparators exceed grace."""

    class _FastFormatModel:
        async def astream(self, _prompt, config=None):
            yield AIMessageChunk(content="**Hospital course & procedures.**\nStable stay ^[1].")

    class _SlowToolbox:
        async def call(self, name, _args):
            if name == "rag_search_sections":
                return {
                    "hadm_id": 90000015,
                    "returned": 1,
                    "passages": [{"section": "brief_hospital_course", "text": "Stable stay.", "id": "p1"}],
                }
            if name == "predict_readmission":
                return {"probability": 0.15, "threshold": 0.11, "decision": 1, "top_factors": []}
            return {}

    async def _slow_comp(*_a, **_kw):
        await asyncio.sleep(1.0)
        return [], None, [], [], routing.OUTCOME_EXTRACTION_DEGRADED, []

    monkeypatch.setattr(deterministic, "COMPARATOR_POST_FORMAT_GRACE_S", 0.03)
    monkeypatch.setattr(deterministic, "_readmission_comparators", _slow_comp)
    with patch.object(model_turn, "build_llm", lambda *_a, **_kw: _FastFormatModel()):
        state = asyncio.run(deterministic.run_command(
            _SlowToolbox(),
            routing.command_for("summarize"),
            90000015,
            question="/ehr",
            model="gemini-4-hydrogen",
            on_event=lambda _e: None,
            prose_stream=True,
        ))
    assert state["comparator_outcome"] == routing.OUTCOME_EXTRACTION_DEGRADED
    assert state["comparators"] == []
