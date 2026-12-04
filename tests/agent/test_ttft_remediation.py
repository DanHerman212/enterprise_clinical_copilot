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
from services.agent.engine import comparators, deterministic, gateway, graph, mcp_client, model as model_turn
from services.agent.ingress import http
from services.agent.postprocess import answer as answer_text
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


def test_ehr_comparators_are_not_killed_after_fast_format_turn(monkeypatch):
    """`/ehr` waits for `comp_task` cleanly instead of cutting comparators off early."""

    class _FastFormatModel:
        async def astream(self, _prompt, config=None):
            yield AIMessageChunk(content="**Hospital course & procedures.**\nStable stay ^[1].")

    class _ChartToolbox:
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

    async def _verified_comp(*_a, **_kw):
        await asyncio.sleep(0.05)
        rows = [{"pmid": "39655937", "reported_rate": "12.4%", "rate_kind": "point", "cohort_summary": "Older adults"}]
        return rows, {"condition": "Hip fracture"}, [], [], "verified", []

    monkeypatch.setattr(deterministic, "_readmission_comparators", _verified_comp)
    with patch.object(model_turn, "build_llm", lambda *_a, **_kw: _FastFormatModel()):
        state = asyncio.run(deterministic.run_command(
            _ChartToolbox(),
            routing.command_for("summarize"),
            90000015,
            question="/ehr",
            model="gemini-4-hydrogen",
            on_event=lambda _e: None,
            prose_stream=True,
        ))
    assert state["comparator_outcome"] == "verified"
    assert len(state["comparators"]) == 1


def test_thirty_day_rate_scopes_to_clause_for_multi_horizon_sentences():
    """Multi-horizon abstracts do not reject a valid 30-day rate due to adjacent mortality figures."""
    pmid_37120515 = (
        "There were no significant differences between two models in In-hospital mortality "
        "(1.0% vs. 2.1%; P = 0.273), 30-day readmission rate (7.8% vs. 11.5%; P = 0.352) "
        "and 90-day mortality (2.9% vs. 3.1%; P = 0.782)."
    )
    assert comparators._thirty_day_rate(pmid_37120515) == "7.8"
    assert comparators._thirty_day_rate(
        "The 30-day and 90-day readmission rates were 8.4% and 14.2%, respectively."
    ) == "8.4"
    assert comparators._thirty_day_rate(
        "At 30 days, readmission was 6.1%, whereas at 90 days it was 12.0%."
    ) == "6.1"


def test_ehr_starts_formatting_without_waiting_for_predict_readmission(monkeypatch):
    """`/ehr` starts Hydrogen as soon as note passages arrive, merging risk in parallel."""
    events_log: list[str] = []

    class _ParallelToolbox:
        async def call(self, name, _args):
            if name == "rag_search_sections":
                events_log.append("notes_done")
                return {
                    "hadm_id": 90000015,
                    "returned": 1,
                    "passages": [{"section": "brief_hospital_course", "text": "Stable stay.", "id": "p1"}],
                }
            if name == "predict_readmission":
                await asyncio.sleep(0.08)
                events_log.append("predict_done")
                return {"probability": 0.24, "threshold": 0.11, "decision": 1, "top_factors": []}
            return {}

    class _RecordingFormatModel:
        async def astream(self, _prompt, config=None):
            events_log.append("format_started")
            yield AIMessageChunk(content="**Hospital course & procedures.**\nStable stay ^[1].")

    async def _no_comp(*_a, **_kw):
        return [], None, [], [], routing.OUTCOME_EXTRACTION_DEGRADED, []

    monkeypatch.setattr(deterministic, "_readmission_comparators", _no_comp)
    with patch.object(model_turn, "build_llm", lambda *_a, **_kw: _RecordingFormatModel()):
        state = asyncio.run(deterministic.run_command(
            _ParallelToolbox(),
            routing.command_for("summarize"),
            90000015,
            question="/ehr",
            model="gemini-4-hydrogen",
            on_event=lambda _e: None,
            prose_stream=True,
        ))

    assert events_log.index("notes_done") < events_log.index("format_started")
    assert events_log.index("format_started") < events_log.index("predict_done")
    assert [c["name"] for c in state["tool_calls"]] == ["rag_search_sections", "predict_readmission"]
    graph._settle(state, prose=graph.final_text(state))
    assert "24.0%" in graph.final_text(state)


def test_thought_headline_extractor_streams_clinical_headers_and_filters_prompt_meta():
    """Clinical thought headlines emit as `reviewing` progress events; prompt meta is suppressed."""
    events: list[dict] = []

    class _ThoughtThenTextLLM:
        async def astream(self, _messages):
            yield AIMessageChunk(content=[{"type": "thinking", "thinking": "**Analyzing Prompt Instructions**\nChecking rules.\n"}])
            yield AIMessageChunk(content=[{"type": "thinking", "thinking": "**Synthesizing "}])
            yield AIMessageChunk(content=[{"type": "thinking", "thinking": "Patient Data**\nReviewing stay."}])
            yield AIMessageChunk(content=[{"type": "thinking", "thinking": "**Consolidating Medication Regimen**\nCoumadin 5mg."}])
            yield AIMessageChunk(content="Visible prose answer.")
            yield AIMessageChunk(content=[{"type": "thinking", "thinking": "**Should Not Emit After Prose**"}])

    reply = asyncio.run(model_turn.streamed_turn(
        _ThoughtThenTextLLM(), [], events.append, immediate=True
    ))
    assert model_turn.text_of(reply.content) == "Visible prose answer."
    review_labels = [e["label"] for e in events if e.get("stage") == stages.STAGE_REVIEWING]
    assert review_labels == ["Synthesizing Patient Data", "Consolidating Medication Regimen"]
    assert events[-1] == {"stage": stages.STAGE_ANSWER_DELTA, "text": "Visible prose answer."}


def test_medication_narrative_filters_continued_drugs_from_not_continued_list():
    """Dedicated `/meds` omits drugs continued at discharge from the not-continued tail."""
    rows = [
        {"medication": "Celebrex", "setting": "discharge"},
        {"medication": "Toprol-XL", "setting": "discharge"},
        {"medication": "Coumadin", "setting": "discharge"},
        {"medication": "Celebrex", "setting": "inpatient"},
        {"medication": "Toprol XL", "setting": "inpatient"},
        {"medication": "Lovenox", "setting": "inpatient"},
        {"medication": "niacin", "setting": "inpatient"},
    ]
    text = answer_text.medication_narrative(
        rows, 2, sections=("discharge_medications", "discharge_instructions")
    )
    assert "3 discharge medications, as recorded in the discharge note: Celebrex, Toprol-XL, Coumadin" in text
    assert "Listed and not continued at discharge: Lovenox, niacin" in text
    assert "not continued at discharge: Celebrex" not in text
    assert deterministic.COMPARATOR_BUDGET_S >= 25.0


def test_meds_skips_prior_session_bloat_and_max_output_bind():
    """`/meds` neither injects prior-turn `<session_evidence_state>` nor calls `.bind(max_output_tokens=...)`."""
    captured_prompts: list[list[Any]] = []
    bind_calls: list[dict[str, Any]] = []

    class _MedsToolbox:
        async def call(self, name, _args):
            if name == "discharge_medications":
                return {
                    "hadm_id": 90000015,
                    "returned": 1,
                    "passages": [{
                        "id": "MT-2788-DS_discharge_medications_1",
                        "section": "discharge_medications",
                        "text": "Discharge medications: Aspirin 81 mg daily.",
                    }],
                }
            return {}

    class _NoBindSpyLLM:
        def bind(self, **kwargs):
            bind_calls.append(kwargs)
            return self

        async def ainvoke(self, messages, config=None):
            captured_prompts.append(messages)
            return AIMessage(content='{"medications": [{"medication": "Aspirin", "dosage": "81 mg", "frequency": "daily", "context": "", "setting": "discharge"}]}')

    replayed = [{
        "name": "rag_search_sections",
        "args": {"hadm_id": 90000015},
        "response": {
            "hadm_id": 90000015,
            "returned": 1,
            "passages": [{
                "id": "MT-2788-DS_brief_hospital_course_1",
                "section": "brief_hospital_course",
                "text": "Prior turn long hospital course narrative that should not bloat /meds.",
            }],
        },
    }]

    with patch.object(deterministic, "_formatting_client", lambda *_a, **_kw: _NoBindSpyLLM()):
        state = asyncio.run(deterministic.run_command(
            _MedsToolbox(),
            routing.command_for("meds"),
            90000015,
            question="/meds",
            model="gemini-4-hydrogen",
            replayed_calls=replayed,
        ))

    assert bind_calls == []
    assert len(captured_prompts) == 1
    human_prompt = captured_prompts[0][-1].content
    assert "<session_evidence_state" not in human_prompt
    assert "Aspirin 81 mg daily" in human_prompt
    assert "Aspirin" in state["deterministic_answer"]


def test_predict_one_passes_bounded_timeout_and_retries_on_deadline_exceeded(monkeypatch):
    """`predict_one` enforces `PREDICT_TIMEOUT_SECONDS` and clears the channel on DeadlineExceeded."""
    from services.mcp.dependencies import model_endpoint

    timeouts_seen: list[float | None] = []
    cleared = {"count": 0}

    class _Response:
        predictions = [{"probability": 0.19}]
        deployed_model_id = "dep-model-1"

    class _TimeoutAwareEndpoint:
        def predict(self, instances, timeout=None):
            timeouts_seen.append(timeout)
            if len(timeouts_seen) == 1:
                raise model_endpoint.google_exceptions.DeadlineExceeded("504 RPC hung")
            return _Response()

    def _endpoint():
        return _TimeoutAwareEndpoint()

    _endpoint.cache_clear = lambda: cleared.__setitem__("count", cleared["count"] + 1)
    monkeypatch.setattr(model_endpoint, "endpoint", _endpoint)
    monkeypatch.setattr(model_endpoint.time, "sleep", lambda _s: None)

    pred, served = model_endpoint.predict_one({"x": 1.0})
    assert pred["probability"] == 0.19
    assert served == "dep-model-1"
    assert timeouts_seen == [model_endpoint.PREDICT_TIMEOUT_SECONDS, model_endpoint.PREDICT_TIMEOUT_SECONDS]
    assert model_endpoint.PREDICT_TIMEOUT_SECONDS == 8.0
    assert cleared["count"] == 1


def test_stream_first_token_timeout_hardened():
    """Stream first-token guards fail over promptly on dead sockets without clipping healthy turns."""
    assert model_turn.STREAM_FIRST_TOKEN_TIMEOUT_S == 18.0


def test_ehr_command_routes_default_pin_to_helper_model(monkeypatch):
    """On `GEMINI_MODEL`, `/ehr` prose routes to `HELPER_MODEL` (`CALL_PROFILE_MINIMAL`); others keep their model."""
    seen: dict[str, Any] = {}

    def _build(model, **kwargs):
        seen["model"] = model
        seen.update(kwargs)
        return object()

    monkeypatch.setattr(model_turn, "build_llm", _build)
    deterministic._formatting_client(routing.command_for("summarize"), gateway.GEMINI_MODEL)
    assert seen == {
        "model": gateway.HELPER_MODEL,
        "call_profile": gateway.CALL_PROFILE_MINIMAL,
    }

    seen.clear()
    deterministic._formatting_client(routing.command_for("summarize"), "test-model")
    assert seen == {
        "model": "test-model",
        "call_profile": gateway.CALL_PROFILE_LOW,
    }

    seen.clear()
    deterministic._formatting_client(routing.command_for("labs"), gateway.GEMINI_MODEL)
    assert seen == {
        "model": gateway.HELPER_MODEL,
        "call_profile": gateway.CALL_PROFILE_MINIMAL,
    }

    seen.clear()
    deterministic._formatting_client(routing.command_for("literature"), gateway.GEMINI_MODEL)
    assert seen == {
        "model": gateway.GEMINI_MODEL,
        "call_profile": gateway.CALL_PROFILE_LOW,
    }


def test_ehr_late_predict_result_does_not_overwrite_reviewing_stage(monkeypatch):
    """Late `predict_readmission` completion suppresses its `result` UI event once `reviewing` starts."""

    class _LatePredictToolbox:
        async def call(self, name, _args):
            if name == "rag_search_sections":
                return {
                    "hadm_id": 90000015,
                    "returned": 1,
                    "passages": [{"section": "brief_hospital_course", "text": "Stable stay.", "id": "p1"}],
                }
            if name == "predict_readmission":
                await asyncio.sleep(0.05)
                return {"probability": 0.24, "threshold": 0.11, "decision": 1, "top_factors": []}
            return {}

    class _DelayedFormatModel:
        async def astream(self, _prompt, config=None):
            await asyncio.sleep(0.08)
            yield AIMessageChunk(content="**Hospital course & procedures.**\nStable stay ^[1].")

    async def _no_comp(*_a, **_kw):
        return [], None, [], [], routing.OUTCOME_EXTRACTION_DEGRADED, []

    events: list[dict[str, Any]] = []
    monkeypatch.setattr(deterministic, "_readmission_comparators", _no_comp)
    with patch.object(model_turn, "build_llm", lambda *_a, **_kw: _DelayedFormatModel()):
        state = asyncio.run(deterministic.run_command(
            _LatePredictToolbox(),
            routing.command_for("summarize"),
            90000015,
            question="/ehr",
            model="gemini-4-hydrogen",
            on_event=events.append,
            prose_stream=True,
        ))

    review_idx = next(i for i, e in enumerate(events) if e.get("stage") == stages.STAGE_REVIEWING)
    late_predict_results = [
        e for e in events[review_idx:]
        if e.get("stage") == stages.STAGE_RESULT and e.get("tool") == "predict_readmission"
    ]
    assert late_predict_results == []
    assert [c["name"] for c in state["tool_calls"]] == ["rag_search_sections", "predict_readmission"]
    graph._settle(state, prose=graph.final_text(state))
    assert "24.0%" in graph.final_text(state)


def test_record_turn_timing_stamps_langfuse_metadata_and_numeric_score(monkeypatch):
    """`record_turn_timing` stamps timing metadata and numeric `ttft_ms` score best-effort."""

    class _FakeSpan:
        def __init__(self, *, fail_update: bool = False, fail_score: bool = False):
            self.metadata_calls: list[dict[str, Any]] = []
            self.score_calls: list[dict[str, Any]] = []
            self._fail_update = fail_update
            self._fail_score = fail_score

        def update(self, *, metadata=None, **_kwargs):
            if self._fail_update:
                raise RuntimeError("update failed")
            if metadata is not None:
                self.metadata_calls.append(metadata)

        def score_trace(self, **kwargs):
            if self._fail_score:
                raise RuntimeError("score_trace failed")
            self.score_calls.append(kwargs)

    # Streaming turn with ttft_ms present stamps both metadata and NUMERIC score
    span = _FakeSpan()
    observability.record_turn_timing(
        ttft_ms=2450,
        pre_llm_ms=650,
        llm_ttft_ms=1800,
        duration_ms=4100,
        trace_id="lf-trace-1",
        span=span,
    )
    assert span.metadata_calls == [{
        "ttft_ms": 2450,
        "ttft_s": 2.45,
        "pre_llm_ms": 650,
        "llm_ttft_ms": 1800,
        "duration_ms": 4100,
    }]
    assert span.score_calls == [{
        "name": "ttft_s",
        "value": 2.45,
        "data_type": "NUMERIC",
    }]

    # Non-streaming or timed-out turn (ttft_ms=None) stamps metadata without scoring ttft_s
    no_ttft_span = _FakeSpan()
    observability.record_turn_timing(
        ttft_ms=None,
        pre_llm_ms=700,
        llm_ttft_ms=None,
        duration_ms=5200,
        trace_id="lf-trace-2",
        span=no_ttft_span,
    )
    assert no_ttft_span.metadata_calls == [{
        "ttft_ms": None,
        "ttft_s": None,
        "pre_llm_ms": 700,
        "llm_ttft_ms": None,
        "duration_ms": 5200,
    }]
    assert no_ttft_span.score_calls == []

    # Rule 1 sink invariant: span update / score_trace exceptions never raise
    broken_span = _FakeSpan(fail_update=True, fail_score=True)
    observability.record_turn_timing(
        ttft_ms=1234,
        pre_llm_ms=200,
        llm_ttft_ms=1034,
        duration_ms=1500,
        trace_id="lf-trace-3",
        span=broken_span,
    )

    # StageLog.record forwards computed ttft_ms / pre_llm_ms / llm_ttft_ms / duration_ms
    captured: list[dict[str, Any]] = []
    monkeypatch.setattr(
        observability,
        "record_turn_timing",
        lambda **kwargs: captured.append(kwargs),
    )
    log = turn.StageLog(intent="summarize")
    log.stages.extend([
        {"stage": "planning", "tool": None, "ms": 0},
        {"stage": "reviewing", "tool": None, "ms": 500},
        {"stage": "answer_delta", "tool": None, "ms": 2100},
    ])
    record = log.record("t-1", "/ehr", "ok", langfuse_trace_id="lf-trace-4")
    assert len(captured) == 1
    assert captured[0] == {
        "ttft_ms": 2100,
        "pre_llm_ms": 500,
        "llm_ttft_ms": 1600,
        "duration_ms": record["duration_ms"],
        "trace_id": "lf-trace-4",
    }


def test_labs_skips_prior_session_bloat():
    """`/labs` does not inject prior-turn `<session_evidence_state>` into its formatting prompt."""
    captured_prompts: list[list[Any]] = []

    class _LabsToolbox:
        async def call(self, name, _args):
            if name == "get_lab_trends":
                return {
                    "hadm_id": 90000015,
                    "returned": 1,
                    "trends": [{
                        "label": "Creatinine",
                        "specimen": "Blood",
                        "unit": "mg/dL",
                        "reference_low": 0.6,
                        "reference_high": 1.3,
                        "points": [{"offset_days": 1.0, "value": 1.8}],
                    }],
                }
            return {}

    class _SpyLabsLLM:
        async def ainvoke(self, messages, config=None):
            captured_prompts.append(messages)
            return AIMessage(content="Creatinine was 1.8 mg/dL on day 1.")

    replayed = [{
        "name": "rag_search_sections",
        "args": {"hadm_id": 90000015},
        "response": {
            "hadm_id": 90000015,
            "returned": 1,
            "passages": [{
                "id": "MT-2788-DS_brief_hospital_course_1",
                "section": "brief_hospital_course",
                "text": "Prior turn hospital course narrative that should not bloat /labs.",
            }],
        },
    }]

    with patch.object(deterministic, "_formatting_client", lambda *_a, **_kw: _SpyLabsLLM()):
        state = asyncio.run(deterministic.run_command(
            _LabsToolbox(),
            routing.command_for("labs"),
            90000015,
            question="/labs",
            model="gemini-4-hydrogen",
            replayed_calls=replayed,
        ))

    assert len(captured_prompts) == 1
    human_prompt = captured_prompts[0][-1].content
    assert "<session_evidence_state" not in human_prompt
    assert "Creatinine" in human_prompt
    assert "Creatinine" in graph.final_text(state)


def test_meds_bounded_ainvoke_fails_over_on_12s_timeout():
    """`/meds` bounds `ainvoke` at `MEDS_AINVOKE_TIMEOUT_S` and retries cleanly without calling `astream`."""
    assert deterministic.MEDS_AINVOKE_TIMEOUT_S == 12.0

    calls: list[str] = []

    class _MedsToolbox:
        async def call(self, name, _args):
            if name == "discharge_medications":
                return {
                    "hadm_id": 90000015,
                    "returned": 1,
                    "passages": [{
                        "id": "MT-2788-DS_discharge_medications_1",
                        "section": "discharge_medications",
                        "text": "Discharge medications: Aspirin 81 mg daily.",
                    }],
                }
            return {}

    class _SlowThenFastInvokeMedsLLM:
        async def astream(self, _messages, config=None):
            calls.append("astream")
            yield AIMessageChunk(content="{}")

        async def ainvoke(self, _messages, config=None):
            calls.append("ainvoke")
            if len(calls) == 1:
                await asyncio.sleep(0.5)
            return AIMessage(
                content='{"medications": [{"medication": "Aspirin", "dosage": "81 mg", "frequency": "daily", "route": "", "setting": "discharge"}]}'
            )

    events: list[dict[str, Any]] = []
    with (
        patch.object(deterministic, "MEDS_AINVOKE_TIMEOUT_S", 0.04),
        patch.object(deterministic, "_formatting_client", lambda *_a, **_kw: _SlowThenFastInvokeMedsLLM()),
    ):
        state = asyncio.run(deterministic.run_command(
            _MedsToolbox(),
            routing.command_for("meds"),
            90000015,
            question="/meds",
            model="gemini-4-hydrogen",
            on_event=events.append,
            prose_stream=True,
        ))

    assert calls == ["ainvoke", "ainvoke"]
    deltas = [e["text"] for e in events if e.get("stage") == stages.STAGE_ANSWER_DELTA]
    assert deltas == [state["deterministic_answer"]]
    assert "Aspirin" in state["deterministic_answer"]


def test_streamed_turn_fails_over_to_fallback_factory_on_429(monkeypatch):
    """Pre-output 429 RESOURCE_EXHAUSTED on helper fails over once to primary model."""
    monkeypatch.setattr(model_turn, "HELPER_FIRST_TOKEN_TIMEOUT_S", 0.2)
    monkeypatch.setattr(model_turn, "STREAM_FIRST_TOKEN_TIMEOUT_S", 0.2)
    calls: list[str] = []

    class _RateLimitedHelperLLM:
        async def astream(self, _messages, config=None):
            calls.append("helper:astream")
            raise RuntimeError("429 RESOURCE_EXHAUSTED")
            yield  # pragma: no cover

        async def ainvoke(self, _messages, config=None):
            calls.append("helper:ainvoke")
            raise AssertionError("helper ainvoke should not run when fallback factory exists")

    class _FallbackPrimaryLLM:
        async def astream(self, _messages, config=None):
            calls.append("primary:astream")
            yield AIMessageChunk(content="Fallback clinical answer.")

    events: list[dict[str, Any]] = []
    reply = asyncio.run(model_turn.streamed_turn(
        _RateLimitedHelperLLM(),
        [HumanMessage(content="Summarize")],
        events.append,
        immediate=True,
        fallback_llm_factory=_FallbackPrimaryLLM,
    ))

    assert model_turn.text_of(reply.content) == "Fallback clinical answer."
    assert calls == ["helper:astream", "primary:astream"]
    assert [e["text"] for e in events if e.get("stage") == stages.STAGE_ANSWER_DELTA] == [
        "Fallback clinical answer."
    ]


def test_streamed_turn_fails_over_to_fallback_factory_on_timeout(monkeypatch):
    """Pre-output first-token timeout on helper fails over cleanly to primary model."""
    monkeypatch.setattr(model_turn, "HELPER_FIRST_TOKEN_TIMEOUT_S", 0.03)
    calls: list[str] = []

    class _StalledHelperLLM:
        async def astream(self, _messages, config=None):
            calls.append("helper:astream")
            await asyncio.sleep(0.3)
            yield AIMessageChunk(content="late")  # pragma: no cover

    class _FallbackPrimaryLLM:
        async def astream(self, _messages, config=None):
            calls.append("primary:astream")
            yield AIMessageChunk(content="Recovered after helper timeout.")

    events: list[dict[str, Any]] = []
    reply = asyncio.run(model_turn.streamed_turn(
        _StalledHelperLLM(),
        [HumanMessage(content="Summarize")],
        events.append,
        immediate=True,
        fallback_llm_factory=_FallbackPrimaryLLM,
    ))

    assert model_turn.text_of(reply.content) == "Recovered after helper timeout."
    assert calls == ["helper:astream", "primary:astream"]


def test_streamed_turn_does_not_fail_over_after_visible_output():
    """Never switch models mid-stream after tokens have already been emitted."""
    fallback_built = False

    def _fallback():
        nonlocal fallback_built
        fallback_built = True
        raise AssertionError("fallback must not be built after visible output")

    class _MidStreamRateLimitLLM:
        async def astream(self, _messages, config=None):
            yield AIMessageChunk(content="First sentence. ")
            raise RuntimeError("429 RESOURCE_EXHAUSTED")

    events: list[dict[str, Any]] = []
    with pytest.raises(RuntimeError, match="429 RESOURCE_EXHAUSTED"):
        asyncio.run(model_turn.streamed_turn(
            _MidStreamRateLimitLLM(),
            [HumanMessage(content="Summarize")],
            events.append,
            immediate=True,
            fallback_llm_factory=_fallback,
        ))

    assert not fallback_built
    assert [e["text"] for e in events if e.get("stage") == stages.STAGE_ANSWER_DELTA] == [
        "First sentence. "
    ]


def test_ainvoke_with_retry_fails_over_on_429_and_timeout():
    """`ainvoke_with_retry` fails over to `fallback_llm_factory` on 429 and timeout."""

    class _RateLimitedLLM:
        async def ainvoke(self, _messages, config=None):
            raise RuntimeError("429 RESOURCE_EXHAUSTED")

    class _SlowLLM:
        async def ainvoke(self, _messages, config=None):
            await asyncio.sleep(0.2)
            return AIMessage(content="too late")

    class _HealthyPrimaryLLM:
        async def ainvoke(self, _messages, config=None):
            return AIMessage(content="primary response")

    reply_429 = asyncio.run(model_turn.ainvoke_with_retry(
        _RateLimitedLLM(),
        [HumanMessage(content="meds")],
        fallback_llm_factory=_HealthyPrimaryLLM,
    ))
    assert model_turn.text_of(reply_429.content) == "primary response"

    reply_timeout = asyncio.run(model_turn.ainvoke_with_retry(
        _SlowLLM(),
        [HumanMessage(content="meds")],
        timeout_s=0.02,
        fallback_llm_factory=_HealthyPrimaryLLM,
    ))
    assert model_turn.text_of(reply_timeout.content) == "primary response"

