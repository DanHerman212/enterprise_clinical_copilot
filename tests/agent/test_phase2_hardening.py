"""Phase 2 hardening regressions: pooling, client caching, streaming timeouts, ContextVar parity."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import patch

from langchain_core.messages import AIMessage, AIMessageChunk
from starlette.testclient import TestClient

from services.agent.engine import gateway, mcp_client
from services.agent.engine import model as model_turn
from services.agent.ingress import http as srv
from services.agent.routing import admission_context, encounter
from services.agent.telemetry import stages


def test_outpatient_ask_stream_parity_across_task_boundary():
    """Child task ContextVar changes propagate via `state['is_outpatient']` to `/ask/stream`."""

    class _OutpatientToolbox:
        session = None

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return False

        async def call(self, name, _arguments):
            if name == admission_context.PROFILE_TOOL:
                return {
                    "profile": {
                        "hadm_id": 90000073,
                        "encounter_type": "outpatient encounter (no inpatient stay)",
                    }
                }
            return {}

    async def _fake_ask(_box, _question, **_options):
        assert encounter.current_is_outpatient() is True
        return {
            "deterministic_answer": "The outpatient speech therapy progress note is documented.",
            "tool_calls": [
                {
                    "name": "predict_readmission",
                    "args": {"hadm_id": 90000073},
                    "response": {
                        "probability": 0.42,
                        "top_factors": [{"feature": "rdw_max", "contribution": 0.2}],
                    },
                }
            ],
            "command": None,
            "zero_llm": True,
        }

    with (
        patch.object(srv, "REQUIRE_AUTH_HEADER", False),
        patch.object(srv, "toolbox", _OutpatientToolbox),
        patch.object(srv, "ask", _fake_ask),
        patch.object(srv, "_unserved_admission", return_value=None),
    ):
        client = TestClient(srv.app)
        resp_sync = client.post("/ask", json={"question": "Summarize visit", "hadm_id": 90000073})
        resp_stream = client.post("/ask/stream", json={"question": "Summarize visit", "hadm_id": 90000073})

    assert resp_sync.status_code == 200
    assert resp_stream.status_code == 200
    body_sync = resp_sync.json()

    answer_frame = None
    event_name = None
    for line in resp_stream.text.splitlines():
        if line.startswith("event: "):
            event_name = line[len("event: "):].strip()
        elif line.startswith("data: ") and event_name == stages.STAGE_ANSWER:
            answer_frame = json.loads(line[len("data: "):])

    assert answer_frame is not None
    sync_components = [
        c.get("component")
        for m in (body_sync.get("a2ui") or {}).get("messages", [])
        for c in (m.get("updateComponents") or {}).get("components", [])
    ]
    stream_components = [
        c.get("component")
        for m in (answer_frame.get("a2ui") or {}).get("messages", [])
        for c in (m.get("updateComponents") or {}).get("components", [])
    ]
    assert "RiskInfluencers" not in sync_components
    assert "RiskInfluencers" not in stream_components
    assert sync_components == stream_components


def test_streamed_turn_enforces_first_token_timeout_after_empty_metadata_chunk():
    """An empty metadata-only chunk does not disarm STREAM_FIRST_TOKEN_TIMEOUT_S."""

    class _StallingLLM:
        def __init__(self) -> None:
            self.ainvoke_calls = 0

        async def astream(self, _messages):
            yield AIMessageChunk(content="")
            await asyncio.sleep(0.2)
            yield AIMessageChunk(content="never reached")

        async def ainvoke(self, _messages):
            self.ainvoke_calls += 1
            return AIMessage(content="fallback answer", response_metadata={"finish_reason": "STOP"})

    events: list[dict] = []
    llm = _StallingLLM()
    with patch.object(model_turn, "STREAM_FIRST_TOKEN_TIMEOUT_S", 0.03):
        reply = asyncio.run(model_turn.streamed_turn(llm, [], events.append, immediate=True))

    assert llm.ainvoke_calls == 1
    assert model_turn.text_of(reply.content) == "fallback answer"
    assert [e["text"] for e in events if e.get("stage") == stages.STAGE_ANSWER_DELTA] == ["fallback answer"]


def test_streamed_turn_ainvoke_fallback_suppresses_delta_on_tool_calls():
    """Timeout fallback to `ainvoke` never emits text deltas if the message has tool calls."""

    class _ToolCallFallbackLLM:
        async def astream(self, _messages):
            if False:
                yield AIMessageChunk(content="")
            raise TimeoutError("stream stalled")

        async def ainvoke(self, _messages):
            return AIMessage(
                content="Let me look up labs.",
                tool_calls=[{"name": "get_lab_trends", "args": {"hadm_id": 1}, "id": "call_1"}],
            )

    events: list[dict] = []
    reply = asyncio.run(model_turn.streamed_turn(_ToolCallFallbackLLM(), [], events.append, immediate=True))
    assert getattr(reply, "tool_calls", None)
    assert [e for e in events if e.get("stage") == stages.STAGE_ANSWER_DELTA] == []
    assert events == [stages.reviewing_event(label=model_turn.LABEL_FALLBACK_RETRY)]


def test_gateway_chat_model_caches_clients_per_profile_and_effort():
    """Identical `chat_model` calls return the cached client instance until cleared."""
    c1 = gateway.chat_model(gateway.DEFAULT_PROFILE_NAME, call_profile_name=gateway.CALL_PROFILE_LOW)
    c2 = gateway.chat_model(gateway.DEFAULT_PROFILE_NAME, call_profile_name=gateway.CALL_PROFILE_LOW)
    assert c1 is c2
    gateway.clear_client_cache()
    c3 = gateway.chat_model(gateway.DEFAULT_PROFILE_NAME, call_profile_name=gateway.CALL_PROFILE_LOW)
    assert c3 is not c1


def test_mcp_toolbox_tools_cache_skips_redundant_list_tools():
    """Second `MCPToolbox.load()` with the same cache key skips `session.list_tools()`."""

    class _Session:
        def __init__(self) -> None:
            self.calls = 0

        async def list_tools(self):
            self.calls += 1
            return SimpleNamespace(
                tools=[
                    SimpleNamespace(
                        name="rag_search",
                        description="Search clinical notes",
                        input_schema={"type": "object", "properties": {}},
                    )
                ]
            )

    session = _Session()

    async def _run():
        await mcp_client.MCPToolbox(session, _cache_key="https://mcp.test").load()
        await mcp_client.MCPToolbox(session, _cache_key="https://mcp.test").load()

    asyncio.run(_run())
    assert session.calls == 1


def test_cached_read_deduplicates_concurrent_inflight_calls():
    """Two concurrent `cached_read` calls for the same key share one MCP RPC."""

    class _ServedToolbox:
        def __init__(self) -> None:
            self.session = object()
            self.calls = 0

        async def call(self, _name, _arguments):
            self.calls += 1
            await asyncio.sleep(0.02)
            return {"profile": {"hadm_id": 90000015}}

    box = _ServedToolbox()

    async def _run():
        return await asyncio.gather(
            admission_context.cached_read(
                box, admission_context.PROFILE_TOOL, {"hadm_id": 90000015}, hadm_id=90000015
            ),
            admission_context.cached_read(
                box, admission_context.PROFILE_TOOL, {"hadm_id": 90000015}, hadm_id=90000015
            ),
        )

    r1, r2 = asyncio.run(_run())
    assert box.calls == 1
    assert r1 == r2 == {"profile": {"hadm_id": 90000015}}
