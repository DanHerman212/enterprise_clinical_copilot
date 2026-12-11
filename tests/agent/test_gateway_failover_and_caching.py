"""Tests for regional failover, 0-byte stall detection, and Gemini 4 prefix caching."""

from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import patch

from langchain_core.messages import AIMessageChunk, HumanMessage, SystemMessage

from services.agent.engine import gateway, graph, mcp_client, prompts
from services.agent.engine import model as model_gateway
from services.agent.telemetry import stages


def test_streamed_turn_zero_byte_stall_fails_over_once_to_regional_backup(monkeypatch):
    """0-byte stall past STREAM_FIRST_TOKEN_TIMEOUT_S triggers one regional failover without retrying primary."""
    monkeypatch.setattr(model_gateway, "STREAM_HEARTBEAT_INTERVAL_S", 0.01)
    monkeypatch.setattr(model_gateway, "STREAM_FIRST_TOKEN_TIMEOUT_S", 0.03)
    monkeypatch.setattr(model_gateway, "FALLBACK_AINVOKE_TIMEOUT_S", 0.5)

    counts = {"primary": 0, "backup": 0}

    class _StalledPrimaryLLM:
        async def astream(self, _messages):
            counts["primary"] += 1
            await asyncio.sleep(0.2)
            yield  # pragma: no cover

    class _BackupLLM:
        async def astream(self, _messages):
            yield AIMessageChunk(content="Regional ")
            yield AIMessageChunk(content="backup answer.")

    def _failover_factory():
        counts["backup"] += 1
        return _BackupLLM()

    events: list[dict[str, Any]] = []
    turn = asyncio.run(
        model_gateway.streamed_turn(
            _StalledPrimaryLLM(),
            [HumanMessage(content="Summarize clinical course")],
            events.append,
            immediate=True,
            failover_factory=_failover_factory,
        )
    )

    assert counts == {"primary": 1, "backup": 1}
    assert turn.content == "Regional backup answer."
    review_labels = [e.get("label") for e in events if e.get("stage") == stages.STAGE_REVIEWING]
    assert model_gateway.LABEL_REGIONAL_FAILOVER in review_labels
    deltas = [e.get("text") for e in events if e.get("stage") == stages.STAGE_ANSWER_DELTA]
    assert deltas == ["Regional ", "backup answer."]


def test_streamed_turn_pre_output_429_and_504_fail_over_immediately_without_sleeping(monkeypatch):
    """Pre-output 429 or 504 fails over immediately to regional backup with zero primary retry or sleep."""
    monkeypatch.setattr(model_gateway, "FALLBACK_AINVOKE_TIMEOUT_S", 0.5)
    sleep_calls: list[float] = []

    async def _record_sleep(seconds: float) -> None:
        sleep_calls.append(seconds)

    monkeypatch.setattr(model_gateway.asyncio, "sleep", _record_sleep)

    for error_text in ("429 RESOURCE_EXHAUSTED", "504 DEADLINE_EXCEEDED"):
        counts = {"primary": 0, "backup": 0}

        class _FailingPrimaryLLM:
            def __init__(self, msg: str) -> None:
                self._msg = msg

            async def astream(self, _messages):
                counts["primary"] += 1
                raise RuntimeError(self._msg)
                yield  # pragma: no cover

        class _BackupLLM:
            async def astream(self, _messages):
                yield AIMessageChunk(content=f"Recovered from {error_text[:3]}.")

        def _failover_factory():
            counts["backup"] += 1
            return _BackupLLM()

        turn = asyncio.run(
            model_gateway.streamed_turn(
                _FailingPrimaryLLM(error_text),
                [HumanMessage(content="What were the labs?")],
                None,
                immediate=False,
                failover_factory=_failover_factory,
            )
        )
        assert counts == {"primary": 1, "backup": 1}
        assert f"Recovered from {error_text[:3]}." in turn.content

    assert sleep_calls == []


def test_streamed_turn_thought_chunk_before_timeout_keeps_primary_without_failover(monkeypatch):
    """Emitting a thought chunk before STREAM_FIRST_TOKEN_TIMEOUT_S keeps primary alive without failover."""
    monkeypatch.setattr(model_gateway, "STREAM_HEARTBEAT_INTERVAL_S", 0.5)
    monkeypatch.setattr(model_gateway, "STREAM_FIRST_TOKEN_TIMEOUT_S", 0.04)
    monkeypatch.setattr(model_gateway, "STREAM_CHUNK_TIMEOUT_S", 0.4)

    backup_calls = {"n": 0}

    class _ThinkingPrimaryLLM:
        async def astream(self, _messages):
            await asyncio.sleep(0.01)
            yield AIMessageChunk(content=[{"type": "thinking", "thinking": "Evaluating trends..."}])
            await asyncio.sleep(0.08)
            yield AIMessageChunk(content="Primary survived after thoughts.")

    def _unexpected_failover():
        backup_calls["n"] += 1
        return None  # pragma: no cover

    turn = asyncio.run(
        model_gateway.streamed_turn(
            _ThinkingPrimaryLLM(),
            [HumanMessage(content="Explain risk")],
            None,
            immediate=True,
            failover_factory=_unexpected_failover,
        )
    )

    assert backup_calls["n"] == 0
    assert model_gateway.text_of(turn.content) == "Primary survived after thoughts."


def test_failover_target_and_call_profile_failover_contract():
    """Only registered Gemini 4 models fail over to regional gemini-2.5-flash (thinking_budget=1024)."""
    assert gateway.failover_target("gemini-4-hydrogen") == (
        "gemini-2.5-flash",
        gateway.CALL_PROFILE_FAILOVER,
    )
    assert gateway.failover_target("gemini-3.8-flash") is None
    assert gateway.failover_target("gemini-2.5-flash") is None
    assert gateway.failover_target("test-model") is None
    assert gateway.failover_target(None) is None

    backup = gateway.chat_model(
        "gemini-2.5-flash",
        safety_profile=gateway.SAFETY_SERVED,
        effort=gateway.EFFORT_SERVED,
        call_profile_name=gateway.CALL_PROFILE_FAILOVER,
    )
    assert backup.location == "us-east1"
    assert backup.thinking_budget == 1024
    assert backup.timeout == 45.0
    assert backup.max_retries == 1


def test_prefix_caching_stability_across_turns_and_rounds_with_runtime_enforcement():
    """SystemMessage and ordered bound tool schemas remain constant across turns and Round 2."""
    captured_systems: list[str] = []
    bound_schema_snapshots: list[tuple[str | None, list[str]]] = []
    round2_choices: list[str | None] = []
    executed_tools: list[str] = []

    class _FakeTool:
        description = "Clinical tool."
        input_schema = {"type": "object", "properties": {}}

    box = mcp_client.MCPToolbox(session=None)
    box._tools = {name: _FakeTool() for name in sorted(graph.CACHE_STABLE_TOOL_ALLOWLIST)}

    async def _box_call(name: str, _args: dict[str, Any]) -> dict[str, Any]:
        executed_tools.append(name)
        if name == "rag_search":
            return {"hadm_id": 90000015, "returned": 1, "passages": [{"section": "hospital_course", "text": "Stable.", "id": "p1"}]}
        if name == "predict_readmission":
            return {"probability": 0.2, "threshold": 0.11, "decision": 1, "top_factors": []}
        return {"articles": [{"pmid": "12345678", "title": "Study", "abstract": "Summary"}], "returned": 1}

    box.call = _box_call

    class _CachingClient:
        def __init__(self, *, choice: str | None = None, turn_tag: str = "") -> None:
            self._choice = choice
            self._turn_tag = turn_tag
            self._attempt_disallowed_once = False

        def bind_tools(self, tools, tool_choice=None):
            bound_schema_snapshots.append((tool_choice, [t.name for t in tools]))
            return _BoundCachingClient(self, choice=tool_choice)

        async def ainvoke(self, messages, **_kwargs):
            return AIMessageChunk(content="Unbound fallback response.")

    class _BoundCachingClient:
        def __init__(self, root: _CachingClient, *, choice: str | None) -> None:
            self._root = root
            self._choice = choice

        async def ainvoke(self, messages, **_kwargs):
            if isinstance(messages[0], SystemMessage):
                captured_systems.append(messages[0].content)
            if self._choice == "none":
                round2_choices.append(self._choice)
                return AIMessageChunk(content="Final grounded synthesis ^[1].")
            if self._root._turn_tag == "turn1" and not self._root._attempt_disallowed_once:
                self._root._attempt_disallowed_once = True
                return AIMessageChunk(
                    content="",
                    tool_calls=[
                        {"name": "predict_readmission", "args": {}, "id": "disallowed-1"},
                        {"name": "rag_search", "args": {"query": "course"}, "id": "allowed-1"},
                    ],
                )
            round2_choices.append(self._choice)
            return AIMessageChunk(content="Direct grounded synthesis ^[1].")

    turns_to_run = [
        ("turn1", "What happened during the admission?"),
        ("turn2", "Why is inpatient length of stay a top risk driver?"),
        ("turn3", "What does the published literature say about heart failure readmission?"),
    ]
    for tag, question in turns_to_run:
        client = _CachingClient(turn_tag=tag)
        with patch.object(model_gateway, "build_llm", lambda *_a, _c=client, **_kw: _c):
            asyncio.run(graph.ask(box, question, hadm_id=90000015, model="test"))

    expected_names = sorted(graph.CACHE_STABLE_TOOL_ALLOWLIST)
    assert captured_systems
    assert all(sys_text == prompts.SYSTEM_PROMPT for sys_text in captured_systems)
    assert all(names == expected_names for _, names in bound_schema_snapshots)
    # Turn 1 Round 2 must reuse canonical schemas with tool_choice="none".
    assert "none" in round2_choices
    # Turn 1 disallowed `predict_readmission` call was refused by tool_executor without calling MCP.
    assert "predict_readmission" not in executed_tools
    assert "rag_search" in executed_tools
