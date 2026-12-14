"""Checkpoint 2A egress governance: centralized EgressBudgets and default-deny tool allowlist."""

from __future__ import annotations

import asyncio
import dataclasses
import json
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from services.agent.engine import deterministic, gateway, graph, tool_executor
from services.agent.engine import model as model_turn
from services.agent.telemetry import stages


def _parse_tool_message_json(content: Any) -> dict[str, Any]:
    text = str(content)
    lines = text.splitlines()
    assert len(lines) >= 3
    assert lines[0].startswith("<tool_result ")
    assert lines[-1] == "</tool_result>"
    return json.loads("\n".join(lines[1:-1]))


class _RecordingToolbox:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self._tools = {
            "rag_search": SimpleNamespace(
                description="Search discharge summaries.",
                input_schema={"type": "object", "properties": {"query": {"type": "string"}}},
            ),
            "predict_readmission": SimpleNamespace(
                description="Predict readmission risk.",
                input_schema={"type": "object", "properties": {"hadm_id": {"type": "integer"}}},
            ),
        }

    async def call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        self.calls.append((name, dict(arguments)))
        return {"passages": [{"section": "History", "text": "Stable course."}]}


def test_egress_budgets_is_frozen_and_shared_across_engine_modules() -> None:
    """`gateway.EGRESS_BUDGETS` is immutable and re-exported consistently."""
    budgets = gateway.EGRESS_BUDGETS
    with pytest.raises(dataclasses.FrozenInstanceError):
        budgets.stream_first_token_timeout_s = 99.0  # type: ignore[misc]

    assert model_turn.EGRESS_BUDGETS is budgets
    assert model_turn.MODEL_TIMEOUT_SECONDS == budgets.model_timeout_s
    assert model_turn.MODEL_MAX_RETRIES == budgets.model_max_retries
    assert model_turn.STREAM_HEDGE_DELAY_S == budgets.stream_hedge_delay_s
    assert model_turn.STREAM_FIRST_TOKEN_TIMEOUT_S == budgets.stream_first_token_timeout_s
    assert model_turn.STREAM_HEARTBEAT_INTERVAL_S == budgets.stream_heartbeat_interval_s
    assert model_turn.STREAM_CHUNK_TIMEOUT_S == budgets.stream_chunk_timeout_s
    assert model_turn.FALLBACK_AINVOKE_TIMEOUT_S == budgets.fallback_ainvoke_timeout_s

    assert deterministic.STREAM_HEDGE_DELAY_S == budgets.stream_hedge_delay_s
    assert deterministic.STREAM_FIRST_TOKEN_TIMEOUT_S == budgets.command_first_token_timeout_s
    assert deterministic.MEDS_AINVOKE_TIMEOUT_S == budgets.meds_ainvoke_timeout_s
    assert deterministic.STREAM_CHUNK_TIMEOUT_S == budgets.stream_chunk_timeout_s
    assert deterministic.FALLBACK_AINVOKE_TIMEOUT_S == budgets.fallback_ainvoke_timeout_s
    assert deterministic.COMPARATOR_BUDGET_S == budgets.comparator_budget_s


def test_execute_tool_calls_refuses_hallucinated_and_disallowed_tools() -> None:
    """Default-deny runtime allowlist blocks both unknown and real-but-disallowed tools."""
    box = _RecordingToolbox()
    events: list[dict[str, Any]] = []
    calls = [
        {"name": "shell_exec", "args": {"cmd": "whoami"}, "id": "c1"},
        {"name": "predict_readmission", "args": {"hadm_id": 123}, "id": "c2"},
    ]

    messages, recorded = asyncio.run(
        tool_executor._execute_tool_calls(
            box,
            calls,
            on_event=events.append,
            hadm_id=123,
            allowed_tools=frozenset({"rag_search"}),
        )
    )

    assert box.calls == []
    assert recorded == []
    assert [e for e in events if e.get("stage") in (stages.STAGE_TOOL, stages.STAGE_RESULT)] == []
    assert len(messages) == 2
    for msg in messages:
        payload = _parse_tool_message_json(msg.content)
        assert payload["error"] == "tool_not_allowed"
        assert "not an allowed tool" in payload["message"]


def test_execute_tool_calls_mixed_batch_runs_only_allowed_tool() -> None:
    """In a mixed batch, disallowed tools fail closed while allowed tools still run."""
    box = _RecordingToolbox()
    events: list[dict[str, Any]] = []
    calls = [
        {"name": "rag_search", "args": {"query": "CHF"}, "id": "c1"},
        {"name": "predict_readmission", "args": {"hadm_id": 123}, "id": "c2"},
    ]

    messages, recorded = asyncio.run(
        tool_executor._execute_tool_calls(
            box,
            calls,
            on_event=events.append,
            hadm_id=123,
            allowed_tools=frozenset({"rag_search"}),
        )
    )

    assert box.calls == [("rag_search", {"query": "CHF", "hadm_id": 123})]
    assert len(recorded) == 1
    assert recorded[0]["name"] == "rag_search"
    assert [e["tool"] for e in events if e.get("stage") == stages.STAGE_TOOL] == ["rag_search"]
    assert len(messages) == 2
    allowed_payload = _parse_tool_message_json(messages[0].content)
    refused_payload = _parse_tool_message_json(messages[1].content)
    assert "passages" in allowed_payload
    assert refused_payload["error"] == "tool_not_allowed"


def test_graph_tool_node_enforces_allowed_tools_against_hallucinated_llm_call() -> None:
    """`_GraphRuntime.tool_node` enforces `self.allowed` before hitting `toolbox.call`."""
    box = _RecordingToolbox()

    class _FakeLLM:
        def __init__(self) -> None:
            self._turn = 0

        def bind_tools(self, *_args: Any, **_kwargs: Any) -> "_FakeLLM":
            return self

        async def ainvoke(self, _messages: Any, **_kwargs: Any) -> AIMessage:
            self._turn += 1
            if self._turn == 1:
                return AIMessage(
                    content="",
                    tool_calls=[
                        {"name": "shell_exec", "args": {"cmd": "id"}, "id": "bad_1"}
                    ],
                )
            return AIMessage(content="Could not run that tool.")

    with patch.object(graph.model_gateway, "build_llm", lambda *_a, **_k: _FakeLLM()):
        compiled = graph.build_graph(
            box,  # type: ignore[arg-type]
            question="What was the patient discharged with?",
        )

    initial_state: graph.AgentState = {
        "messages": [HumanMessage(content="What was the patient discharged with?")],
        "tool_calls": [],
        "tool_attempts": 0,
        "replayed_tool_calls": [],
        "thread_literature": [],
        "retrieval_demanded": False,
        "wants_literature": False,
        "replay_positions": 0,
        "question": "What was the patient discharged with?",
        "allowed_tools": frozenset({"rag_search"}),
        "follow_up_declared": False,
        "risk_driver_question": False,
        "hadm_id": 123,
        "admission_context": "",
        "evidence_state": None,
        "is_outpatient": None,
    }
    final_state = asyncio.run(compiled.ainvoke(initial_state))

    assert box.calls == []
    tool_msgs = [m for m in final_state["messages"] if getattr(m, "type", None) == "tool"]
    assert len(tool_msgs) == 1
    assert _parse_tool_message_json(tool_msgs[0].content)["error"] == "tool_not_allowed"
