"""Checkpoint 2C tests: explicit turn-state `is_outpatient` ownership without ContextVar drift."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from typing import Any
from unittest.mock import patch

from langchain_core.messages import AIMessage

from services.agent import turn
from services.agent.engine import deterministic, graph
from services.agent.engine import model as model_gateway
from services.agent.routing import admission_context, encounter, routing


def _component_kinds(a2ui_payload: dict[str, Any] | None) -> list[str]:
    return [
        str(c.get("component"))
        for msg in (a2ui_payload or {}).get("messages", [])
        for c in (msg.get("updateComponents") or {}).get("components", [])
        if c.get("component")
    ]


class _ConcurrentToolbox:
    session = None

    def __init__(self, profiles: dict[int, str], barriers: tuple[asyncio.Event, asyncio.Event] | None = None):
        self._profiles = profiles
        self._barriers = barriers

    async def call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name == admission_context.PROFILE_TOOL:
            hadm_id = int(arguments["hadm_id"])
            enc = self._profiles[hadm_id]
            if self._barriers is not None:
                first_ready, second_ready = self._barriers
                if encounter.classify({"encounter_type": enc}) == encounter.INPATIENT:
                    first_ready.set()
                    await second_ready.wait()
                else:
                    await first_ready.wait()
                    second_ready.set()
            return {"profile": {"hadm_id": hadm_id, "encounter_type": enc}}
        if name == "rag_search_sections":
            return {
                "passages": [
                    {
                        "section": "History of Present Illness",
                        "text": "Presented with dyspnea.",
                    }
                ]
            }
        return {}


def test_concurrent_inpatient_and_outpatient_turns_never_cross_contaminate() -> None:
    """Simultaneous `run_chain` -> `compose_success` turns keep `is_outpatient` isolated."""
    encounter.set_current(None)
    profiles = {
        1001: "inpatient stay",
        1002: "outpatient encounter (no inpatient stay)",
    }

    async def _scenario() -> tuple[dict[str, Any], dict[str, Any]]:
        hydrate_barrier = (asyncio.Event(), asyncio.Event())
        ask_inpatient_done = asyncio.Event()

        @asynccontextmanager
        async def _toolbox_factory():
            yield _ConcurrentToolbox(profiles, hydrate_barrier)

        async def _fake_ask(
            _box: Any,
            _question: str,
            *,
            hadm_id: int | None = None,
            is_outpatient: bool | None = None,
            **_kwargs: Any,
        ) -> dict[str, Any]:
            assert encounter.current() is None
            if hadm_id == 1002:
                # Outpatient waits until inpatient finishes hydration/ask overlap.
                await ask_inpatient_done.wait()
                assert is_outpatient is True
            else:
                assert is_outpatient is False
                ask_inpatient_done.set()
            return {
                "deterministic_answer": "Stable clinical trajectory documented.",
                "tool_calls": [
                    {
                        "name": "predict_readmission",
                        "args": {"hadm_id": hadm_id},
                        "response": {
                            "decision": 1,
                            "probability": 0.42,
                            "threshold": 0.11,
                            "top_factors": [{"feature": "rdw_max", "contribution": 0.2}],
                        },
                    }
                ],
                "command": None,
                "zero_llm": True,
                "is_outpatient": is_outpatient,
            }

        async def _one_turn(hadm_id: int) -> dict[str, Any]:
            parsed = {
                "question": "Why is readmission risk elevated?",
                "hadm_id": hadm_id,
                "kind": None,
                "topic": None,
                "turns": [],
                "stream_prose": False,
                "intent": None,
                "run_tag": None,
            }
            state = await turn.run_chain(
                parsed,
                ask_fn=_fake_ask,
                toolbox_fn=_toolbox_factory,
                deadline=10.0,
            )
            return await turn.compose_success(parsed["question"], state, f"trace-{hadm_id}")

        return await asyncio.gather(_one_turn(1001), _one_turn(1002))

    inpatient_payload, outpatient_payload = asyncio.run(_scenario())

    assert "RiskInfluencers" in _component_kinds(inpatient_payload["a2ui"])
    assert "RiskInfluencers" not in _component_kinds(outpatient_payload["a2ui"])
    assert encounter.current() is None


def test_concurrent_run_command_with_context_task_stays_isolated() -> None:
    """Concurrent `deterministic.run_command` calls resolve `context_task` without setting `_CURRENT`."""
    encounter.set_current(None)
    profiles = {
        2001: "inpatient stay",
        2002: "outpatient encounter (no inpatient stay)",
    }

    class _FormatterLLM:
        async def ainvoke(self, _messages: Any, **_kwargs: Any) -> AIMessage:
            return AIMessage(content="Inpatient summary narrative.")

    async def _scenario() -> tuple[dict[str, Any], dict[str, Any]]:
        barrier = (asyncio.Event(), asyncio.Event())
        box = _ConcurrentToolbox(profiles, barrier)
        command = routing.command_for("summarize")

        async def _run_one(hadm_id: int) -> dict[str, Any]:
            context_task = asyncio.create_task(
                admission_context.hydrate_with_encounter(box, hadm_id)
            )
            return await deterministic.run_command(
                box,
                command,
                hadm_id,
                question="/ehr",
                model="test",
                context_task=context_task,
            )

        with patch.object(model_gateway, "build_llm", lambda *_a, **_k: _FormatterLLM()):
            return await asyncio.gather(_run_one(2001), _run_one(2002))

    inpatient_state, outpatient_state = asyncio.run(_scenario())

    assert inpatient_state["is_outpatient"] is False
    assert outpatient_state["is_outpatient"] is True
    assert "deterministic_answer" in outpatient_state
    assert encounter.current() is None


def test_working_memory_and_context_block_follow_explicit_state_not_contextvar() -> None:
    """Explicit `state['is_outpatient']` overrides ambient `encounter._CURRENT` in prompt overlays."""
    try:
        encounter.set_current(encounter.INPATIENT)
        outpatient_overlay = graph._working_memory(
            {
                "question": "What happened?",
                "hadm_id": 3001,
                "admission_context": "",
                "is_outpatient": True,
                "evidence_state": None,
                "tool_calls": [],
                "replayed_tool_calls": [],
            },
            frozenset({"rag_search"}),
        )
        assert "<encounter_notice>" in outpatient_overlay

        encounter.set_current(encounter.OUTPATIENT)
        inpatient_overlay = graph._working_memory(
            {
                "question": "What happened?",
                "hadm_id": 3002,
                "admission_context": "",
                "is_outpatient": False,
                "evidence_state": None,
                "tool_calls": [],
                "replayed_tool_calls": [],
            },
            frozenset({"rag_search"}),
        )
        assert "<encounter_notice>" not in inpatient_overlay
    finally:
        encounter.set_current(None)
