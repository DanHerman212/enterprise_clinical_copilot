"""Regression tests for Dec 6 pure `gemini-4-hydrogen` gateway, streaming retry, and live thought status."""

from __future__ import annotations

import asyncio
from unittest.mock import patch

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage
import pytest

from services.agent.engine import deterministic, gateway, model as model_turn
from services.agent.routing import routing
from services.agent.telemetry import stages


def test_fast_commands_keeps_literature_on_hydrogen():
    """`FAST_COMMANDS` stays restricted to summarize/meds/labs; `/pubmed` stays on `gemini-4-hydrogen`."""
    assert model_turn.FAST_COMMANDS == frozenset({"summarize", "meds", "labs"})
    assert "literature" not in model_turn.FAST_COMMANDS

    for wire in ("summarize", "meds", "labs"):
        eff_model, profile = model_turn.command_model_and_profile(wire)
        assert eff_model == gateway.FAST_COMMAND_MODEL
        assert profile == gateway.CALL_PROFILE_ZERO

    lit_model, lit_profile = model_turn.command_model_and_profile("literature")
    assert lit_model == gateway.GEMINI_MODEL
    assert lit_model == "gemini-4-hydrogen"
    assert lit_profile == gateway.CALL_PROFILE_LOW


def test_gateway_preserves_native_sampling_only_for_served_gemini4():
    """Served `gemini-4*` leaves `temperature=None` while extraction and Flash models keep `temperature=0`."""
    gateway.clear_client_cache()
    try:
        served_h = gateway.chat_model(
            "gemini-4-hydrogen",
            safety_profile=gateway.SAFETY_SERVED,
            call_profile_name=gateway.CALL_PROFILE_LOW,
        )
        assert served_h.temperature is None
        assert getattr(served_h, "_primary", served_h).temperature is None

        ext_h = gateway.chat_model(
            "gemini-4-hydrogen",
            safety_profile=gateway.SAFETY_EXTRACTION,
            effort=gateway.EFFORT_EXTRACTION,
            call_profile_name=gateway.CALL_PROFILE_EXTRACTION,
        )
        assert ext_h.temperature == 0

        for model_id in (gateway.FAST_COMMAND_MODEL, gateway.HELPER_MODEL, "gemini-3.8-flash"):
            client = gateway.chat_model(model_id, safety_profile=gateway.SAFETY_SERVED)
            assert client.temperature == 0
    finally:
        gateway.clear_client_cache()


def test_budget_fallback_with_config_preserves_wrapper_and_gateway_profile():
    """`with_config` on `_BudgetFallback` keeps the wrapper and `gateway_profile` intact."""
    gateway.clear_client_cache()
    try:
        llm = gateway.chat_model(
            "gemini-4-hydrogen",
            safety_profile=gateway.SAFETY_SERVED,
            call_profile_name=gateway.CALL_PROFILE_LOW,
        )
        assert isinstance(llm, gateway._BudgetFallback)

        cb = BaseCallbackHandler()
        configured = llm.with_config({"callbacks": [cb], "metadata": {"trace": "t1"}})
        assert isinstance(configured, gateway._BudgetFallback)
        assert configured.gateway_profile == llm.gateway_profile
        assert configured._fallback_client().config["metadata"] == {"trace": "t1"}
    finally:
        gateway.clear_client_cache()


def test_stream_timeout_constants_and_fresh_stream_retry_on_first_token_stall(monkeypatch):
    """Pre-output timeout retries a fresh `astream` once after 0.3s before falling back to `ainvoke`."""
    assert model_turn.STREAM_FIRST_TOKEN_TIMEOUT_S == 12.0
    assert model_turn.STREAM_CHUNK_TIMEOUT_S == 20.0
    assert model_turn.FALLBACK_AINVOKE_TIMEOUT_S == 22.0

    sleeps: list[float] = []
    real_sleep = asyncio.sleep

    async def _spy_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        await real_sleep(0)

    class _StallThenRecoverLLM:
        def __init__(self) -> None:
            self.used: list[str] = []

        async def astream(self, _messages):
            self.used.append("astream")
            if len(self.used) == 1:
                await real_sleep(0.2)
                yield AIMessageChunk(content="stale")
            else:
                yield AIMessageChunk(content="Fresh stream recovery.")

        async def ainvoke(self, _messages):
            self.used.append("ainvoke")
            return AIMessage(content="Should not reach ainvoke")

    monkeypatch.setattr(model_turn, "STREAM_FIRST_TOKEN_TIMEOUT_S", 0.03)
    monkeypatch.setattr(model_turn.asyncio, "sleep", _spy_sleep)

    events: list[dict] = []
    llm = _StallThenRecoverLLM()
    reply = asyncio.run(model_turn.streamed_turn(llm, [], events.append, immediate=True))

    assert llm.used == ["astream", "astream"]
    assert sleeps == [0.3]
    assert model_turn.text_of(reply.content) == "Fresh stream recovery."
    assert [e["label"] for e in events if e.get("stage") == stages.STAGE_REVIEWING] == [
        "Refreshing Clinical Reasoning Stream",
    ]
    assert [e["text"] for e in events if e.get("stage") == stages.STAGE_ANSWER_DELTA] == [
        "Fresh stream recovery.",
    ]


def test_stream_double_failure_emits_both_status_labels_and_forwards_config(monkeypatch):
    """Two pre-output failures emit refresh then finalize labels and forward `config` to `ainvoke`."""
    sleeps: list[float] = []

    async def _spy_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    class _DoubleFailLLM:
        def __init__(self) -> None:
            self.calls: list[tuple[str, dict | None]] = []

        async def astream(self, _messages, config=None):
            self.calls.append(("astream", config))
            raise TimeoutError("stream timeout")
            yield  # pragma: no cover

        async def ainvoke(self, _messages, config=None):
            self.calls.append(("ainvoke", config))
            return AIMessage(content="Synthesized fallback.")

    monkeypatch.setattr(model_turn.asyncio, "sleep", _spy_sleep)

    cfg = {"metadata": {"turn": 1}}
    events: list[dict] = []
    llm = _DoubleFailLLM()
    reply = asyncio.run(
        model_turn.streamed_turn(llm, [], events.append, immediate=True, config=cfg)
    )

    assert sleeps == [0.3]
    assert llm.calls == [("astream", cfg), ("astream", cfg), ("ainvoke", cfg)]
    assert [e["label"] for e in events if e.get("stage") == stages.STAGE_REVIEWING] == [
        "Refreshing Clinical Reasoning Stream",
        "Finalizing Clinical Synthesis",
    ]
    assert [e["text"] for e in events if e.get("stage") == stages.STAGE_ANSWER_DELTA] == [
        "Synthesized fallback.",
    ]
    assert model_turn.text_of(reply.content) == "Synthesized fallback."


def test_stream_transport_error_pauses_1_5s_and_retries_fresh_stream(monkeypatch):
    """Pre-output transport/capacity errors pause 1.5s before opening a fresh stream."""
    sleeps: list[float] = []

    async def _spy_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    class _Transient503LLM:
        def __init__(self) -> None:
            self.attempts = 0

        async def astream(self, _messages):
            self.attempts += 1
            if self.attempts == 1:
                raise RuntimeError("503 Service Unavailable")
            yield AIMessageChunk(content="Recovered after 503.")

    monkeypatch.setattr(model_turn.asyncio, "sleep", _spy_sleep)
    events: list[dict] = []
    llm = _Transient503LLM()
    reply = asyncio.run(model_turn.streamed_turn(llm, [], events.append, immediate=True))

    assert llm.attempts == 2
    assert sleeps == [1.5]
    assert [e["label"] for e in events if e.get("stage") == stages.STAGE_REVIEWING] == [
        "Refreshing Clinical Reasoning Stream",
    ]
    assert model_turn.text_of(reply.content) == "Recovered after 503."


def test_citation_headlines_surface_and_progressive_milestones_advance_without_repeats():
    """`citation`/`citations` headings are allowed and plain thoughts emit 80/300/650 char milestones."""
    extractor = model_turn.ThoughtHeadlineExtractor()
    assert extractor.feed("**Checking Citation Alignment**\n") == ["Checking Citation Alignment"]
    assert extractor.feed("**Reviewing PubMed Citations**\n") == ["Reviewing PubMed Citations"]
    assert extractor.feed("**Checking Prompt Formatting**\n") == []

    class _ProgressivePlainThoughtsLLM:
        async def astream(self, _messages):
            yield AIMessageChunk(content=[{"type": "thinking", "thinking": "a" * 85}])
            yield AIMessageChunk(content=[{"type": "thinking", "thinking": "b" * 100}])
            yield AIMessageChunk(content=[{"type": "thinking", "thinking": "c" * 130}])
            yield AIMessageChunk(content=[{"type": "thinking", "thinking": "d" * 350}])
            yield AIMessageChunk(content=[{"type": "thinking", "thinking": "e" * 200}])
            yield AIMessageChunk(content="Grounded answer.")

    events: list[dict] = []
    reply = asyncio.run(
        model_turn.streamed_turn(_ProgressivePlainThoughtsLLM(), [], events.append, immediate=True)
    )
    assert model_turn.text_of(reply.content) == "Grounded answer."
    review_labels = [e["label"] for e in events if e.get("stage") == stages.STAGE_REVIEWING]
    assert review_labels == [
        "Analyzing Clinical Evidence",
        "Synthesizing Clinical Findings",
        "Drafting Grounded Response",
    ]


def test_progressive_milestones_respect_headline_count_caps():
    """Milestones are suppressed once the model itself emits enough markdown thought headlines."""
    class _TwoHeadlinesThenLongPlainThoughtLLM:
        async def astream(self, _messages):
            yield AIMessageChunk(content=[{"type": "thinking", "thinking": "**Evaluating Literature Citations**\n"}])
            yield AIMessageChunk(content=[{"type": "thinking", "thinking": "**Comparing Cohort Mortality**\n"}])
            yield AIMessageChunk(content=[{"type": "thinking", "thinking": "x" * 320}])
            yield AIMessageChunk(content=[{"type": "thinking", "thinking": "y" * 350}])
            yield AIMessageChunk(content="Answer.")

    events: list[dict] = []
    asyncio.run(
        model_turn.streamed_turn(_TwoHeadlinesThenLongPlainThoughtLLM(), [], events.append, immediate=True)
    )
    review_labels = [e["label"] for e in events if e.get("stage") == stages.STAGE_REVIEWING]
    assert review_labels == [
        "Evaluating Literature Citations",
        "Comparing Cohort Mortality",
        "Drafting Grounded Response",
    ]


def test_pubmed_branch_emits_synthesizing_literature_findings_and_forwards_config(monkeypatch):
    """`/pubmed` emits `Synthesizing Literature Findings`, stays on `gemini-4-hydrogen`, and forwards `config`."""
    seen_build: list[tuple[str, str]] = []
    seen_configs: list[dict | None] = []
    events: list[dict] = []

    class _PubMedToolbox:
        async def call(self, name, _args):
            if name == "search_literature":
                return {
                    "query": "heart failure",
                    "returned": 1,
                    "articles": [{
                        "pmid": "40000001",
                        "title": "HF Readmission",
                        "journal": "Circulation",
                        "pub_date": "2024",
                        "authors": "Doe J",
                        "abstract": "30-day readmission was 10%.",
                        "url": "https://pubmed.ncbi.nlm.nih.gov/40000001/",
                    }],
                }
            return {}

    class _SpyHydrogenLLM:
        async def astream(self, _messages, config=None):
            seen_configs.append(config)
            yield AIMessageChunk(content="Literature shows 10% readmission [PMID 40000001].")

    def _build(model_name: str, *, call_profile: str = model_turn.CALL_PROFILE_DEFAULT):
        seen_build.append((model_name, call_profile))
        return _SpyHydrogenLLM()

    monkeypatch.setattr(model_turn, "build_llm", _build)
    cb = BaseCallbackHandler()
    state = asyncio.run(
        deterministic.run_command(
            _PubMedToolbox(),
            routing.command_for("literature"),
            None,
            topic="heart failure",
            question="/pubmed heart failure",
            model=gateway.GEMINI_MODEL,
            on_event=events.append,
            callbacks=[cb],
            prose_stream=True,
            trace_metadata={"command": "literature"},
        )
    )

    assert seen_build == [(gateway.GEMINI_MODEL, gateway.CALL_PROFILE_LOW)]
    assert seen_configs == [{"callbacks": [cb], "metadata": {"command": "literature"}}]
    review_labels = [e["label"] for e in events if e.get("stage") == stages.STAGE_REVIEWING]
    assert review_labels[0] == "Synthesizing Literature Findings"
    assert "40000001" in state["messages"][-1].content


def test_invoke_formatter_supports_monkeypatched_streamed_turn_without_config(monkeypatch):
    """If a test monkeypatches `streamed_turn` without `config`, `_invoke_formatter` falls back cleanly."""
    seen: dict[str, object] = {}

    class _ConfigurableLLM:
        def with_config(self, config):
            seen["with_config"] = config
            return self

    async def _legacy_streamed_turn(llm, messages, on_event, *, immediate: bool = False):
        seen["called"] = (llm, len(messages), immediate)
        return AIMessage(content="ok")

    monkeypatch.setattr(model_turn, "streamed_turn", _legacy_streamed_turn)
    run = deterministic._CommandRun(
        toolbox=None,
        command=routing.command_for("literature"),
        hadm_id=None,
        topic="hf",
        question="/pubmed hf",
        model=gateway.GEMINI_MODEL,
        on_event=None,
        callbacks=None,
        replayed_calls=[],
        extraction_llm=None,
        admission_context="",
        evidence_state=None,
        replay_positions=0,
        prior_session_block="",
        enc_type=None,
        streams=True,
        stream_model=True,
    )
    llm = _ConfigurableLLM()
    reply = asyncio.run(
        deterministic._invoke_formatter(run, llm, [HumanMessage(content="hi")], {"metadata": {"k": 1}})
    )
    assert reply.content == "ok"
    assert seen["with_config"] == {"metadata": {"k": 1}}
    assert seen["called"] == (llm, 1, True)
