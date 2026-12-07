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


def test_stream_timeout_constants_and_no_second_stream_on_first_token_stall(monkeypatch):
    """Pre-output timeout skips a second `astream` and falls back directly to `ainvoke`."""
    assert model_turn.STREAM_FIRST_TOKEN_TIMEOUT_S == 18.0
    assert model_turn.STREAM_CHUNK_TIMEOUT_S == 25.0
    assert model_turn.FALLBACK_AINVOKE_TIMEOUT_S == 30.0

    sleeps: list[float] = []
    real_sleep = asyncio.sleep

    async def _spy_sleep(seconds: float) -> None:
        sleeps.append(seconds)
        await real_sleep(0)

    class _StallThenFallbackLLM:
        def __init__(self) -> None:
            self.used: list[str] = []

        async def astream(self, _messages):
            self.used.append("astream")
            await real_sleep(0.2)
            yield AIMessageChunk(content="stale")

        async def ainvoke(self, _messages):
            self.used.append("ainvoke")
            return AIMessage(content="Recovered via ainvoke.")

    monkeypatch.setattr(model_turn, "STREAM_FIRST_TOKEN_TIMEOUT_S", 0.03)
    monkeypatch.setattr(model_turn.asyncio, "sleep", _spy_sleep)

    events: list[dict] = []
    llm = _StallThenFallbackLLM()
    reply = asyncio.run(model_turn.streamed_turn(llm, [], events.append, immediate=True))

    assert llm.used == ["astream", "ainvoke"]
    assert sleeps == []
    assert model_turn.text_of(reply.content) == "Recovered via ainvoke."
    assert [e["label"] for e in events if e.get("stage") == stages.STAGE_REVIEWING] == [
        "Finalizing Clinical Synthesis",
    ]
    assert [e["text"] for e in events if e.get("stage") == stages.STAGE_ANSWER_DELTA] == [
        "Recovered via ainvoke.",
    ]


def test_stream_double_failure_emits_both_status_labels_and_forwards_config(monkeypatch):
    """Two pre-output transient failures emit refresh then finalize labels and forward `config` to `ainvoke`."""
    sleeps: list[float] = []

    async def _spy_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    class _DoubleFailLLM:
        def __init__(self) -> None:
            self.calls: list[tuple[str, dict | None]] = []

        async def astream(self, _messages, config=None):
            self.calls.append(("astream", config))
            raise RuntimeError("503 Service Unavailable")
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

    assert sleeps == [2.0]
    assert llm.calls == [("astream", cfg), ("astream", cfg), ("ainvoke", cfg)]
    assert [e["label"] for e in events if e.get("stage") == stages.STAGE_REVIEWING] == [
        "Refreshing Clinical Reasoning Stream",
        "Finalizing Clinical Synthesis",
    ]
    assert [e["text"] for e in events if e.get("stage") == stages.STAGE_ANSWER_DELTA] == [
        "Synthesized fallback.",
    ]
    assert model_turn.text_of(reply.content) == "Synthesized fallback."


def test_stream_transport_and_capacity_errors_pause_2s_and_retry_fresh_stream(monkeypatch):
    """Pre-output transport/capacity errors pause 2.0s before opening a fresh stream."""
    sleeps: list[float] = []

    async def _spy_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    class _TransientErrorLLM:
        def __init__(self, exc: Exception) -> None:
            self.attempts = 0
            self._exc = exc

        async def astream(self, _messages):
            self.attempts += 1
            if self.attempts == 1:
                raise self._exc
            yield AIMessageChunk(content="Recovered after transient error.")

    monkeypatch.setattr(model_turn.asyncio, "sleep", _spy_sleep)
    for err in (RuntimeError("503 Service Unavailable"), RuntimeError("429 RESOURCE_EXHAUSTED")):
        sleeps.clear()
        events: list[dict] = []
        llm = _TransientErrorLLM(err)
        reply = asyncio.run(model_turn.streamed_turn(llm, [], events.append, immediate=True))

        assert llm.attempts == 2
        assert sleeps == [2.0]
        assert [e["label"] for e in events if e.get("stage") == stages.STAGE_REVIEWING] == [
            "Refreshing Clinical Reasoning Stream",
        ]
        assert model_turn.text_of(reply.content) == "Recovered after transient error."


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


def test_budget_fallback_preserves_bound_tools_across_bind_and_with_config():
    """`_BudgetFallback` stores `_bound_tools` in `bind_tools` and preserves it through `bind`/`with_config`."""
    class _FakePrimary:
        def bind(self, **kwargs):
            return self

        def bind_tools(self, tools, **kwargs):
            return self

        def with_config(self, config=None, **kwargs):
            return self

    profile_ = gateway.profile(gateway.GEMINI_MODEL)
    wrapped = gateway._BudgetFallback(_FakePrimary(), _FakePrimary, profile_)
    assert wrapped._bound_tools is None

    tools = [{"name": "rag_search"}]
    with_tools = wrapped.bind_tools(tools, tool_choice="any")
    assert with_tools._bound_tools == ((tools[0],), {"tool_choice": "any"})

    rebound = with_tools.bind(temperature=0).with_config({"metadata": {"t": 1}})
    assert rebound._bound_tools == ((tools[0],), {"tool_choice": "any"})


@pytest.mark.parametrize(
    "failure",
    [
        RuntimeError("429 RESOURCE_EXHAUSTED: quota exceeded"),
        TimeoutError("primary timed out"),
    ],
)
def test_ainvoke_and_streamed_turn_failover_to_helper_preserving_bound_tools(monkeypatch, failure):
    """Primary `GEMINI_MODEL` fails over to `HELPER_MODEL` on 429/TimeoutError, preserving `_bound_tools`."""
    async def _no_sleep(_seconds: float) -> None:
        return None

    monkeypatch.setattr(model_turn.asyncio, "sleep", _no_sleep)

    class _FakePrimaryClient:
        def __init__(self) -> None:
            self.ainvoke_calls = 0

        def bind_tools(self, _tools, **_kwargs):
            return self

        async def astream(self, _messages, config=None):
            raise failure
            yield  # pragma: no cover

        async def ainvoke(self, _messages, config=None):
            self.ainvoke_calls += 1
            raise failure

    class _FakeBackupClient:
        def __init__(self) -> None:
            self.bound_calls: list[tuple[list, dict]] = []
            self.invocations: list[dict | None] = []

        def bind_tools(self, tools, **kwargs):
            self.bound_calls.append((list(tools), dict(kwargs)))
            return self

        async def ainvoke(self, _messages, config=None):
            self.invocations.append(config)
            return AIMessage(content="Backup clinical synthesis.")

    build_calls: list[tuple[str, str]] = []
    backup = _FakeBackupClient()

    def _fake_build_llm(model_name: str, *, call_profile: str = model_turn.CALL_PROFILE_DEFAULT):
        build_calls.append((model_name, call_profile))
        return backup

    monkeypatch.setattr(model_turn, "build_llm", _fake_build_llm)

    primary = gateway._BudgetFallback(
        _FakePrimaryClient(),
        _FakePrimaryClient,
        gateway.profile(gateway.GEMINI_MODEL),
    ).bind_tools([{"name": "rag_search"}], tool_choice="auto")

    events: list[dict] = []
    cfg = {"metadata": {"trace": "t-failover"}}
    reply = asyncio.run(
        model_turn.ainvoke_with_failover(primary, [], config=cfg, on_event=events.append)
    )

    assert build_calls == [(gateway.HELPER_MODEL, model_turn.CALL_PROFILE_LOW)]
    assert backup.bound_calls == [([{"name": "rag_search"}], {"tool_choice": "auto"})]
    assert backup.invocations == [cfg]
    assert reply.response_metadata["model_name"] == gateway.HELPER_MODEL
    assert reply.response_metadata["fallback_from"] == gateway.GEMINI_MODEL
    assert [e["label"] for e in events if e.get("stage") == stages.STAGE_REVIEWING] == [
        "Finalizing Clinical Synthesis",
    ]

    # Also verify `streamed_turn` fails over through `ainvoke_with_failover`.
    stream_events: list[dict] = []
    stream_reply = asyncio.run(
        model_turn.streamed_turn(primary, [], stream_events.append, immediate=True, config=cfg)
    )
    assert model_turn.text_of(stream_reply.content) == "Backup clinical synthesis."
    assert stream_reply.response_metadata["model_name"] == gateway.HELPER_MODEL
    assert stream_reply.response_metadata["fallback_from"] == gateway.GEMINI_MODEL


def test_ainvoke_with_failover_does_not_failover_on_untyped_mock_llm(monkeypatch):
    """Untyped test mock LLMs without `gateway_profile` or declared model never invoke `build_llm`."""
    async def _no_sleep(_seconds: float) -> None:
        return None

    monkeypatch.setattr(model_turn.asyncio, "sleep", _no_sleep)
    monkeypatch.setattr(
        model_turn,
        "build_llm",
        lambda *_a, **_kw: pytest.fail("build_llm must not be called for untyped mocks"),
    )

    class _UntypedMockLLM:
        async def ainvoke(self, _messages, config=None):
            raise RuntimeError("429 RESOURCE_EXHAUSTED")

    with pytest.raises(RuntimeError, match="429 RESOURCE_EXHAUSTED"):
        asyncio.run(model_turn.ainvoke_with_failover(_UntypedMockLLM(), []))
