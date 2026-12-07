"""Regression tests for Dec 6 multi-turn graph repairs:
1. Router hops pass `emit_deltas=False` and never leak draft prose as `answer_delta`.
2. Turn 2+ lab/medication follow-ups after `/ehr` route Hop 1 to `router_model`.
3. `_with_overlay` keeps the overlay immediately before the current turn's `HumanMessage`
   on both Hop 1 and Hop 2 (preserving the prefix and never appending after `ToolMessage`).
"""

from __future__ import annotations

import asyncio
from unittest.mock import patch

from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, SystemMessage, ToolMessage

from services.agent.engine import graph
from services.agent.engine import model as model_gateway
from services.agent.engine.mcp_client import MCPToolbox
from services.agent.postprocess.evidence_state import SessionEvidenceState
from services.agent.routing import routing
from services.agent.telemetry import stages

HADM = 90000069

EHR_SECTIONS = {
    "hadm_id": HADM,
    "returned": 1,
    "passages": [
        {
            "id": "MT-1_brief_hospital_course_1",
            "section": "brief_hospital_course",
            "text": "Patient stabilized after diuresis.",
        },
    ],
}

LABS_POTASSIUM = {
    "hadm_id": HADM,
    "synthetic": True,
    "note": "Values are synthetic.",
    "trends": [
        {
            "key": "potassium",
            "label": "Potassium",
            "unit": "mmol/L",
            "points": [{"day": 1, "value": 4.9}, {"day": 3, "value": 3.8}],
        },
    ],
}

MEDS_PAYLOAD = {
    "hadm_id": HADM,
    "returned": 1,
    "passages": [
        {
            "id": "MT-2_discharge_medications_1",
            "section": "discharge_medications",
            "text": "Furosemide 40 mg PO daily.",
        },
    ],
}

EHR_TURN = {
    "question": "/ehr For admission 90000069.",
    "answer": "Patient stabilized after diuresis ^[1].",
    "tool_calls": [
        {"name": "rag_search_sections", "args": {"hadm_id": HADM}, "payload": EHR_SECTIONS},
    ],
}


class _Tool:
    description = "Stub tool"
    input_schema = {"type": "object", "properties": {}}


def _box() -> MCPToolbox:
    box = MCPToolbox(session=None)
    box._tools = {
        name: _Tool()
        for name in (
            "rag_search",
            "rag_search_sections",
            "discharge_medications",
            "get_lab_trends",
            "predict_readmission",
            "search_literature",
        )
    }
    payloads = {
        "rag_search_sections": EHR_SECTIONS,
        "get_lab_trends": LABS_POTASSIUM,
        "discharge_medications": MEDS_PAYLOAD,
        "rag_search": EHR_SECTIONS,
    }

    async def call(name: str, arguments: dict) -> dict:
        return payloads[name]

    box.call = call
    return box


# ---------------------------------------------------------------------------
# 1. Router hops pass emit_deltas=False and never leak draft prose
# ---------------------------------------------------------------------------


def test_call_model_passes_emit_deltas_false_only_when_disabled(monkeypatch):
    legacy_calls: list[tuple[bool]] = []

    async def _legacy_spy(llm, msgs, on_event, *, immediate: bool = False):
        legacy_calls.append((immediate,))
        on_event(stages.answer_delta_event("draft prose that must be suppressed"))
        on_event(stages.planning_event())
        return AIMessage(content="draft prose")

    monkeypatch.setattr(graph, "_streamed_turn", _legacy_spy)

    events: list[dict] = []
    cfg = graph.GraphConfig(prose_stream=True, on_event=events.append)

    # emit_deltas=True: does NOT pass emit_deltas kwarg -> legacy 3-arg spy works
    asyncio.run(graph._call_model(object(), [], cfg, immediate=True, emit_deltas=True))
    assert legacy_calls == [(True,)]
    assert [e for e in events if e.get("stage") == stages.STAGE_ANSWER_DELTA] == [
        {"stage": stages.STAGE_ANSWER_DELTA, "text": "draft prose that must be suppressed"}
    ]

    # emit_deltas=False against legacy spy: does NOT raise TypeError and suppresses answer_delta
    events.clear()
    asyncio.run(graph._call_model(object(), [], cfg, immediate=False, emit_deltas=False))
    assert [e for e in events if e.get("stage") == stages.STAGE_ANSWER_DELTA] == []
    assert any(e.get("stage") == stages.STAGE_PLANNING for e in events)

    # emit_deltas=False against modern spy accepting emit_deltas: forwards emit_deltas=False
    modern_calls: list[tuple[bool, bool]] = []

    async def _modern_spy(llm, msgs, on_event, *, immediate: bool = False, emit_deltas: bool = True):
        modern_calls.append((immediate, emit_deltas))
        return AIMessage(content="ok")

    monkeypatch.setattr(graph, "_streamed_turn", _modern_spy)
    asyncio.run(graph._call_model(object(), [], cfg, immediate=False, emit_deltas=False))
    asyncio.run(graph._call_model(object(), [], cfg, immediate=True, emit_deltas=True))
    assert modern_calls == [(False, False), (True, True)]


def test_pre_tool_hop_passes_emit_deltas_false_and_suppresses_draft_deltas(monkeypatch):
    """On a pre-tool hop (`_is_pre_tool_hop` True), `_call_model` receives `emit_deltas=False`
    so discarded drafts never emit `answer_delta`, while Hop 2 synthesis on `chat_model`
    emits deltas cleanly without cross-model `thought_signature` mismatch.
    """
    call_log: list[tuple[bool, bool]] = []

    class _UnifiedModel:
        def __init__(self) -> None:
            self.hop = 0

        def bind_tools(self, tools, tool_choice=None):
            return self

        async def astream(self, messages):
            self.hop += 1
            if self.hop == 1:
                yield AIMessageChunk(
                    content="",
                    tool_call_chunks=[
                        {"name": "get_lab_trends", "args": '{"analyte": "potassium"}', "id": "call_1", "index": 0}
                    ],
                )
            else:
                yield AIMessageChunk(content="Potassium fell from 4.9 to 3.8 mmol/L ^[1].")

    orig_call_model = graph._call_model

    async def _spy_call_model(client, msgs, cfg, *, immediate: bool, emit_deltas: bool = True):
        call_log.append((immediate, emit_deltas))
        return await orig_call_model(client, msgs, cfg, immediate=immediate, emit_deltas=emit_deltas)

    stub = _UnifiedModel()
    monkeypatch.setattr(model_gateway, "build_llm", lambda *_a, **_kw: stub)
    monkeypatch.setattr(graph, "_call_model", _spy_call_model)

    events: list[dict] = []
    state = asyncio.run(
        graph.ask(
            _box(),
            "What happened during her stay?",
            hadm_id=HADM,
            model=model_gateway.GEMINI_MODEL,
            turns=[],
            prose_stream=True,
            on_event=events.append,
        )
    )

    assert call_log == [
        (False, False),
        (True, True),
    ]
    deltas = [e["text"] for e in events if e.get("stage") == stages.STAGE_ANSWER_DELTA]
    assert deltas == ["Potassium fell from 4.9 to 3.8 mmol/L ^[1]."]
    assert "Potassium" in graph.final_text(state)


def test_pre_tool_draft_prose_never_leaks_answer_delta(monkeypatch):
    """If a pre-tool hop produces text instead of a tool call before `demand_retrieval`,
    that discarded draft prose must NEVER be emitted as `answer_delta`.
    """
    class _DraftThenToolModel:
        def __init__(self) -> None:
            self.calls = 0

        def bind_tools(self, tools, tool_choice=None):
            return self

        async def astream(self, messages):
            self.calls += 1
            if self.calls == 1:
                yield AIMessageChunk(content="Discarded pre-tool draft prose.")
            elif self.calls == 2:
                yield AIMessageChunk(
                    content="",
                    tool_call_chunks=[
                        {"name": "rag_search", "args": '{"query": "course"}', "id": "c_r", "index": 0}
                    ],
                )
            else:
                yield AIMessageChunk(content="Final verified answer ^[1].")

    model = _DraftThenToolModel()
    monkeypatch.setattr(model_gateway, "build_llm", lambda *_a, **_kw: model)

    events: list[dict] = []
    state = asyncio.run(
        graph.ask(
            _box(),
            "What happened during her stay?",
            hadm_id=HADM,
            model=model_gateway.GEMINI_MODEL,
            turns=[],
            prose_stream=True,
            on_event=events.append,
        )
    )

    deltas = "".join(e["text"] for e in events if e.get("stage") == stages.STAGE_ANSWER_DELTA)
    assert "Discarded pre-tool draft prose" not in deltas
    assert deltas == "Final verified answer ^[1]."
    assert "Final verified answer" in graph.final_text(state)


def test_unbound_fallback_after_malformed_tool_call_passes_emit_deltas_true(monkeypatch):
    call_log: list[tuple[bool, bool]] = []

    class _StubBound:
        pass

    class _StubChat:
        def bind_tools(self, *_a, **_kw):
            return _StubBound()

    malformed = AIMessage(content="", response_metadata={"finish_reason": "MALFORMED_FUNCTION_CALL"})
    responses = [malformed, malformed, AIMessage(content="Recovered answer.")]

    async def _fake_call_model(client, msgs, cfg, *, immediate: bool, emit_deltas: bool = True):
        call_log.append((immediate, emit_deltas))
        return responses.pop(0)

    monkeypatch.setattr(model_gateway, "build_llm", lambda *_a, **_kw: _StubChat())
    monkeypatch.setattr(graph, "_call_model", _fake_call_model)

    cfg = graph.GraphConfig(
        model=model_gateway.GEMINI_MODEL,
        question="What happened during her stay?",
    )
    rt = graph.build_graph(_box(), cfg)
    state = {
        "messages": [SystemMessage(content="sys"), HumanMessage(content="What happened during her stay?")],
        "tool_calls": [],
        "replayed_tool_calls": [],
        "evidence_state": None,
        "tool_attempts": 0,
        "retrieval_demanded": True,
        "allowed_tools": graph._freetext_allowed(False, False, False, question=cfg.question),
        "question": cfg.question,
        "hadm_id": HADM,
    }
    asyncio.run(rt.ainvoke(state))
    assert call_log == [
        (False, False),  # initial pre-tool attempt
        (False, False),  # malformed retry on bound model
        (True, True),    # unbound fallback on chat_model
    ]


# ---------------------------------------------------------------------------
# 2. Pre-tool hop detection and unified model family
# ---------------------------------------------------------------------------


def test_is_pre_tool_hop_and_turn2_unified_model(monkeypatch):
    record_ehr = SessionEvidenceState(hadm_id=HADM)
    record_ehr.ingest_tool_output("rag_search_sections", {"hadm_id": HADM}, EHR_SECTIONS)

    cfg = graph.GraphConfig(model=model_gateway.GEMINI_MODEL, question="What happened?")
    allowed = frozenset({"get_lab_trends", "rag_search"})

    assert graph._is_pre_tool_hop({"tool_calls": [], "retrieval_demanded": False}, cfg, allowed) is True
    assert graph._is_pre_tool_hop({"tool_calls": [], "retrieval_demanded": True, "evidence_state": record_ehr}, cfg, allowed) is True
    assert graph._is_pre_tool_hop({"tool_calls": [], "retrieval_demanded": False, "evidence_state": record_ehr}, cfg, allowed) is False
    assert graph._is_pre_tool_hop(
        {"tool_calls": [{"name": "get_lab_trends", "response": LABS_POTASSIUM}], "retrieval_demanded": False},
        cfg,
        frozenset({"rag_search"}),
    ) is False

    # Even if Hop 1 tool fails, Hop 2 with tools bound stays on GEMINI_MODEL cleanly
    models_used: list[str] = []

    class _UnifiedMultiHop:
        def __init__(self, model_name: str) -> None:
            self.model_name = model_name

        def bind_tools(self, tools, tool_choice=None):
            return self

        async def ainvoke(self, messages, **_kw):
            models_used.append(self.model_name)
            if len(models_used) == 1:
                return AIMessage(
                    content="",
                    tool_calls=[{"name": "discharge_medications", "args": {"hadm_id": HADM}, "id": "call_m1"}],
                )
            return AIMessage(content="Discharged on Furosemide 40 mg PO daily ^[2].")

    monkeypatch.setattr(model_gateway, "build_llm", lambda name, **_kw: _UnifiedMultiHop(name))

    state = asyncio.run(
        graph.ask(
            _box(),
            "What discharge medications was she prescribed?",
            hadm_id=HADM,
            model=model_gateway.GEMINI_MODEL,
            turns=[EHR_TURN],
        )
    )

    assert models_used == [model_gateway.GEMINI_MODEL, model_gateway.GEMINI_MODEL]
    assert [c["name"] for c in state["tool_calls"]] == ["discharge_medications"]


# ---------------------------------------------------------------------------
# 3. _with_overlay placement on Hop 1 and Hop 2 (before last HumanMessage)
# ---------------------------------------------------------------------------


def test_with_overlay_inserts_before_last_human_message_on_hop1_and_hop2():
    sys_msg = SystemMessage(content="system")
    t1_q = HumanMessage(content="turn 1 q")
    t1_a = AIMessage(content="turn 1 a")
    cur_q = HumanMessage(content="current q")
    hop1_tc = AIMessage(content="", tool_calls=[{"name": "get_lab_trends", "args": {}, "id": "c1"}])
    hop1_tr = ToolMessage(content="<tool_result>...</tool_result>", tool_call_id="c1", name="get_lab_trends")

    # Hop 1
    hop1_out = graph._with_overlay([sys_msg, t1_q, t1_a, cur_q], "OVERLAY_1")
    assert [m.content for m in hop1_out] == ["system", "turn 1 q", "turn 1 a", "OVERLAY_1", "current q"]

    # Hop 2: overlay stays BEFORE `cur_q`, NEVER appended after `ToolMessage`
    hop2_out = graph._with_overlay([sys_msg, t1_q, t1_a, cur_q, hop1_tc, hop1_tr], "OVERLAY_2")
    assert [type(m) for m in hop2_out] == [
        SystemMessage,
        HumanMessage,
        AIMessage,
        HumanMessage,  # OVERLAY_2
        HumanMessage,  # current q
        AIMessage,     # tool_calls
        ToolMessage,   # tool_result
    ]
    assert hop2_out[3].content == "OVERLAY_2"
    assert hop2_out[4] is cur_q
    assert hop2_out[-1] is hop1_tr

    # Fallback when no HumanMessage is present
    no_human = graph._with_overlay([sys_msg], "OVERLAY")
    assert [m.content for m in no_human] == ["system", "OVERLAY"]


def test_end_to_end_hop1_and_hop2_preserve_prefix_before_current_question(monkeypatch):
    seen_rounds: list[list] = []

    class _CapturingModel:
        def bind_tools(self, tools, tool_choice=None):
            return self

        async def ainvoke(self, messages, **_kw):
            seen_rounds.append(list(messages))
            if len(seen_rounds) == 1:
                return AIMessage(
                    content="",
                    tool_calls=[{"name": "get_lab_trends", "args": {"analyte": "potassium"}, "id": "c1"}],
                )
            return AIMessage(content="Potassium trended from 4.9 to 3.8 mmol/L ^[2].")

    stub = _CapturingModel()
    monkeypatch.setattr(model_gateway, "build_llm", lambda *_a, **_kw: stub)

    asyncio.run(
        graph.ask(
            _box(),
            "What was her potassium?",
            hadm_id=HADM,
            model=model_gateway.GEMINI_MODEL,
            turns=[EHR_TURN],
        )
    )

    assert len(seen_rounds) == 2
    hop1, hop2 = seen_rounds

    # Exact prefix [SystemMessage, replayed HumanMessage, replayed AIMessage, overlay, current question]
    # is byte-for-byte identical across hops (KV-cache stability, no Hop-2 duplication).
    assert hop1[:5] == hop2[:5]
    assert isinstance(hop1[0], SystemMessage)
    assert isinstance(hop1[1], HumanMessage)
    assert isinstance(hop1[2], AIMessage)

    # Overlay sits immediately before the current question on BOTH Hop 1 and Hop 2
    assert isinstance(hop1[3], HumanMessage) and "<session_evidence_state>" in hop1[3].content
    assert isinstance(hop1[4], HumanMessage) and hop1[4].content == "What was her potassium?"

    assert isinstance(hop2[3], HumanMessage) and "<session_evidence_state>" in hop2[3].content
    assert "mmol/l" not in hop2[3].content.lower()
    assert isinstance(hop2[4], HumanMessage) and hop2[4].content == "What was her potassium?"
    assert isinstance(hop2[5], AIMessage) and hop2[5].tool_calls
    assert isinstance(hop2[6], ToolMessage)


# ---------------------------------------------------------------------------
# 4. Named route_after_agent coroutine & dead router_model removal
# ---------------------------------------------------------------------------


def test_build_graph_uses_named_route_after_agent_and_omits_router_model():
    import dataclasses
    import inspect

    assert "router_model" not in {f.name for f in dataclasses.fields(graph._GraphRuntime)}

    compiled = graph.build_graph(_box(), graph.GraphConfig(question="What happened?"))
    agent_branches = compiled.builder.branches["agent"]
    assert len(agent_branches) == 1
    branch = next(iter(agent_branches.values())).path
    branch_fn = getattr(branch, "afunc", None) or getattr(branch, "func", None)
    assert branch_fn is not None
    assert branch_fn.__name__ == "route_after_agent"
    assert inspect.iscoroutinefunction(branch_fn)


# ---------------------------------------------------------------------------
# 5. Turn 2+ Hop-1 stage labels & _saw_current_turn_model_step
# ---------------------------------------------------------------------------


def test_saw_current_turn_model_step_distinguishes_prior_turns_from_current_hops():
    t1_q = HumanMessage(content="turn 1 q")
    t1_a = AIMessage(content="turn 1 a")
    cur_q = HumanMessage(content="current q")
    demand = HumanMessage(content=graph.prompts.RETRIEVAL_DEMAND)

    assert graph._saw_current_turn_model_step({"messages": [SystemMessage(content="sys"), cur_q]}) is False
    assert graph._saw_current_turn_model_step({"messages": [SystemMessage(content="sys"), t1_q, t1_a, cur_q]}) is False
    assert graph._saw_current_turn_model_step({
        "messages": [SystemMessage(content="sys"), t1_q, t1_a, cur_q, AIMessage(content="", tool_calls=[])],
    }) is True
    assert graph._saw_current_turn_model_step({
        "messages": [SystemMessage(content="sys"), cur_q, AIMessage(content="draft"), demand],
        "retrieval_demanded": True,
    }) is True
    assert graph._saw_current_turn_model_step({
        "messages": [SystemMessage(content="sys"), cur_q],
        "tool_calls": [{"name": "get_lab_trends", "args": {}, "response": {}}],
    }) is True


def test_turn2_hop1_emits_checking_or_planning_label_then_reviewing_on_hop2(monkeypatch):
    class _TwoHopLitModel:
        def __init__(self) -> None:
            self.hop = 0

        def bind_tools(self, tools, tool_choice=None):
            return self

        async def ainvoke(self, messages, **_kw):
            self.hop += 1
            if self.hop == 1:
                return AIMessage(
                    content="",
                    tool_calls=[{"name": "search_literature", "args": {"query": "heart failure"}, "id": "l1"}],
                )
            return AIMessage(content="Studies report benefit ^[PMID: 24108298].")

    box = _box()

    async def _lit_call(name: str, arguments: dict) -> dict:
        if name == "search_literature":
            return {
                "query": "heart failure",
                "returned": 1,
                "articles": [{"pmid": "24108298", "title": "HF", "journal": "JAMA", "pub_date": "2024", "abstract": "Benefit."}],
            }
        return EHR_SECTIONS

    box.call = _lit_call
    monkeypatch.setattr(model_gateway, "build_llm", lambda *_a, **_kw: _TwoHopLitModel())
    events_pre_tool: list[dict] = []
    pubmed_turn = {
        "question": "/pubmed heart failure",
        "answer": "Initial study ^[PMID: 11111111].",
        "tool_calls": [
            {
                "name": "search_literature",
                "args": {"query": "heart failure"},
                "payload": {"returned": 1, "articles": [{"pmid": "11111111", "title": "Old", "journal": "J", "pub_date": "2023", "abstract": "A"}]},
            }
        ],
    }
    asyncio.run(
        graph.ask(
            box,
            "What else does the published literature report on heart failure?",
            hadm_id=HADM,
            model=model_gateway.GEMINI_MODEL,
            turns=[pubmed_turn],
            intent="follow_up",
            on_event=events_pre_tool.append,
        )
    )
    review_labels = [e["label"] for e in events_pre_tool if e.get("stage") == stages.STAGE_REVIEWING]
    assert review_labels == ["Planning Clinical Lookup", "Reviewing the Evidence"]

    # When Turn 2+ already holds all needed evidence (synthesis turn), Hop 1 emits "Checking Session Evidence"
    class _OneHopModel:
        def bind_tools(self, tools, tool_choice=None):
            return self

        async def ainvoke(self, messages, **_kw):
            return AIMessage(content="Patient stabilized after diuresis ^[1].")

    monkeypatch.setattr(model_gateway, "build_llm", lambda *_a, **_kw: _OneHopModel())
    events_synth: list[dict] = []
    ehr_with_lit = {
        "question": "/ehr For admission 90000069.",
        "answer": "Stabilized after diuresis ^[1]. Benchmark rate is 2.5% ^[PMID: 24108298].",
        "tool_calls": [
            {"name": "rag_search_sections", "args": {"hadm_id": HADM}, "payload": EHR_SECTIONS},
            {
                "name": "predict_readmission",
                "args": {"hadm_id": HADM},
                "payload": {"hadm_id": HADM, "probability": 0.08, "threshold": 0.11, "decision": 0, "top_factors": []},
            },
            {
                "name": "search_literature",
                "args": {"query": "heart failure", "scope": "readmission"},
                "payload": {
                    "hadm_id": HADM,
                    "returned": 1,
                    "articles": [{"pmid": "24108298", "title": "HF Cohort", "journal": "JAMA", "pub_date": "2024", "abstract": "2.5%"}],
                },
            },
        ],
    }
    asyncio.run(
        graph.ask(
            _box(),
            "How does the peer reviewed medical research compare to the risk model?",
            hadm_id=HADM,
            model=model_gateway.GEMINI_MODEL,
            turns=[ehr_with_lit],
            on_event=events_synth.append,
        )
    )
    synth_labels = [e["label"] for e in events_synth if e.get("stage") == stages.STAGE_REVIEWING]
    assert synth_labels == ["Checking Session Evidence"]


# ---------------------------------------------------------------------------
# 6. Direct build_graph callers freeze turn_overlay on Hop 1 for Hop 2
# ---------------------------------------------------------------------------


def test_direct_build_graph_freezes_overlay_on_hop1_for_hop2(monkeypatch):
    seen_rounds: list[list] = []

    class _CapturingDirectModel:
        def bind_tools(self, tools, tool_choice=None):
            return self

        async def ainvoke(self, messages, **_kw):
            seen_rounds.append(list(messages))
            if len(seen_rounds) == 1:
                return AIMessage(
                    content="",
                    tool_calls=[{"name": "get_lab_trends", "args": {"analyte": "potassium"}, "id": "c1"}],
                )
            return AIMessage(content="Potassium fell ^[1].")

    monkeypatch.setattr(model_gateway, "build_llm", lambda *_a, **_kw: _CapturingDirectModel())
    cfg = graph.GraphConfig(model=model_gateway.GEMINI_MODEL, question="What was her potassium?")
    compiled = graph.build_graph(_box(), cfg)
    record = SessionEvidenceState(hadm_id=HADM)
    record.ingest_tool_output("rag_search_sections", {"hadm_id": HADM}, EHR_SECTIONS)
    initial_state = {
        "messages": [
            SystemMessage(content="sys"),
            HumanMessage(content="/ehr"),
            AIMessage(content="Stabilized ^[1]."),
            HumanMessage(content="What was her potassium?"),
        ],
        "tool_calls": [],
        "tool_attempts": 0,
        "replayed_tool_calls": [EHR_TURN["tool_calls"][0]],
        "evidence_state": record,
        "retrieval_demanded": False,
        "allowed_tools": cfg.allowed_tools or graph._freetext_allowed(False, False, question=cfg.question),
        "question": cfg.question,
        "hadm_id": HADM,
    }
    asyncio.run(compiled.ainvoke(initial_state))
    assert len(seen_rounds) == 2
    assert seen_rounds[0][3].content == seen_rounds[1][3].content
    assert "mmol/l" not in seen_rounds[1][3].content.lower()


# ---------------------------------------------------------------------------
# 7. Literature tool unbinding, error retry, and additional-literature cues
# ---------------------------------------------------------------------------


def test_asks_for_additional_literature_and_search_literature_unbinding():
    assert graph._asks_for_additional_literature("What else does the published literature report on HF?") is True
    assert graph._asks_for_additional_literature("Are there other studies on diuretics?") is True
    assert graph._asks_for_additional_literature("Show me additional literature beyond this") is True
    assert graph._asks_for_additional_literature("How does the peer reviewed medical research compare to the risk model?") is False

    allowed = frozenset({"search_literature", "rag_search", "rag_search_sections"})
    # Successful search_literature spends search_literature on Hop 2
    spent_ok = {
        "tool_calls": [{"name": "search_literature", "args": {"query": "hf"}, "response": {"returned": 1, "articles": []}}],
        "replayed_tool_calls": [],
    }
    assert "search_literature" not in graph._still_bound(allowed, spent_ok)

    # Errored search_literature (e.g., patient_identifier_refused) MUST stay bound for retry
    errored = {
        "tool_calls": [{"name": "search_literature", "args": {"query": "90000069"}, "response": {"error": "patient_identifier_refused"}}],
        "replayed_tool_calls": [],
    }
    assert "search_literature" in graph._still_bound(allowed, errored)
    assert graph._ready_for_direct_answer(errored, graph.GraphConfig(wants_literature=True, question="Search literature")) is False
    assert graph._ready_for_direct_answer(spent_ok, graph.GraphConfig(wants_literature=True, question="Search literature")) is True

    # Declared follow-up asking "What else..." does not bind discharge_medications or get_lab_trends
    followup_lit_allowed = graph._freetext_allowed(
        False, True, declared_follow_up=True, intent="follow_up",
        question="What else does the published literature report on heart failure?",
    )
    assert followup_lit_allowed == routing.LITERATURE_QUESTION_TOOLS
    assert "discharge_medications" not in followup_lit_allowed
    assert "get_lab_trends" not in followup_lit_allowed


def test_post_search_literature_hop2_unbinds_tools_and_streams_live(monkeypatch):
    recorded_bindings: list[list[str]] = []
    call_log: list[tuple[bool, bool]] = []

    class _BoundWrapper:
        def __init__(self, owner, names: list[str]) -> None:
            self._owner = owner
            self._names = names

        async def astream(self, messages):
            recorded_bindings.append(self._names)
            yield AIMessageChunk(
                content="",
                tool_call_chunks=[{"name": "search_literature", "args": '{"query": "heart failure"}', "id": "lit1", "index": 0}],
            )

    class _LitStreamModel:
        def bind_tools(self, tools, tool_choice=None):
            return _BoundWrapper(self, sorted(t.name for t in tools))

        async def astream(self, messages):
            recorded_bindings.append([])
            yield AIMessageChunk(content="Published studies report reduced readmissions ^[PMID: 24108298].")

    box = _box()

    async def _lit_call(name: str, arguments: dict) -> dict:
        if name == "search_literature":
            return {
                "query": "heart failure",
                "returned": 1,
                "articles": [{"pmid": "24108298", "title": "HF study", "journal": "JAMA", "pub_date": "2024", "abstract": "Benefit."}],
            }
        return EHR_SECTIONS

    box.call = _lit_call

    orig_call_model = graph._call_model

    async def _spy_call_model(client, msgs, cfg, *, immediate: bool, emit_deltas: bool = True):
        call_log.append((immediate, emit_deltas))
        return await orig_call_model(client, msgs, cfg, immediate=immediate, emit_deltas=emit_deltas)

    monkeypatch.setattr(model_gateway, "build_llm", lambda *_a, **_kw: _LitStreamModel())
    monkeypatch.setattr(graph, "_call_model", _spy_call_model)

    events: list[dict] = []
    pubmed_turn = {
        "question": "/pubmed heart failure",
        "answer": "Initial study ^[PMID: 11111111].",
        "tool_calls": [
            {
                "name": "search_literature",
                "args": {"query": "heart failure"},
                "payload": {"returned": 1, "articles": [{"pmid": "11111111", "title": "Old", "journal": "J", "pub_date": "2023", "abstract": "A"}]},
            }
        ],
    }
    asyncio.run(
        graph.ask(
            box,
            "What else does the published literature report on heart failure?",
            hadm_id=HADM,
            model=model_gateway.GEMINI_MODEL,
            turns=[pubmed_turn],
            intent="follow_up",
            prose_stream=True,
            on_event=events.append,
        )
    )
    assert call_log == [(False, False), (True, True)]
    assert recorded_bindings[0] == sorted(routing.LITERATURE_QUESTION_TOOLS)
    assert recorded_bindings[1] == []  # Unbound chat_model on Hop 2!
    deltas = "".join(e["text"] for e in events if e.get("stage") == stages.STAGE_ANSWER_DELTA)
    assert "Published studies report reduced readmissions" in deltas


# ---------------------------------------------------------------------------
# 8. /pubmed skips MCP chart re-fetching on replay_messages
# ---------------------------------------------------------------------------


def test_pubmed_command_skips_mcp_chart_rehydration_in_replay(monkeypatch):
    called_tools: list[str] = []
    box = _box()

    async def _recording_call(name: str, arguments: dict) -> dict:
        called_tools.append(name)
        if name == "search_literature":
            return {"query": "sepsis", "returned": 1, "articles": [{"pmid": "24108298", "title": "Sepsis", "journal": "J", "pub_date": "2024", "abstract": "Text."}]}
        raise AssertionError(f"Unexpected MCP chart re-fetch for /pubmed: {name}")

    box.call = _recording_call

    class _CmdModel:
        async def ainvoke(self, messages, **_kw):
            return AIMessage(content="Literature synthesis ^[PMID: 24108298].")

    monkeypatch.setattr(model_gateway, "build_llm", lambda *_a, **_kw: _CmdModel())

    unhydrated_ehr_turn = {
        "question": "/ehr For admission 90000069.",
        "answer": "Patient stabilized ^[1].",
        "tool_calls": [
            {"name": "rag_search_sections", "args": {"hadm_id": HADM}, "payload": None},
            {"name": "predict_readmission", "args": {"hadm_id": HADM}, "payload": None},
        ],
    }

    state = asyncio.run(
        graph.ask(
            box,
            "sepsis",
            question_kind="literature",
            topic="sepsis",
            hadm_id=HADM,
            model=model_gateway.GEMINI_MODEL,
            turns=[unhydrated_ehr_turn],
        )
    )
    assert called_tools == ["search_literature"]
    assert "Literature synthesis" in graph.final_text(state)


def test_turn2_synthesis_keeps_tools_bound_for_kv_cache_and_streams_live(monkeypatch):
    recorded_bindings: list[list[str]] = []
    call_log: list[tuple[bool, bool]] = []

    class _BoundWrapper:
        def __init__(self, names: list[str]) -> None:
            self._names = names

        async def astream(self, messages):
            recorded_bindings.append(self._names)
            yield AIMessageChunk(content="Estimate exceeds 2.5% ^[PMID: 24108298].")

    class _SynthModel:
        def bind_tools(self, tools, tool_choice=None):
            return _BoundWrapper(sorted(t.name for t in tools))

        async def astream(self, messages):
            recorded_bindings.append([])
            yield AIMessageChunk(content="Estimate exceeds 2.5% ^[PMID: 24108298].")

    orig_call_model = graph._call_model

    async def _spy_call_model(client, msgs, cfg, *, immediate: bool, emit_deltas: bool = True):
        call_log.append((immediate, emit_deltas))
        return await orig_call_model(client, msgs, cfg, immediate=immediate, emit_deltas=emit_deltas)

    monkeypatch.setattr(model_gateway, "build_llm", lambda *_a, **_kw: _SynthModel())
    monkeypatch.setattr(graph, "_call_model", _spy_call_model)
    events: list[dict] = []
    ehr_with_lit = {
        "question": "/ehr For admission 90000069.",
        "answer": "Stabilized after diuresis ^[1]. Benchmark rate is 2.5% ^[PMID: 24108298].",
        "tool_calls": [
            {"name": "rag_search_sections", "args": {"hadm_id": HADM}, "payload": EHR_SECTIONS},
            {
                "name": "predict_readmission",
                "args": {"hadm_id": HADM},
                "payload": {"hadm_id": HADM, "probability": 0.08, "threshold": 0.11, "decision": 0, "top_factors": []},
            },
            {
                "name": "search_literature",
                "args": {"query": "heart failure", "scope": "readmission"},
                "payload": {
                    "hadm_id": HADM,
                    "returned": 1,
                    "articles": [{"pmid": "24108298", "title": "HF Cohort", "journal": "JAMA", "pub_date": "2024", "abstract": "2.5%"}],
                },
            },
        ],
    }
    question = "How does the peer reviewed medical research for readmission risk compare to the risk model?"
    assert graph._ready_for_direct_answer(
        {
            "tool_calls": [],
            "replayed_tool_calls": ehr_with_lit["tool_calls"],
            "evidence_state": SessionEvidenceState(hadm_id=HADM),
            "retrieval_demanded": False,
        },
        graph.GraphConfig(question=question, wants_literature=True, risk_score_question=True),
    ) is False

    asyncio.run(
        graph.ask(
            _box(),
            question,
            hadm_id=HADM,
            model=model_gateway.GEMINI_MODEL,
            turns=[ehr_with_lit],
            prose_stream=True,
            on_event=events.append,
        )
    )
    assert len(recorded_bindings) == 1
    assert recorded_bindings[0]  # Tools stay bound on Turn 2+ Hop 1 for KV-cache stability
    assert call_log == [(True, True)]
    assert [e["label"] for e in events if e.get("stage") == stages.STAGE_REVIEWING] == ["Checking Session Evidence"]
    assert "".join(e["text"] for e in events if e.get("stage") == stages.STAGE_ANSWER_DELTA) == "Estimate exceeds 2.5% ^[PMID: 24108298]."


def test_turn_span_with_id_updates_active_turn_root_and_strips_langfuse_keys(monkeypatch):
    updates: list[dict] = []

    class _FakeSpan:
        def update(self, *, metadata: dict) -> None:
            updates.append(metadata)

    fake_root = _FakeSpan()
    monkeypatch.setattr(graph.observability, "current_turn_span", lambda: fake_root)
    monkeypatch.setattr(graph.observability, "span_trace_id", lambda span: "trace-123" if span is fake_root else None)

    metadata = {
        "turn": 2,
        "allowed_tools": ["discharge_medications", "rag_search", "rag_search_sections"],
        "langfuse_session_id": "run1:hadm_90000069",
        "langfuse_tags": ["turn:2", "hadm:90000069"],
    }
    with graph._turn_span_with_id("free_text.turn2", metadata) as (span, trace_id):
        assert span is fake_root
        assert trace_id == "trace-123"

    assert len(updates) == 1
    assert updates[0]["allowed_tools"] == ["discharge_medications", "rag_search", "rag_search_sections"]
    assert updates[0]["turn"] == 2
    assert "langfuse_session_id" not in updates[0]
    assert "langfuse_tags" not in updates[0]


def test_meds_command_still_rehydrates_missing_replay_payloads(monkeypatch):
    called_tools: list[str] = []
    box = _box()

    async def _recording_call(name: str, arguments: dict) -> dict:
        called_tools.append(name)
        if name == "rag_search_sections":
            return EHR_SECTIONS
        if name == "discharge_medications":
            return MEDS_PAYLOAD
        return {}

    box.call = _recording_call

    class _MedsExtractModel:
        async def ainvoke(self, messages, **_kw):
            return AIMessage(content='{"medications": [{"medication": "Furosemide", "dosage": "40 mg", "frequency": "daily", "route": "PO", "setting": "discharge"}]}')

    monkeypatch.setattr(model_gateway, "build_llm", lambda *_a, **_kw: _MedsExtractModel())
    unhydrated_ehr_turn = {
        "question": "/ehr For admission 90000069.",
        "answer": "Patient stabilized ^[1].",
        "tool_calls": [
            {"name": "rag_search_sections", "args": {"hadm_id": HADM}, "payload": None},
        ],
    }
    state = asyncio.run(
        graph.ask(
            box,
            "What medications was she discharged on?",
            question_kind="meds",
            hadm_id=HADM,
            model=model_gateway.GEMINI_MODEL,
            turns=[unhydrated_ehr_turn],
        )
    )
    assert called_tools == ["rag_search_sections", "discharge_medications"]
    assert [c["name"] for c in state["replayed_tool_calls"]] == ["rag_search_sections"]
