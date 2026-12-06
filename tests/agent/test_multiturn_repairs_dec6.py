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


def test_router_hop_passes_emit_deltas_false_and_suppresses_draft_deltas(monkeypatch):
    """On a router hop (`router_model` bound), `_call_model` receives `emit_deltas=False`
    and never emits discarded prose drafts as `answer_delta`, while Hop 2 synthesis
    on `chat_model` emits deltas and unbound malformed fallback passes `emit_deltas=True`.
    """
    call_log: list[tuple[str, bool, bool]] = []

    class _BoundLLM:
        def __init__(self, role: str) -> None:
            self.role = role

        async def astream(self, messages):
            if self.role == "router":
                yield AIMessageChunk(
                    content="",
                    tool_call_chunks=[
                        {"name": "get_lab_trends", "args": '{"analyte": "potassium"}', "id": "call_1", "index": 0}
                    ],
                )
            else:
                yield AIMessageChunk(content="Potassium fell from 4.9 to 3.8 mmol/L ^[1].")

    class _RoleModel:
        def __init__(self, role: str) -> None:
            self.role = role

        def bind_tools(self, tools, tool_choice=None):
            return _BoundLLM(self.role)

        async def astream(self, messages):
            yield AIMessageChunk(content="Potassium fell from 4.9 to 3.8 mmol/L ^[1].")

    def _build_llm(model_name: str, **_kw):
        if model_name == model_gateway.FAST_COMMAND_MODEL:
            return _RoleModel("router")
        return _RoleModel("chat")

    orig_call_model = graph._call_model

    async def _spy_call_model(client, msgs, cfg, *, immediate: bool, emit_deltas: bool = True):
        role = getattr(client, "role", "unknown")
        call_log.append((role, immediate, emit_deltas))
        return await orig_call_model(client, msgs, cfg, immediate=immediate, emit_deltas=emit_deltas)

    monkeypatch.setattr(model_gateway, "build_llm", _build_llm)
    monkeypatch.setattr(graph, "_call_model", _spy_call_model)

    events: list[dict] = []
    state = asyncio.run(
        graph.ask(
            _box(),
            "What was her potassium?",
            hadm_id=HADM,
            model=model_gateway.GEMINI_MODEL,
            turns=[EHR_TURN],
            prose_stream=True,
            on_event=events.append,
        )
    )

    assert call_log == [
        ("router", False, False),
        ("chat", True, True),
    ]
    deltas = [e["text"] for e in events if e.get("stage") == stages.STAGE_ANSWER_DELTA]
    assert deltas == ["Potassium fell from 4.9 to 3.8 mmol/L ^[1]."]
    assert "Potassium" in graph.final_text(state)


def test_router_draft_prose_never_leaks_answer_delta(monkeypatch):
    """If the router hop produces text instead of a tool call before `demand_retrieval`,
    that discarded draft prose must NEVER be emitted as `answer_delta`.
    """
    class _DraftThenToolRouter:
        def __init__(self) -> None:
            self.calls = 0

        def bind_tools(self, tools, tool_choice=None):
            return self

        async def astream(self, messages):
            self.calls += 1
            if self.calls == 1:
                yield AIMessageChunk(content="Discarded router draft prose.")
            else:
                yield AIMessageChunk(
                    content="",
                    tool_call_chunks=[
                        {"name": "rag_search", "args": '{"query": "course"}', "id": "c_r", "index": 0}
                    ],
                )

    class _Chat:
        def bind_tools(self, tools, tool_choice=None):
            return self

        async def astream(self, messages):
            yield AIMessageChunk(content="Final verified answer ^[1].")

    router = _DraftThenToolRouter()
    chat = _Chat()
    monkeypatch.setattr(
        model_gateway,
        "build_llm",
        lambda name, **_kw: router if name == model_gateway.FAST_COMMAND_MODEL else chat,
    )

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
    assert "Discarded router draft prose" not in deltas
    assert deltas == "Final verified answer ^[1]."
    assert "Final verified answer" in graph.final_text(state)


def test_unbound_fallback_after_malformed_tool_call_passes_emit_deltas_true(monkeypatch):
    call_log: list[tuple[bool, bool]] = []

    class _StubBound:
        pass

    class _StubChat:
        def bind_tools(self, *_a, **_kw):
            return _StubBound()

    class _StubRouter:
        def bind_tools(self, *_a, **_kw):
            return _StubBound()

    def _build_llm(model_name: str, **_kw):
        return _StubRouter() if model_name == model_gateway.FAST_COMMAND_MODEL else _StubChat()

    malformed = AIMessage(content="", response_metadata={"finish_reason": "MALFORMED_FUNCTION_CALL"})
    responses = [malformed, malformed, AIMessage(content="Recovered answer.")]

    async def _fake_call_model(client, msgs, cfg, *, immediate: bool, emit_deltas: bool = True):
        call_log.append((immediate, emit_deltas))
        return responses.pop(0)

    monkeypatch.setattr(model_gateway, "build_llm", _build_llm)
    monkeypatch.setattr(graph, "_call_model", _fake_call_model)

    record_ehr = SessionEvidenceState(hadm_id=HADM)
    record_ehr.ingest_tool_output("rag_search_sections", {"hadm_id": HADM}, EHR_SECTIONS)

    cfg = graph.GraphConfig(
        model=model_gateway.GEMINI_MODEL,
        question="What was her potassium?",
        lab_driver_question=True,
        domains=frozenset({routing.DOMAIN_LABS}),
    )
    rt = graph.build_graph(_box(), cfg)
    state = {
        "messages": [SystemMessage(content="sys"), HumanMessage(content="What was her potassium?")],
        "tool_calls": [],
        "replayed_tool_calls": [{"name": "rag_search_sections", "args": {"hadm_id": HADM}, "response": EHR_SECTIONS}],
        "evidence_state": record_ehr,
        "tool_attempts": 0,
        "retrieval_demanded": False,
        "allowed_tools": graph._freetext_allowed(False, False, True, question=cfg.question),
        "question": cfg.question,
        "hadm_id": HADM,
    }
    asyncio.run(rt.ainvoke(state))
    assert call_log == [
        (False, False),  # initial router attempt
        (False, False),  # malformed retry on router
        (True, True),    # unbound fallback on chat_model
    ]


# ---------------------------------------------------------------------------
# 2. Turn 2+ lab/med follow-ups after /ehr route Hop 1 to router_model
# ---------------------------------------------------------------------------


def test_use_router_for_step_routes_unfetched_lab_and_med_followups_on_hop1():
    record_ehr = SessionEvidenceState(hadm_id=HADM)
    record_ehr.ingest_tool_output("rag_search_sections", {"hadm_id": HADM}, EHR_SECTIONS)

    # Lab follow-up after /ehr -> Hop 1 uses router
    lab_cfg = graph.GraphConfig(
        model=model_gateway.GEMINI_MODEL,
        question="What was her potassium?",
        lab_driver_question=True,
        domains=frozenset({routing.DOMAIN_LABS}),
    )
    lab_state = {
        "question": "What was her potassium?",
        "tool_calls": [],
        "retrieval_demanded": False,
        "evidence_state": record_ehr,
        "allowed_tools": frozenset({"get_lab_trends", "rag_search"}),
    }
    assert graph._use_router_for_step(lab_state, lab_cfg, frozenset({"get_lab_trends", "rag_search"})) is True

    # Med follow-up after /ehr (DOMAIN_MEDICATIONS and "meds" alias both accepted) -> Hop 1 uses router
    for domain_val in (routing.DOMAIN_MEDICATIONS, "meds"):
        med_cfg = graph.GraphConfig(
            model=model_gateway.GEMINI_MODEL,
            question="What medications was she discharged on?",
            domains=frozenset({domain_val}),
        )
        med_state = {
            "question": med_cfg.question,
            "tool_calls": [],
            "retrieval_demanded": False,
            "evidence_state": record_ehr,
            "allowed_tools": frozenset({"discharge_medications", "rag_search"}),
        }
        assert graph._use_router_for_step(
            med_state, med_cfg, frozenset({"discharge_medications", "rag_search"})
        ) is True

    # Once discharge_medications is already in checked_sections -> Hop 1 does NOT use router
    record_with_meds = SessionEvidenceState(hadm_id=HADM)
    record_with_meds.ingest_tool_output("discharge_medications", {"hadm_id": HADM}, MEDS_PAYLOAD)
    assert graph._use_router_for_step(
        {**med_state, "evidence_state": record_with_meds},
        med_cfg,
        frozenset({"discharge_medications", "rag_search"}),
    ) is False

    # Hop 2 (tool_calls non-empty) -> False
    assert graph._use_router_for_step(
        {**lab_state, "tool_calls": [{"name": "get_lab_trends", "response": LABS_POTASSIUM}]},
        lab_cfg,
        frozenset({"rag_search"}),
    ) is False

    # manifest_answers_question=True -> False
    assert graph._use_router_for_step(
        lab_state,
        graph.GraphConfig(
            model=model_gateway.GEMINI_MODEL,
            question=lab_cfg.question,
            lab_driver_question=True,
            manifest_answers_question=True,
        ),
        frozenset({"get_lab_trends"}),
    ) is False


def test_turn2_med_followup_after_ehr_routes_hop1_to_router_model(monkeypatch):
    models_used: list[str] = []

    class _Model:
        def __init__(self, model_name: str) -> None:
            self.model_name = model_name

        def bind_tools(self, tools, tool_choice=None):
            return _Bound(self.model_name)

        async def ainvoke(self, messages, **_kw):
            models_used.append(self.model_name)
            return AIMessage(content="Discharged on Furosemide 40 mg PO daily ^[2].")

    class _Bound:
        def __init__(self, model_name: str) -> None:
            self.model_name = model_name

        async def ainvoke(self, messages, **_kw):
            models_used.append(self.model_name)
            if self.model_name == model_gateway.FAST_COMMAND_MODEL:
                return AIMessage(
                    content="",
                    tool_calls=[{"name": "discharge_medications", "args": {"hadm_id": HADM}, "id": "call_m1"}],
                )
            return AIMessage(content="Discharged on Furosemide 40 mg PO daily ^[2].")

    monkeypatch.setattr(model_gateway, "build_llm", lambda name, **_kw: _Model(name))

    state = asyncio.run(
        graph.ask(
            _box(),
            "What discharge medications was she prescribed?",
            hadm_id=HADM,
            model=model_gateway.GEMINI_MODEL,
            turns=[EHR_TURN],
        )
    )

    assert models_used == [model_gateway.FAST_COMMAND_MODEL, model_gateway.GEMINI_MODEL]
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

    # Exact prefix [SystemMessage, replayed HumanMessage, replayed AIMessage] is identical across hops
    assert hop1[:3] == hop2[:3]
    assert isinstance(hop1[0], SystemMessage)
    assert isinstance(hop1[1], HumanMessage)
    assert isinstance(hop1[2], AIMessage)

    # Overlay sits immediately before the current question on BOTH Hop 1 and Hop 2
    assert isinstance(hop1[3], HumanMessage) and "<session_evidence_state>" in hop1[3].content
    assert isinstance(hop1[4], HumanMessage) and hop1[4].content == "What was her potassium?"

    assert isinstance(hop2[3], HumanMessage) and "<session_evidence_state>" in hop2[3].content
    assert isinstance(hop2[4], HumanMessage) and hop2[4].content == "What was her potassium?"
    assert isinstance(hop2[5], AIMessage) and hop2[5].tool_calls
    assert isinstance(hop2[6], ToolMessage)
