"""Regression tests for Wave 1 bug fixes across agent, MCP, and guardrail layers."""

from __future__ import annotations

import asyncio
from unittest.mock import patch

from langchain_core.messages import AIMessage

from services.agent import turn
from services.agent.engine import comparators, deterministic, graph, prompts
from services.agent.engine import model as model_gateway
from services.agent.postprocess import answer as answer_text
from services.agent.postprocess import guardrail
from services.agent.postprocess.evidence_state import SessionEvidenceState
from services.agent.routing import encounter, routing
from services.mcp.dependencies.labs import synthetic
from services.mcp.tools import prediction, retrieval


def test_labs_strip_markers_updates_response_message():
    class _LabsBox:
        async def call(self, name, args):
            return {
                "hadm_id": 90000015,
                "returned": 1,
                "trends": [{
                    "key": "sodium",
                    "label": "Sodium",
                    "unit": "mmol/L",
                    "reference_low": 135.0,
                    "reference_high": 145.0,
                    "decimals": 0,
                    "anchored": True,
                    "series": [{"day": 1.0, "value": 138.0, "flag": "normal"}],
                }],
                "synthetic": True,
                "source": "synthetic",
            }

    class _MarkerModel:
        def bind_tools(self, *args, **kwargs):
            raise AssertionError("unexpected bind_tools")

        async def ainvoke(self, messages, config=None):
            return AIMessage(content="All labs stayed normal ^[1].")

    with patch.object(model_gateway, "build_llm", lambda name, **_kw: _MarkerModel()):
        state = asyncio.run(deterministic.run_command(
            _LabsBox(),
            routing.command_for("labs"),
            90000015,
            question="/labs",
            model="test-model",
            encounter_type=encounter.INPATIENT,
        ))
    graph._settle(state, prose=graph.final_text(state))

    assert "^[1]" not in graph.final_text(state)
    assert "All labs stayed normal." in graph.final_text(state)


def test_ehr_fold_unsupported_plan_heading_persists_without_risk_section():
    class _NoPredictBox:
        async def call(self, name, args):
            if name == "rag_search_sections":
                return {
                    "returned": 1,
                    "passages": [{"id": "n1:brief_hospital_course:0",
                                  "section": "brief_hospital_course",
                                  "text": "Uncomplicated inpatient stay."}],
                }
            if name == "predict_readmission":
                return {"error": "prediction_failed", "message": "down"}
            return {"returned": 0, "articles": []}

    class _EhrModel:
        def bind_tools(self, *args, **kwargs):
            raise AssertionError("unexpected bind_tools")

        async def ainvoke(self, messages, config=None):
            return AIMessage(
                content="**Clinical course.** Uncomplicated stay ^[1].\n\n"
                        "**Discharge plan & medications.** No discharge instructions documented."
            )

    with patch.object(model_gateway, "build_llm", lambda name, **_kw: _EhrModel()):
        state = asyncio.run(deterministic.run_command(
            _NoPredictBox(),
            routing.command_for("summarize"),
            90000015,
            question="/ehr",
            model="test-model",
            encounter_type=encounter.INPATIENT,
        ))
    graph._settle(state, prose=graph.final_text(state))

    assert "**Discharge plan & medications.**" not in graph.final_text(state)


def test_outpatient_ehr_cancels_async_predict_when_context_task_resolves_outpatient():
    class _OutpatientBox:
        def __init__(self) -> None:
            self.calls: list[str] = []

        async def call(self, name, args):
            self.calls.append(name)
            if name == "predict_readmission":
                await asyncio.sleep(0.05)
                return {"probability": 0.2, "threshold": 0.3, "decision": 0,
                        "base_value": 0.1, "top_factors": []}
            return {"returned": 0, "passages": []}

    async def _context():
        return "<admission_metadata>\n- encounter: outpatient\n</admission_metadata>", encounter.OUTPATIENT

    async def _run():
        box = _OutpatientBox()
        task = asyncio.create_task(_context())
        state = await deterministic.run_command(
            box,
            routing.command_for("summarize"),
            90000051,
            question="/ehr",
            model="test-model",
            context_task=task,
        )
        return state

    state = asyncio.run(_run())
    assert state["deterministic_answer"] == answer_text.OUTPATIENT_EHR_NOTICE
    assert all(c["name"] != "predict_readmission" for c in state["tool_calls"])


def test_verify_comparator_checks_all_two_arm_figures_and_reports_rejected():
    target = comparators.ClinicalTarget(
        condition="heart failure",
        anchors=("heart failure",),
        procedure="",
        patient_age=70,
        patient_sex="M",
    )
    article = {
        "pmid": "12345678",
        "title": "Heart failure readmissions",
        "abstract": "30-day readmission rate was 12.3% in group A vs 15.4% in group B.",
        "journal": "J Med",
        "pub_date": "2024",
    }
    kept, reason = comparators.verify_comparator(
        {
            "pmid": "12345678",
            "reported_rate": "12.3% vs. 99.9%",
            "rate_sentence": "30-day readmission rate was 12.3% in group A vs 15.4% in group B.",
            "horizon_days": 30,
            "clinical_match": True,
        },
        {"12345678": article},
        target,
    )
    assert kept is None
    assert "not the figure" in reason

    class _FakeLLM:
        async def ainvoke(self, messages, config=None):
            return AIMessage(
                content='{"comparators": [{"pmid": "12345678", '
                        '"reported_rate": "12.3% vs. 99.9%", '
                        '"rate_sentence": "30-day readmission rate was 12.3% in group A vs 15.4% in group B.", '
                        '"horizon_days": 30, "clinical_match": true}]}'
            )

    async def _search(terms, wide=True):
        return {"articles": [article]}

    res = asyncio.run(comparators.extract_comparators(_FakeLLM(), target, search=_search))
    assert res.rows == []
    assert res.passes[0].rejected == tuple(res.rejected)
    assert len(res.passes[0].rejected) == 1


def test_build_graph_forwards_intent_and_ask_preserves_trace_id(monkeypatch):
    class _StubBox:
        _tools = {}

        async def load(self):
            return []

    captured: dict = {}
    real_allowed = graph._freetext_allowed

    def _spy_allowed(*args, **kwargs):
        captured["intent"] = kwargs.get("intent")
        return real_allowed(*args, **kwargs)

    class _DummyBound:
        async def ainvoke(self, msgs, config=None):
            return AIMessage(content="Prior inpatient days increased risk.")

    class _DummyChat:
        def bind_tools(self, tools, **kwargs):
            return _DummyBound()

        async def ainvoke(self, msgs, config=None):
            return AIMessage(content="Prior inpatient days increased risk.")

    monkeypatch.setattr(graph, "_freetext_allowed", _spy_allowed)
    monkeypatch.setattr(model_gateway, "build_llm", lambda *a, **kw: _DummyChat())

    graph.build_graph(
        _StubBox(),
        graph.GraphConfig(
            risk_driver_question=True,
            lab_driver_question=False,
            intent="risk_driver",
        ),
    )
    assert captured["intent"] == "risk_driver"

    class _Span:
        trace_id = "trace-abc-123"

    monkeypatch.setattr(graph.observability, "handler", lambda: None)
    monkeypatch.setattr(graph.observability, "current_turn_span", lambda: _Span())
    monkeypatch.setattr(graph.observability, "trace_id", lambda h: "")

    async def _fake_run_command(*args, **kwargs):
        return {
            "messages": [AIMessage(content="Done.")],
            "tool_calls": [],
            "replayed_tool_calls": [],
            "command": "labs",
        }

    monkeypatch.setattr(graph, "run_command", _fake_run_command)
    state = asyncio.run(graph.ask(
        _StubBox(), "/labs", question_kind="labs", hadm_id=90000015,
    ))
    assert state["langfuse_trace_id"] == "trace-abc-123"


def test_guardrail_abbreviation_safe_split_and_post_guard_recompaction():
    text = (
        "**Hospital course.** Dr. Smith started Lasix 20 mg p.o. b.i.d. after admission. "
        "Patient was discharged to hospice care."
    )
    cleaned, flags = guardrail.verify_dispositions(text, "Discharged home in stable condition.")
    assert "Dr. Smith started Lasix 20 mg p.o. b.i.d. after admission." in cleaned
    assert "hospice" not in cleaned
    assert flags == ["disposition_unsupported:hospice"]

    lab_cleaned, lab_flags = guardrail.verify_lab_values(
        "Dr. Lee noted Cr 1.1 mg/dL was stable. Cr was 9.9 mg/dL later.",
        "Cr 1.1 mg/dL",
    )
    assert "Dr. Lee noted Cr 1.1 mg/dL was stable." in lab_cleaned
    assert "9.9" not in lab_cleaned
    assert lab_flags == ["lab_value_unsupported:9.9 mg/dL"]

    evidence = SessionEvidenceState(hadm_id=90000015)
    evidence.ingest_tool_output(
        "rag_search",
        {"hadm_id": 90000015, "query": "stay"},
        {"returned": 2, "passages": [
            {"id": "n1:brief_hospital_course:0", "section": "brief_hospital_course",
             "text": "Treated for pneumonia."},
            {"id": "n1:discharge_instructions:1", "section": "discharge_instructions",
             "text": "Discharged home in good condition."},
        ]},
    )
    state = {
        "messages": [AIMessage(
            content="Patient was discharged to hospice ^[1]. Discharged home safely ^[2]."
        )],
        "tool_calls": [{"name": "rag_search", "args": {"hadm_id": 90000015, "query": "stay"},
                        "response": {"returned": 2, "passages": [
                            {"id": "n1:brief_hospital_course:0", "section": "brief_hospital_course",
                             "text": "Treated for pneumonia.", "cite": 1},
                            {"id": "n1:discharge_instructions:1", "section": "discharge_instructions",
                             "text": "Discharged home in good condition.", "cite": 2},
                        ]}}],
        "replayed_tool_calls": [],
        "evidence_state": evidence,
        "citation_display_map": {"1": 1, "2": 2},
        "citations_settled": True,
        "is_outpatient": False,
        "admission_context": "",
    }
    payload = asyncio.run(turn.compose_success("Summarize stay", state, trace="t1"))
    assert "^[1]" in payload["answer"]
    assert "^[2]" not in payload["answer"]
    assert payload["citation_map"] == {"1": 2}


def test_rag_search_targets_pertinent_results_and_rejects_bool_top_k():
    from services.mcp.retrieval import chunking

    assert "pertinent_results" in chunking.INDEX_SECTIONS
    assert "pertinent_results" in retrieval._sections_for_query("What were the admission labs?")
    assert retrieval._parse_datapoint_id("MT-2626-DS_pertinent_results_1") == (
        "MT-2626-DS",
        "pertinent_results",
    )
    bad = retrieval._search(90000015, "admission labs", top_k=True)
    assert bad["error"] == "bad_request"


def test_predict_readmission_catches_manifest_and_malformed_payload(monkeypatch):
    monkeypatch.setattr(prediction, "feature_order", lambda: (_ for _ in ()).throw(RuntimeError("gcs down")))
    err1 = asyncio.run(prediction.predict_readmission(90000015))
    assert err1["error"] == "manifest_unavailable"

    monkeypatch.setattr(prediction, "feature_order", lambda: ["age"])
    monkeypatch.setattr(
        prediction,
        "_source",
        lambda: type("_S", (), {"fetch": lambda self, h: {"age": 60}})(),
    )
    monkeypatch.setattr(
        prediction,
        "predict_one",
        lambda inst: ({"probability": "not-a-float"}, "m1"),
    )
    err2 = asyncio.run(prediction.predict_readmission(90000015))
    assert err2["error"] == "invalid_tool_response"


def test_synthetic_equal_min_max_preserves_exact_anchor():
    trends = {
        s["key"]: s
        for s in synthetic.lab_trends(
            90000015,
            features={"sodium_min": 138.0, "sodium_max": 138.0, "index_los_days": 5.0},
            analytes=["sodium"],
        )
    }
    values = [pt["value"] for pt in trends["sodium"]["series"]]
    assert min(values) == 138.0
    assert max(values) == 138.0


def test_comparators_child_pugh_age_horizon_percent_and_partial_split_fixes():
    # 1. Child-Pugh / adult exclusion phrases are not pediatric; <18 still matches (not EF <18%).
    assert comparators.names_pediatric_population("30-day readmission in Child-Pugh class B cirrhosis") is False
    assert comparators.names_pediatric_population("Adult patients (excluding pediatric patients)") is False
    assert comparators.names_pediatric_population("Pediatric patients were excluded from this study") is False
    assert comparators.names_pediatric_population("Patients with LVEF <18% were included") is False
    assert comparators.names_pediatric_population("Patients <18 years were included") is True

    cirrhosis = comparators.ClinicalTarget(
        condition="decompensated cirrhosis",
        procedure="",
        anchors=("decompensated cirrhosis",),
        patient_age=58,
        patient_sex="M",
    )
    cirrhosis_70 = comparators.ClinicalTarget(
        condition="decompensated cirrhosis",
        procedure="",
        anchors=("decompensated cirrhosis",),
        patient_age=70,
        patient_sex="M",
    )
    adult_65_sentence = "Among patients aged 65 years or older, the readmission rate was 14.2%."
    child_pugh_article = {
        "pmid": "55555555",
        "title": "30-Day Readmission in Child-Pugh Class B Cirrhosis",
        "abstract": adult_65_sentence,
        "journal": "Hepatology",
        "pub_date": "2024",
    }
    kept, reason = comparators.verify_comparator(
        {
            "pmid": "55555555",
            "reported_rate": "14.2%",
            "rate_sentence": adult_65_sentence,
            "horizon_days": 30,
            "clinical_match": True,
        },
        {"55555555": child_pugh_article},
        cirrhosis_70,
    )
    assert reason == ""
    assert kept is not None and kept["pub_date"] == "2024"
    assert "2024" in prompts.comparator_block([kept])

    # 2. _shares_a_percent_sign & decimal-prefix guard block "30%" and "6%" false matches.
    rate_article = {
        "pmid": "66666666",
        "title": "Readmission Outcomes",
        "abstract": "The 30-day readmission rate was 6.87% in this adult cohort.",
        "journal": "J Hosp Med",
        "pub_date": "2024",
    }
    for bad_rate in ("30%", "6%"):
        bad_kept, _ = comparators.verify_comparator(
            {
                "pmid": "66666666",
                "reported_rate": bad_rate,
                "rate_sentence": "The 30-day readmission rate was 6.87% in this adult cohort.",
                "horizon_days": 30,
                "clinical_match": True,
            },
            {"66666666": rate_article},
            cirrhosis,
        )
        assert bad_kept is None

    # 3. Elderly cohort guard allows general-adult "mean age 68" and rejects "65+ years" for age 55.
    age55 = comparators.ClinicalTarget(
        condition="decompensated cirrhosis",
        procedure="",
        anchors=("decompensated cirrhosis",),
        patient_age=55,
        patient_sex="M",
    )
    mean_age_article = {
        "pmid": "77777777",
        "title": "All adults (mean age 68 years)",
        "abstract": "The 30-day readmission rate was 14.2%.",
        "journal": "J Hosp Med",
        "pub_date": "2024",
    }
    elderly_article = {
        "pmid": "88888888",
        "title": "Adults aged 65+ years",
        "abstract": "The 30-day readmission rate was 14.2%.",
        "journal": "J Hosp Med",
        "pub_date": "2024",
    }
    kept_adult, _ = comparators.verify_comparator(
        {
            "pmid": "77777777",
            "reported_rate": "14.2%",
            "rate_sentence": "The 30-day readmission rate was 14.2%.",
            "horizon_days": 30,
            "clinical_match": True,
            "cohort_summary": "All adults (mean age 68 years)",
        },
        {"77777777": mean_age_article},
        age55,
    )
    assert kept_adult is not None
    rejected_elderly, _ = comparators.verify_comparator(
        {
            "pmid": "88888888",
            "reported_rate": "14.2%",
            "rate_sentence": "The 30-day readmission rate was 14.2%.",
            "horizon_days": 30,
            "clinical_match": True,
            "cohort_summary": "Adults aged 65+ years",
        },
        {"88888888": elderly_article},
        age55,
    )
    assert rejected_elderly is None

    # 4. Partial split failure returns degraded instead of verified_empty.
    calls = {"n": 0}

    class _SplitHalfFailsLLM:
        def bind_tools(self, *a, **kw):
            return self

        async def ainvoke(self, messages, config=None):
            calls["n"] += 1
            if calls["n"] == 1:
                return AIMessage(content="not json")
            if calls["n"] == 2:
                return AIMessage(content='{"comparators": [], "rejected": []}')
            return AIMessage(content="still not json")

    split_articles = [
        {
            "pmid": "99999991",
            "title": "Heart failure readmission cohort A",
            "abstract": "30-day readmission rate in heart failure was 12.0%.",
            "journal": "J Med",
            "pub_date": "2024",
        },
        {
            "pmid": "99999992",
            "title": "Heart failure readmission cohort B",
            "abstract": "30-day readmission rate in heart failure was 15.0%.",
            "journal": "J Med",
            "pub_date": "2024",
        },
    ]

    async def _search_two(terms, wide=True):
        return {"articles": split_articles}

    hf_target = comparators.ClinicalTarget(
        condition="heart failure",
        procedure="",
        anchors=("heart failure",),
        patient_age=70,
        patient_sex="M",
    )
    split_res = asyncio.run(comparators.extract_comparators(
        _SplitHalfFailsLLM(), hf_target, search=_search_two,
    ))
    assert split_res.rows == []
    assert split_res.passes[0].outcome != "verified_empty"


def test_graph_invalid_decline_retry_analytes_synonyms_and_replay_fixes(monkeypatch):
    # 1. ask() must NOT wipe {"evidence_found": false} before calling _correct_invalid_decline.
    class _StubBox:
        _tools = {}

        async def load(self):
            return []

    evidence = SessionEvidenceState(hadm_id=90000015)
    evidence.ingest_tool_output(
        "rag_search_sections",
        {"hadm_id": 90000015},
        {"passages": [{"id": "n1:brief_hospital_course:0", "section": "brief_hospital_course",
                       "text": "Treated for pneumonia."}]},
    )

    class _DecliningGraph:
        async def ainvoke(self, payload, config=None):
            return {
                **payload,
                "messages": [*payload["messages"], AIMessage(content='{"evidence_found": false}')],
                "tool_calls": [],
                "evidence_state": evidence,
            }

    seen_retry_messages: list = []

    class _RetryLLM:
        async def ainvoke(self, msgs, config=None):
            seen_retry_messages.extend(msgs)
            return AIMessage(content="Treated for pneumonia during this admission ^[1].")

    monkeypatch.setattr(graph, "build_graph", lambda *_a, **_k: _DecliningGraph())
    monkeypatch.setattr(model_gateway, "build_llm", lambda *_a, **_k: _RetryLLM())

    state = asyncio.run(graph.ask(
        _StubBox(), "Why was the patient hospitalized?", hadm_id=90000015,
        turns=[{
            "question": "Summarize the stay.",
            "answer": "Treated for pneumonia.",
            "tool_calls": [{"name": "rag_search_sections", "args": {"hadm_id": 90000015},
                            "payload": {"passages": [{"id": "n1:brief_hospital_course:0",
                                                      "section": "brief_hospital_course",
                                                      "text": "Treated for pneumonia."}]}}],
            "citation_map": {"1": 1},
        }],
    ))
    assert any(
        isinstance(m, AIMessage) and m.content == '{"evidence_found": false}'
        for m in seen_retry_messages
    )
    assert "Treated for pneumonia during this admission" in graph.final_text(state)

    # 2. Collective panel terms ("blood counts") do not trigger unqueried-analyte contradictions.
    def _tool_desc():
        return type("_Desc", (), {"description": "stub", "input_schema": {"type": "object", "properties": {}}})()

    panel_prompts: list[str] = []
    panel_round = {"n": 0}
    panel_unbound = {"called": False}

    class _PanelBox:
        _tools = {
            "rag_search_sections": _tool_desc(),
            "get_lab_trends": _tool_desc(),
        }

        async def load(self):
            return []

        async def call(self, name, args):
            if name == "get_lab_trends":
                return {"returned": 0, "trends": []}
            return {
                "returned": 1,
                "passages": [{"id": "n1:brief_hospital_course:0",
                              "section": "brief_hospital_course",
                              "text": "Discharge blood counts were stable."}],
            }

    class _PanelBoundLLM:
        async def ainvoke(self, msgs, config=None):
            panel_prompts.extend(str(getattr(m, "content", "")) for m in msgs)
            panel_round["n"] += 1
            if panel_round["n"] == 1:
                return AIMessage(
                    content="",
                    tool_calls=[{"name": "rag_search_sections", "args": {"section": "brief_hospital_course"}, "id": "p1"}],
                )
            return AIMessage(content="Blood counts were stable ^[1].")

    class _PanelChatLLM:
        def bind_tools(self, tools, **kwargs):
            return _PanelBoundLLM()

        async def ainvoke(self, msgs, config=None):
            panel_unbound["called"] = True
            panel_prompts.extend(str(getattr(m, "content", "")) for m in msgs)
            return AIMessage(content="Blood counts were stable ^[1].")

    # Restore real build_graph for the public graph.ask() checks below.
    monkeypatch.undo()
    monkeypatch.setattr(model_gateway, "build_llm", lambda *_a, **_k: _PanelChatLLM())
    panel_state = asyncio.run(graph.ask(
        _PanelBox(), "What were her blood counts and blood work?", hadm_id=90000015,
    ))
    assert panel_unbound["called"] is True
    assert not any("has not read them" in text for text in panel_prompts)
    assert "Blood counts were stable" in graph.final_text(panel_state)

    # 3. Outbound patient identifier guard in ask() rejects hadm_id in synonyms as well as query.
    called_tools: list[str] = []

    class _LeakGuardBox:
        _tools = {"search_literature": _tool_desc()}

        async def load(self):
            return []

        async def call(self, name, args):
            called_tools.append(name)
            return {"returned": 0, "articles": []}

    lit_round = {"n": 0}

    class _LeakBoundLLM:
        async def ainvoke(self, msgs, config=None):
            lit_round["n"] += 1
            if lit_round["n"] == 1:
                return AIMessage(
                    content="",
                    tool_calls=[{
                        "name": "search_literature",
                        "args": {"query": "pneumonia readmission", "synonyms": ["cohort 90000015"]},
                        "id": "lit1",
                    }],
                )
            return AIMessage(content="Pneumonia readmission depends on comorbidities.")

    class _LeakChatLLM:
        def bind_tools(self, tools, **kwargs):
            return _LeakBoundLLM()

        async def ainvoke(self, msgs, config=None):
            return AIMessage(content="Pneumonia readmission depends on comorbidities.")

    monkeypatch.setattr(model_gateway, "build_llm", lambda *_a, **_k: _LeakChatLLM())
    leak_state = asyncio.run(graph.ask(
        _LeakGuardBox(), "Find pneumonia readmission literature", hadm_id=90000015,
    ))
    assert called_tools == []
    assert any(
        "patient_identifier_refused" in str(getattr(m, "content", ""))
        for m in leak_state.get("messages") or []
    )

    # 4. replay_messages skips malformed non-dict tool_call entries instead of crashing.
    _, replayed_calls, _ = asyncio.run(graph.replay_messages(
        _StubBox(),
        [{"question": "Hi", "answer": "Hello", "tool_calls": ["bad-entry"]}],
        hadm_id=None,
    ))
    assert replayed_calls == []


def test_citations_regex_bounds_extract_decimal_sentence_and_render_fixes():
    from services.agent.postprocess import citations

    # 1. extract_section handles punctuation-ending aliases like "Unit No.".
    note = "Unit No.: 12345\nAdmission Date: 2024-01-01\nBrief Hospital Course:\nStable."
    assert citations.extract_section(note, "unit_no") == "Unit No.: 12345"

    # 2. Bracket whitespace & trailing junk in first_citation / cited_numbers.
    assert citations.first_citation("Claim ^[3abc] and ^[ 4 ].") == 4
    assert citations.cited_numbers("Value ^[ 7 ].") == [7]

    # 3. Bounded range expansion caps huge spans and flags inverted/oversized ranges.
    assert citations.first_citation("Claim ^[1-100000000] and ^[5-1] and ^[2].") == 2
    kept, flags = citations.enforce_citations("Text ^[5-1] ^[1-100] ^[1-100000000].", 5)
    assert kept == "Text."
    assert flags == [
        "citation_out_of_range:^5-1",
        "citation_out_of_range:^1-100",
        "citation_out_of_range:^1-100000000",
    ]

    # 4. Unified PMID regex supports "PMID 123" and semicolon/repeated-PMID badges cleanly.
    badge = "^[PMID: 111; PMID: 222] and ^[PMID 333]"
    assert citations.drop_unknown_markers(badge) == badge
    assert citations.cited_pmids(badge) == ["111", "222", "333"]

    # 5. Leading indentation survives when no marker is removed, and decimal labs stay in one sentence.
    md = "  - Item one ^[1]\n  - Item two ^[2]"
    kept_md, md_flags = citations.enforce_citations(md, 2)
    assert kept_md == md and md_flags == []
    mm = citations.evidence_kind_mismatches(
        "The discharge summary notes K was 4.2 ^[1].",
        [{"name": "get_lab_trends", "response": {"trends": [
            {"label": "Potassium", "series": [{"day": 1, "value": 4.2, "flag": "normal"}]}
        ]}}],
    )
    assert mm == ["citation_kind_mismatch:^1"]

    # 6. bool guard in rewrite_pmid_markers / lab_passage and JSON-string scope filtering in literature_calls.
    assert citations.rewrite_pmid_markers("Study ^[PMID: 111].", {"111": True}) == "Study ^[PMID: 111]."
    lp = citations.lab_passage({"label": "Sodium", "series": [{"value": True, "day": True}], "reference_low": False, "reference_high": True})
    assert "day unknown" in lp["text"] and "Reference interval" not in lp["text"]
    rendered = citations.render_numbered({"passages": ["bad", {"section": "brief_hospital_course", "text": "ok"}]}, ref_ids=(9,))
    assert rendered["passages"][1]["cite"] == 9
    assert citations.literature_calls([
        {"name": "search_literature", "args": '{"scope": "readmission"}', "response": {"articles": [{"pmid": "1"}]}},
    ]) == []
    assert len(citations.literature_calls([
        {"name": "search_literature", "args": '{"scope": "general"}', "response": {"articles": [{"pmid": "1"}]}},
    ])) == 1


def test_guardrail_audit_fixes():
    from services.agent.postprocess import guardrail as g

    # 1. Decimal boundary in verify_lab_values & metadata leak closed in guard_answer.
    dec_cleaned, dec_flags = g.verify_lab_values(
        "Potassium was 10 mg/dL.", "Potassium 10.5 mg/dL",
    )
    assert dec_cleaned == ""
    assert dec_flags == ["lab_value_unsupported:10 mg/dL"]
    out = g.guard_answer(
        "Calcium peaked at 4 mg/dL.",
        [{"name": "get_lab_trends", "response": {"trends": [
            {"label": "Sodium", "unit": "mEq/L", "decimals": 0, "series": [{"day": 4, "value": 140}]}
        ]}}],
    )
    assert "lab_value_unsupported:4 mg/dL" in out["flags"]

    # 2. reply_withheld respects deterministic_answer and counts actual retrieved items only.
    kept_det = g.guard_answer(
        "ignored", [], finish_reason="SAFETY",
        state={"deterministic_answer": "No medications were documented."},
    )
    assert kept_det["flags"] == []
    empty_lit = g.guard_answer(
        "", [{"name": "search_literature", "response": {"articles": []}}],
        finish_reason="SAFETY", state={"is_outpatient": True},
    )
    assert "records themselves were retrieved" not in empty_lit["answer"].lower()
    assert "encounter note" in empty_lit["answer"].lower()

    # 3. verify_med_freqs_per_med skips header preamble before item 1 and normalise_factor_values skips sci notation.
    med_text = "Discharge Medications:\n1. Spironolactone 25 mg DAILY.\n"
    med_kept, med_kept_flags = g.verify_med_freqs_per_med(
        "Discharged on spironolactone 25 mg daily.", med_text,
    )
    assert "spironolactone" in med_kept.lower() and med_kept_flags == []
    med_drop, med_drop_flags = g.verify_med_freqs_per_med(
        "Discharged on spironolactone 25 mg BID.", med_text,
    )
    assert med_drop == ""
    assert med_drop_flags == ["med_freq_permed_mismatch:spironolactone:BID"]
    norm_out, _ = g.normalise_factor_values(
        "Value 1.23e-05 unchanged.",
        [{"name": "predict_readmission", "response": {"top_factors": [
            {"feature": "tiny", "value": 1.23e-05},
        ]}}],
    )
    assert "1.23e-05" in norm_out


