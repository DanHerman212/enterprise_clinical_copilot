"""Multi-domain prompt & tool pruning and ACDF anchor tests (2026-12-06)."""

from __future__ import annotations

from services.agent.engine import graph, prompts
from services.agent.routing import routing


def test_narrow_to_domains_takes_union_across_multiple_domains():
    allowed = frozenset(
        routing.FREETEXT_TOOLS | {"predict_readmission", "search_literature"}
    )
    narrowed = routing.narrow_to_domains(
        allowed,
        frozenset({routing.DOMAIN_RISK, routing.DOMAIN_LITERATURE}),
    )

    assert "discharge_medications" not in narrowed
    assert {
        "predict_readmission",
        "get_lab_trends",
        "rag_search",
        "rag_search_sections",
        "search_literature",
    } <= narrowed


def test_narrow_to_domains_meds_and_labs_drops_risk_and_literature():
    allowed = frozenset(
        routing.FREETEXT_TOOLS | {"predict_readmission", "search_literature"}
    )
    narrowed = routing.narrow_to_domains(
        allowed,
        frozenset({routing.DOMAIN_MEDICATIONS, routing.DOMAIN_LABS}),
    )

    assert narrowed == frozenset({
        "discharge_medications",
        "get_lab_trends",
        "rag_search",
        "rag_search_sections",
    })


def test_narrow_to_domains_edge_cases_preserve_allowed():
    allowed = frozenset({"rag_search", "discharge_medications"})

    assert routing.narrow_to_domains(allowed, frozenset()) == allowed
    assert routing.narrow_to_domains(allowed, frozenset({"unknown_domain"})) == allowed
    assert (
        routing.narrow_to_domains(
            frozenset({"discharge_medications"}),
            frozenset({routing.DOMAIN_LITERATURE}),
        )
        == frozenset({"discharge_medications"})
    )


def test_risk_and_literature_comparison_prunes_unrelated_tools_and_spokes():
    question = (
        "how does the unplanned readmission risk compare to the "
        "peer reviewed medical literature?"
    )
    domains = routing.question_domains(question)
    assert domains == frozenset({routing.DOMAIN_RISK, routing.DOMAIN_LITERATURE})

    allowed = graph._freetext_allowed(
        risk_driver_question=False,
        wants_literature=True,
        lab_driver_question=False,
        declared_follow_up=False,
        risk_score_question=True,
        question=question,
        domains=domains,
    )
    assert "discharge_medications" not in allowed
    assert "get_lab_trends" not in allowed
    assert "predict_readmission" in allowed
    assert "search_literature" in allowed

    composed = prompts.compose_system_prompt(
        allowed_tools=allowed,
        wants_literature=True,
        risk_driver_question=False,
        risk_score_question=True,
        lab_driver_question=False,
        has_prediction=True,
        has_labs=True,
        has_literature=True,
        domains=domains,
    )
    assert composed.startswith(prompts.CORE_HUB_PROMPT.rstrip())
    assert prompts.RISK_SPOKE.strip() in composed
    assert prompts.LITERATURE_SPOKE.strip() in composed
    assert prompts.CHART_SPOKE.strip() not in composed
    assert prompts.MEDS_SPOKE.strip() not in composed
    assert prompts.LABS_SPOKE.strip() not in composed


def test_compose_system_prompt_multi_domain_followup_prunes_chart_meds_and_labs():
    composed = prompts.compose_system_prompt(
        allowed_tools=frozenset({"rag_search", "search_literature"}),
        wants_literature=True,
        has_prediction=True,
        has_labs=True,
        has_literature=True,
        domains=frozenset({routing.DOMAIN_RISK, routing.DOMAIN_LITERATURE}),
    )

    assert prompts.RISK_SPOKE.strip() in composed
    assert prompts.LITERATURE_SPOKE.strip() in composed
    assert prompts.CHART_SPOKE.strip() not in composed
    assert prompts.MEDS_SPOKE.strip() not in composed
    assert prompts.LABS_SPOKE.strip() not in composed


def test_compose_system_prompt_keeps_chart_and_labs_spokes_for_driver_turns():
    composed_driver = prompts.compose_system_prompt(
        allowed_tools=frozenset({"rag_search", "get_lab_trends"}),
        risk_driver_question=True,
        has_prediction=True,
        domains=frozenset({routing.DOMAIN_RISK}),
    )

    assert prompts.CHART_SPOKE.strip() in composed_driver
    assert prompts.RISK_SPOKE.strip() in composed_driver
    assert prompts.LABS_SPOKE.strip() in composed_driver
    assert prompts.MEDS_SPOKE.strip() not in composed_driver

    composed_lab_driver = prompts.compose_system_prompt(
        allowed_tools=frozenset({"rag_search"}),
        risk_driver_question=True,
        lab_driver_question=True,
        domains=frozenset({routing.DOMAIN_RISK}),
    )
    assert prompts.LABS_SPOKE.strip() in composed_lab_driver
    assert prompts.CHART_SPOKE.strip() in composed_lab_driver


def test_compose_system_prompt_chart_care_plan_and_medications_domains():
    for domain in (
        routing.DOMAIN_CHART,
        routing.DOMAIN_CARE_PLAN,
        routing.DOMAIN_MEDICATIONS,
    ):
        composed = prompts.compose_system_prompt(
            allowed_tools=frozenset({"rag_search"}),
            domains=frozenset({domain}),
        )
        assert prompts.CHART_SPOKE.strip() in composed, domain

    med_bound = prompts.compose_system_prompt(
        allowed_tools=frozenset({"discharge_medications", "rag_search"}),
        domains=frozenset({routing.DOMAIN_RISK}),
    )
    assert prompts.MEDS_SPOKE.strip() in med_bound


def test_compose_system_prompt_none_or_empty_domains_keeps_matching_spokes():
    for empty_domains in (None, frozenset()):
        composed = prompts.compose_system_prompt(
            allowed_tools=frozenset({"rag_search"}),
            has_prediction=True,
            has_labs=True,
            has_literature=True,
            domains=empty_domains,
        )
        assert prompts.CHART_SPOKE.strip() in composed
        assert prompts.MEDS_SPOKE.strip() in composed
        assert prompts.LABS_SPOKE.strip() in composed
        assert prompts.RISK_SPOKE.strip() in composed
        assert prompts.LITERATURE_SPOKE.strip() in composed


def test_literature_target_prompt_uses_specific_acdf_anchor_example():
    assert '"anterior cervical discectomy and fusion"' in prompts.LITERATURE_TARGET_PROMPT
    assert '"cervical fusion"' not in prompts.LITERATURE_TARGET_PROMPT
