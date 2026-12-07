"""Single-domain prompt & tool pruning and prefix-cache stability tests."""

from __future__ import annotations

from services.agent.engine import graph, prompts
from services.agent.routing import routing


def test_narrow_to_domains_narrows_strictly_for_single_domain_and_preserves_multi_domain():
    allowed = frozenset(
        routing.FREETEXT_TOOLS | {"predict_readmission", "search_literature"}
    )
    multi = routing.narrow_to_domains(
        allowed,
        frozenset({routing.DOMAIN_RISK, routing.DOMAIN_LITERATURE}),
    )
    assert multi == allowed

    multi_meds_labs = routing.narrow_to_domains(
        allowed,
        frozenset({routing.DOMAIN_MEDICATIONS, routing.DOMAIN_LABS}),
    )
    assert multi_meds_labs == allowed

    single_meds = routing.narrow_to_domains(
        allowed,
        frozenset({routing.DOMAIN_MEDICATIONS}),
    )
    assert single_meds == frozenset({
        "discharge_medications",
        "rag_search",
        "rag_search_sections",
    })

    single_labs = routing.narrow_to_domains(
        allowed,
        frozenset({routing.DOMAIN_LABS}),
    )
    assert single_labs == frozenset({
        "get_lab_trends",
        "rag_search",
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


def test_multi_domain_comparison_preserves_full_tools_and_spokes_for_prefix_cache():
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
    assert allowed == routing.LITERATURE_QUESTION_TOOLS | {"predict_readmission"}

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
    assert prompts.CHART_SPOKE.strip() in composed
    assert prompts.MEDS_SPOKE.strip() in composed
    assert prompts.LABS_SPOKE.strip() in composed
    assert prompts.RISK_SPOKE.strip() in composed
    assert prompts.LITERATURE_SPOKE.strip() in composed


def test_compose_system_prompt_multi_domain_followup_preserves_spokes_for_kv_cache():
    composed = prompts.compose_system_prompt(
        allowed_tools=frozenset({"rag_search", "search_literature"}),
        wants_literature=True,
        has_prediction=True,
        has_labs=True,
        has_literature=True,
        domains=frozenset({routing.DOMAIN_RISK, routing.DOMAIN_LITERATURE}),
    )

    assert prompts.CHART_SPOKE.strip() in composed
    assert prompts.MEDS_SPOKE.strip() in composed
    assert prompts.LABS_SPOKE.strip() in composed
    assert prompts.RISK_SPOKE.strip() in composed
    assert prompts.LITERATURE_SPOKE.strip() in composed


def test_compose_system_prompt_single_domain_risk_narrows_meds_and_labs_spokes():
    composed_driver = prompts.compose_system_prompt(
        allowed_tools=frozenset({"rag_search", "get_lab_trends"}),
        risk_driver_question=True,
        has_prediction=True,
        has_labs=True,
        domains=frozenset({routing.DOMAIN_RISK}),
    )

    assert prompts.CHART_SPOKE.strip() in composed_driver
    assert prompts.RISK_SPOKE.strip() in composed_driver
    assert prompts.LABS_SPOKE.strip() not in composed_driver
    assert prompts.MEDS_SPOKE.strip() not in composed_driver

    composed_lab_and_risk = prompts.compose_system_prompt(
        allowed_tools=frozenset({"rag_search", "get_lab_trends"}),
        risk_driver_question=True,
        lab_driver_question=True,
        domains=frozenset({routing.DOMAIN_RISK, routing.DOMAIN_LABS}),
    )
    assert prompts.LABS_SPOKE.strip() in composed_lab_and_risk
    assert prompts.CHART_SPOKE.strip() in composed_lab_and_risk
    assert prompts.RISK_SPOKE.strip() in composed_lab_and_risk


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

    med_single = prompts.compose_system_prompt(
        allowed_tools=frozenset({"discharge_medications", "rag_search"}),
        domains=frozenset({routing.DOMAIN_MEDICATIONS}),
    )
    assert prompts.MEDS_SPOKE.strip() in med_single

    risk_single = prompts.compose_system_prompt(
        allowed_tools=frozenset({"discharge_medications", "rag_search"}),
        domains=frozenset({routing.DOMAIN_RISK}),
    )
    assert prompts.MEDS_SPOKE.strip() not in risk_single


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
