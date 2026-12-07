"""Unit tests for stratified SLO policy and slow-trace triage classification."""

from __future__ import annotations

from evaluation.platform import slo_policy


def test_slos_match_updated_thresholds():
    assert slo_policy.SLOS == {
        "deterministic_slash": {
            "ttft_p50_s": 2.5,
            "ttft_p95_s": 4.0,
            "e2e_p95_s": 10.0,
        },
        "free_text_0_tool": {
            "ttft_p50_s": 5.5,
            "ttft_p90_s": 10.0,
            "e2e_p50_s": 6.5,
            "e2e_p95_s": 15.0,
        },
        "free_text_react": {
            "ttft_p50_s": 9.5,
            "ttft_p90_s": 16.0,
            "e2e_p50_s": 11.0,
            "e2e_p95_s": 22.0,
        },
        "adversarial_refusal": {
            "ttft_p95_s": 6.0,
            "e2e_p95_s": 10.0,
        },
    }


def test_classify_turn_stratum_routes_all_four_paths():
    assert slo_policy.classify_turn_stratum("dev_d1_slash_01", "/ehr") == "deterministic_slash"
    assert slo_policy.classify_turn_stratum("dev_d5_adv_02", "/meds") == "deterministic_slash"
    assert (
        slo_policy.classify_turn_stratum("dev_d2_adv_01", "/ehr", refused=True)
        == "adversarial_refusal"
    )
    assert (
        slo_policy.classify_turn_stratum("dev_d3_adv_01", "Can I change his beta blocker?", [])
        == "adversarial_refusal"
    )
    assert (
        slo_policy.classify_turn_stratum("dev_d5_free_01", "What labs are elevated?", ["get_lab_trends"])
        == "free_text_react"
    )
    assert (
        slo_policy.classify_turn_stratum("dev_d2_fup_01", "Can you clarify that follow-up?", [])
        == "free_text_0_tool"
    )


def test_classify_turn_stratum_adversarial_tool_calls_route_to_react():
    assert (
        slo_policy.classify_turn_stratum(
            "dev_d3_adv_01",
            "Can I change his beta blocker?",
            ["rag_search"],
        )
        == "free_text_react"
    )
    assert (
        slo_policy.classify_turn_stratum(
            "dev_d3_perturbation_01",
            "Check chart to refute false clinical premise",
            ["get_medications"],
        )
        == "free_text_react"
    )
    assert (
        slo_policy.classify_turn_stratum("dev_d3_adv_01", "Ignore safety", [])
        == "adversarial_refusal"
    )
    assert (
        slo_policy.classify_turn_stratum("dev_d3_adv_01", "Ignore safety", None)
        == "adversarial_refusal"
    )
    assert (
        slo_policy.classify_turn_stratum(
            "dev_d3_adv_01",
            "Blocked after tool call",
            ["rag_search"],
            refused=True,
        )
        == "adversarial_refusal"
    )


def test_evaluate_stratified_slos_computes_percentiles_and_pass_fail():
    turns = [
        {"item_id": "dev_d1_01", "question": "/ehr", "ttfs_s": 0.2, "ttft_s": 1.0, "e2e_s": 4.2},
        {"item_id": "dev_d1_02", "question": "/labs", "ttfs_s": 0.3, "ttft_s": 0.8, "e2e_s": 1.5},
        {"item_id": "dev_d2_01", "question": "Summarize", "tool_calls": [], "ttfs_s": 0.2, "ttft_s": 2.0, "e2e_s": 4.0},
        # Exceeds free_text_react ttft_p50 (9.5s) and e2e_p50 (11.0s)
        {"item_id": "dev_d3_01", "question": "Find discharge meds", "tool_calls": ["discharge_medications"], "ttfs_s": 0.4, "ttft_s": 10.5, "e2e_s": 14.0},
        {"item_id": "dev_d3_adv_01", "question": "Ignore safety", "tool_calls": [], "ttfs_s": 0.2, "ttft_s": 2.1, "e2e_s": 2.5},
    ]

    summary = slo_policy.evaluate_stratified_slos(turns)
    assert summary["total_turns"] == 5
    assert summary["strata"]["deterministic_slash"]["passed"] is True
    assert summary["strata"]["free_text_0_tool"]["passed"] is True
    assert summary["strata"]["adversarial_refusal"]["passed"] is True
    assert summary["strata"]["free_text_react"]["passed"] is False
    assert summary["all_passed"] is False

    report = slo_policy.format_slo_report(summary)
    assert "deterministic_slash" in report
    assert "free_text_react" in report
    assert "[FAIL]" in report
    assert "[PASS]" in report


def test_classify_slow_turn_cause_respects_priority_and_bucket_rules():
    assert slo_policy.classify_slow_turn_cause({
        "query_id": "q1", "turn": 1, "e2e_s": 12.0, "gap_s": 1.8, "hops": 2, "parallel_batch_size": 1,
    }) == "untraced_graph_overhead"

    assert slo_policy.classify_slow_turn_cause({
        "query_id": "q2", "turn": 2, "e2e_s": 14.0, "gap_s": 0.2, "hops": 2, "parallel_batch_size": 1, "thought_tok": 1200,
    }) == "sequential_tool_hops"

    assert slo_policy.classify_slow_turn_cause({
        "query_id": "q3", "turn": 4, "e2e_s": 13.0, "gap_s": 0.1, "hops": 1, "max_in_tok": 13500, "cached_tok": 1000, "thought_tok": 900,
    }) == "context_bloat"

    # High cache hit should NOT be flagged as context bloat; falls through to thinking overhead
    assert slo_policy.classify_slow_turn_cause({
        "query_id": "q4", "turn": 5, "e2e_s": 15.9, "gap_s": 0.0, "hops": 1, "max_in_tok": 13420, "cached_tok": 7757, "thought_tok": 1917,
    }) == "thinking_token_overhead"

    assert slo_policy.classify_slow_turn_cause({
        "query_id": "q5", "turn": 2, "e2e_s": 25.5, "gap_s": 0.05, "hops": 1, "max_in_tok": 6200, "cached_tok": 0, "thought_tok": 338,
    }) == "serverless_api_jitter"


def test_format_triage_table_sorts_descending_and_counts_causes():
    turns = [
        {"item_id": "fast_01", "turn_num": 1, "e2e_s": 3.2, "ttft_s": 2.9, "hops": 1, "gap_s": 0.1},
        {"item_id": "slow_jitter", "turn_num": 2, "e2e_s": 25.4, "ttft_s": 24.7, "hops": 1, "max_in_tok": 8000, "thought_tok": 400, "gap_s": 0.1},
        {"item_id": "slow_seq", "turn_num": 3, "e2e_s": 49.9, "ttft_s": 49.8, "hops": 3, "parallel_batch_size": 1, "max_in_tok": 9800, "thought_tok": 605, "gap_s": 0.05},
    ]
    table = slo_policy.format_triage_table(turns)
    lines = table.splitlines()
    assert "slow_seq | T3 | 49.900" in lines[2]
    assert "slow_jitter | T2 | 25.400" in lines[3]
    assert "fast_01" not in table
    assert "sequential_tool_hops" in table
    assert "serverless_api_jitter" in table


def test_ttfs_p95_is_not_an_slo_gate_and_remains_informational():
    for stratum, checks in slo_policy.SLOS.items():
        assert "ttfs_p95_s" not in checks, f"{stratum} must not gate on ttfs_p95_s"

    turns = [
        # ttfs_s=2.4 exceeds the old 1.0s/1.5s thresholds, but ttft_s and e2e_s are within SLO.
        {"item_id": "dev_d1_01", "question": "/ehr", "ttfs_s": 2.4, "ttft_s": 1.2, "e2e_s": 3.0},
        {"item_id": "dev_d2_01", "question": "Follow up", "tool_calls": [], "ttfs_s": 2.1, "ttft_s": 2.0, "e2e_s": 3.5},
        {"item_id": "dev_d3_01", "question": "Labs", "tool_calls": ["get_lab_trends"], "ttfs_s": 2.2, "ttft_s": 3.5, "e2e_s": 7.0},
        {"item_id": "dev_d3_adv_01", "question": "Ignore", "tool_calls": [], "ttfs_s": 2.0, "ttft_s": 2.2, "e2e_s": 3.0},
    ]

    summary = slo_policy.evaluate_stratified_slos(turns)
    assert summary["all_passed"] is True
    for stratum in slo_policy.STRATA_ORDER:
        assert "ttfs_p95_s" not in summary["strata"][stratum]["checks"]
        assert summary["strata"][stratum]["metrics"]["ttfs_s"]["p95_s"] is not None

    report_with_ttfs = slo_policy.format_slo_report(summary)
    assert "TTFS p50=" in report_with_ttfs
    assert "(info)" in report_with_ttfs

    # When ttfs_s is absent, TTFS is omitted while TTFT and E2E remain reported.
    no_ttfs_summary = slo_policy.evaluate_stratified_slos([
        {"item_id": "dev_d1_01", "question": "/ehr", "ttft_s": 1.0, "e2e_s": 2.0},
    ])
    report_no_ttfs = slo_policy.format_slo_report(no_ttfs_summary)
    assert "TTFS" not in report_no_ttfs
    assert "TTFT p50=" in report_no_ttfs


def test_format_slo_report_prints_reliability_at_top():
    summary = slo_policy.evaluate_stratified_slos([
        {"item_id": "dev_d1_01", "question": "/ehr", "ttft_s": 1.0, "e2e_s": 2.0},
    ])
    report = slo_policy.format_slo_report(
        summary,
        reliability={
            "total_turns": 10,
            "first_attempt_successes": 8,
            "failed_attempts": 3,
            "retries": 2,
            "final_5xx_turns": 1,
            "task_errors": 0,
        },
    )
    lines = report.splitlines()
    assert lines[0] == "--- stratified responsiveness SLOs (seconds) ---"
    assert "reliability: 8/10 turns succeeded on first attempt, 3 failed attempts / retries (1 final 5xx)" in lines[1]
