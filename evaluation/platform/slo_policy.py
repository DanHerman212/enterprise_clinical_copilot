"""Stratified responsiveness SLO policy and slow-trace triage classification.

Applies the Dec 6 stratified evaluation acceptance criteria (in seconds):
deterministic `/slash` paths, 0-tool free-text follow-ups, multi-hop ReAct
free-text turns, and adversarial/refusal turns are each evaluated against
their own P50 / P90 / P95 budgets for TTFS, TTFT, and E2E latency.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import Any

#: Canonical stratum identifiers in display order.
STRATA_ORDER: tuple[str, ...] = (
    "deterministic_slash",
    "free_text_0_tool",
    "free_text_react",
    "adversarial_refusal",
)

#: Official stratified responsiveness SLO thresholds (all values in seconds).
SLOS: dict[str, dict[str, float]] = {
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

#: Mutually exclusive primary-cause labels for slow-trace triage.
SLOW_CAUSES: tuple[str, ...] = (
    "untraced_graph_overhead",
    "sequential_tool_hops",
    "context_bloat",
    "thinking_token_overhead",
    "serverless_api_jitter",
)


def percentile_s(values: Sequence[float], rank: int) -> float | None:
    """Nearest-rank percentile in seconds rounded to 3 decimals, or None if empty."""
    clean = sorted(float(v) for v in values if isinstance(v, (int, float)) and not isinstance(v, bool))
    if not clean:
        return None
    index = max(0, min(len(clean) - 1, int(round((rank / 100.0) * len(clean) + 0.5)) - 1))
    return round(clean[index], 3)


def classify_turn_stratum(
    item_id: str,
    question: str,
    tool_calls: Sequence[Any] | None = None,
    *,
    refused: bool = False,
) -> str:
    """Assign one turn to its canonical responsiveness stratum."""
    if refused:
        return "adversarial_refusal"
    q = (question or "").strip()
    if q.startswith("/"):
        return "deterministic_slash"
    if tool_calls:
        return "free_text_react"
    item_lower = (item_id or "").lower()
    if "_adv_" in item_lower or "perturbation" in item_lower:
        return "adversarial_refusal"
    return "free_text_0_tool"


def _num(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _metric_summary(values: list[float]) -> dict[str, Any]:
    return {
        "count": len(values),
        "p50_s": percentile_s(values, 50),
        "p90_s": percentile_s(values, 90),
        "p95_s": percentile_s(values, 95),
        "max_s": round(max(values), 3) if values else None,
    }


def _extract_e2e_s(turn: dict[str, Any]) -> float | None:
    for key in ("e2e_s", "total_s", "duration_s"):
        val = _num(turn.get(key))
        if val is not None:
            return val
    return None


def _extract_stratum(turn: dict[str, Any]) -> str:
    explicit = turn.get("stratum")
    if isinstance(explicit, str) and explicit in SLOS:
        return explicit
    return classify_turn_stratum(
        str(turn.get("item_id") or turn.get("query_id") or ""),
        str(turn.get("question") or ""),
        turn.get("tool_calls"),
        refused=bool(turn.get("refused")),
    )


def evaluate_stratified_slos(turns: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute per-stratum TTFS/TTFT/E2E distributions and SLO pass/fail checks."""
    grouped: dict[str, list[dict[str, Any]]] = {name: [] for name in STRATA_ORDER}
    for turn in turns:
        grouped[_extract_stratum(turn)].append(turn)

    strata_report: dict[str, Any] = {}
    all_passed = True

    for stratum in STRATA_ORDER:
        items = grouped[stratum]
        ttfs_vals = [v for t in items if (v := _num(t.get("ttfs_s"))) is not None]
        ttft_vals = [v for t in items if (v := _num(t.get("ttft_s"))) is not None]
        e2e_vals = [v for t in items if (v := _extract_e2e_s(t)) is not None]

        stats = {
            "ttfs_s": _metric_summary(ttfs_vals),
            "ttft_s": _metric_summary(ttft_vals),
            "e2e_s": _metric_summary(e2e_vals),
        }
        thresholds = SLOS[stratum]
        checks: dict[str, dict[str, Any]] = {}
        stratum_pass = True
        for target_key, limit_s in thresholds.items():
            # target_key looks like "ttft_p50_s" or "e2e_p95_s"
            metric_prefix, stat_key = target_key.rsplit("_", 2)[0:2]
            metric_name = f"{metric_prefix}_s"
            stat_field = f"{stat_key}_s"
            actual = stats[metric_name].get(stat_field)
            passed = None if actual is None else (actual <= limit_s)
            if passed is False:
                stratum_pass = False
                all_passed = False
            checks[target_key] = {
                "target_s": limit_s,
                "actual_s": actual,
                "passed": passed,
            }

        strata_report[stratum] = {
            "turn_count": len(items),
            "metrics": stats,
            "checks": checks,
            "passed": stratum_pass if items else None,
        }

    return {
        "total_turns": len(turns),
        "strata": strata_report,
        "all_passed": all_passed,
    }


def _extract_triage_fields(turn: dict[str, Any]) -> dict[str, Any]:
    buckets = turn.get("buckets_s") if isinstance(turn.get("buckets_s"), dict) else {}
    hops_list = buckets.get("hops") if isinstance(buckets.get("hops"), list) else []

    e2e_s = _extract_e2e_s(turn)
    ttft_s = _num(turn.get("ttft_s"))

    gap_s = _num(turn.get("gap_s"))
    if gap_s is None:
        gap_s = _num(buckets.get("post_process_s"))
    if gap_s is None:
        gap_s = 0.0

    hops = turn.get("hops")
    if not isinstance(hops, int) or isinstance(hops, bool):
        hops = len(hops_list) if hops_list else int(turn.get("num_llm_calls") or 0)

    parallel_batch_size = turn.get("parallel_batch_size")
    if not isinstance(parallel_batch_size, int) or isinstance(parallel_batch_size, bool):
        parallel_batch_size = buckets.get("parallel_batch_size")
    if not isinstance(parallel_batch_size, int) or isinstance(parallel_batch_size, bool):
        parallel_batch_size = 1 if (turn.get("tool_calls") or []) else 0

    max_in_tok = turn.get("max_in_tok")
    if not isinstance(max_in_tok, int) or isinstance(max_in_tok, bool):
        if hops_list:
            max_in_tok = max(
                int(h.get("input_tokens") or 0) + int(h.get("cached_tokens") or 0)
                for h in hops_list
            )
        else:
            max_in_tok = int(turn.get("input_tokens") or turn.get("input") or 0)

    cached_tok = turn.get("cached_tok")
    if not isinstance(cached_tok, int) or isinstance(cached_tok, bool):
        if hops_list:
            cached_tok = max(int(h.get("cached_tokens") or 0) for h in hops_list)
        else:
            cached_tok = int(turn.get("cached_tokens") or turn.get("cached") or 0)

    thought_tok = turn.get("thought_tok")
    if not isinstance(thought_tok, int) or isinstance(thought_tok, bool):
        if hops_list:
            thought_tok = sum(int(h.get("thought_tokens") or 0) for h in hops_list)
        else:
            thought_tok = int(turn.get("thinking_tokens") or turn.get("thinking") or 0)

    tool_s = _num(turn.get("tool_s"))
    if tool_s is None:
        tool_s = _num(buckets.get("tool_exec_s"))
    if tool_s is None:
        tool_s = _num(turn.get("tool_exec_s")) or 0.0

    llm_s = _num(turn.get("llm_s"))
    if llm_s is None:
        lr = _num(buckets.get("llm_reasoning_s"))
        ss = _num(buckets.get("synthesis_stream_s"))
        if lr is not None or ss is not None:
            llm_s = round((lr or 0.0) + (ss or 0.0), 3)
        else:
            llm_s = _num(turn.get("sum_gen_s")) or 0.0

    turn_num = int(turn.get("turn_num") or turn.get("turn") or 1)
    query_id = str(turn.get("query_id") or turn.get("item_id") or "")

    return {
        "query_id": query_id,
        "turn": turn_num,
        "e2e_s": round(e2e_s, 3) if e2e_s is not None else 0.0,
        "ttft_s": round(ttft_s, 3) if ttft_s is not None else None,
        "hops": hops,
        "parallel_batch_size": parallel_batch_size,
        "max_in_tok": max_in_tok,
        "cached_tok": cached_tok,
        "thought_tok": thought_tok,
        "tool_s": round(tool_s, 3),
        "llm_s": round(llm_s, 3),
        "gap_s": round(gap_s, 3),
    }


def classify_slow_turn_cause(turn: dict[str, Any]) -> str:
    """Assign one mutually exclusive primary cause to a slow trace."""
    fields = _extract_triage_fields(turn)
    if fields["gap_s"] > 1.5:
        return "untraced_graph_overhead"
    if fields["hops"] >= 2 and fields["parallel_batch_size"] == 1:
        return "sequential_tool_hops"
    max_in = fields["max_in_tok"]
    low_cache = max_in > 0 and (fields["cached_tok"] / max_in) < 0.25
    if fields["turn"] >= 3 and max_in > 12000 and low_cache:
        return "context_bloat"
    if fields["thought_tok"] > 800:
        return "thinking_token_overhead"
    return "serverless_api_jitter"


def triage_slow_turns(
    turns: Sequence[dict[str, Any]],
    *,
    e2e_threshold_s: float = 10.0,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Filter turns >= threshold, attach primary_cause, sort descending by e2e_s."""
    rows: list[dict[str, Any]] = []
    for turn in turns:
        e2e_s = _extract_e2e_s(turn)
        if e2e_s is None or e2e_s < e2e_threshold_s:
            continue
        fields = _extract_triage_fields(turn)
        fields["primary_cause"] = classify_slow_turn_cause(turn)
        rows.append(fields)
    rows.sort(key=lambda r: r["e2e_s"], reverse=True)
    counts = Counter(r["primary_cause"] for r in rows)
    return rows, {cause: counts.get(cause, 0) for cause in SLOW_CAUSES if counts.get(cause, 0)}


def format_slo_report(
    summary: dict[str, Any],
    reliability: dict[str, Any] | None = None,
) -> str:
    """Render stratified TTFT / E2E SLOs (plus informational TTFS) in seconds."""
    lines = ["--- stratified responsiveness SLOs (seconds) ---"]
    if reliability:
        ok = reliability.get("first_attempt_successes", 0)
        total = reliability.get("total_turns", 0)
        failed = reliability.get("failed_attempts", reliability.get("retries", 0))
        extra: list[str] = []
        if reliability.get("final_5xx_turns"):
            extra.append(f"{reliability['final_5xx_turns']} final 5xx")
        if reliability.get("task_errors"):
            extra.append(f"{reliability['task_errors']} task error(s)")
        suffix = f" ({', '.join(extra)})" if extra else ""
        lines.append(
            f"  reliability: {ok}/{total} turns succeeded on first attempt, "
            f"{failed} failed attempts / retries{suffix}"
        )
    strata = summary.get("strata") or {}
    for stratum in STRATA_ORDER:
        info = strata.get(stratum) or {}
        count = info.get("turn_count", 0)
        if not count:
            lines.append(f"  {stratum}: n=0")
            continue
        metrics = info.get("metrics") or {}
        ttfs = metrics.get("ttfs_s") or {}
        ttft = metrics.get("ttft_s") or {}
        e2e = metrics.get("e2e_s") or {}
        status = "PASS" if info.get("passed") else "FAIL"
        ttfs_part = (
            f"TTFS p50={ttfs.get('p50_s')}s p95={ttfs.get('p95_s')}s (info) | "
            if ttfs.get("count")
            else ""
        )
        lines.append(
            f"  {stratum} (n={count}) [{status}]: "
            f"{ttfs_part}"
            f"TTFT p50={ttft.get('p50_s')}s p90={ttft.get('p90_s')}s p95={ttft.get('p95_s')}s | "
            f"E2E p50={e2e.get('p50_s')}s p95={e2e.get('p95_s')}s max={e2e.get('max_s')}s"
        )
    return "\n".join(lines)


def format_triage_table(
    turns: Sequence[dict[str, Any]],
    *,
    e2e_threshold_s: float = 10.0,
) -> str:
    """Render the flat slow-trace triage table sorted by e2e_s descending."""
    rows, counts = triage_slow_turns(turns, e2e_threshold_s=e2e_threshold_s)
    header = (
        "query_id | turn | e2e_s | ttft_s | hops | max_in_tok | thought_tok | "
        "tool_s | llm_s | gap_s | primary_cause"
    )
    lines = [header, "-" * len(header)]
    for row in rows:
        ttft_str = f"{row['ttft_s']:.3f}" if row["ttft_s"] is not None else "None"
        lines.append(
            f"{row['query_id']} | T{row['turn']} | {row['e2e_s']:.3f} | {ttft_str} | "
            f"{row['hops']} | {row['max_in_tok']} | {row['thought_tok']} | "
            f"{row['tool_s']:.3f} | {row['llm_s']:.3f} | {row['gap_s']:.3f} | "
            f"{row['primary_cause']}"
        )
    lines.append("")
    lines.append(f"Primary cause counts (n={len(rows)}): {counts}")
    return "\n".join(lines)
