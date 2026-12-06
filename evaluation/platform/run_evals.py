"""Step 8 runner (spec: docs/agent_evaluation/runner_spec.md).

Scope is hardcoded to the two small datasets. The full census is not reachable from
this file at all — not by argument, not by typo.

    PROJECT_ID=trim-icon-498815-a0 \
    LANGFUSE_HOST=https://observability.danielmherman.com \
    LANGFUSE_PUBLIC_KEY=... LANGFUSE_SECRET_KEY=... \
    API_URL=https://agent-jamycsjjzq-ue.a.run.app \
    ./.venv/bin/python evaluation/platform/run_evals.py [--dry-payloads]
"""

from __future__ import annotations

import argparse
import os
import re
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# The repository root goes on `sys.path` before anything under `evaluation.` is imported,
# because this file is run as a script (`python evaluation/platform/run_evals.py`), which
# puts `evaluation/platform` — not the root — on the path. Importing the platform modules
# above this point raised `ModuleNotFoundError: evaluation` on every run: the two imports
# had been lifted to the top of the file while the bootstrap stayed below them, and the
# unit suite could not see it because pytest supplies the root itself.
HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from evaluation.platform.evaluators import gate_verdict  # noqa: E402
from evaluation.platform.judge_client import JUDGE_MODEL  # noqa: E402
from evaluation.platform.schemas import MIN_PASS_RATE  # noqa: E402

#: Hardcoded targets (spec §5). Deliberately not a parameter.
#:
#: The two Tier 2 suites, as of the v8 repair (2026-11-04). The legacy census pilot and
#: suite-2 sets were the default while their items carried no ground truth — 41 census
#: items assert an envelope and nothing else, and the judge was never shown an answer key.
#: A bare `run_evals` would then have reported a pass rate over the suites that measure the
#: least, while the suites that measure the product sat behind a flag.
DATASETS = ("ecc-tier2-dev-suite_v3", "ecc-tier2-holdout-suite")

#: The Tier 2 dev suite (Phase 04). A gated target rather than a routine one: its
#: canary is named, and the full 40 run needs sign-off, so it is
#: reached by `--datasets ecc-tier2-dev-suite_v3` and not by the default.
DEV_SUITE_DATASET = "ecc-tier2-dev-suite_v3"

#: Historical Dev suite version kept allowed for archival lookups.
LEGACY_DEV_SUITE_DATASET = "ecc-tier2-dev-suite_v2"

#: The Tier 2 blind holdout suite (Phase 05). Same gate, opposite cohort: 15 scenarios
#: over four records the dev suite never names (`dev_suite.HOLDOUT_HADM_IDS`). Seeded by
#: `evaluation/platform/sync_holdout_suite.py`; reached the same way, by naming it.
HOLDOUT_SUITE_DATASET = "ecc-tier2-holdout-suite"
HOLDOUT_SUITE_V2_DATASET = "ecc-tier2-holdout-suite_v2"

#: The multi-model selection slice, v2. Sixteen scenarios and 32 turns over seven records
#: that neither Tier 2 suite uses, seeded by `sync_selection_slice.py` — which owns the
#: name, and this constant only repeats it so the runner will accept it.
#:
#: It is a NAMED target and not a default, for the same reason the two gated suites are:
#: a model-comparison run is a deliberate act with its own budget, and a bare `run_evals`
#: must keep measuring the suites it has always measured.
SELECTION_SLICE_DATASET = "ecc-model-selection-slice-v2"

#: Gate 1's three canary scenarios, and nothing else (Phase 04 §4.2).
#:
#: Renamed with the 40-scenario matrix: the canaries are the three cells that would fail
#: first if the matrix itself were wrong — a command briefing, a chip loop-back in a
#: five-turn thread, and the outpatient trap.
CANARY_SCENARIOS = ("dev_d1_slash_01", "dev_d3_fup_01", "dev_d2_adv_01")

#: The Step 9 census: 82 patients x 4 prompts = 328 items, ~2.9 h at concurrency 2.
#:
#: Kept OUT of `DATASETS` on purpose. The pilot set is what a routine check runs, and
#: the census is a deliberate, announced step with its own gate — naming it must be an
#: act, not a typo away from `--datasets`. `--allow-full-census` is that act.
FULL_CENSUS_DATASET = "clinical-census-full-v1"
#: Six concurrent scenarios. Previously capped at 2 for Grok's tight 21,000 OTPM ceiling;
#: `meta/muse-spark-1.3` handles 6+ concurrent grading calls without throttling while Cloud
#: Run agent supports 20 concurrent requests per instance (`EVAL_MAX_CONCURRENCY` overrides).
MAX_CONCURRENCY = int(os.environ.get("EVAL_MAX_CONCURRENCY", "6"))
#: `MIN_PASS_RATE` is `schemas`', and `gate_verdict` is `evaluators`' (`00d8` Rows 3, 4).
#:
#: A local copy of the five-term verdict lived in this module after `structural_failures`
#: was found missing from an inline version — on the 2026-10-28 retest (`00d2`) an item
#: failed `must_contain` on a fact its answer never carried and the run printed
#: `structural_failures: 1` beside `gate_pass: True`. Keeping a second copy here while the
#: Langfuse score used a third rule reproduced the same defect one layer up.

#: The judge ceiling for the end-of-run retry pass, longer than the in-run default.
#:
#: A retry runs alone, so it can afford to wait: the item it is rescuing was already
#: given two 150s attempts inside a concurrent batch, where the call competes for quota
#: and for the model's own queue. If it does not answer in four minutes on its own, the
#: item is genuinely unjudgeable and the run says so.
RETRY_JUDGE_TIMEOUT_SECONDS = int(os.environ.get("EVAL_RETRY_JUDGE_TIMEOUT", "240"))
REQUIRED_ENV = ("API_URL", "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY",
                "LANGFUSE_HOST", "PROJECT_ID")
LOCAL_HOSTS = ("localhost", "127.0.0.1", "0.0.0.0")


def verify_environment() -> dict[str, str]:
    """Fail fast, before importing Langfuse or sending anything.

    A laptop run against localhost looks identical to a real one in the summary, which
    is exactly the phantom run this gate exists to prevent.
    """
    missing = [name for name in REQUIRED_ENV if not (os.environ.get(name) or "").strip()]
    if missing:
        raise EnvironmentError(f"missing required environment: {missing}")

    api_url = os.environ["API_URL"].strip()
    if any(host in api_url for host in LOCAL_HOSTS):
        raise EnvironmentError(
            f"API_URL points at a local host ({api_url}); Step 8 must exercise the "
            "deployed service"
        )
    return {name: os.environ[name].strip() for name in REQUIRED_ENV}


_run_tag: str = ""
_task: Any = None


def _item_scenario_id(item: Any) -> str:
    """The scenario id on an item, from its input or its dataset id."""
    data = item.get("input") if isinstance(item, dict) else getattr(item, "input", None)
    if isinstance(data, dict) and data.get("scenario_id"):
        return str(data["scenario_id"])
    return str(item.get("id") if isinstance(item, dict) else getattr(item, "id", ""))


def _select_scenarios(items: list[Any], wanted: tuple[str, ...]) -> list[Any]:
    """The named scenarios, in the order the caller named them.

    Refuses an unknown id rather than quietly running fewer items: a canary that runs
    two of its three scenarios and reports green is the failure this gate exists to
    prevent.
    """
    by_id = {_item_scenario_id(item): item for item in items}
    missing = [name for name in wanted if name not in by_id]
    if missing:
        raise RuntimeError(
            f"scenario(s) not in the dataset: {missing}; have {sorted(by_id)}")
    return [by_id[name] for name in wanted]


def execute_agent_thread(item: Any) -> dict[str, Any]:
    """The `task` passed to run_experiment: one item, one session, both turns.

    The session id is a local label only — the service refuses `session_id` as a
    conversation field (`contracts.CONVERSATION_FIELDS`) because it holds no
    conversation state. Turn 2 therefore carries Turn 1 in `turns`, which is what
    actually preserves the conversation.
    """
    global _task
    if _task is None:
        from evaluation.platform.runner import http_ask
        from evaluation.platform.task import make_task

        _task = make_task(http_ask, run_tag=_run_tag,
                          new_session_id=lambda: uuid.uuid4().hex[:12])
    return _task(item=item)


def dry_payloads() -> int:
    """Validate the request bodies against the service parser, and send nothing.

    One Turn-1 and one Turn-2 body per dataset, PLUS the three shapes the Tier 2 suites
    now use and the legacy ones do not: a replayed turn whose derivable result is
    stripped, a body that declares an `intent`, and a body that carries a `chip` and no
    question. Those three are the wire changes of Phase A, and a dry run that did not
    build them would report "accepted" for a contract it never exercised.
    """
    from evaluation.platform.fixtures import census_items, suite2_items
    from evaluation.platform.runner import build_body, validate_body
    from evaluation.platform.task import replay_turn

    def manifest(ids):
        return {int(h): {"age": "70", "index_los_days": "4"} for h in ids}

    items = [*census_items(hadm_ids=[90000015], manifest_provider=manifest)[:1],
             *suite2_items(manifest_provider=manifest)[:1]]
    for item in items:
        prompts = item.prompts
        validate_body(build_body(question=prompts[0], hadm_id=int(item.patient_id),
                                 run_tag="dry"))
        if len(prompts) > 1:
            validate_body(build_body(
                question=prompts[1], hadm_id=int(item.patient_id), run_tag="dry",
                turns=[replay_turn(prompts[0], {
                    "answer": "placeholder",
                    "tool_calls": [{"name": "predict_readmission",
                                    "args": {"hadm_id": 90000015},
                                    "response": {"probability_display": "16.7%"}}]})]))
        print(f"  OK  {item.workflow_type}: {prompts[0][:60]}")

    turn = replay_turn("/ehr", {
        "answer": "placeholder",
        # A retrieval result and a kept result in one turn: the first must travel as
        # `payload: None` so the agent re-resolves it, the second must keep its payload.
        "tool_calls": [
            {"name": "rag_search_sections", "args": {"hadm_id": 90000015},
             "response": {"passages": [{"section": "brief_hospital_course"}]},
             "derivable": True},
            {"name": "predict_readmission", "args": {"hadm_id": 90000015},
             "response": {"probability_display": "16.7%", "derivable_hint": True},
             "derivable": False},
        ]})
    stripped = [call.get("payload") for call in turn["tool_calls"]]
    if stripped[0] is not None or stripped[1] is None:
        print(f"FATAL: replayed payloads are wrong: {stripped}", flush=True)
        return 2
    print("  OK  replay_turn: derivable payload stripped, kept payload preserved")

    validate_body(build_body(question="What is the oxycodone SR taper?",
                             hadm_id=90000015, run_tag="dry", intent="follow_up",
                             turns=[turn]))
    print("  OK  intent: a declared follow_up is accepted")
    validate_body(build_body(question=None, hadm_id=90000015, run_tag="dry",
                             chip="summarize"))
    print("  OK  chip: a command with no question is accepted")
    print("payloads accepted by the service contract; nothing sent")
    return 0


def served_revision(api_url: str, *, timeout: float = 30.0,
                    token: str | None = None) -> str | None:
    """The `code_revision` the deployed service reports, or None if unreadable.

    The eval never runs this checkout: it POSTs to `api_url`, so the prompts under
    test are whichever revision is deployed. `services/agent/chain.py` resolves that
    identity from `CODE_REVISION` and then Cloud Run's `K_REVISION`, and `/health`
    reports it — which is the only way to tell "the fix is committed" from "the fix
    is serving".

    `/health` sits behind the same Cloud Run IAM as `/ask` (verified: an anonymous
    GET is a 403 from the frontend, not the app), so the probe carries an identity
    token audienced to the service, exactly as `http_ask` does.

    The timeout is generous because the service scales to zero and this probe is
    what wakes it; the first eval POST would pay that cold start anyway.
    """
    base = api_url.rstrip("/")
    url = f"{base}/health"
    import httpx  # noqa: PLC0415 — the same stack `http_ask` uses for /ask

    try:
        if token is None:
            from evaluation.platform.http_auth import identity_token  # noqa: PLC0415

            token = identity_token(base)
        with httpx.Client(timeout=timeout) as client:
            response = client.get(url, headers={"Authorization": f"Bearer {token}"})
        response.raise_for_status()
        payload = response.json()
    except (httpx.HTTPError, OSError, ValueError, RuntimeError) as exc:
        print(f"WARNING: {url} unreadable ({exc}); this run's code_revision is unknown",
              flush=True)
        return None
    revision = payload.get("code_revision") if isinstance(payload, dict) else None
    revision = (revision or "").strip()
    return revision or None


def rubric_version() -> str:
    """The rubric the run is graded under, read from the rubric itself.

    It was hardcoded to `v4` while the rubric file was at v5, so three runs claimed a
    version that had already been superseded and could not be compared with anything.
    """
    text = (REPO / "evaluation" / "rubric.md").read_text()
    first = text.splitlines()[0] if text else ""
    match = re.search(r"Rubric (v\d+)", first)
    return match.group(1) if match else "unknown"


def run(datasets: tuple[str, ...], *, run_name: str,
        code_revision: str | None = None,
        scenarios: tuple[str, ...] = ()) -> dict[str, Any]:
    global _run_tag
    _run_tag = run_name

    from langfuse import Langfuse

    from evaluation.platform import evaluators as ev
    from evaluation.platform import diagnostics
    from evaluation.platform.experiment import (
        record_run_scores,
        retry_unscored,
        run_linked,
    )
    from evaluation.platform.judge_call import make_judge_fn

    client = Langfuse()
    assertions = ev.make_assertions_evaluator()
    composite = ev.make_judge_composite(make_judge_fn())
    run_evaluators = ev.make_run_evaluators(min_pass_rate=MIN_PASS_RATE)

    summary: dict[str, Any] = {}
    rubric = rubric_version()
    for dataset_name in datasets:
        dataset = client.get_dataset(dataset_name)
        items = list(getattr(dataset, "items", []) or [])
        if not items:
            raise RuntimeError(f"{dataset_name}: 0 items — seed it first")
        if scenarios:
            items = _select_scenarios(items, scenarios)
        print(f"\n=== {dataset_name}: {len(items)} item(s) as {run_name} ===",
              flush=True)

        # One local JSONL per dataset run: every turn's question, answer, sources and
        # tool payloads, every dimension, and the judge's FULL reasoning. The stored
        # score comment is capped at 500 characters and the payloads of a free-text
        # turn are not exported as spans, so without this a post-mortem cannot answer
        # "which passage did `^[2]` point at" (`00e`, 2026-10-28).
        diagnostics_path = diagnostics.configure(
            diagnostics.DEFAULT_DIR / f"{run_name}-{dataset_name}.jsonl")
        if diagnostics_path is not None:
            print(f"  diagnostics: {diagnostics_path}", flush=True)

        # The scores go onto the trace the SERVICE opened for this answer, not onto a
        # wrapper trace of the harness's own. That is what makes the run tag usable as
        # a filter in the Scores view, and what puts a score beside the prompts and
        # tool calls that produced it (`experiment.run_linked`).
        experiment = run_linked(
            client,
            dataset_name=dataset_name,
            run_name=run_name,
            items=items,
            task=execute_agent_thread,
            evaluators=[assertions],
            composite=composite,
            max_concurrency=MAX_CONCURRENCY,
            # Named from the dataset being run rather than from the suite this file was
            # written for: the description is what a reader sees on the Langfuse run, and
            # it said "Phase 04 Tier 2 dev suite" over every holdout and selection-slice
            # run the same function produced.
            description=f"{dataset_name}, rubric {rubric}",
            metadata={"rubric_version": rubric, "run_tag": run_name,
                      "agent_url": os.environ.get("API_URL", ""),
                      "code_revision": code_revision or "unknown"},
        )

        stats = experiment.stats
        if stats["unscored"]:
            # One quiet second attempt, at concurrency 1 and with a longer ceiling. A
            # judge call that did not answer is the harness failing to measure, and a
            # single item left unscored blocks the gate — so it is worth half a minute
            # to recover it rather than rerunning a multi-hour census.
            print(f"  retry pass: {stats['unscored']} unscored item(s)", flush=True)
            previous = os.environ.get("JUDGE_TIMEOUT_SECONDS")
            os.environ["JUDGE_TIMEOUT_SECONDS"] = str(RETRY_JUDGE_TIMEOUT_SECONDS)
            try:
                stats = retry_unscored(
                    client, items=items, outcomes=experiment.item_results,
                    evaluators=[assertions], composite=composite,
                )
            finally:
                if previous is None:
                    os.environ.pop("JUDGE_TIMEOUT_SECONDS", None)
                else:
                    os.environ["JUDGE_TIMEOUT_SECONDS"] = previous

        record_run_scores(
            client, dataset_run_id=experiment.dataset_run_id,
            outcomes=experiment.item_results, run_evaluators=run_evaluators,
        )

        # Both channels' tokens and dollars, read from the traces rather than from the
        # service: the agent's wire contract carries no token counts and is not going to.
        # Informational only — the gate below reads none of it.
        costs = _record_costs(client, experiment.item_results,
                              dataset_name=dataset_name,
                              dataset_run_id=experiment.dataset_run_id)

        _print_item_report(experiment.item_results, dataset_name=dataset_name,
                           run_name=run_name,
                           dataset_run_id=experiment.dataset_run_id)

        summary[dataset_name] = {
            "items": len(items), **stats, "cost": costs,
            "stratified_slos": costs.get("stratified_slos"),
            "reliability": costs.get("reliability") or _reliability_totals(experiment.item_results),
            "signals": _signal_totals(experiment.item_results,
                                      costs.get("trace_signals")),
            "dataset_run_id": experiment.dataset_run_id,
            "gate_pass": gate_verdict(stats),
        }
        print(f"  {summary[dataset_name]}", flush=True)

    client.flush()
    return summary


def _judge_channel(outcome: Any) -> dict[str, Any]:
    """The grading cost this item already carries, read from the run's own record.

    The composite stores the judge's usage beside the trace it graded, in process only:
    since Sprint 04d the scoring onto Langfuse covers judgements and nothing else, so the
    price of the grading is a local number rather than a score row. The price is applied
    here, once, from the model the judge reported.

    Falls back to the (now normally absent) `judge_*` scores so an older run still prices,
    and reports `None` rather than `0` when nothing was recorded — an unscraped grading
    must read as unattributed, not free.
    """
    from evaluation.platform import evaluators as ev
    from evaluation.platform import pricing

    record: dict[str, Any] = {}
    keys = [outcome.trace_id, *((outcome.output or {}).get("turn_trace_ids") or [])]
    for key in keys:
        if isinstance(key, str) and ev.JUDGE_CHANNEL.get(key):
            record = dict(ev.JUDGE_CHANNEL.pop(key) or {})
            break
    if record:
        usage = pricing.normalise_usage(record.get("usage"))
        model = record.get("model")
        try:
            cost = pricing.cost_usd(model, usage) if model else None
        except pricing.UnknownModelError:
            cost = None
        return {"usage": usage, "cost_usd": cost}

    scores = {evaluation.name: evaluation.value for evaluation in outcome.evaluations}
    usage = {
        field: int(scores[f"judge_{field}_tokens"])
        for field in ("input", "cached", "output", "thinking")
        if f"judge_{field}_tokens" in scores
    }
    cost = scores.get("judge_cost_usd")
    return {"usage": usage or None,
            "cost_usd": float(cost) if isinstance(cost, (int, float)) else None}


def _percentile(values: list[float], rank: int) -> float | None:
    """The nearest-rank percentile of `values`, or None for an empty sample.

    Nearest-rank rather than interpolated, because these are turn durations and a reader
    asks "how long did the slow tail wait", not "what would a smooth curve say between
    two turns". With eighteen turns the p95 is the 18th, which is the number a clinician
    on the worst turn of the run actually waited.
    """
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1,
                       int(round((rank / 100.0) * len(ordered) + 0.5)) - 1))
    return ordered[index]


def _record_costs(client: Any, outcomes: list[Any], *,
                  dataset_name: str,
                  dataset_run_id: str | None = None) -> dict[str, Any]:
    """Price every item from its traces, then report the run's cost and latency.

    Called after the run's scores are written and before its summary is printed, because
    the agent's usage does not exist until its traces can be read: a turn's generations
    are recorded by the tracer, not returned by the service. Nothing here can change a
    verdict — `gate_verdict` never reads a price — and an item that could not be priced is
    counted `unattributed` rather than costed at zero.
    """
    from evaluation.platform import diagnostics
    from evaluation.platform import evaluators as ev
    from evaluation.platform import slo_policy
    from evaluation.platform import trace_export

    agent_total = 0.0
    agent_priced: list[float] = []
    agent_turn_costs: list[float] = []
    judge_total = 0.0
    judge_priced = 0
    tokens = {f"agent_{field}_tokens": 0 for field in ev.TOKEN_FIELDS}
    tokens.update({f"judge_{field}_tokens": 0 for field in ev.TOKEN_FIELDS})
    generations = 0
    unattributed = 0
    turn_latencies_s: list[float] = []
    slo_turns: list[dict[str, Any]] = []
    # What each turn's root span said the safety nets did, in item order. Collected here
    # because these traces are already being fetched for the price: one read, two facts.
    trace_signals: list[Any] = []

    from concurrent.futures import ThreadPoolExecutor

    print(f"\n--- cost: {dataset_name} ---", flush=True)
    with ThreadPoolExecutor(max_workers=min(8, max(1, len(outcomes)))) as pool:
        usages = list(pool.map(
            lambda o: trace_export.scenario_usage(client, o.output or {}),
            outcomes,
        ))
    for outcome, usage in zip(outcomes, usages):
        agent_cost = usage.get("cost_usd")
        judge = _judge_channel(outcome)

        if agent_cost is None:
            unattributed += 1
            agent_phrase = "unattributed"
        else:
            agent_total += float(agent_cost)
            agent_priced.append(float(agent_cost))
            agent_phrase = f"${float(agent_cost):.4f}"
            turns = int(usage.get("turn_count") or 0)
            if turns:
                agent_turn_costs.append(float(agent_cost) / turns)
        if judge["cost_usd"] is None:
            judge_phrase = "unattributed"
        else:
            judge_total += float(judge["cost_usd"])
            judge_priced += 1
            judge_phrase = f"${float(judge['cost_usd']):.4f}"
        for field in ev.TOKEN_FIELDS:
            value = usage.get(field)
            if isinstance(value, int):
                tokens[f"agent_{field}_tokens"] += value
            value = (judge["usage"] or {}).get(field)
            if isinstance(value, int):
                tokens[f"judge_{field}_tokens"] += value
        generations += int(usage.get("generations") or 0)

        output = outcome.output or {}
        turn_prompts = output.get("turn_prompts") or []
        turn_calls = output.get("turn_tool_calls") or []
        turn_flags = output.get("turn_guardrail_flags") or []
        for idx, turn_info in enumerate(usage.get("turns") or []):
            flags = turn_flags[idx] if idx < len(turn_flags) and isinstance(turn_flags[idx], list) else []
            signals_dict = turn_info.get("signals") if isinstance(turn_info.get("signals"), dict) else {}
            slo_turns.append({
                "item_id": outcome.item_id,
                "turn_num": turn_info.get("turn") or (idx + 1),
                "question": turn_prompts[idx] if idx < len(turn_prompts) else "",
                "tool_calls": turn_calls[idx] if idx < len(turn_calls) else [],
                "refused": (
                    "admission_not_found" in flags
                    or (signals_dict.get("deterministic_turn") is True and not (
                        str(turn_prompts[idx] if idx < len(turn_prompts) else "").strip().startswith("/")
                    ))
                ),
                "ttfs_s": turn_info.get("ttfs_s"),
                "ttft_s": turn_info.get("ttft_s"),
                "e2e_s": turn_info.get("e2e_s"),
                "buckets_s": turn_info.get("buckets_s") or {},
            })

        diagnostics.record_cost(outcome.item_id, agent=usage, judge=judge)
        trace_signals.append(usage.get("signals") or [])
        reason = f" — {usage['reason']}" if usage.get("reason") else ""
        print(f"  {outcome.item_id[:8]} agent={agent_phrase} judge={judge_phrase} "
              f"turns={usage.get('turn_count')} "
              f"generations={usage.get('generations')}{reason}", flush=True)
        for value in usage.get("latencies_s") or []:
            if isinstance(value, (int, float)):
                turn_latencies_s.append(round(float(value), 3))

    reliability = _reliability_totals(outcomes)
    stratified_slos = slo_policy.evaluate_stratified_slos(slo_turns)
    print(slo_policy.format_slo_report(stratified_slos, reliability=reliability), flush=True)

    scenarios = len(agent_priced)
    p50_s = _percentile(turn_latencies_s, 50)
    p95_s = _percentile(turn_latencies_s, 95)
    totals = {
        "agent_cost_usd": agent_total,
        "agent_scenarios_priced": scenarios,
        "agent_cost_mean_per_scenario": (agent_total / scenarios) if scenarios else None,
        "agent_cost_mean_per_turn": (
            sum(agent_turn_costs) / len(agent_turn_costs) if agent_turn_costs else None),
        "judge_cost_usd": judge_total,
        "judge_scenarios_priced": judge_priced,
        "unattributed": unattributed,
        "generations": generations,
        # The distribution a reader waits on, over every turn the run served (in seconds).
        "turn_latency_count": len(turn_latencies_s),
        "turn_latency_p50_s": round(p50_s, 3) if p50_s is not None else None,
        "turn_latency_p95_s": round(p95_s, 3) if p95_s is not None else None,
        "turn_latency_max_s": (round(max(turn_latencies_s), 3) if turn_latencies_s else None),
        "stratified_slos": stratified_slos,
        "reliability": reliability,
        # Per item, per turn: which guardrails fired, how the comparison pass ended, how
        # many medication rows were withheld. Read from the traces rather than from the
        # answers, because the comparison pass's own verdict is not on the wire at all.
        "trace_signals": trace_signals,
        **tokens,
    }
    # The two totals are computed here and reported by this function's return value, the
    # CLI summary and the diagnostics JSONL. They are deliberately NOT written as
    # dataset-run scores: Langfuse's Scores table holds judgements, and a run-level price
    # in it sorts runs by money in the same column a reader checks for quality. The native
    # trace cost is where a reader who wants money looks.
    return totals


def _signal_totals(outcomes: list[Any],
                   trace_signals: list[Any] | None = None) -> dict[str, Any]:
    """How many turns were corrected, how many rows withheld, how many passes cut short.

    The first two are counted from the settled response, because that is where the answer
    the reader got is defined: the flags it carried and the rows its grid said were
    missing. The third comes from `trace_signals` — each turn's trace metadata — because
    how the comparison pass ended is recorded there and nowhere on the wire.

    `flag_names` is the distinct set rather than a total, because "one flag on fourteen
    turns" and "four different flags on one turn" are different findings and a single
    count reports them the same way.
    """
    rescued_turns = 0
    flag_names: set[str] = set()
    flags_total = 0
    meds_dropped = 0
    for outcome in outcomes:
        output = outcome.output or {}
        per_turn = output.get("turn_guardrail_flags") or []
        if isinstance(per_turn, list):
            for flags in per_turn:
                if isinstance(flags, list) and flags:
                    rescued_turns += 1
                    flags_total += len(flags)
                    flag_names.update(str(flag) for flag in flags)
        dropped = output.get("turn_meds_dropped") or []
        if isinstance(dropped, list):
            meds_dropped += sum(int(value) for value in dropped
                                if isinstance(value, int) and not isinstance(value, bool))
    degraded = 0
    traced_turns = 0
    for item_signals in trace_signals or []:
        if not isinstance(item_signals, list):
            continue
        for turn in item_signals:
            if not isinstance(turn, dict) or not turn:
                continue
            traced_turns += 1
            if turn.get("comparator_outcome") == "extraction_degraded":
                degraded += 1
    return {
        "guardrail_rescued_turns": rescued_turns,
        "guardrail_flags": flags_total,
        "guardrail_flag_names": sorted(flag_names),
        "meds_dropped_rows": meds_dropped,
        "comparisons_degraded": degraded,
        # How many turns the traces could speak for at all. A zero here with a zero above
        # is a run whose traces said nothing, which is not the same finding as a clean
        # run and must not be reported as one.
        "turns_with_trace_signals": traced_turns,
    }


def _reliability_totals(outcomes: list[Any]) -> dict[str, Any]:
    """Count first-attempt turn successes, retries, and unhandled task failures."""
    total_turns = 0
    first_attempt_successes = 0
    total_retries = 0
    final_5xx_turns = 0
    task_errors = 0
    turns_with_retries = 0

    for outcome in outcomes:
        output = getattr(outcome, "output", None)
        if output is None and isinstance(outcome, dict):
            output = outcome.get("output")
        output = output or {}
        error = getattr(outcome, "error", None)
        if error is None and isinstance(outcome, dict):
            error = outcome.get("error")

        statuses = output.get("turn_statuses") or []
        retry_counts = output.get("turn_retry_counts") or []
        failed_per_turn = output.get("turn_failed_attempts") or []
        responses = output.get("turn_responses") or []
        n_turns = max(
            len(statuses) if isinstance(statuses, list) else 0,
            len(retry_counts) if isinstance(retry_counts, list) else 0,
            len(failed_per_turn) if isinstance(failed_per_turn, list) else 0,
            len(responses) if isinstance(responses, list) else 0,
        )

        if n_turns == 0 and error:
            total_turns += 1
            task_errors += 1
            continue

        for idx in range(n_turns):
            total_turns += 1
            status = statuses[idx] if isinstance(statuses, list) and idx < len(statuses) else None
            failed_list = (
                failed_per_turn[idx]
                if isinstance(failed_per_turn, list)
                and idx < len(failed_per_turn)
                and isinstance(failed_per_turn[idx], list)
                else []
            )
            raw_retries = (
                retry_counts[idx]
                if isinstance(retry_counts, list) and idx < len(retry_counts)
                else None
            )
            retries = (
                int(raw_retries)
                if isinstance(raw_retries, int) and not isinstance(raw_retries, bool)
                else len(failed_list)
            )
            retries = max(retries, len(failed_list))
            total_retries += retries
            if retries > 0:
                turns_with_retries += 1
            is_5xx = isinstance(status, int) and not isinstance(status, bool) and status >= 500
            if is_5xx:
                final_5xx_turns += 1
            if retries == 0 and not is_5xx:
                first_attempt_successes += 1

        if error and n_turns > 0:
            task_errors += 1

    return {
        "total_turns": total_turns,
        "first_attempt_successes": first_attempt_successes,
        "failed_attempts": total_retries + final_5xx_turns + task_errors,
        "retries": total_retries,
        "final_5xx_turns": final_5xx_turns,
        "task_errors": task_errors,
        "turns_with_retries": turns_with_retries,
    }


def _format_reliability_line(reliability: dict[str, Any]) -> str:
    """Format the summary reliability line consistently across sections."""
    ok = reliability.get("first_attempt_successes", 0)
    total = reliability.get("total_turns", 0)
    failed = reliability.get("failed_attempts", reliability.get("retries", 0))
    extra: list[str] = []
    if reliability.get("final_5xx_turns"):
        extra.append(f"{reliability['final_5xx_turns']} final 5xx")
    if reliability.get("task_errors"):
        extra.append(f"{reliability['task_errors']} task error(s)")
    suffix = f" ({', '.join(extra)})" if extra else ""
    return (
        f"reliability: {ok}/{total} turns succeeded on first attempt, "
        f"{failed} failed attempts / retries{suffix}"
    )


def _print_item_report(outcomes: list[Any], *, dataset_name: str, run_name: str,
                       dataset_run_id: str | None) -> None:



    """One block per item: what was asked, what came back, how it scored.

    The run's aggregate cannot answer the questions a gate asks — which chip was
    resolved, whether an outpatient refusal really carried `verified=False`, which
    dimension lost the item — so each item is reported here rather than re-queried
    from Langfuse afterwards.
    """
    from evaluation.platform import evaluators as ev

    dimensions = ev.DIMENSIONS
    print(f"\n--- per-item report: {dataset_name} / {run_name} "
          f"(run {dataset_run_id or 'unattributed'}) ---", flush=True)
    for outcome in outcomes:
        output = outcome.output or {}
        scores = {e.name: e for e in outcome.evaluations}
        structural = scores.get(ev.STRUCTURAL)
        verdict = scores.get(ev.VERDICT)

        print(f"\n  {outcome.item_id}  "
              f"verdict={'none' if verdict is None else f'{verdict.value:g}'}",
              flush=True)
        prompts = output.get("turn_prompts") or []
        for index, prompt in enumerate(prompts, start=1):
            print(f"    turn {index} asked: {prompt}", flush=True)
        offered = next((turn for turn in output.get("turn_follow_ups") or [] if turn),
                       [])
        if offered:
            print(f"    turn 1 proposed: {offered}", flush=True)
        print("    verified per turn: "
              f"{output.get('turn_verified') or []}", flush=True)
        print("    components per turn: "
              f"{output.get('turn_components') or []}", flush=True)
        # What the safety nets and the extraction did. Printed even when every value is
        # clean, because the absence of a line is not evidence of an absence of a flag:
        # the run that produced the first baseline reported nothing here and could not
        # have reported anything, whatever the answers had done.
        print("    guardrail flags per turn: "
              f"{output.get('turn_guardrail_flags') or []}", flush=True)
        print("    medication rows withheld per turn: "
              f"{output.get('turn_meds_dropped') or []}", flush=True)
        if structural is not None:
            print(f"    structural: {structural.value:g} — "
                  f"{structural.comment or 'ok'}", flush=True)
        dims = {name: scores[name].value for name in dimensions if name in scores}
        if dims:
            print(f"    dimensions: {dims}", flush=True)
        if verdict is not None and verdict.comment:
            print(f"    verdict note: {verdict.comment}", flush=True)
        if outcome.error:
            print(f"    ERROR: {outcome.error}", flush=True)
        print(f"    traces: {output.get('turn_trace_ids') or [outcome.trace_id]}",
              flush=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--datasets", nargs="+", default=None,
                    help=("subset of the allowed datasets; default is both. The full "
                          "census needs --allow-full-census as well."))
    ap.add_argument("--allow-full-census", action="store_true",
                    help=(f"permit {FULL_CENSUS_DATASET} (Step 9, ~2.9h). Without "
                          "this flag the census is refused by name."))
    ap.add_argument("--dry-payloads", action="store_true",
                    help="validate request bodies against the service contract, send nothing")
    ap.add_argument("--expect-revision", default=None,
                    help=("refuse to run unless the deployed service reports this "
                          "code_revision; use the commit you built the image from"))
    ap.add_argument("--canary", action="store_true",
                    help=(f"run only {list(CANARY_SCENARIOS)} (Gate 1, Phase 04 §4.2)"))
    ap.add_argument("--scenarios", default="",
                    help="comma-separated scenario ids to run from the dev suite; "
                         "an unknown id is refused")
    ap.add_argument("--run-name", default=None,
                    help=("label for this run; default is a UTC timestamp. The name is the "
                          "Langfuse run name and the `run:<name>` tag on every trace, so "
                          "it is what a later comparison and a purge address."))
    args = ap.parse_args(argv)

    targets = tuple(args.datasets) if args.datasets else DATASETS
    allowed = (*DATASETS, DEV_SUITE_DATASET, LEGACY_DEV_SUITE_DATASET,
               HOLDOUT_SUITE_DATASET, HOLDOUT_SUITE_V2_DATASET,
               SELECTION_SLICE_DATASET)
    if args.allow_full_census:
        allowed = (*allowed, FULL_CENSUS_DATASET)
    refused = [name for name in targets if name not in allowed]
    if refused:
        print(f"FATAL: refusing {refused}; allowed targets are {list(allowed)}",
              flush=True)
        return 2

    scenarios: tuple[str, ...] = ()
    if args.canary:
        if DEV_SUITE_DATASET not in targets:
            print(f"FATAL: --canary runs the dev suite; add "
                  f"--datasets {DEV_SUITE_DATASET}", flush=True)
            return 2
        scenarios = CANARY_SCENARIOS
    elif args.scenarios.strip():
        scenarios = tuple(name.strip() for name in args.scenarios.split(",")
                          if name.strip())

    try:
        env = verify_environment()
    except EnvironmentError as exc:
        print(f"FATAL: {exc}", flush=True)
        return 2

    if args.dry_payloads:
        return dry_payloads()

    code_revision = served_revision(env["API_URL"])
    if args.expect_revision and code_revision != args.expect_revision:
        print(f"FATAL: service reports code_revision {code_revision or 'unknown'}, "
              f"not {args.expect_revision}; the image was not built from that commit "
              "(or the deploy has not landed). Refusing to attribute a run to it.",
              flush=True)
        return 2

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    generated = (f"phase04-gate1-canary-{stamp}" if scenarios
                 and tuple(scenarios) == CANARY_SCENARIOS else f"pilot-verify-{stamp}")
    # A caller-supplied name is for a run that has to be findable later — "baseline" and
    # "muse" are what a comparison is read by, and a timestamp cannot say which arm it
    # was. Whitespace becomes a dash because the name is also a trace TAG, and a tag with
    # a space in it cannot be filtered on.
    run_name = re.sub(r"\s+", "-", (args.run_name or "").strip()) or generated
    print(f"agent:   {env['API_URL']}\n"
          f"serving: {code_revision or 'unknown'}\n"
          f"run:     {run_name}\ndatasets: {list(targets)}")
    if scenarios:
        print(f"scenarios: {list(scenarios)}")

    summary = run(targets, run_name=run_name, code_revision=code_revision,
                  scenarios=scenarios)

    print("\n=== STEP 8 SUMMARY ===")
    for name, stats in summary.items():
        print(f"  {name}: {stats}")
        reliability = stats.get("reliability") or {}
        if reliability:
            print(f"    {_format_reliability_line(reliability)}", flush=True)
        signals = stats.get("signals") or {}
        if signals:
            # Reported above the price because it is the first thing a reader checks on
            # a baseline: whether every answer in it is the answer the model wrote.
            print(
                f"    safety: {signals.get('guardrail_rescued_turns', 0)} turn(s) "
                f"corrected, {signals.get('guardrail_flags', 0)} flag(s) "
                f"{signals.get('guardrail_flag_names') or []}, "
                f"{signals.get('meds_dropped_rows', 0)} medication row(s) withheld, "
                f"{signals.get('comparisons_degraded', 0)} degraded comparison(s), "
                f"{signals.get('turns_with_trace_signals', 0)} turn(s) verified from "
                "their trace",
                flush=True)
        cost = stats.get("cost") or {}
        if cost:
            print(
                f"    cost: agent ${cost.get('agent_cost_usd', 0.0):.4f} total, "
                f"${cost.get('agent_cost_mean_per_scenario') or 0.0:.4f} mean/scenario, "
                f"${cost.get('agent_cost_mean_per_turn') or 0.0:.4f} mean/turn, "
                f"judge ${cost.get('judge_cost_usd', 0.0):.4f} total, "
                f"{cost.get('unattributed', 0)} unattributed, "
                f"{cost.get('generations', 0)} generation(s)", flush=True)
            print(
                f"    tokens: agent in={cost.get('agent_input_tokens', 0)} "
                f"cached={cost.get('agent_cached_tokens', 0)} "
                f"out={cost.get('agent_output_tokens', 0)} "
                f"thinking={cost.get('agent_thinking_tokens', 0)} | judge "
                f"in={cost.get('judge_input_tokens', 0)} "
                f"cached={cost.get('judge_cached_tokens', 0)} "
                f"out={cost.get('judge_output_tokens', 0)} "
                f"thinking={cost.get('judge_thinking_tokens', 0)}", flush=True)
        if stats.get("stratified_slos"):
            from evaluation.platform import slo_policy
            print(
                slo_policy.format_slo_report(
                    stats["stratified_slos"],
                    reliability=stats.get("reliability"),
                ),
                flush=True,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
