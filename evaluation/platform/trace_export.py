"""Read a finished run's traces back, with their spans, for root-cause analysis.

The harness records trace ids; it does not record what is inside them. That gap is
what made the 2026-10-21 census dump unreadable: it carried turn 1's id and an
eight-character prefix for turn 2, so a reviewer could open half a thread and no
script could open the other half at all.

What a reviewer needs from a turn is its SPANS — the root span's input and output,
then one observation per tool call with the arguments it was given and the payload it
returned. Those are the rows that say why an answer was wrong; the trace row alone
says only that something ran.

Two shapes matter here and both are handled:

* An item with no trace id for a turn. The record is returned with `error` set rather
  than dropped, because a missing turn is the finding, not an absence of one.
* A read that fails. The store answers a single-trace read slowly under load (measured
  at fourteen seconds) and a timeout is not evidence about the trace, so the record
  says `unreadable` and the run continues.

Nothing here raises for the same reason the agent's tracing never raises: an export is
a convenience for a reviewer, and losing one turn's spans must not lose the run's.
"""

from __future__ import annotations

from datetime import datetime, timezone
import time
from typing import Any

from evaluation.platform import pricing

#: Fields copied off an observation. Chosen because they are what a failure is read
#: from: which step it was, what went in, what came out, and whether it was levelled.
_SPAN_FIELDS = ("id", "name", "type", "input", "output", "level",
                "status_message", "start_time", "end_time")

#: The observation type that carries token usage. A `SPAN` and an `EVENT` carry none, and
#: a `GENERATION` that a provider answered without reporting usage carries none either —
#: which is a different thing from zero, and the difference is what `unattributed` says.
GENERATION_TYPE = "GENERATION"


def trace_ids_for_turns(output: dict[str, Any]) -> list[str]:
    """Every turn's trace id for one item, in turn order.

    Falls back to the two ids earlier runs recorded, so an artifact written before the
    list existed still yields both turns — and one whose second id was never captured
    yields the first alone. That shape cannot say whether a second turn ran without a
    trace or never ran, so it is reported as a single turn rather than as an empty one:
    inventing a gap is as wrong as hiding it.
    """
    ids = [str(value or "") for value in (output.get("turn_trace_ids") or [])]
    if ids:
        return ids
    legacy = [str(output.get("langfuse_trace_id") or "")]
    second = str(output.get("turn_2_trace_id") or "")
    if second:
        legacy.append(second)
    return legacy


def export_turn(client: Any, trace_id: str, *, turn: int,
                timeout: int = 90) -> dict[str, Any]:
    """One turn's trace, its spans and its scores, labelled with the turn index.

    `turn` is carried on the record rather than inferred from position by the caller:
    the spans of a two-turn thread are the same shape, and which turn produced them is
    the first thing a reviewer asks of them.
    """
    if not trace_id:
        return {"turn": turn, "trace_id": "", "error": "no trace id for this turn"}
    try:
        trace = client.api.trace.get(
            trace_id, request_options={"timeout_in_seconds": timeout})
    except Exception as exc:  # noqa: BLE001 — an export may not lose the run
        return {"turn": turn, "trace_id": trace_id,
                "error": f"unreadable: {type(exc).__name__}"}

    spans = []
    for observation in getattr(trace, "observations", None) or []:
        spans.append({name: getattr(observation, name, None) for name in _SPAN_FIELDS})

    return {
        "turn": turn,
        "trace_id": trace_id,
        "name": getattr(trace, "name", None),
        "input": getattr(trace, "input", None),
        "output": getattr(trace, "output", None),
        "latency": getattr(trace, "latency", None),
        "spans": spans,
        "scores": [
            {"name": getattr(score, "name", None),
             "value": getattr(score, "value", None),
             "comment": getattr(score, "comment", None)}
            for score in (getattr(trace, "scores", None) or [])
        ],
    }


def export_item(client: Any, output: dict[str, Any], **kwargs: Any) -> list[dict[str, Any]]:
    """Every turn of one item, in order, each with its spans attached."""
    return [
        export_turn(client, trace_id, turn=index + 1, **kwargs)
        for index, trace_id in enumerate(trace_ids_for_turns(output))
    ]


# ===========================================================================
# Token usage, read back from the generations a turn actually made.
#
# The agent's wire contract (`AgentSuccess`) carries no token counts, and Sprint 03 is
# explicitly forbidden from adding them: the numbers a run is costed from are the ones
# the provider reported to the tracer, so they are read from the trace rather than
# accepted from the service being measured. That also makes the cost independent of the
# candidate: a model that reports its usage sloppily is costed from what the tracer saw.
#
# A turn is not one model call. `/ehr` runs a command that may extract JSON, then a
# reasoning loop that calls tools round by round, then a formatting turn; a `/meds` turn
# adds an extraction call of its own. Summing only the first generation, or only the
# root, understates the bill by a factor that varies per model — which would make the
# cheaper arm look like the cheaper arm by accident of call shape. So every GENERATION
# observation inside every turn's trace is summed, and the count is reported beside the
# total so a reader can see how many calls produced it.
# ===========================================================================


#: The names Langfuse's LangChain handler gives the counts it splits out of a provider's
#: usage block, and the term this harness calls each one.
#:
#: The handler subtracts a sub-category from its parent before storing it — `output`
#: becomes the tokens the reader saw and `output_reasoning` the ones the model spent
#: thinking — which is the opposite convention to the raw provider payload, where reasoning
#: is inside `output`. Read without translating, a turn whose model thought for 3,929
#: tokens and answered in 163 was costed at 163 tokens of output: `trace_export` reported
#: `agent_cost_usd 0.001632` on 2026-11-13 where the trace's own `calculated_total_cost`
#: was `0.01636575`, a factor of ten, in the column the arms are compared on.
#:
#: The mapping is by name rather than by arithmetic, so nothing is inferred: the two counts
#: are reported, and `pricing.billable_output` decides from `total` whether the reasoning
#: has already been billed once.
_LANGFUSE_SUBCOUNTS: tuple[tuple[str, str], ...] = (
    ("output_reasoning", "thinking"),
    ("input_cache_read", "cached"),
    ("input_cache_write", "cache_write"),
)


def _langfuse_terms(block: dict[str, Any]) -> dict[str, Any]:
    """One stored usage block, with Langfuse's sub-category names read as ours.

    A name that is already present is left alone, because a block that reports both
    spellings is reporting the same count twice and the first one wins.
    """
    out = dict(block)
    for source, target in _LANGFUSE_SUBCOUNTS:
        if source in out and target not in out:
            out[target] = out.pop(source)
    return out


def _observation_usage(observation: Any) -> dict[str, int | None]:
    """One generation's usage, normalised. Reads `usage_details` then `usage`."""
    block: Any = getattr(observation, "usage_details", None)
    if block is None:
        block = getattr(observation, "usage", None)
    if block is not None and hasattr(block, "model_dump"):
        try:
            block = block.model_dump()
        except Exception:  # noqa: BLE001 — a usage block may not fail an export
            block = None
    if not isinstance(block, dict):
        return pricing.normalise_usage(None)
    return pricing.normalise_usage(_langfuse_terms(block))


def _is_generation(observation: Any) -> bool:
    value = getattr(observation, "type", None)
    kind = str(getattr(value, "value", value) or "").upper()
    return kind == GENERATION_TYPE


def generation_usages(trace: Any) -> list[dict[str, Any]]:
    """Every generation in one trace, as `{model, usage}` pairs, in observation order."""
    found: list[dict[str, Any]] = []
    for observation in getattr(trace, "observations", None) or []:
        if not _is_generation(observation):
            continue
        found.append({
            "model": str(getattr(observation, "model", "") or "").strip(),
            "usage": _observation_usage(observation),
        })
    return found


def _totals(generations: list[dict[str, Any]]) -> dict[str, Any]:
    """Token totals and cost for a set of generations.

    `cost_usd` is `None` — not zero — as soon as one generation cannot be priced, and the
    reason is reported: an unpriced model would otherwise be costed at nothing and make
    the run look cheap in exactly the column it is being compared on.
    """
    merged = pricing.merge_usage(generation["usage"] for generation in generations)
    total = 0.0
    priced = True
    unpriced: list[str] = []
    for generation in generations:
        model = generation["model"]
        if not model:
            unpriced.append("(unreported)")
            priced = False
            continue
        try:
            total += pricing.cost_usd(model, generation["usage"])
        except pricing.UnknownModelError:
            unpriced.append(model)
            priced = False
    return {
        **merged,
        # What the cost was computed from, stated beside the counts it was computed from:
        # `output` is what the reader saw and `billable_output` is what the provider
        # charges for, and on a model that thinks they are different numbers.
        "billable_input": pricing.billable_input(merged),
        "billable_output": pricing.billable_output(merged),
        "cost_usd": total if priced else None,
        "models": sorted({generation["model"] for generation in generations
                          if generation["model"]}),
        "unpriced_models": sorted(set(unpriced)),
        "generations": len(generations),
    }


SIGNAL_KEYS = ("guardrail_flags", "comparator_outcome", "meds_dropped_count",
               "deterministic_turn")


def signal_metadata(trace: Any) -> dict[str, Any]:
    """What the safety nets and the extraction did, as the turn recorded it.

    The service writes these three onto the turn's root span, because the trace is where
    a reviewer triages an answer and a corrected answer that does not say it was corrected
    is the whole reason this exists. The harness reads the same place rather than
    re-deriving them: the point is to report what the deployed service recorded, and a
    second derivation here would agree with itself and with nothing else.

    Every observation is scanned and the FIRST stated value wins, because only one span
    carries them and its position in the tree is the SDK's business rather than this
    module's. A trace that does not carry them — an older revision, or a turn that failed
    before composition — reports an empty dict, which is different from zero flags.
    """
    found: dict[str, Any] = {}
    for observation in getattr(trace, "observations", None) or []:
        block = getattr(observation, "metadata", None)
        if not isinstance(block, dict):
            continue
        for key in SIGNAL_KEYS:
            if key in block and key not in found:
                found[key] = block[key]
    return found


def _e2e_s(trace: Any) -> float | None:
    """The trace's own end-to-end duration in seconds, or None when absent.

    Langfuse stores trace `latency` directly in seconds. Absent values remain None
    rather than 0.0 so unrecorded turns never pull down the reported tail.
    """
    value = getattr(trace, "latency", None)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return round(float(value), 3)


def _metadata_seconds(
    trace: Any,
    sec_keys: tuple[str, ...],
    ms_keys: tuple[str, ...] = (),
    score_names: tuple[str, ...] = (),
) -> float | None:
    """Read a timing value in seconds from metadata (or scores), converting ms fallbacks."""
    blocks = [getattr(trace, "metadata", None)]
    blocks.extend(
        getattr(obs, "metadata", None)
        for obs in (getattr(trace, "observations", None) or [])
    )
    for block in blocks:
        if not isinstance(block, dict):
            continue
        for key in sec_keys:
            sec = block.get(key)
            if not isinstance(sec, bool) and isinstance(sec, (int, float)):
                return round(float(sec), 3)
        for key in ms_keys:
            ms = block.get(key)
            if not isinstance(ms, bool) and isinstance(ms, (int, float)):
                return round(float(ms) / 1000.0, 3)
    for score in (getattr(trace, "scores", None) or []):
        name = getattr(score, "name", None)
        val = getattr(score, "value", None)
        if name in score_names and not isinstance(val, bool) and isinstance(val, (int, float)):
            return round(float(val), 3)
    return None


def _ttft_s(trace: Any) -> float | None:
    """Time to first answer token in seconds from trace metadata/scores, or None."""
    return _metadata_seconds(trace, ("ttft_s",), ("ttft_ms",), ("ttft_s",))


def _ttfs_s(trace: Any) -> float | None:
    """Time to first UI status signal in seconds from trace metadata/scores, or None."""
    return _metadata_seconds(
        trace,
        ("ttfs_s", "pre_llm_s"),
        ("ttfs_ms", "pre_llm_ms"),
        ("ttfs_s",),
    )


def _parse_ts(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        dt = value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(text)
        except ValueError:
            return None
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    return None


def _delta_s(start: Any, end: Any) -> float | None:
    t0 = _parse_ts(start)
    t1 = _parse_ts(end)
    if t0 is None or t1 is None:
        return None
    return round(max(0.0, t1 - t0), 3)


def _is_tool_observation(observation: Any) -> bool:
    kind = str(getattr(getattr(observation, "type", None), "value",
                     getattr(observation, "type", None)) or "").upper()
    if kind == "TOOL":
        return True
    name = str(getattr(observation, "name", "") or "").lower()
    return name.startswith("tool.") or name.startswith("mcp.") or "tool_call" in name


def latency_buckets_s(trace: Any, *, e2e_s: float | None = None,
                      ttft_s: float | None = None) -> dict[str, Any]:
    """Partition one turn trace into the 5 mutually exclusive latency buckets (seconds)."""
    resolved_e2e = e2e_s if e2e_s is not None else _e2e_s(trace)
    resolved_ttft = ttft_s if ttft_s is not None else _ttft_s(trace)
    observations = list(getattr(trace, "observations", None) or [])

    def _sort_key(item: tuple[int, Any]) -> tuple[int, float, int]:
        idx, obs = item
        ts = _parse_ts(getattr(obs, "start_time", None))
        return (0 if ts is not None else 1, ts or 0.0, idx)

    ordered = [obs for _, obs in sorted(enumerate(observations), key=_sort_key)]
    gens = [obs for obs in ordered if _is_generation(obs)]
    tool_obs = [obs for obs in ordered if _is_tool_observation(obs)]

    # Bucket 1: Graph & Pre-Call Overhead
    trace_start = _parse_ts(getattr(trace, "timestamp", None))
    obs_starts = [t for obs in ordered if (t := _parse_ts(getattr(obs, "start_time", None))) is not None]
    root_start = trace_start if trace_start is not None else (min(obs_starts) if obs_starts else None)
    first_gen_start = _parse_ts(getattr(gens[0], "start_time", None)) if gens else None
    if root_start is not None and first_gen_start is not None and first_gen_start >= root_start:
        pre_call_s: float | None = round(first_gen_start - root_start, 3)
    else:
        pre_call_s = _metadata_seconds(trace, ("ttfs_s", "pre_llm_s"), ("ttfs_ms", "pre_llm_ms"))
        if pre_call_s is None:
            pre_call_s = 0.0 if (resolved_e2e is not None or not gens) else None

    # Per-hop breakdown (Bucket 2 + Bucket 4)
    hops: list[dict[str, Any]] = []
    for index, gen in enumerate(gens, start=1):
        usage = _observation_usage(gen)
        start = getattr(gen, "start_time", None)
        comp = getattr(gen, "completion_start_time", None)
        end = getattr(gen, "end_time", None)
        total_llm_s = _delta_s(start, end)
        hop_ttft_s = _delta_s(start, comp)
        hop_stream_s = _delta_s(comp, end)
        hops.append({
            "hop_index": index,
            "model": str(getattr(gen, "model", "") or "").strip(),
            "ttft_s": hop_ttft_s,
            "stream_s": hop_stream_s,
            "total_llm_s": total_llm_s,
            "input_tokens": usage.get("input") or 0,
            "cached_tokens": usage.get("cached") or 0,
            "output_tokens": usage.get("output") or 0,
            "thought_tokens": usage.get("thinking") or 0,
        })

    llm_reasoning_s = 0.0
    synthesis_stream_s = 0.0
    if hops:
        for hop in hops[:-1]:
            llm_reasoning_s += hop["total_llm_s"] if hop["total_llm_s"] is not None else (hop["ttft_s"] or 0.0)
        last = hops[-1]
        if last["stream_s"] is not None:
            synthesis_stream_s = last["stream_s"]
            if last["ttft_s"] is not None:
                llm_reasoning_s += last["ttft_s"]
            elif last["total_llm_s"] is not None:
                llm_reasoning_s += max(0.0, last["total_llm_s"] - synthesis_stream_s)
        elif resolved_e2e is not None and resolved_ttft is not None and (last["total_llm_s"] or 0.0) > 0:
            synthesis_stream_s = min(last["total_llm_s"] or 0.0, max(0.0, resolved_e2e - resolved_ttft))
            llm_reasoning_s += max(0.0, (last["total_llm_s"] or 0.0) - synthesis_stream_s)
        else:
            llm_reasoning_s += last["total_llm_s"] if last["total_llm_s"] is not None else (last["ttft_s"] or 0.0)

    llm_reasoning_s = round(llm_reasoning_s, 3)
    synthesis_stream_s = round(synthesis_stream_s, 3)

    # Bucket 3: Tool Execution (MCP)
    tool_names = [
        str(getattr(obs, "name", "") or "").removeprefix("tool.").removeprefix("mcp.")
        for obs in tool_obs
    ]
    tool_exec_s = round(
        sum(
            dur
            for obs in tool_obs
            if (dur := _delta_s(getattr(obs, "start_time", None), getattr(obs, "end_time", None))) is not None
        ),
        3,
    )
    parallel_batch_size = 0
    if tool_obs:
        current_batch = 0
        max_batch = 0
        for obs in ordered:
            if _is_tool_observation(obs):
                current_batch += 1
                max_batch = max(max_batch, current_batch)
            elif _is_generation(obs):
                current_batch = 0
        parallel_batch_size = max(1, max_batch)

    # Bucket 5: Post-Processing / A2UI / Untraced Overhead
    post_process_s: float | None = None
    if resolved_e2e is not None:
        accounted = (pre_call_s or 0.0) + llm_reasoning_s + tool_exec_s + synthesis_stream_s
        post_process_s = round(max(0.0, resolved_e2e - accounted), 3)

    return {
        "pre_call_s": pre_call_s,
        "llm_reasoning_s": llm_reasoning_s,
        "tool_exec_s": tool_exec_s,
        "synthesis_stream_s": synthesis_stream_s,
        "post_process_s": post_process_s,
        "tool_names": tool_names,
        "parallel_batch_size": parallel_batch_size,
        "hops": hops,
    }


def turn_usage(client: Any, trace_id: str, *, turn: int,
               attempts: int = 4, delay: float = 1.5,
               timeout: int = 90) -> dict[str, Any]:
    """One turn's token usage and cost, from the generations inside its trace.

    The poll is short and bounded on purpose. Langfuse ingests asynchronously, so a read
    immediately after the answer has landed can return a trace whose GENERATION
    observations have not arrived yet — and reporting that as "no usage" would cost an
    item at zero for a reason that fixes itself in a second. Four attempts with a 1.5s
    beat covers ingestion lag without holding the run's summary open indefinitely.

    "No generations found" stays an unattributed result rather than a zero: it means the
    trace was read and held nothing to price, which is a fact about the tracing, not a
    price of zero.

    One exception, and it is the opposite case. A turn the service marked
    `deterministic_turn: true` answered with no model call at all — the outpatient `/ehr`
    encounter notice, the foreign-admission refusal — so its price IS zero and the absence
    of a GENERATION is the evidence for it rather than a gap in the tracing. Those return
    immediately instead of sleeping through four attempts waiting for a generation that
    will never arrive, which on a zero-generation item is four and a half seconds spent to
    keep reporting less than the service already told us.

    A zero-generation trace that does NOT carry the flag stays unattributed, and that is
    the load-bearing half. An older revision of the service, or a turn whose generation
    failed to ingest, is exactly the shape a free turn has on the wire — and calling those
    free would move real spend out of the column the arms are compared on.
    """
    if not trace_id:
        return {"turn": turn, "trace_id": "", "error": "no trace id for this turn",
                **_totals([]), "cost_usd": None, "unattributed": True,
                "e2e_s": None, "ttfs_s": None, "ttft_s": None,
                "buckets_s": {}, "reason": "no trace id for this turn"}

    last_error = ""
    for attempt in range(max(1, attempts)):
        try:
            trace = client.api.trace.get(
                trace_id, request_options={"timeout_in_seconds": timeout})
        except Exception as exc:  # noqa: BLE001 — an export may not lose the run
            last_error = f"unreadable: {type(exc).__name__}"
        else:
            generations = generation_usages(trace)
            signals = signal_metadata(trace)
            e2e_s = _e2e_s(trace)
            ttfs_s = _ttfs_s(trace)
            ttft_s = _ttft_s(trace)
            if not generations and signals.get("deterministic_turn") is True:
                return {
                    "turn": turn,
                    "trace_id": trace_id,
                    # Stated as zeros rather than left None: the turn answered, and it
                    # spent nothing. `merge_usage` sums these straight into an item total.
                    "input": 0, "cached": 0, "output": 0, "cache_write": 0,
                    "thinking": 0, "total": 0,
                    "billable_input": 0, "billable_output": 0,
                    "cost_usd": 0.0,
                    "models": [], "unpriced_models": [],
                    "generations": 0,
                    "unattributed": False,
                    "e2e_s": e2e_s,
                    "ttfs_s": ttfs_s,
                    "ttft_s": ttft_s,
                    "buckets_s": latency_buckets_s(trace, e2e_s=e2e_s, ttft_s=ttft_s),
                    "signals": signals,
                    "reason": None,
                    "error": None,
                }
            if generations:
                summary = _totals(generations)
                return {
                    "turn": turn,
                    "trace_id": trace_id,
                    **summary,
                    "unattributed": summary["cost_usd"] is None,
                    "e2e_s": e2e_s,
                    "ttfs_s": ttfs_s,
                    "ttft_s": ttft_s,
                    "buckets_s": latency_buckets_s(trace, e2e_s=e2e_s, ttft_s=ttft_s),
                    # What the turn's safety nets did, read from the same trace the
                    # price came from: one fetch, two facts.
                    "signals": signals,
                    "reason": (f"unpriced model(s): {summary['unpriced_models']}"
                               if summary["cost_usd"] is None else None),
                    "error": None,
                }
            last_error = "no GENERATION observation in this trace"
        if attempt < attempts - 1:
            time.sleep(delay)

    return {"turn": turn, "trace_id": trace_id, "error": last_error,
            **_totals([]), "cost_usd": None, "unattributed": True,
            "e2e_s": None, "ttfs_s": None, "ttft_s": None,
            "buckets_s": {}, "reason": last_error}


def scenario_usage(client: Any, output: dict[str, Any], **kwargs: Any) -> dict[str, Any]:
    """Every turn of one scenario, summed, with the per-turn detail kept.

    The sum is across turns: a two-turn item's cost is what both requests cost, and a
    per-turn mean is only meaningful when the numerator is honest about how many turns
    each item actually ran.
    """
    ids = trace_ids_for_turns(output)
    turns = [turn_usage(client, trace_id, turn=index + 1, **kwargs)
             for index, trace_id in enumerate(ids)]
    merged = pricing.merge_usage(
        {key: turn.get(key) for key in ("input", "cached", "output", "cache_write",
                                        "thinking", "total")}
        for turn in turns)
    costs = [turn.get("cost_usd") for turn in turns]
    priced_values = [float(cost) for cost in costs if isinstance(cost, (int, float))]
    priced = bool(turns) and len(priced_values) == len(costs)
    reasons = [str(turn["reason"]) for turn in turns if turn.get("reason")]
    return {
        "turns": turns,
        "turn_count": len(turns),
        **merged,
        "billable_input": pricing.billable_input(merged),
        "billable_output": pricing.billable_output(merged),
        "cost_usd": (sum(priced_values) if priced else None),
        "generations": sum(int(turn.get("generations") or 0) for turn in turns),
        # Per TURN, not per item: a two-turn scenario has two request durations and the
        # report's distribution is over the turns a reader waited on.
        "latencies_s": [turn.get("e2e_s") for turn in turns
                        if isinstance(turn.get("e2e_s"), (int, float))],
        "ttfs_s": [turn.get("ttfs_s") for turn in turns
                   if isinstance(turn.get("ttfs_s"), (int, float))],
        "ttft_s": [turn.get("ttft_s") for turn in turns
                   if isinstance(turn.get("ttft_s"), (int, float))],
        "models": sorted({model for turn in turns for model in turn.get("models") or []}),
        # The per-turn safety signals, kept per turn: "which turn was corrected" and
        # "was anything corrected" are different questions and the run has to answer the
        # first one. Read from the traces because the two wire-borne facts (the flags and
        # the withheld-row count) say nothing about how the comparison pass ended, and the
        # answer to that lives only on the trace.
        "signals": [turn.get("signals") or {} for turn in turns],
        "unattributed": not priced,
        "reason": ("; ".join(dict.fromkeys(reasons)) if reasons else None),
    }

