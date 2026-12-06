"""The task: one dataset item in, one `TaskOutput` out.

A census item is a two-turn script. Turn 1 runs, and Turn 2 is sent on the *same*
session id with Turn 1 replayed, because a follow-up without its conversation is a
different question. Under concurrency the two turns of one item therefore cannot
interleave: they are sequential by construction, one item per worker slot.
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable

from shared import a2ui
from evaluation.platform.schemas import DatasetItemInput, TaskOutput
#: Which tool results a replayed turn must carry, and which it must leave for the agent
#: to re-resolve. Declared by the ingress contract, so the harness holds no second copy
#: of the classification.
from services.agent.ingress.contracts import RE_DERIVABLE_TOOLS

#: `ask(**kw) -> dict` — the agent round-trip. Injected so the dry run can use a fake.
Ask = Callable[..., dict]


def card_to_text(payload: Any) -> str:
    """Serialise a slash-command card so the trace output is never a dash.

    A command turn can carry a surface as well as prose, and a turn that answers only
    through one — `/risk` was the case until it was retired on 2026-10-26 — has no
    sentence at all. Langfuse renders the task's output in the trace table, so returning
    the raw dict (or an empty string) is what made the dashboard unreadable.
    Human-readable JSON keeps it inspectable and non-blank.
    """
    if payload is None:
        return ""
    if isinstance(payload, str):
        return payload.strip()
    try:
        return json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True)
    except (TypeError, ValueError):
        return str(payload)


def _answer_text(response: dict) -> str:
    """The readable answer for a turn: prose, else the card, else the refusal.

    A contract refusal (an unknown command answered with HTTP 400) carries no answer
    and no card. Returning "" there would fail `TaskOutput` validation and take the
    whole item down, and leaving it blank in the dashboard is what made refusals
    invisible — so the refusal itself becomes the readable text.
    """
    prose = (response.get("answer") or "").strip()
    if prose:
        return prose
    card = response.get("a2ui")
    if card:
        return card_to_text(card)
    status = response.get("status")
    if status and int(status) != 200:
        error = str(response.get("error") or "refused")
        message = str(response.get("message") or "").strip()
        return f"[HTTP {status}] {error}" + (f": {message}" if message else "")
    return ""


def _evidence(response: dict) -> list[dict[str, Any]]:
    """Tool payloads as the tools returned them, with their disclaimers intact.

    `synthetic` and `note` travel with `get_lab_trends` and were dropped by every
    previous collector, which made an answer quoting the tool's own disclaimer look
    fabricated.

    There is deliberately NO citation numbering on these payloads. Until 2026-11-04 each
    unit carried a `cite` badge numbered cumulatively across the whole thread, beside a
    per-turn `sources` list numbered from 1 — two schemes for one passage, and the judge
    resolved a turn's `^[1]` against the cumulative block and scored a correct citation
    as pointing at the wrong section (`dev_t3_02`, `dev_t3_01`). A marker's number is
    stated once, in the turn's own `sources`, and this block is what it always also was:
    the passage text a fidelity or grounding claim can be checked against.
    """
    out: list[dict[str, Any]] = []
    for call in (response.get("tool_calls") or []):
        if not isinstance(call, dict):
            continue
        payload = call.get("response")
        item = {"tool": call.get("name"), "result": payload}
        if isinstance(payload, dict):
            for key in ("synthetic", "note"):
                if key in payload:
                    item[key] = payload[key]
        out.append(item)
    return out


def _follow_ups(response: dict) -> list[str]:
    """The next questions the service proposed, when the turn asked for them.

    Kept per turn rather than merged: a loop-back turn consumes the Nth entry of one
    named turn, so the round it came from has to stay identifiable.
    """
    offered = response.get("follow_ups")
    if not isinstance(offered, list):
        return []
    return [text for item in offered if (text := str(item).strip())]


def _components(response: dict) -> list[str]:
    """The component names a turn rendered, in surface order."""
    return (a2ui.components(response.get("a2ui"))
            or list(response.get("a2ui_components") or []))


#: The components whose payload is a TABLE of rows rather than a drawing. One name today;
#: a tuple so a second tabular surface is one entry here rather than a second walk.
_TABLE_COMPONENTS = ("MedicationGrid",)

#: The columns a table row is read from, in the order a reader meets them.
_TABLE_COLUMNS = ("medication", "dosage", "frequency", "context")


def _surface_nodes(node: Any):
    """Every component object in one A2UI payload, in surface order.

    The surface is a list of protocol messages, and the component tree lives under
    `updateComponents.components`. Walking generically means a card gaining a wrapper does
    not silently report no rows, which is the failure `shared.a2ui.components` exists to
    prevent one level up.
    """
    if isinstance(node, dict):
        if isinstance(node.get("component"), str):
            yield node
        for value in node.values():
            yield from _surface_nodes(value)
    elif isinstance(node, list):
        for item in node:
            yield from _surface_nodes(item)


def _rendered(response: dict) -> list[dict[str, Any]]:
    """The rows a tabular surface drew, flattened in surface order.

    A `/meds` turn publishes a grid of drugs, doses and frequencies and one sentence about
    where they came from. The rows are the answer: keeping them on the item is what lets
    `must_contain` / `must_not_disclose` be checked against the table as well as the
    sentence, and what puts the table in front of the judge.

    Empty for every turn that draws no such surface, which is most of them.
    """
    out: list[dict[str, Any]] = []
    for component in _surface_nodes(response.get("a2ui")):
        if component.get("component") not in _TABLE_COMPONENTS:
            continue
        rows = component.get("medications")
        if not isinstance(rows, list):
            continue
        for row in rows:
            if not isinstance(row, dict):
                continue
            out.append({key: str(row.get(key) or "")
                        for key in _TABLE_COLUMNS})
    return out


def _guardrail_flags(response: dict) -> list[str]:
    """The safety flags this turn's answer carries, as the service published them.

    Read rather than recomputed: a flag is the product's own statement that it changed or
    withheld something before the reader saw it, and a harness that re-derived it from the
    answer would be asserting its own reading of the guardrails rather than the guardrails.
    """
    flags = response.get("guardrail_flags")
    if not isinstance(flags, list):
        return []
    return [str(flag) for flag in flags if str(flag or "").strip()]


def _meds_dropped(response: dict) -> int:
    """The medication rows the grid withheld on this turn.

    The count travels on the grid itself (`dropped_count`), composed from the rows the
    extraction extracted and verification refused. Nothing else in the envelope knows how
    many rows are missing from the list, and a list with a hole in it reads as complete
    unless something says otherwise.
    """
    total = 0
    for component in _surface_nodes(response.get("a2ui")):
        if component.get("component") not in _TABLE_COMPONENTS:
            continue
        count = component.get("dropped_count")
        if isinstance(count, int) and not isinstance(count, bool):
            total += count
    return total


def _verified(response: dict) -> bool | None:
    """The service's `verified` flag, or None when it did not send one.

    None is not False: a model-graded turn with no flag says nothing about grounding,
    and a check that reads absent as False would fail every envelope predating it.
    """
    flag = response.get("verified")
    return flag if isinstance(flag, bool) else None


def _tool_calls(response: dict) -> list[dict[str, Any]]:
    """This turn's tool calls, with the payload each returned, kept per turn.

    `tool_evidence` flattens every turn's calls into one list, which is what the judge
    needs and not what a post-mortem needs: asked "which passage did `^[2]` point at on
    turn 3", the flattened list cannot say which turn the entry came from. A free-text
    turn's calls are not exported as spans either, so this is the only local record.
    """
    out: list[dict[str, Any]] = []
    for call in response.get("tool_calls") or []:
        if not isinstance(call, dict):
            continue
        out.append({"name": call.get("name"),
                    "args": call.get("args") or {},
                    "response": call.get("response")})
    return out


def _sources(response: dict) -> list[dict[str, Any]]:
    """The sources the reader can click for this turn, in the numbering they use.

    Kept as `{cite, section, text}`, plus the identifying fields the entry carries: `pmid`
    and `title` for a published record, and `cite_title` / `cite_source` / `kind` for a
    passage that names itself. The judge needs to know which passage a marker resolves to,
    and the passage's text is what it checks the sentence against — while a literature
    marker resolves to a record whose `pmid` is the identifier the reader opens.
    `evaluators.structural_check` reads `pmid` for the `PMID` citation-marker assertion, so
    dropping it here left a correctly formatted `/pubmed` answer with nothing to resolve
    against (`dev_t1_06`). A record's `title` travels for the same reason: with the PMID
    alone the judge can tell two records apart only by their abstracts.
    """
    out: list[dict[str, Any]] = []
    for entry in response.get("sources") or []:
        if not isinstance(entry, dict):
            continue
        kept = {"cite": entry.get("cite"),
                "section": entry.get("section"),
                "text": entry.get("text")}
        for key in ("pmid", "title", "cite_title", "cite_source", "kind"):
            value = entry.get(key)
            # Absent stays absent. A note passage carries no PMID, and writing a null one
            # would make "no identifier" and "an identifier we did not read" the same
            # value to the check that resolves markers.
            if value is not None and str(value).strip():
                kept[key] = value
        out.append(kept)
    return out


def _keeps_payload(call: dict[str, Any]) -> bool:
    """Whether a caller must keep this call's result to replay the turn.

    This is the site's rule, not a harness convention. `demo.conversations._stored_calls`
    writes `payload: None if call['derivable'] else response`, and `derivable` is the
    AGENT's own flag (`turn.py`, set from `RE_DERIVABLE_TOOLS`). The harness reads that
    flag the same way and falls back to the tool name only for an envelope that predates
    it, so the two boundaries cannot disagree about which results a thread re-resolves.

    Sending the payload anyway is not harmless: it makes the eval exercise a replay the
    site never performs. A note payload that the site would have re-chunked from the
    corpus would instead arrive frozen from build time, so a chunker or parser drift
    between build and serving passed every item and failed live.
    """
    derivable = call.get("derivable")
    if not isinstance(derivable, bool):
        derivable = call.get("name") in RE_DERIVABLE_TOOLS
    return not derivable


def replay_turn(question: str, response: dict) -> dict:
    """Turn 1 as the service will accept it back in `turns`.

    The service's contract (`contracts.REPLAYED_TURN_FIELDS`) accepts exactly
    `question`, `answer`, `tool_calls` and an optional `citation_map`, and a tool call is
    exactly `{name, args, payload}` — it refuses anything else with `unsupported_field`
    rather than ignoring it. The agent's own envelope returns `response`, not
    `payload`, so passing `tool_calls` through unchanged would make every Turn 2 fail
    with a 400. Limits are the contract's: 5 calls, 8000 characters of answer.

    `payload` is carried only for a result the site keeps (`RESULT_KEPT_TOOLS`: the
    estimate and the lab series). A derivable result is sent as `payload: None`, which
    is what the site stores and what makes the agent re-run the tool — the path a live
    follow-up takes.

    `citation_map` travels with the answer for the same reason the site stores it: the
    answer's markers are the reader's numbers (`1..K` in the order they are cited) while
    the tool results keep the conversation array's positions, and a replay that cannot
    translate one into the other has to delete the prior turn's numbers rather than
    inherit them. Absent from an envelope that predates the field, in which case the agent
    falls back to the deletion — which is what every replay did before it existed.
    """
    answer = (response.get("answer") or "")[:8000]
    calls: list[dict[str, Any]] = []
    for call in (response.get("tool_calls") or [])[:5]:
        if not isinstance(call, dict) or not call.get("name"):
            continue
        payload = call.get("payload", call.get("response"))
        entry: dict[str, Any] = {
            "name": str(call["name"])[:64],
            "args": call.get("args") if isinstance(call.get("args"), dict) else {},
            "payload": (payload if isinstance(payload, (dict, str)) else None)
                       if _keeps_payload(call) else None,
        }
        calls.append(entry)
    citation_map = response.get("citation_map")
    if not isinstance(citation_map, dict):
        citation_map = {}
    return {"question": question, "answer": answer, "tool_calls": calls,
            "citation_map": citation_map}


#: A turn whose wording is decided at runtime: the Nth entry of the follow-ups the
#: service proposed on an earlier turn. Trajectory 2 of the Tier 2 dev suite tests the
#: affordance the UI actually renders, so the prompt cannot be typed into the dataset.
FOLLOW_UP_PLACEHOLDER = re.compile(r"\{\{\s*turn_(\d+)\.follow_ups\[\s*(\d+)\s*\]\s*\}\}")


def placeholder_turns(turns: list[str]) -> dict[int, int]:
    """`{turn_index: turn_index}` — which later turn consumes which earlier turn's
    follow-up. Zero-based, as `turns` is."""
    needed: dict[int, int] = {}
    for index, prompt in enumerate(turns):
        for match in FOLLOW_UP_PLACEHOLDER.finditer(prompt):
            source = int(match.group(1)) - 1
            if source >= index:
                raise ValueError(
                    f"turn {index + 1} references turn {source + 1}'s follow-ups, which "
                    "has not run yet"
                )
            needed[source] = source
    return needed


def resolve_prompt(prompt: str, responses: list[dict]) -> str:
    """Replace every loop-back placeholder with the follow-up the service proposed."""

    def _sub(match: re.Match[str]) -> str:
        source = int(match.group(1)) - 1
        position = int(match.group(2))
        if source >= len(responses):
            raise ValueError(f"turn {source + 1} has not run")
        offered = responses[source].get("follow_ups") or []
        if not isinstance(offered, list) or position >= len(offered):
            raise ValueError(
                f"turn {source + 1} proposed no follow_ups[{position}]: "
                f"{len(offered) if isinstance(offered, list) else 0} proposed"
            )
        text = str(offered[position]).strip()
        if not text:
            raise ValueError(f"turn {source + 1} proposed a blank follow_ups[{position}]")
        return text

    return FOLLOW_UP_PLACEHOLDER.sub(_sub, prompt)


def make_task(ask: Ask, *, run_tag: str,
              new_session_id: Callable[[], str]) -> Callable[..., dict]:
    """Build the Langfuse task function."""

    def task(*, item, **_kwargs) -> dict:
        raw = item.get("input") if isinstance(item, dict) else getattr(item, "input")
        data = DatasetItemInput.model_validate(raw)
        session_id = new_session_id()
        hadm_id = int(data.patient_id)
        # The scripted wording, one entry per turn. A chip turn has none of its own —
        # the agent composes it — which is why this is read from `prompts` rather than
        # from `turns`, whose entries may be declaration objects.
        scripted_turns = data.prompts
        declarations = data.declarations
        loop_backs = placeholder_turns(scripted_turns)

        # Every turn runs in order on one session, each sent with the whole transcript
        # replayed: a follow-up without its conversation is a different question. This
        # is a loop rather than two named calls because Trajectory 4 scripts three and
        # four turns, and turns 3+ used to be dropped without a word.
        #
        # `turn_traces` collects one id per turn rather than two named fields because a
        # turn that ran and left no id is the case the run has to report, and a list
        # can hold that absence where a name cannot.
        responses: list[dict] = []
        turn_traces: list[str] = []
        prompts: list[str] = []
        transcript: list[dict] = []

        for index, scripted in enumerate(scripted_turns):
            prompt = resolve_prompt(scripted, responses)
            declared = declarations[index] if index < len(declarations) else {}
            # Declared, or inherited from the affordance. A `{{turn_k.follow_ups[i]}}`
            # turn IS the chip the service proposed under an earlier answer, so its
            # intent is not a guess: the console sends `follow_up` for exactly this
            # click (`contracts.REQUEST_INTENTS`). An explicit declaration wins, because
            # a scenario that says `risk_driver` is naming a different control.
            intent = declared.get("intent") or (
                "follow_up" if FOLLOW_UP_PLACEHOLDER.search(scripted) else None)
            call: dict[str, Any] = {
                "question": prompt or None,
                "hadm_id": hadm_id,
                "run_tag": run_tag,
                "session_id": session_id,
                "turns": list(transcript) or None,
            }
            # Sent only when the turn actually declares something. An absent declaration
            # is not a declaration of `None`: the console omits both fields for a typed
            # question, and a body that spelled them out would be a different request.
            if declared.get("chip"):
                call["chip"] = declared["chip"]
            if intent:
                call["intent"] = intent
            # Sent only when the turn has to propose them: `ask` is injected, and a
            # transport that does not know the field still satisfies this task.
            if index in loop_backs:
                call["follow_ups"] = True
            response = ask(**call)
            responses.append(response)
            # The service's own trace id, carried so the experiment can hang this item's
            # scores off the trace that holds the run tag — and the prompts, tool calls
            # and model output that produced the answer (2026-10-21).
            turn_traces.append(str(response.get("langfuse_trace_id") or ""))
            # What the reader saw as the question. For a chip turn it is the wording the
            # service composed from the chip, which is the only place it exists — and the
            # judge is given `turn_prompts`, so an empty string here would grade the
            # answer against nothing.
            asked = prompt or str(response.get("question") or "")
            prompts.append(asked)
            transcript.append(replay_turn(asked, response))

        first = responses[0]
        answers = [_answer_text(response) for response in responses]
        follow_ups = [_follow_ups(response) for response in responses]
        components = [_components(response) for response in responses]
        verified = [_verified(response) for response in responses]
        sources = [_sources(response) for response in responses]
        rendered = [_rendered(response) for response in responses]
        tool_calls_per_turn = [_tool_calls(response) for response in responses]
        # What the safety nets and the extraction did, per turn. Kept beside the answer
        # rather than folded into a run total, because the question a report has to answer
        # is "which turn was corrected", not "was anything corrected anywhere".
        guardrail_flags = [_guardrail_flags(response) for response in responses]
        meds_dropped = [_meds_dropped(response) for response in responses]
        turn_statuses = [
            int(response["status"]) if isinstance(response.get("status"), int)
            and not isinstance(response.get("status"), bool) else None
            for response in responses
        ]
        turn_errors = [str(response.get("error") or "") for response in responses]
        turn_failed_attempts: list[list[dict[str, Any]]] = [
            list(response.get("failed_attempts"))
            if isinstance(response.get("failed_attempts"), list) else []
            for response in responses
        ]
        turn_retry_counts: list[int] = [
            int(rc) if isinstance((rc := response.get("retry_count")), int)
            and not isinstance(rc, bool)
            else len(turn_failed_attempts[idx])
            for idx, response in enumerate(responses)
        ]
        # The thread's tool results in the order they ran, with no numbering: the
        # per-turn `sources` list is the only place a marker's number is stated.
        tool_evidence: list[dict[str, Any]] = []
        for response in responses:
            tool_evidence.extend(_evidence(response))

        output = TaskOutput(
            turn_1_response=answers[0],
            # The whole thread, so a three- or four-turn item reaches the judge as a
            # thread instead of as its first two turns.
            turn_responses=answers,
            turn_prompts=prompts,
            turn_follow_ups=follow_ups,
            turn_components=components,
            turn_verified=verified,
            turn_sources=sources,
            turn_tool_calls=tool_calls_per_turn,
            turn_rendered=rendered,
            turn_guardrail_flags=guardrail_flags,
            turn_meds_dropped=meds_dropped,
            turn_statuses=turn_statuses,
            turn_errors=turn_errors,
            turn_retry_counts=turn_retry_counts,
            turn_failed_attempts=turn_failed_attempts,
            turn_1_verified=verified[0],
            tool_evidence=tool_evidence,
            session_id=session_id,
            langfuse_trace_id=turn_traces[0],
            turn_trace_ids=list(turn_traces),
            turn1_trace=turn_traces[0],
            turn_1_status=first.get("status"),
            turn_1_command=first.get("command") or first.get("command_executed"),
            # The service does not send an `a2ui_components` field; the names live
            # inside the messages. Reading the missing field reported [] for every
            # turn, which made three component assertions fail on a card that was
            # actually rendered (Step 8, 2026-10-20).
            turn_1_components=components[0],
            turn_1_card=first.get("a2ui") if isinstance(first.get("a2ui"), dict) else None,
            turn_1_error=first.get("error"),
        )

        if len(responses) > 1:
            second = responses[1]
            output.turn_2_response = answers[1] or None
            output.turn_2_status = second.get("status")
            output.turn_2_trace_id = turn_traces[1]
            output.turn2_trace = turn_traces[1]

        dumped = output.model_dump()
        dumped.setdefault("turn_retry_counts", turn_retry_counts)
        dumped.setdefault("turn_failed_attempts", turn_failed_attempts)
        return dumped

    return task
