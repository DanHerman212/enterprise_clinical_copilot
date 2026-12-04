"""Validated request contract for the private agent HTTP service."""
from __future__ import annotations

from shared.errors import AgentResponseError

import re
from typing import Any, NotRequired, TypedDict

from services.agent.routing import routing
from services.agent.routing.routing import UnknownChip, compose_question, own_words
from services.mcp.contracts import LiteratureResult


class AgentRequest(TypedDict):
    """What a validated request resolves to."""

    question: str
    own_words: str
    kind: str | None
    hadm_id: int | None
    topic: str | None
    turns: list[dict[str, Any]]
    stream_prose: bool
    follow_ups: bool


class AgentToolCall(TypedDict):
    name: str
    args: dict[str, Any]
    response: dict[str, Any]
    derivable: bool


class ResolvedSource(TypedDict):
    cite: int
    section: str
    text: str
    query: NotRequired[str]
    kind: NotRequired[str]
    pmid: NotRequired[str]
    url: NotRequired[str]


RE_DERIVABLE_TOOLS = routing.PASSAGE_TOOLS
RESULT_KEPT_TOOLS = routing.RESULT_KEPT_TOOLS


class AgentSuccess(TypedDict):
    question: str
    answer: str
    verified: bool
    guardrail_flags: list[str]
    tool_calls: list[AgentToolCall]
    a2ui: dict[str, Any] | None
    command: str | None
    routed_to: str | None
    sources: list[ResolvedSource]
    citation_map: dict[str, int]
    literature: LiteratureResult | None
    model: str
    code_revision: str
    langfuse_trace_id: str
    mcp_transport: str
    follow_ups: list[str]
    scope: str | None
    references: list[dict[str, Any]]
    steps: list[str]


class AgentRequestError(ValueError):
    """A request failed the agent service's public input contract."""

    def __init__(self, code: str, message: str, status_code: int):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code


ACCEPTED_REQUEST_FIELDS = frozenset(
    {"question", "hadm_id", "chip", "turns", "stream_prose", "follow_ups", "run_tag", "intent"}
)
REQUEST_INTENTS = frozenset({"risk_driver", "follow_up"})
CONVERSATION_FIELDS = frozenset(
    {"history", "messages", "session_id", "conversation_id", "context"}
)

REPLAYED_TURN_FIELDS = frozenset({"question", "answer", "tool_calls", "citation_map"})
REPLAYED_TOOL_CALL_FIELDS = frozenset({"name", "args", "payload"})
MAX_REPLAYED_TURNS = 6
MAX_REPLAYED_TOOL_CALLS = 5
MAX_TURN_ANSWER_CHARS = 8000
MAX_TOOL_NAME_CHARS = 64
MAX_CITATION_MAP_ENTRIES = 200


def _parse_citation_map(value: Any, turn_index: int) -> dict[str, int]:
    """The numbering a replayed answer's markers were written in."""
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise AgentRequestError(
            "invalid_request",
            f"'turns[{turn_index}].citation_map' must be an object",
            400,
        )
    if len(value) > MAX_CITATION_MAP_ENTRIES:
        raise AgentRequestError(
            "invalid_request",
            f"'turns[{turn_index}].citation_map' holds {len(value)} entries; at most "
            f"{MAX_CITATION_MAP_ENTRIES} are replayed.",
            413,
        )
    mapping: dict[str, int] = {}
    for key, position in value.items():
        if not isinstance(position, int) or isinstance(position, bool):
            raise AgentRequestError(
                "invalid_request",
                f"'turns[{turn_index}].citation_map[{key!r}]' must be a whole number",
                400,
            )
        mapping[str(key)] = position
    return mapping


def _parse_tool_calls(value: Any, turn_index: int) -> list[dict[str, Any]]:
    """Validate the tool calls a replayed turn says it made."""
    if value is None:
        return []
    if not isinstance(value, list):
        raise AgentRequestError(
            "invalid_request", f"'turns[{turn_index}].tool_calls' must be a list", 400
        )
    if len(value) > MAX_REPLAYED_TOOL_CALLS:
        raise AgentRequestError(
            "invalid_request",
            f"'turns[{turn_index}].tool_calls' holds {len(value)} calls; at most "
            f"{MAX_REPLAYED_TOOL_CALLS} are replayed.",
            413,
        )

    calls: list[dict[str, Any]] = []
    for call_index, call in enumerate(value):
        where = f"'turns[{turn_index}].tool_calls[{call_index}]'"
        if not isinstance(call, dict):
            raise AgentRequestError(
                "invalid_request", f"{where} must be an object", 400
            )
        unknown = sorted(set(call) - REPLAYED_TOOL_CALL_FIELDS)
        if unknown:
            named = ", ".join(f"'{name}'" for name in unknown)
            raise AgentRequestError(
                "unsupported_field",
                f"Unsupported field(s) in {where}: {named}. A replayed tool call "
                "carries 'name', 'args' and optionally 'payload'.",
                400,
            )
        name = call.get("name")
        if not isinstance(name, str) or not name.strip():
            raise AgentRequestError(
                "invalid_request", f"{where}.name must be a non-empty string", 400
            )
        if len(name) > MAX_TOOL_NAME_CHARS:
            raise AgentRequestError(
                "invalid_request", f"{where}.name is over "
                f"{MAX_TOOL_NAME_CHARS} characters",
                400,
            )
        args = call.get("args") or {}
        if not isinstance(args, dict):
            raise AgentRequestError(
                "invalid_request", f"{where}.args must be an object", 400
            )
        payload = call.get("payload")
        if payload is not None and not isinstance(payload, (dict, str)):
            raise AgentRequestError(
                "invalid_request",
                f"{where}.payload must be an object or a string when present",
                400,
            )
        calls.append({"name": name, "args": args, "payload": payload})
    return calls


def _parse_turns(value: Any, max_question_chars: int) -> list[dict[str, str]]:
    """Validate the earlier turns a caller wants this question considered with."""
    if value is None:
        return []
    if not isinstance(value, list):
        raise AgentRequestError("invalid_request", "'turns' must be a list", 400)
    if len(value) > MAX_REPLAYED_TURNS:
        raise AgentRequestError(
            "too_many_turns",
            f"At most {MAX_REPLAYED_TURNS} earlier turns may be replayed.",
            413,
        )

    turns: list[dict[str, str]] = []
    for index, turn in enumerate(value):
        if not isinstance(turn, dict):
            raise AgentRequestError(
                "invalid_request", f"'turns[{index}]' must be an object", 400
            )
        unknown = sorted(set(turn) - REPLAYED_TURN_FIELDS)
        if unknown:
            named = ", ".join(f"'{name}'" for name in unknown)
            raise AgentRequestError(
                "unsupported_field",
                f"Unsupported field(s) in 'turns[{index}]': {named}. A replayed "
                "turn carries 'question', 'answer', 'tool_calls' and optionally "
                "'citation_map'.",
                400,
            )
        question = turn.get("question")
        answer = turn.get("answer")
        if not isinstance(question, str) or not question.strip():
            raise AgentRequestError(
                "invalid_request",
                f"'turns[{index}].question' must be a non-empty string",
                400,
            )
        if len(question) > max_question_chars:
            raise AgentRequestError(
                "question_too_long",
                f"'turns[{index}].question' is over the "
                f"{max_question_chars} character limit.",
                413,
            )
        if not isinstance(answer, str):
            raise AgentRequestError(
                "invalid_request",
                f"'turns[{index}].answer' must be a string",
                400,
            )
        if len(answer) > MAX_TURN_ANSWER_CHARS:
            raise AgentRequestError(
                "answer_too_long",
                f"'turns[{index}].answer' is over the {MAX_TURN_ANSWER_CHARS} "
                "character limit.",
                413,
            )
        turns.append({
            "question": question.strip(),
            "answer": answer.strip(),
            "tool_calls": _parse_tool_calls(turn.get("tool_calls"), index),
            "citation_map": _parse_citation_map(turn.get("citation_map"), index),
        })
    return turns


def _unsupported_field_error(unknown: list[str]) -> AgentRequestError:
    """Refuse fields outside the contract, naming them."""
    named = ", ".join(f"'{name}'" for name in unknown)
    if CONVERSATION_FIELDS.intersection(unknown):
        return AgentRequestError(
            "unsupported_field",
            f"Unsupported field(s): {named}. The agent is single-turn, so a "
            "conversation field is refused rather than silently ignored; "
            "conversation state belongs to the memory layer.",
            400,
        )
    return AgentRequestError(
        "unsupported_field",
        f"Unsupported field(s): {named}. Send 'question', or a 'chip' with a "
        "'hadm_id'.",
        400,
    )


def _leading_command(question: str) -> tuple[str, str] | None:
    """(chip, remainder) when a question opens with a known slash command."""
    match = re.match(r"^\s*/([A-Za-z]+)\s*(.*)$", question, re.S)
    if not match:
        return None
    name = match.group(1).lower()
    for command in routing.COMMANDS:
        if command.slash.lstrip("/").lower() == name:
            return command.wire, match.group(2).strip()
    return None


def parse_agent_request(body: Any, *, max_question_chars: int) -> AgentRequest:
    """Validate JSON-decoded input and return the agent request contract."""
    if not isinstance(body, dict):
        raise AgentRequestError(
            "invalid_request",
            "Send a 'question', or a 'chip' with a 'hadm_id'",
            400,
        )

    unknown = sorted(set(body) - ACCEPTED_REQUEST_FIELDS)
    if unknown:
        raise _unsupported_field_error(unknown)

    hadm_id = body.get("hadm_id")
    if hadm_id is not None:
        if not isinstance(hadm_id, int) or isinstance(hadm_id, bool) or hadm_id <= 0:
            raise AgentRequestError(
                "invalid_request", "'hadm_id' must be a positive integer", 400
            )

    chip = body.get("chip")
    if chip is not None and not isinstance(chip, str):
        raise AgentRequestError("invalid_request", "'chip' must be a string", 400)

    question = body.get("question")
    if question is not None and not isinstance(question, str):
        raise AgentRequestError("invalid_request", "'question' must be a string", 400)

    intent = body.get("intent")
    if intent is not None:
        if not isinstance(intent, str) or intent not in REQUEST_INTENTS:
            raise AgentRequestError(
                "invalid_request",
                f"'intent' must be one of {sorted(REQUEST_INTENTS)}",
                400,
            )

    if chip is None and isinstance(question, str):
        typed_command = _leading_command(question)
        if typed_command is not None:
            chip, question = typed_command

    stream_prose = body.get("stream_prose", False)
    if not isinstance(stream_prose, bool):
        raise AgentRequestError(
            "invalid_request", "'stream_prose' must be a boolean", 400
        )

    run_tag = body.get("run_tag")
    if run_tag is not None:
        if not isinstance(run_tag, str) or not re.fullmatch(r"[A-Za-z0-9._-]{1,64}", run_tag):
            raise AgentRequestError(
                "invalid_request",
                "'run_tag' must be 1-64 characters of letters, digits, dot, dash or "
                "underscore",
                400,
            )

    follow_ups = body.get("follow_ups", False)
    if not isinstance(follow_ups, bool):
        raise AgentRequestError(
            "invalid_request", "'follow_ups' must be a boolean", 400
        )

    topic: str | None = None
    if chip is not None and routing.is_command(chip):
        command = routing.command_for(chip)
        typed = question.strip() if isinstance(question, str) else ""
        if command.topic_arg is not None:
            if not typed:
                raise AgentRequestError(
                    "topic_required", routing.MissingTopic(command).message, 400
                )
            topic = typed
        elif typed:
            raise AgentRequestError(
                "ambiguous_intent",
                "A command and a question arrived together. Send the command on its own, "
                "or ask your question without the command.",
                400,
            )

    turns = _parse_turns(body.get("turns"), max_question_chars)

    try:
        composed = compose_question(
            chip=chip, question=question, hadm_id=hadm_id, topic=topic
        )
        asked_in_own_words = own_words(
            chip=chip, question=question, hadm_id=hadm_id, topic=topic
        )
    except UnknownChip as exc:
        raise AgentRequestError("unknown_chip", str(exc), 400) from exc
    except ValueError as exc:
        raise AgentRequestError(
            "invalid_request",
            "Send a 'question', or a 'chip' with a 'hadm_id'",
            400,
        ) from exc

    if len(composed) > max_question_chars:
        raise AgentRequestError(
            "question_too_long",
            f"Limit is {max_question_chars} characters.",
            413,
        )
    parsed = {
        "question": composed,
        "own_words": asked_in_own_words,
        "kind": chip,
        "hadm_id": hadm_id,
        "topic": topic,
        "turns": turns,
        "stream_prose": stream_prose,
        "follow_ups": follow_ups,
    }
    if intent is not None:
        parsed["intent"] = intent
    if run_tag is not None:
        parsed["run_tag"] = run_tag
    return parsed


def _draws_the_answer(payload: dict) -> bool:
    """Whether the payload carries a surface capable of drawing the answer alone."""
    surface = payload.get("a2ui")
    return isinstance(surface, dict) and bool(surface.get("messages"))


def validate_agent_success(payload: Any) -> AgentSuccess:
    """Validate the complete 19-field payload emitted by the agent HTTP service."""
    if not isinstance(payload, dict):
        raise AgentResponseError("Agent produced a malformed response.")

    required_strings = ("question", "answer", "model", "mcp_transport")
    if any(not isinstance(payload.get(field), str) for field in required_strings):
        raise AgentResponseError("Agent produced an invalid response field.")
    surface_only = _draws_the_answer(payload)
    if not payload["answer"].strip() and not surface_only:
        raise AgentResponseError("Agent produced an empty answer.")

    if not isinstance(payload.get("verified"), bool):
        raise AgentResponseError("Agent produced malformed verified flag.")

    flags = payload.get("guardrail_flags")
    if not isinstance(flags, list) or not all(
        isinstance(flag, str) for flag in flags
    ):
        raise AgentResponseError("Agent produced malformed guardrail flags.")

    calls = payload.get("tool_calls")
    if not isinstance(calls, list):
        raise AgentResponseError("Agent produced malformed tool calls.")
    for call in calls:
        if not isinstance(call, dict):
            raise AgentResponseError("Agent produced malformed tool calls.")
        if not isinstance(call.get("name"), str):
            raise AgentResponseError("Agent produced malformed tool calls.")
        if not isinstance(call.get("response"), dict):
            raise AgentResponseError("Agent produced malformed tool calls.")
        if not isinstance(call.get("args", {}), dict):
            raise AgentResponseError("Agent produced malformed tool calls.")
        if not isinstance(call.get("derivable"), bool):
            raise AgentResponseError("Agent produced malformed tool calls.")

    if "a2ui" not in payload or (
        payload["a2ui"] is not None and not isinstance(payload["a2ui"], dict)
    ):
        raise AgentResponseError("Agent produced malformed A2UI data.")

    for nullable_str in ("command", "routed_to", "scope"):
        if nullable_str not in payload:
            raise AgentResponseError(f"Agent produced no {nullable_str} field.")
        value = payload[nullable_str]
        if value is not None and not isinstance(value, str):
            raise AgentResponseError(f"Agent produced malformed {nullable_str}.")

    if "literature" not in payload:
        raise AgentResponseError("Agent produced no literature field.")
    literature = payload["literature"]
    if literature is not None:
        if not isinstance(literature, dict):
            raise AgentResponseError("Agent produced malformed literature.")
        articles = literature.get("articles")
        returned = literature.get("returned")
        if (
            not isinstance(articles, list)
            or not isinstance(returned, int)
            or isinstance(returned, bool)
        ):
            raise AgentResponseError("Agent produced malformed literature.")
        if returned != len(articles):
            raise AgentResponseError("Agent produced inconsistent literature.")
        for article in articles:
            if not isinstance(article, dict) or not isinstance(
                article.get("pmid"), str
            ):
                raise AgentResponseError("Agent produced malformed literature.")
        if "degraded" in literature and not isinstance(literature["degraded"], bool):
            raise AgentResponseError("Agent produced malformed literature.")

    if not isinstance(payload.get("code_revision"), str):
        raise AgentResponseError("Agent produced no code revision.")

    if not isinstance(payload.get("langfuse_trace_id"), str):
        raise AgentResponseError("Agent produced no langfuse trace id.")

    sources = payload.get("sources")
    if not isinstance(sources, list):
        raise AgentResponseError("Agent produced malformed sources.")
    for source in sources:
        if not isinstance(source, dict):
            raise AgentResponseError("Agent produced malformed sources.")
        if not isinstance(source.get("cite"), int) or isinstance(source.get("cite"), bool):
            raise AgentResponseError("Agent produced malformed sources.")
        if any(not isinstance(source.get(k), str) for k in ("section", "text")):
            raise AgentResponseError("Agent produced malformed sources.")
        if "kind" in source and source["kind"] is not None and not isinstance(
            source["kind"], str
        ):
            raise AgentResponseError("Agent produced malformed sources.")
        if source.get("kind") == "Literature":
            if any(not isinstance(source.get(k), str) for k in ("pmid", "url")):
                raise AgentResponseError("Agent produced malformed sources.")
        elif not isinstance(source.get("query"), str):
            raise AgentResponseError("Agent produced malformed sources.")

    citation_map = payload.get("citation_map")
    if not isinstance(citation_map, dict) or any(
        not isinstance(key, str) or not isinstance(pos, int) or isinstance(pos, bool)
        for key, pos in citation_map.items()
    ):
        raise AgentResponseError("Agent produced malformed citation map.")

    follow_ups = payload.get("follow_ups")
    if not isinstance(follow_ups, list) or not all(
        isinstance(item, str) for item in follow_ups
    ):
        raise AgentResponseError("Agent produced malformed follow-ups.")

    references = payload.get("references")
    if not isinstance(references, list) or not all(
        isinstance(item, dict) for item in references
    ):
        raise AgentResponseError("Agent produced malformed references.")

    steps = payload.get("steps")
    if not isinstance(steps, list) or not all(
        isinstance(step, str) for step in steps
    ):
        raise AgentResponseError("Agent produced malformed workflow steps.")

    return payload
