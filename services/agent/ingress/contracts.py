"""Validated request contract for the private agent HTTP service."""
from __future__ import annotations

import re
from typing import Any, TypedDict, cast

from services.agent.routing import routing
from services.agent.routing.routing import UnknownChip, compose_question, own_words
from shared.errors import AgentResponseError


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
    query: str


from services.mcp.contracts import LiteratureArticle, LiteratureResult  # noqa: F401

RE_DERIVABLE_TOOLS = routing.PASSAGE_TOOLS
RESULT_KEPT_TOOLS = routing.RESULT_KEPT_TOOLS


class AgentSuccess(TypedDict):
    question: str
    answer: str
    guardrail_flags: list[str]
    tool_calls: list[AgentToolCall]
    a2ui: dict[str, Any] | None
    sources: list[ResolvedSource]
    literature: LiteratureResult | None
    model: str
    code_revision: str
    mcp_transport: str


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


def _parse_turns(value: Any, max_question_chars: int) -> list[dict[str, Any]]:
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

    turns: list[dict[str, Any]] = []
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


def _parse_hadm_id(value: Any) -> int | None:
    if value is None:
        return None
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise AgentRequestError(
            "invalid_request", "'hadm_id' must be a positive integer", 400
        )
    return value


def _parse_optional_str(body: dict[str, Any], field: str) -> str | None:
    value = body.get(field)
    if value is not None and not isinstance(value, str):
        raise AgentRequestError("invalid_request", f"'{field}' must be a string", 400)
    return value


def _parse_intent(value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or value not in REQUEST_INTENTS:
        raise AgentRequestError(
            "invalid_request",
            f"'intent' must be one of {sorted(REQUEST_INTENTS)}",
            400,
        )
    return value


def _parse_bool_flag(body: dict[str, Any], field: str) -> bool:
    value = body.get(field, False)
    if not isinstance(value, bool):
        raise AgentRequestError("invalid_request", f"'{field}' must be a boolean", 400)
    return value


def _parse_run_tag(value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9._-]{1,64}", value):
        raise AgentRequestError(
            "invalid_request",
            "'run_tag' must be 1-64 characters of letters, digits, dot, dash or "
            "underscore",
            400,
        )
    return value


def _parse_command_topic(chip: str | None, question: str | None) -> str | None:
    if chip is None or not routing.is_command(chip):
        return None
    command = routing.command_for(chip)
    typed = question.strip() if isinstance(question, str) else ""
    if command.topic_arg is not None:
        if not typed:
            raise AgentRequestError(
                "topic_required", routing.MissingTopic(command).message, 400
            )
        return typed
    if typed:
        raise AgentRequestError(
            "ambiguous_intent",
            "A command and a question arrived together. Send the command on its own, "
            "or ask your question without the command.",
            400,
        )
    return None


def _compose_request_text(
    chip: str | None,
    question: str | None,
    hadm_id: int | None,
    topic: str | None,
    *,
    max_question_chars: int,
) -> tuple[str, str]:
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
    return composed, asked_in_own_words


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

    hadm_id = _parse_hadm_id(body.get("hadm_id"))
    chip = _parse_optional_str(body, "chip")
    question = _parse_optional_str(body, "question")
    intent = _parse_intent(body.get("intent"))

    if chip is None and isinstance(question, str):
        typed_command = _leading_command(question)
        if typed_command is not None:
            chip, question = typed_command

    stream_prose = _parse_bool_flag(body, "stream_prose")
    run_tag = _parse_run_tag(body.get("run_tag"))
    follow_ups = _parse_bool_flag(body, "follow_ups")
    topic = _parse_command_topic(chip, question)
    turns = _parse_turns(body.get("turns"), max_question_chars)
    composed, asked_in_own_words = _compose_request_text(
        chip, question, hadm_id, topic, max_question_chars=max_question_chars
    )

    parsed: dict[str, Any] = {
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
    return cast(AgentRequest, parsed)


def _draws_the_answer(payload: dict) -> bool:
    """Whether the payload carries a surface capable of drawing the answer alone."""
    surface = payload.get("a2ui")
    return isinstance(surface, dict) and bool(surface.get("messages"))


def _validate_required_text(payload: dict[str, Any]) -> None:
    required_strings = ("question", "answer", "model", "mcp_transport")
    if any(not isinstance(payload.get(field), str) for field in required_strings):
        raise AgentResponseError("Agent produced an invalid response field.")
    if not payload["answer"].strip() and not _draws_the_answer(payload):
        raise AgentResponseError("Agent produced an empty answer.")


def _validate_str_list(
    value: Any, error_message: str, *, allow_none: bool = False
) -> None:
    if allow_none and value is None:
        return
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise AgentResponseError(error_message)


def _is_valid_tool_call(call: Any) -> bool:
    return (
        isinstance(call, dict)
        and isinstance(call.get("name"), str)
        and isinstance(call.get("response"), dict)
        and isinstance(call.get("args", {}), dict)
        and isinstance(call.get("derivable"), bool)
    )


def _validate_tool_calls(calls: Any) -> None:
    if not isinstance(calls, list):
        raise AgentResponseError("Agent produced malformed tool calls.")
    for call in calls:
        if not _is_valid_tool_call(call):
            raise AgentResponseError("Agent produced malformed tool calls.")


def _validate_literature(literature: Any) -> None:
    if literature is None:
        return
    if not isinstance(literature, dict):
        raise AgentResponseError("Agent produced malformed literature.")
    articles = literature.get("articles")
    if not isinstance(articles, list) or not isinstance(
        literature.get("returned"), int
    ):
        raise AgentResponseError("Agent produced malformed literature.")
    if literature["returned"] != len(articles):
        raise AgentResponseError("Agent produced inconsistent literature.")
    for article in articles:
        if not isinstance(article, dict) or not isinstance(article.get("pmid"), str):
            raise AgentResponseError("Agent produced malformed literature.")
    if "degraded" in literature and not isinstance(literature["degraded"], bool):
        raise AgentResponseError("Agent produced malformed literature.")


def _validate_trace_and_surface(payload: dict[str, Any]) -> None:
    if not isinstance(payload.get("code_revision"), str):
        raise AgentResponseError("Agent produced no code revision.")
    if not isinstance(payload.get("langfuse_trace_id"), str):
        raise AgentResponseError("Agent produced no langfuse trace id.")
    if payload.get("a2ui") is not None and not isinstance(payload["a2ui"], dict):
        raise AgentResponseError("Agent produced malformed A2UI data.")


def _is_valid_source(source: Any) -> bool:
    if not isinstance(source, dict):
        return False
    cite = source.get("cite")
    if not isinstance(cite, int) or isinstance(cite, bool):
        return False
    if any(not isinstance(source.get(k), str) for k in ("section", "text")):
        return False
    if source.get("kind") == "Literature":
        return all(isinstance(source.get(k), str) for k in ("pmid", "url"))
    return isinstance(source.get("query"), str)


def _validate_sources(sources: Any) -> None:
    if not isinstance(sources, list):
        raise AgentResponseError("Agent produced malformed sources.")
    for source in sources:
        if not _is_valid_source(source):
            raise AgentResponseError("Agent produced malformed sources.")


def validate_agent_success(payload: Any) -> AgentSuccess:
    """Validate the complete payload emitted by the agent HTTP service."""
    if not isinstance(payload, dict):
        raise AgentResponseError("Agent produced a malformed response.")

    _validate_required_text(payload)
    _validate_str_list(
        payload.get("guardrail_flags"), "Agent produced malformed guardrail flags."
    )
    _validate_tool_calls(payload.get("tool_calls"))
    _validate_literature(payload.get("literature"))
    _validate_trace_and_surface(payload)
    _validate_sources(payload.get("sources"))
    _validate_str_list(
        payload.get("steps"),
        "Agent produced malformed workflow steps.",
        allow_none=True,
    )

    return cast(AgentSuccess, payload)


SERVED_HADM_IDS: frozenset[int] = frozenset({
    90000001, 90000002, 90000003, 90000004, 90000005, 90000009, 90000010, 90000011,
    90000012, 90000013, 90000014, 90000015, 90000016, 90000017, 90000018, 90000019,
    90000020, 90000022, 90000023, 90000024, 90000025, 90000026, 90000027, 90000028,
    90000029, 90000030, 90000031, 90000033, 90000034, 90000035, 90000036, 90000037,
    90000040, 90000041, 90000043, 90000044, 90000045, 90000046, 90000047, 90000048,
    90000049, 90000050, 90000051, 90000052, 90000053, 90000054, 90000055, 90000056,
    90000057, 90000058, 90000059, 90000060, 90000063, 90000064, 90000065, 90000067,
    90000068, 90000069, 90000070, 90000071, 90000073, 90000074, 90000076, 90000077,
    90000078, 90000079, 90000081, 90000082, 90000084, 90000086, 90000087, 90000088,
    90000090, 90000091, 90000092, 90000094, 90000095, 90000097, 90000099, 90000100,
    90000101, 90000102, 90000103, 90000104, 90000105, 90000106, 90000108,
})


def is_served(hadm_id: object) -> bool:
    """Whether this admission may be answered for."""
    return isinstance(hadm_id, int) and not isinstance(hadm_id, bool) \
        and hadm_id in SERVED_HADM_IDS
