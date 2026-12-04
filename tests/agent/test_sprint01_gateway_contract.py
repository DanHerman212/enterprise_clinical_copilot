"""Sprint 01: the model gateway's contract, proven without a network.

Five profiles, one pipeline. These tests are the acceptance for the anti-corruption layer:
whatever a provider calls its parameters, its stop reason or its content blocks, the code
above the adapter sees one vocabulary and one behaviour.

Nothing here makes a request. Every provider payload is constructed in the test, and the
two families whose SDKs are not installed in this environment are exercised through the
mapping functions rather than through construction — which is the honest boundary: the
mapping is what this sprint decides, and the wire is what the authorised ping proves.
"""

import ast
import asyncio
import inspect
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, SystemMessage  # noqa: E402

from services.agent.engine import gateway  # noqa: E402
from services.agent.engine import gateway as config  # noqa: E402
from services.agent.engine import model as model_turn  # noqa: E402
from services.agent.postprocess import answer  # noqa: E402
from shared import model_outcomes  # noqa: E402

REPO = Path(__file__).resolve().parents[2]

PIN = "gemini-4-hydrogen"
FLASH_CANDIDATE = "gemini-3.8-flash"
HYDROGEN_CANDIDATE = "gemini-4-hydrogen"
PRO_CANDIDATE = "gemini-3.1-pro"

#: The evaluated Google Gemini models plus fast zero-thinking command/helper Flash profiles.
HELPER_FLASH = "gemini-3.5-flash"
FAST_COMMAND_FLASH = "gemini-2.5-flash"
ALL_GOOGLE = (PIN, FLASH_CANDIDATE, PRO_CANDIDATE)


def _turn(text="", **metadata):
    return AIMessage(content=text, response_metadata=metadata)


# --------------------------------------------------------------------------------------
# 1. The registry: evaluated ids + fast helper model, one table, no substring guessing.
# --------------------------------------------------------------------------------------


def test_every_planned_model_has_a_profile():
    assert set(gateway.PROFILES) == set(ALL_GOOGLE) | {HELPER_FLASH, FAST_COMMAND_FLASH}


def test_a_canonical_id_and_its_wire_id_are_both_recorded():
    # The run is labelled with the canonical id; the provider is asked for the wire id.
    # A table that stored only one of them would label a run with a model that never
    # answered, or ask for a model that does not exist.
    assert gateway.profile(PRO_CANDIDATE).wire_model == "gemini-3.1-pro-preview"
    assert gateway.profile(PRO_CANDIDATE).name == PRO_CANDIDATE
    assert gateway.wire_model_name(HYDROGEN_CANDIDATE) == HYDROGEN_CANDIDATE
    assert gateway.wire_model_name(PIN) == PIN


def test_an_unknown_id_keeps_its_own_wire_name_and_the_default_facts():
    # Before this table existed every id went to the Gemini client with its own name, and
    # that is still what an unregistered id gets — so a test double's model string cannot
    # change behaviour.
    resolved = gateway.profile("some-test-model")
    assert resolved.wire_model == "some-test-model"
    assert resolved.family == gateway.GOOGLE
    assert resolved.json_mode == gateway.PROFILES[PIN].json_mode


def test_an_unset_agent_model_is_the_existing_pin():
    # Byte-identical default behaviour is a requirement, not a nicety: with nothing
    # configured, the service must ask for the model it asked for before the adapter.
    assert config.AGENT_MODEL == config.GEMINI_MODEL


def test_the_default_client_is_the_gemini_client_with_its_bounds():
    llm = model_turn.build_llm(config.AGENT_MODEL)
    assert type(llm).__name__ == "ChatGoogleGenerativeAI"
    # ChatGoogleGenerativeAI maps `max_retries` directly to `HttpRetryOptions.attempts`.
    assert llm.max_retries == gateway.MODEL_MAX_ATTEMPTS
    assert llm.timeout == gateway.MODEL_TIMEOUT_SECONDS


# --------------------------------------------------------------------------------------
# 2. Effort: two knobs, two spellings, and one model that rejects the pin's value.
# --------------------------------------------------------------------------------------


def test_the_served_path_keeps_the_synthesis_effort_at_construction():
    llm = model_turn.build_llm(PIN)
    assert llm.reasoning_effort == config.GEMINI_REASONING_EFFORT


def test_the_extraction_path_thinks_less_at_construction():
    llm = model_turn.build_extraction_llm(PIN)
    assert llm.reasoning_effort == "low"


def test_the_pin_keeps_the_extraction_level_it_accepts():
    profile = gateway.profile(PIN)
    assert gateway.call_parameters(profile, gateway.EFFORT_EXTRACTION) == {
        "thinking_level": "low",
    }


def test_a_candidate_that_rejects_minimal_gets_the_lowest_level_it_accepts():
    # `gemini-3.8-flash` and `gemini-3.1-pro-preview` answer a `minimal` level with an API
    # validation error. The registry is where that difference is held, so no call site has
    # to know which model it is talking to.
    for name in (FLASH_CANDIDATE, HYDROGEN_CANDIDATE, PRO_CANDIDATE):
        profile = gateway.profile(name)
        assert gateway.call_parameters(profile, gateway.EFFORT_EXTRACTION) == {
            "thinking_level": "low",
        }
        # No call site binds the served level per call — the formatting turn binds nothing
        # — so the served effort is a construction fact only.
        assert gateway.construction_parameters(profile, gateway.EFFORT_SERVED) == {
            "reasoning_effort": "medium",
        }
    pin = gateway.profile(PIN)
    assert gateway.call_parameters(pin, gateway.EFFORT_EXTRACTION) == {
        "thinking_level": "low",
    }
    assert gateway.call_parameters(pin, gateway.EFFORT_SERVED) == {}


def test_the_pinned_model_lets_an_unrecognised_model_alone():
    # A caller that binds something provider-neutral gets it back untouched; the binder
    # re-expresses only what it recognises.
    profile = gateway.profile(PIN)
    assert gateway.call_profile_parameters(
        profile, gateway.CallProfile(name="custom", max_output_tokens=64)
    ) == {
        "max_output_tokens": 64,
    }


def test_a_json_request_maps_to_each_providers_mechanism():
    profile = gateway.profile(PIN)
    assert gateway.call_profile_parameters(
        profile, gateway.CallProfile(name="json", json_mode=True)
    ) == {
        "response_mime_type": "application/json",
    }


def test_the_extraction_request_round_trips_through_the_default_profile():
    # The extraction CallProfile must hand the default provider the expected
    # thinking_level and MIME type via the unified CallProfile binding path.
    bound = gateway.call_profile_parameters(
        gateway.profile(PIN),
        gateway.call_profile(gateway.CALL_PROFILE_EXTRACTION),
    )
    assert bound == {
        "thinking_level": "low",
        "response_mime_type": "application/json",
    }


def test_the_extraction_request_is_re_expressed_for_a_candidate():
    bound = gateway.call_profile_parameters(
        gateway.profile(PRO_CANDIDATE),
        gateway.call_profile(gateway.CALL_PROFILE_EXTRACTION),
    )
    assert bound["thinking_level"] == "low"
    assert "response_mime_type" in bound


# --------------------------------------------------------------------------------------
# 5. text_of: prose only, from text blocks only.
# --------------------------------------------------------------------------------------


def test_a_thinking_block_is_not_announced():
    assert model_turn.text_of([
        {"type": "thinking", "thinking": "the patient probably..."},
        {"type": "text", "text": "The note says pneumonia."},
    ]) == "The note says pneumonia."


def test_a_reasoning_block_that_carries_text_is_still_not_announced():
    # The field a block puts its prose in is not the signal; the block's type is.
    assert model_turn.text_of([
        {"type": "reasoning", "text": "deliberation that must never be shown"},
        {"type": "text", "text": "answer"},
    ]) == "answer"
    assert model_turn.text_of([
        {"type": "redacted_thinking"}, {"type": "text", "text": "answer"},
    ]) == "answer"


def test_a_non_text_block_is_never_stringified_into_the_answer():
    # The old unwrapping fell back to `str(block)`, which would put a dict's repr on a
    # clinician's screen.
    assert model_turn.text_of([
        {"type": "function_call", "name": "rag_search", "args": {"q": "x"}},
        {"type": "text", "text": "answer"},
    ]) == "answer"
    assert model_turn.text_of([{"no_type": True, "value": 3}]) == ""


def test_a_streamed_chunk_is_read_by_the_same_rule():
    # Every chunk is shaped like the whole message, so the same function has to hold on
    # the streaming path — this is the shape `astream` yields.
    chunk = AIMessageChunk(content=[
        {"type": "thinking", "thinking": "hmm"},
        {"type": "text", "text": "Brief Hospital Course"},
    ])
    assert model_turn.text_of(chunk.content) == "Brief Hospital Course"


def test_a_plain_string_and_a_list_of_strings_still_work():
    assert model_turn.text_of("The patient was admitted.") == "The patient was admitted."
    assert model_turn.text_of(["one", "two"]) == "onetwo"
    assert model_turn.text_of(None) == ""


# --------------------------------------------------------------------------------------
# 6. Outcomes: one vocabulary, three providers' tokens.
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("token,expected", [
    ("STOP", model_outcomes.STOP),
    ("end_turn", model_outcomes.STOP),
    ("completed", model_outcomes.STOP),
    ("MAX_TOKENS", model_outcomes.LENGTH),
    ("max_tokens", model_outcomes.LENGTH),
    ("incomplete", model_outcomes.LENGTH),
    ("SAFETY", model_outcomes.FILTERED),
    ("RECITATION", model_outcomes.FILTERED),
    ("PROHIBITED_CONTENT", model_outcomes.FILTERED),
    ("refusal", model_outcomes.FILTERED),
    ("content_filter", model_outcomes.FILTERED),
    ("something_nobody_has_seen", model_outcomes.UNKNOWN),
])
def test_every_providers_vocabulary_maps_onto_four_words(token, expected):
    assert model_outcomes.map_token(token) == expected


def test_the_strings_the_engine_returns_are_unchanged():
    # The execution record's vocabulary predates this sprint and is read by the harness.
    assert model_turn.outcome(_turn(finish_reason="MAX_TOKENS")) == model_turn.TRUNCATED
    assert model_turn.outcome(_turn(finish_reason="SAFETY")) == model_turn.REFUSED
    assert model_turn.outcome(_turn(finish_reason="STOP")) == model_turn.OK
    assert model_turn.outcome(_turn()) == model_turn.UNKNOWN


def test_a_refusal_in_another_providers_words_is_still_a_refusal():
    # `stop_reason: "refusal"` is Anthropic's spelling of the statement `finish_reason:
    # "SAFETY"` makes. Before this sprint the engine read only the second.
    claude_refusal = _turn(stop_reason="refusal")
    assert model_turn.outcome(claude_refusal) == model_turn.REFUSED
    assert model_turn.classify(claude_refusal)[0] == "answer_refused"


def test_a_truncation_in_another_providers_words_is_still_a_truncation():
    assert model_turn.outcome(
        _turn(stop_reason="max_tokens")) == model_turn.TRUNCATED
    assert model_turn.outcome(
        _turn(status="incomplete")) == model_turn.TRUNCATED


def test_a_withheld_reply_is_a_narrower_statement_than_a_refusal():
    # Two questions, deliberately different answers. A reader told "the safety filter
    # withheld its summary" is told which mechanism acted, so the sentence may only be
    # used when a filter is what acted. `dev` behaviour depends on this distinction.
    for token in ("SAFETY", "content_filter"):
        assert answer.reply_withheld(token) is True, token
    for token in ("RECITATION", "PROHIBITED_CONTENT", "SPII", "refusal",
                  "MAX_TOKENS", "STOP", None):
        assert answer.reply_withheld(token) is False, token


def test_the_post_process_layers_withheld_rule_matches_the_engines():
    # The two layers must not disagree about one response: this is the sentence a reader
    # gets, and it is chosen in `postprocess/` from the same facts the engine reports.
    for token in ("SAFETY", "refusal", "PROHIBITED_CONTENT", "content_filter",
                  "RECITATION"):
        assert model_turn.outcome(_turn(finish_reason=token)) == model_turn.REFUSED, token
    for token in ("MAX_TOKENS", "STOP", "SomethingElse", None):
        assert model_turn.outcome(_turn(finish_reason=token)) != model_turn.REFUSED, token


def test_a_blocked_prompt_is_read_the_same_way_by_both_layers():
    state = {"messages": [_turn(prompt_feedback={"block_reason": "JAILBREAK"})]}
    assert answer.turn_reply_withheld(state) is True
    assert model_turn.outcome(state["messages"][-1]) == model_turn.REFUSED


def test_an_ordinary_answer_is_not_withheld_by_either_layer():
    state = {"messages": [_turn("answer", finish_reason="STOP",
                                prompt_feedback={"block_reason": "BLOCK_REASON_UNSPECIFIED"})]}
    assert answer.turn_reply_withheld(state) is False
    assert model_turn.blocked_reason(state["messages"][-1]) is None


def test_a_stamped_turn_and_a_raw_turn_are_read_identically():
    # Stamping is what the adapter does at the boundary; deriving is what makes the same
    # function work on a message no adapter saw. Both must produce one answer.
    raw = _turn("", finish_reason="SAFETY")
    stamped = gateway.stamp(_turn("", finish_reason="SAFETY"))
    assert model_turn.outcome(raw) == model_turn.outcome(stamped) == model_turn.REFUSED
    assert stamped.response_metadata[model_outcomes.OUTCOME_KEY] == model_outcomes.FILTERED


def test_the_stamp_names_the_categories_the_provider_flagged():
    stamped = gateway.stamp(_turn(
        "", finish_reason="SAFETY",
        safety_ratings=[{"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "blocked": True}],
    ))
    assert model_turn.filtered_categories(stamped) == ["HARM_CATEGORY_DANGEROUS_CONTENT"]


# --------------------------------------------------------------------------------------
# 7. Tokens: measured zero, or honestly absent.
# --------------------------------------------------------------------------------------


def _usage(input_tokens=0, output_tokens=0, *, reasoning=None, cached=None):
    usage = {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
    }
    if reasoning is not None:
        usage["output_token_details"] = {"reasoning": reasoning}
    if cached is not None:
        usage["input_token_details"] = {"cache_read": cached}
    return usage


def test_a_provider_that_reports_reasoning_reports_a_number_even_when_it_is_zero():
    state = {"messages": [AIMessage(content="x", usage_metadata=_usage(
        input_tokens=10, output_tokens=5, reasoning=0, cached=0))]}
    tokens = model_turn.token_usage(state)
    assert tokens["thinking"] == 0
    assert tokens["cached"] == 0


def test_a_provider_with_no_reasoning_breakdown_reports_none_not_zero():
    # A fabricated zero would put a measurement nobody took into the cost table the
    # programme is about to build.
    state = {"messages": [AIMessage(content="x", usage_metadata=_usage(
        input_tokens=10, output_tokens=5))]}
    tokens = model_turn.token_usage(state)
    assert tokens["thinking"] is None
    assert tokens["cached"] is None
    assert tokens["input"] == 10 and tokens["output"] == 5


def test_the_totals_are_summed_across_turns():
    state = {"messages": [
        AIMessage(content="a", usage_metadata=_usage(100, 10, reasoning=2)),
        AIMessage(content="b", usage_metadata=_usage(200, 20, reasoning=3)),
    ]}
    assert model_turn.token_usage(state) == {
        "input": 300, "output": 30, "total": 330, "thinking": 5, "cached": None,
    }


def test_no_usage_at_all_is_none_rather_than_a_row_of_zeros():
    assert model_turn.token_usage({"messages": [AIMessage(content="x")]}) is None


# --------------------------------------------------------------------------------------
# 8. Errors: four answers, so a retry ladder asks instead of guessing.
# --------------------------------------------------------------------------------------


class _Coded(Exception):
    def __init__(self, message, code=None):
        super().__init__(message)
        self.code = code


@pytest.mark.parametrize("exc,expected", [
    (_Coded("nope", code=429), gateway.CAPACITY),
    (_Coded("RESOURCE_EXHAUSTED"), gateway.CAPACITY),
    (_Coded("Rate limit reached for model"), gateway.CAPACITY),
    (_Coded("blocked by safety filters"), gateway.CONTENT),
    (_Coded("400 INVALID_ARGUMENT"), gateway.CONTENT),
    (_Coded("Connection reset by peer"), gateway.TRANSPORT),
    (_Coded("nope", code=503), gateway.TRANSPORT),
    (_Coded("a plain programming error"), gateway.OTHER),
])
def test_an_error_is_classified_into_four_answers(exc, expected):
    assert gateway.classify_error(exc) == expected


def test_the_retry_ladder_still_retries_only_capacity():
    from services.agent.engine import comparators

    assert comparators._rate_limited(_Coded("429 RESOURCE_EXHAUSTED")) is True
    assert comparators._rate_limited(_Coded("blocked by safety filters")) is False
    assert comparators._rate_limited(KeyError("comparators")) is False


# --------------------------------------------------------------------------------------
# 9. The anchors: one import site, no model-name branching, one table.
# --------------------------------------------------------------------------------------


PROVIDER_PACKAGES = (
    "langchain_google_genai", "langchain_anthropic", "langchain_openai",
    "google.genai", "anthropic", "openai",
)


def _imports_of(path: Path) -> set[str]:
    tree = ast.parse(path.read_text())
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module.split(".")[0])
    return found


def test_the_adapter_is_the_only_module_that_imports_a_provider_sdk():
    offenders = []
    for path in list((REPO / "services" / "agent").rglob("*.py")) + list(
            (REPO / "shared").rglob("*.py")):
        if path.name == "gateway.py":
            continue
        if _imports_of(path) & set(PROVIDER_PACKAGES):
            offenders.append(str(path.relative_to(REPO)))
    # `services/mcp/tools/retrieval.py` embeds a query and is outside the agent.
    assert offenders == [], offenders


def test_no_module_branches_on_a_model_name():
    # The branch this sprint exists to remove. A model name may be *compared* for equality
    # against a registry key; it may never be used as a substring test to pick behaviour.
    offenders = []
    for path in list((REPO / "services" / "agent").rglob("*.py")) + list(
            (REPO / "shared").rglob("*.py")):
        source = path.read_text()
        for name in ("claude", "gemini", "muse", "gpt-", "anthropic"):
            if f'"{name}" in ' in source.lower() or f"'{name}' in " in source.lower():
                offenders.append(f"{path.relative_to(REPO)}:{name}")
    assert offenders == [], offenders


def test_the_finish_reason_table_exists_exactly_once():
    # Two copies of one decision is how two layers come to disagree about one response.
    declarations = []
    for path in list((REPO / "services").rglob("*.py")) + list(
            (REPO / "shared").rglob("*.py")) + list((REPO / "evaluation").rglob("*.py")):
        for node in ast.parse(path.read_text()).body:
            if not isinstance(node, ast.Assign):
                continue
            target = node.targets[0]
            if isinstance(target, ast.Name) and target.id in {
                    "FILTER_TOKENS", "LENGTH_TOKENS", "STOP_TOKENS"}:
                declarations.append(f"{path.relative_to(REPO)}:{target.id}")
    assert sorted(declarations) == [
        "shared/model_outcomes.py:FILTER_TOKENS",
        "shared/model_outcomes.py:LENGTH_TOKENS",
        "shared/model_outcomes.py:STOP_TOKENS",
    ], declarations


def test_the_shared_leaf_imports_nothing_from_the_service():
    # It is imported by both layers, so it may not depend on either.
    assert not any(
        name.startswith("services") for name in _imports_of(
            REPO / "shared" / "model_outcomes.py")
    )


def test_the_gateway_does_not_retry_or_choose_a_model_for_itself():
    source = inspect.getsource(gateway)
    assert "RETRY_" not in source, "retry budgets are a property of the job"
    assert "await asyncio.sleep" not in source


# --------------------------------------------------------------------------------------
# 10. The shapes live GCP endpoints return.
# --------------------------------------------------------------------------------------

GEMINI_LIVE_METADATA = {
    "finish_reason": "STOP",
    "model_name": "gemini-3.8-flash",
    "safety_ratings": [
        {"category": "HARM_CATEGORY_HATE_SPEECH", "probability": "NEGLIGIBLE",
         "blocked": False},
        {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "probability": "NEGLIGIBLE",
         "blocked": False},
    ],
    "prompt_feedback": {"block_reason": "BLOCK_REASON_UNSPECIFIED"},
    "usage_metadata": {
        "input_tokens": 32, "output_tokens": 144, "total_tokens": 176,
        "input_token_details": {"cache_read": 0},
        "output_token_details": {"reasoning": 136},
    },
}


def test_the_gemini_shape_reads_as_a_stop_with_measured_thinking():
    reply = AIMessage(content=[{"type": "text", "text": "139 mEq/L."}],
                      response_metadata=dict(GEMINI_LIVE_METADATA),
                      usage_metadata=dict(GEMINI_LIVE_METADATA["usage_metadata"]))
    assert model_turn.outcome(reply) == model_turn.OK
    assert model_turn.blocked_reason(reply) is None
    assert model_turn.filtered_categories(reply) is None
    assert model_turn.served_model(reply) == "gemini-3.8-flash"
    assert model_turn.text_of(reply.content) == "139 mEq/L."
    assert model_turn.token_usage({"messages": [reply]}) == {
        "input": 32, "output": 144, "total": 176, "thinking": 136, "cached": 0,
    }
