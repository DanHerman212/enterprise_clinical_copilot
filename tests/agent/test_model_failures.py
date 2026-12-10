"""Gap 8: a failing model, rather than a failing description of one.

Section 3.4 of the layer 4 document describes what happens when a model call goes wrong,
and until this file nothing constructed one. The tests that did exist patch `ask` — the
route's seam — which is the right level for testing the route and the wrong level for
testing the chain: with `ask` replaced, the tool loop, `final_message`, `final_text` and
the classification never run, so the graph's own handling of a bad turn was the part
nothing exercised.

So these inject at the model. `_build_llm` is replaced with a model that fails in one
named way and the request arrives through `/ask` as a caller would send it, which means
everything between the route and the client runs for real.

Two things are deliberately not tested here. `max_retries` belongs to the SDK: the fake
stands in for the client *after* the attempts have been spent, so what is asserted is the
route's handling of a failure that got out, not the retry policy — that stays the open
half of gap 2. And the injected failures are the ones that fail *silently* or *late*: an
exception is easy, a model that returns HTTP 200 with nothing in it is not.
"""

import asyncio
import json
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
from langchain_core.messages import AIMessage
from langchain_google_genai.chat_models import GoogleRateLimitError
from starlette.testclient import TestClient

from services.agent.engine import model as model_gateway
from services.agent.ingress import http as srv

RECORD_LOGGER = "services.agent.telemetry.observability"


class _EmptyToolbox:
    """No tools, because the failure under test is the model's.

    `_tools` reads this mapping, so an empty one satisfies the real contract rather than
    skipping it — and that matters: a toolbox that raised would produce the same 502 from
    outside, and the tests below would pass while testing something else entirely.
    """

    _tools: dict = {}


@asynccontextmanager
async def _fake_toolbox():
    yield _EmptyToolbox()


class _FailingModel:
    """A model that fails in one chosen way.

    Duck-typed on purpose: `build_graph` calls `bind_tools` once and the agent node calls
    `ainvoke` once per turn, and those two are the whole contract needed to put a bad turn
    in front of the chain. If the graph grows a third call this raises `AttributeError`,
    which is the failure a test should have.
    """

    def __init__(self, mode: str, delay: float = 0.0):
        self.mode = mode
        self.delay = delay
        self.calls = 0

    def bind_tools(self, tools, **kwargs):
        # `**kwargs` because the real binding takes them: `graph.py` binds a second variant
        # with `tool_choice="any"` for the retrieval demand. A double narrower than the
        # interface fails inside `build_graph`, before the model is ever reached — which
        # reports as "the model was never reached", saying nothing about the failure the
        # test is actually about.
        return self

    async def ainvoke(self, messages, **kwargs):
        self.calls += 1
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.mode == "stalls":
            # A slow model, not a broken one: it answers, eventually. The point of the
            # test is that the deadline fires first, and that is only a meaningful claim
            # if this turn would have been served had it been given the time.
            return AIMessage(content="An answer that arrived too late to be useful.")
        if self.mode == "raises":
            # The 429 gap 8 named, with the kind of detail the SDK puts in it: a quota
            # line naming a project and a region.
            raise GoogleRateLimitError(
                "Error calling model (RESOURCE_EXHAUSTED): 429 quota exceeded for "
                "project trim-icon-498815-a0 in us"
            )
        if self.mode == "empty":
            # What MAX_TOKENS looks like from here: HTTP 200, no text, no exception.
            return AIMessage(
                content="", response_metadata={"finish_reason": "MAX_TOKENS"}
            )
        if self.mode == "safety":
            return AIMessage(
                content="",
                response_metadata={
                    "finish_reason": "SAFETY",
                    "safety_ratings": [
                        {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "blocked": True},
                    ],
                },
            )
        raise AssertionError(f"unknown failure mode {self.mode!r}")


def _client():
    return TestClient(srv.app, raise_server_exceptions=False)


def _with(model, **patches):
    """Patch the model and the toolbox, and whatever else a test needs."""
    stack = [patch.object(model_gateway, "build_llm", lambda name, **_kw: model),
             patch.object(srv, "toolbox", _fake_toolbox)]
    stack += [patch.object(srv, name, value) for name, value in patches.items()]
    return stack


def _post(model, question="Was this patient readmitted?", **patches):
    from contextlib import ExitStack

    with ExitStack() as stack:
        for patcher in _with(model, **patches):
            stack.enter_context(patcher)
        return _client().post("/ask", json={"question": question})


def _record(caplog):
    return json.loads(caplog.records[-1].message)


# --- the model raises --------------------------------------------------------

def test_a_rate_limited_call_is_not_served_as_an_answer(caplog):
    """A 429 that survived the SDK's retries must fail, not produce something plausible.

    The detail in the exception names a project, a region and a quota — the caller gets a
    stable code and a correlation id that pairs with the log line, and nothing else
    (ECC-06).
    """
    model = _FailingModel("raises")
    with caplog.at_level("INFO", logger=RECORD_LOGGER):
        response = _post(model)

    assert model.calls == 1, "the model was never reached, so nothing here was tested"
    assert response.status_code == 502
    body = response.json()
    assert body["error"] == "agent_failed"
    assert body["correlation_id"]
    assert "RESOURCE_EXHAUSTED" not in response.text
    assert "trim-icon-498815-a0" not in response.text
    record = _record(caplog)
    assert record["outcome"] == "error"
    assert record["error"] == "agent_failed"


# --- the model stalls -------------------------------------------------------

def test_a_stalled_call_is_cut_off_by_the_deadline(caplog):
    """The 504, which nothing tested before this file.

    The deadline is a spend control: a call that never returns must not keep billing until
    the caller gives up, and the caller must be told which limit was hit rather than
    getting a connection that simply stops.
    """
    model = _FailingModel("stalls", delay=10)
    started = time.monotonic()
    with caplog.at_level("INFO", logger=RECORD_LOGGER):
        response = _post(model, ASK_TIMEOUT_SECONDS=1.0)
    elapsed = time.monotonic() - started

    assert response.status_code == 504
    body = response.json()
    assert body["error"] == "timeout"
    assert "1s" in body["message"], "the caller is not told which limit it hit"
    assert elapsed < 5, f"the deadline did not fire; the request took {elapsed:.1f}s"
    record = _record(caplog)
    assert record["outcome"] == "timeout"
    assert record["error"] == "timeout"


# --- the model returns nothing ----------------------------------------------

def test_an_empty_turn_is_reported_as_truncated_rather_than_served(caplog):
    """MAX_TOKENS is a 200 with no text and no exception, so nothing raises on its own.

    This is the chain's half of the failure: `final_text` must not fall back to an earlier
    message, and the response's own reason has to reach both the caller and the record.
    """
    model = _FailingModel("empty")
    with caplog.at_level("INFO", logger=RECORD_LOGGER):
        response = _post(model, question="A long question")

    assert model.calls == 1, "the model was never reached, so nothing here was tested"
    assert response.status_code == 502
    assert response.json()["error"] == "answer_truncated"
    record = _record(caplog)
    assert record["finish_reason"] == "MAX_TOKENS"
    assert record["outcome"] == "error"


def test_a_safety_finish_is_reported_as_a_refusal_with_its_category(caplog):
    """A refusal is not a transient failure, and the words have to agree with that.

    At temperature 0 the same question reaches the same decision, so a caller told to
    retry would be told to do something that cannot work. Which category refused it is
    recorded, which is what makes refusals countable rather than only experienced.
    """
    model = _FailingModel("safety")
    with caplog.at_level("INFO", logger=RECORD_LOGGER):
        response = _post(model)

    assert model.calls == 1, "the model was never reached, so nothing here was tested"
    assert response.status_code == 502
    body = response.json()
    assert body["error"] == "answer_refused"
    assert "retry" not in body["message"].lower()
    record = _record(caplog)
    assert record["finish_reason"] == "SAFETY"
    assert record["filtered"] == ["HARM_CATEGORY_DANGEROUS_CONTENT"]


# --- the tool transport retries what a retry can fix --------------------------
#
# One attempt used to be the whole policy: a stream reset between hops, or a read that
# timed out at the transport while the tool was still working, reached the model as
# `tool_call_failed` and the turn answered around a hole. What is bounded here is the
# ladder — three attempts, doubling, no sleep in the tests.


class _ScriptedSession:
    """A session whose `call_tool` fails a scripted number of times and then answers."""

    def __init__(self, failures, *, exc=None, result=None):
        self.failures = failures
        self.exc = exc or TimeoutError("read timed out")
        self.result = result if result is not None else _ok_result()
        self.calls = 0

    async def call_tool(self, name, arguments, **_kwargs):
        self.calls += 1
        if self.calls <= self.failures:
            raise self.exc
        return self.result


class _Result:
    def __init__(self, payload):
        self.structured_content = payload
        self.content = []
        self.is_error = False


def _ok_result(payload=None):
    return _Result(payload or {"hadm_id": 90000015, "query": "q", "returned": 0,
                               "passages": []})


def _toolbox(session):
    from services.agent.engine.mcp_client import MCPToolbox

    box = MCPToolbox(session=session, base_delay_seconds=0.0)
    box._tools = {"rag_search": _Schema()}
    return box


class _Schema:
    description = "Retrieve passages from the discharge note."
    input_schema = {"type": "object", "properties": {"query": {}}}


def test_a_transient_failure_is_retried_until_it_answers():
    session = _ScriptedSession(failures=2)

    result = asyncio.run(_toolbox(session).call("rag_search", {"query": "q"}))

    assert session.calls == 3
    assert "error" not in result, result


def test_a_connection_error_is_transient_too():
    """`ConnectionError` and `TimeoutError` are both `OSError`; so is a reset socket."""
    session = _ScriptedSession(failures=1, exc=ConnectionResetError("peer reset"))

    result = asyncio.run(_toolbox(session).call("rag_search", {"query": "q"}))

    assert session.calls == 2
    assert "error" not in result


def test_a_transport_stream_error_is_retried():
    """The `mcp` transport reports a broken stream as a `RuntimeError` subclass.

    Retried because nothing was decided: the call never reached the tool.
    """
    session = _ScriptedSession(failures=1, exc=RuntimeError("transport reset"))

    result = asyncio.run(_toolbox(session).call("rag_search", {"query": "q"}))

    assert session.calls == 2
    assert "error" not in result


def test_the_attempts_are_bounded_and_the_failure_is_reported():
    """Three attempts, then the model is told. It must not invent a number."""
    session = _ScriptedSession(failures=99)

    result = asyncio.run(_toolbox(session).call("rag_search", {"query": "q"}))

    assert session.calls == 3
    assert result["error"] == "tool_call_failed"
    assert "failed" in result["message"]


def test_an_application_error_is_not_retried():
    """A tool that said `unknown_patient` answered the question. Asking again is waste.

    The distinction the ladder turns on: a transport that failed versus a tool that
    replied. Only the first is worth another attempt, and only the first raises.
    """
    session = _ScriptedSession(
        failures=0, result=_Result({"error": "unknown_patient", "message": "no row"}))

    result = asyncio.run(_toolbox(session).call("rag_search", {"query": "q"}))

    assert session.calls == 1
    assert result["error"] == "unknown_patient"


def test_a_cancelled_turn_is_not_retried():
    """`CancelledError` is the caller's decision, not a transient fault.

    Retrying it would outlive the request that asked for the call, so it is re-raised
    rather than counted against the attempts.
    """
    session = _ScriptedSession(failures=1, exc=asyncio.CancelledError())

    with pytest.raises(asyncio.CancelledError):
        asyncio.run(_toolbox(session).call("rag_search", {"query": "q"}))

    assert session.calls == 1


def test_agent_node_recovers_from_malformed_function_call(monkeypatch):
    """If Gemini rejects its own tool call with MALFORMED_FUNCTION_CALL, retry once and fall back."""
    from langchain_core.messages import AIMessage, HumanMessage

    from services.agent.engine import graph as ag
    from services.agent.engine.mcp_client import MCPToolbox

    class _StubBound:
        def __init__(self, responses):
            self._responses = list(responses)
            self.calls = 0

        async def ainvoke(self, messages, **_kw):
            idx = min(self.calls, len(self._responses) - 1)
            self.calls += 1
            return self._responses[idx]

    class _ScriptedBaseLLM:
        def __init__(self, bound_responses, unbound_responses):
            self.bound = _StubBound(bound_responses)
            self.unbound_calls = 0
            self.unbound_messages = []
            self._unbound_responses = (
                list(unbound_responses)
                if isinstance(unbound_responses, list)
                else [unbound_responses]
            )

        def bind_tools(self, tools, tool_choice=None):
            return self.bound

        async def ainvoke(self, messages, **_kw):
            idx = min(self.unbound_calls, len(self._unbound_responses) - 1)
            self.unbound_calls += 1
            self.unbound_messages.append(messages)
            return self._unbound_responses[idx]

    malformed = AIMessage(content="", response_metadata={"finish_reason": "MALFORMED_FUNCTION_CALL"})
    recovered = AIMessage(content="Additional studies evaluate hemiarthroplasty outcomes.")
    box = MCPToolbox(session=object(), _tools={})

    # Case 1: retry on bound model succeeds
    llm_retry_ok = _ScriptedBaseLLM([malformed, recovered], recovered)
    monkeypatch.setattr(model_gateway, "build_llm", lambda *_a, **_kw: llm_retry_ok)
    compiled = ag.build_graph(box, wants_literature=True, follow_up_declared=True, question="What else?")
    state_ok = asyncio.run(compiled.ainvoke({
        "messages": [HumanMessage(content="What else does literature report?")],
        "tool_calls": [], "replayed_tool_calls": [], "tool_attempts": 0,
        "thread_literature": [], "retrieval_demanded": True, "wants_literature": True,
    }))
    assert llm_retry_ok.bound.calls == 2
    assert llm_retry_ok.unbound_calls == 0
    assert "hemiarthroplasty" in ag.final_text(state_ok)

    # Case 2: bound retry ALSO hits MALFORMED_FUNCTION_CALL -> falls back to unbound base model
    # with prose-only instructions (never telling an unbound model to call search_literature).
    llm_fallback = _ScriptedBaseLLM([malformed, malformed], recovered)
    monkeypatch.setattr(model_gateway, "build_llm", lambda *_a, **_kw: llm_fallback)
    compiled2 = ag.build_graph(box, wants_literature=True, follow_up_declared=True, question="What else?")
    state_fb = asyncio.run(compiled2.ainvoke({
        "messages": [HumanMessage(content="What else does literature report?")],
        "tool_calls": [], "replayed_tool_calls": [], "tool_attempts": 0,
        "thread_literature": [], "retrieval_demanded": True, "wants_literature": True,
    }))
    assert llm_fallback.bound.calls == 2
    assert llm_fallback.unbound_calls == 1
    assert "No tools are available" in llm_fallback.unbound_messages[0][-1].content
    assert "search_literature" not in llm_fallback.unbound_messages[0][-1].content
    assert "hemiarthroplasty" in ag.final_text(state_fb)

    # Case 3: answering_llm is already unbound (tool budget spent) and hits MALFORMED_FUNCTION_CALL
    # -> retries unbound once with prose-only guidance instead of failing.
    llm_unbound = _ScriptedBaseLLM([], [malformed, recovered])
    monkeypatch.setattr(model_gateway, "build_llm", lambda *_a, **_kw: llm_unbound)
    compiled3 = ag.build_graph(box, wants_literature=True, follow_up_declared=True, question="What else?")
    state_unbound = asyncio.run(compiled3.ainvoke({
        "messages": [HumanMessage(content="What else does literature report?")],
        "tool_calls": [], "replayed_tool_calls": [], "tool_attempts": ag.MAX_TOOL_CALLS_PER_TURN,
        "thread_literature": [], "retrieval_demanded": True, "wants_literature": True,
    }))
    assert llm_unbound.unbound_calls == 2
    assert "No tools are available" in llm_unbound.unbound_messages[1][-1].content
    assert "hemiarthroplasty" in ag.final_text(state_unbound)


def test_inner_fallback_timeout_reports_actual_source_and_not_ask_ceiling(caplog):
    """An inner 35s/65s fallback TimeoutError must never log or return the 110s ask ceiling."""

    async def _raise_fallback_timeout(*_a, **_kw):
        raise model_gateway.ModelTimeoutError(
            "fallback ainvoke timed out after 35.0s (budget 35s)",
            timeout_source="fallback_ainvoke_timeout",
            budget_seconds=35.0,
            elapsed_seconds=35.0,
        )

    with (
        caplog.at_level("ERROR", logger="services.agent.ingress.http"),
        patch.object(srv, "toolbox", _fake_toolbox),
        patch.object(srv, "ask", _raise_fallback_timeout),
        patch.object(srv, "ASK_TIMEOUT_SECONDS", 110.0),
    ):
        resp_ask = _client().post("/ask", json={"question": "Why is risk high?"})
        resp_stream = _client().post("/ask/stream", json={"question": "Why is risk high?"})

    assert resp_ask.status_code == 504
    body = resp_ask.json()
    assert body["error"] == "timeout"
    assert "110s" not in body["message"]
    assert "35s" in body["message"]

    assert resp_stream.status_code == 200
    assert "event: error" in resp_stream.text
    assert "110s" not in resp_stream.text
    assert "35s" in resp_stream.text

    error_logs = [r.message for r in caplog.records if "timed out" in r.message]
    assert len(error_logs) == 2
    for msg in error_logs:
        assert "source=fallback_ainvoke_timeout" in msg
        assert "budget=35s" in msg
        assert "110s" not in msg


def test_upstream_504_timeout_reports_upstream_source_and_not_ask_ceiling(caplog):
    async def _raise_504(*_a, **_kw):
        raise TimeoutError("ServerError: 504 DEADLINE_EXCEEDED")

    with (
        caplog.at_level("ERROR", logger="services.agent.ingress.http"),
        patch.object(srv, "toolbox", _fake_toolbox),
        patch.object(srv, "ask", _raise_504),
        patch.object(srv, "ASK_TIMEOUT_SECONDS", 110.0),
    ):
        resp = _client().post("/ask", json={"question": "Summarize risk drivers"})

    assert resp.status_code == 504
    body = resp.json()
    assert body["error"] == "timeout"
    assert "110s" not in body["message"]
    assert "504 DEADLINE_EXCEEDED" in body["message"]
    error_logs = [r.message for r in caplog.records if "timed out" in r.message]
    assert len(error_logs) == 1
    assert "source=upstream_deadline_exceeded" in error_logs[0]
    assert "110s" not in error_logs[0]
