"""A citation removed at settlement is a fact about the turn, and it reached no telemetry.

`answer.settle_answer` is the last pass over the served text: it applies the
citation bound and the PMID allowance to the answer the caller will read, and returns
any `citation_out_of_range` flags in `Settlement.flags` so `graph._settle` / `turn`
records them into the payload.
"""

from __future__ import annotations

from services.agent.postprocess.answer import settle_answer


def _settle(text: str, *, deterministic=None, tool_calls=None, pmids_from=None):
    return settle_answer(
        prose=text,
        deterministic=deterministic,
        tool_calls=tool_calls or [],
        replayed_tool_calls=pmids_from or [],
        wants_literature=bool(pmids_from),
    )


def test_a_marker_removed_at_settlement_is_reported():
    """No literature in the turn, so a PMID badge names a record nobody retrieved."""
    settled = _settle("Warming is the priority.^[PMID: 35010760]")

    assert settled.prose == "Warming is the priority."
    assert list(settled.flags) == ["citation_out_of_range:^35010760"]


def test_a_marker_the_allowance_keeps_is_not_reported():
    search = {
        "name": "search_literature",
        "args": {"query": "hypothermia"},
        "response": {"query": "hypothermia", "returned": 1, "articles": [
            {"pmid": "35010760", "title": "T", "journal": "J", "pub_date": "2022",
             "abstract": "A", "url": ""},
        ]},
    }
    settled = _settle("Warming is the priority.^[PMID: 35010760]", tool_calls=[search])

    assert settled.prose == "Warming is the priority.^[1]"
    assert settled.pmid_numbers == {"35010760": 1}
    assert settled.flags == ()


def test_a_number_beyond_the_bound_is_reported_too():
    settled = _settle("The course was uneventful.^[9]")

    assert settled.prose == "The course was uneventful."
    assert list(settled.flags) == ["citation_out_of_range:^9"]


def test_the_deterministic_answer_is_covered_by_the_same_record():
    """`/meds` writes its answer in code, and that text carries the same markers."""
    settled = _settle("nothing", deterministic="Two discharge medications.^[9]")

    assert settled.deterministic == "Two discharge medications."
    assert list(settled.flags) == ["citation_out_of_range:^9"]


def test_flags_already_on_the_state_are_kept():
    """`graph._settle` preserves existing flags while appending settlement flags."""
    from services.agent.engine import graph
    from langchain_core.messages import AIMessage

    state = {
        "messages": [AIMessage(content="The course was uneventful.^[9]")],
        "tool_calls": [],
        "replayed_tool_calls": [],
        "wants_literature": False,
        "guardrail_flags": ["citation_out_of_range:^3"],
    }

    graph._settle(state, prose="The course was uneventful.^[9]")

    assert state["guardrail_flags"] == [
        "citation_out_of_range:^3", "citation_out_of_range:^9"]
