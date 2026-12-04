"""The pre-flight manifest: decoding, rendering, and failing silently.

The blind spot these cover is an asymmetry rather than a bug. The risk model is
scored on a tabular row, the retrieval tools read note text, and a discharge note
never declares an administrative field — so the agent could name `admission_type`
as a driver and then correctly report that the note does not document it. Both
statements true, the pair useless.

Two properties matter and they pull in opposite directions:

* The values must be *readable* — a clinician asking "what is the admission type?"
  needs "Urgent (URGENT)", not `admission_type_urgent = 1`.
* A value that is not there must be reported as absent, never inferred. The
  decoder resolves a one-hot group to a label or to "Not recorded", and there is
  no third outcome.
"""

from __future__ import annotations

import asyncio
from unittest.mock import patch

import pytest
from langchain_core.messages import AIMessage

from services.agent.engine import graph
from services.agent.engine import mcp_client
from services.agent.engine import model
from services.agent.engine import model as model_gateway
from services.agent.routing import admission_context
from services.mcp.dependencies.features.profile import decode_profile


def _row(**overrides):
    """A minimal encoded row: an urgent admission, home discharge, and a count."""
    row = {
        "age": 61.0,
        "gender": 0.0,
        "admission_type_urgent": 1.0,
        "admission_type_ew_emer": 0.0,
        "discharge_location_home": 1.0,
        "insurance_medicare": 1.0,
        "race_white": 1.0,
        "prior_admission_count": 1.0,
        "prior_inpatient_days": 4.75,
        "recent_ed_visits": 0.0,
        "index_los_days": 3.0,
    }
    row.update(overrides)
    return row


def test_a_one_hot_group_decodes_to_the_level_it_names():
    profile = decode_profile(_row())

    assert profile["admission_type"] == "Urgent (URGENT)"
    assert profile["discharge_location"] == "Home"
    assert profile["insurance"] == "Medicare"
    assert profile["race"] == "White"


def test_a_group_with_no_hit_is_absent_rather_than_guessed():
    """Every dummy zero is a level the row does not carry."""
    row = _row()
    row["admission_type_urgent"] = 0.0

    assert decode_profile(row)["admission_type"] == "Not recorded"


def test_two_hits_in_one_group_are_absent_rather_than_taken_in_column_order():
    """The encoding forbids this, and resolving it would be an invention."""
    row = _row(admission_type_ew_emer=1.0)

    assert decode_profile(row)["admission_type"] == "Not recorded"


def test_a_null_group_is_absent():
    row = _row()
    row["admission_type_urgent"] = None

    assert decode_profile(row)["admission_type"] == "Not recorded"


def test_sex_is_read_from_its_dummy():
    """`gender` is `CAST(gender = 'M' AS INT64)` in the mart: 1 male, 0 female."""
    assert decode_profile(_row(gender=1.0))["gender"] == "Male"
    assert decode_profile(_row(gender=0.0))["gender"] == "Female"
    assert decode_profile(_row(gender=None))["gender"] == "Not recorded"


def test_counts_keep_whole_numbers_whole_and_fractions_fractional():
    profile = decode_profile(_row())

    assert profile["age"] == "61"
    assert profile["prior_inpatient_days"] == "4.75"
    assert profile["prior_admission_count"] == "1"


def test_every_declared_field_is_present_in_the_profile():
    """Callers index the dict; a missing key would be a KeyError at prompt time."""
    declared = {name for name, _label in admission_context._FIELDS}
    profile = decode_profile(_row())

    assert declared <= set(profile)
    # The one key the renderer does not name: `encounter_type` decides which of the
    # others may be stated, and is stated as a sentence rather than a field when the
    # record is a visit. Absent from the row, it is reported as not recorded.
    assert profile["encounter_type"] == "Not recorded"


def test_the_block_states_the_values_and_never_names_the_admission():
    """The block is what the MODEL reads, so it carries no record identifier.

    Until 2026-11-06 the opening tag named the admission, and the model read it back out
    and wrote it into tool arguments — `discharge_medications({"hadm_id": "90000069"})`.
    The session supplies the admission; the model is shown clinical facts only. Asserted as
    an absence because the value is the one thing in the block that must never be echoed.
    """
    block = admission_context.render(90000015, decode_profile(_row()))

    assert block.startswith("<admission_metadata source=")
    assert "hadm_id" not in block
    assert "90000015" not in block
    assert block.rstrip().endswith("</admission_metadata>")
    # The decoder's level without the warehouse's own code: `Urgent (URGENT)` stated the
    # same fact twice, and the second time in a vocabulary no reader uses.
    assert "- admission_type: Urgent" in block
    assert "(URGENT)" not in block
    assert "- age: 61" in block


def test_an_empty_profile_renders_nothing_at_all():
    """A block with no fields in it would imply a fact was found."""
    assert admission_context.render(90000015, {}) == ""
    assert admission_context.render(90000015, None) == ""


def test_a_value_cannot_change_the_shape_of_the_instruction():
    """Values reach a prompt; markup in one would escape its own block."""
    block = admission_context.render(90000015, {"admission_type": "EMER > <b>"})

    assert "<b>" not in block
    assert "EMER > " not in block


class _Box:
    """The sliver of the toolbox `hydrate` uses."""

    def __init__(self, payload):
        self.payload = payload
        self.calls = []

    async def call(self, name, arguments):
        self.calls.append((name, arguments))
        if isinstance(self.payload, Exception):
            raise self.payload
        return self.payload


def test_hydration_reads_the_profile_once_for_the_admission():
    box = _Box({"hadm_id": 90000015, "profile": decode_profile(_row())})

    block, _ = asyncio.run(mcp_client.hydrate_admission_context(box, 90000015))

    assert box.calls == [("get_admission_profile", {"hadm_id": 90000015})]
    assert "admission_type: Urgent" in block


def test_a_turn_with_no_admission_does_not_call_anything():
    box = _Box({})

    assert asyncio.run(mcp_client.hydrate_admission_context(box, None))[0] == ""
    assert box.calls == []


def test_a_refused_profile_leaves_the_prompt_untouched():
    box = _Box({"error": "unknown_patient", "message": "no row"})

    assert asyncio.run(mcp_client.hydrate_admission_context(box, 90000015))[0] == ""


def test_a_failing_profile_call_never_fails_the_turn():
    box = _Box(RuntimeError("transport down"))

    assert asyncio.run(mcp_client.hydrate_admission_context(box, 90000015))[0] == ""


# --- the manifest replaces the forced retrieval -------------------------------


class _AnsweringModel:
    """Answers with fixed text and counts how many turns it was asked for."""

    def __init__(self, text="The length of stay was 17.29 days."):
        self.text = text
        self.calls = 0

    def bind_tools(self, tools, **kwargs):
        return self

    async def ainvoke(self, messages, **kwargs):
        self.calls += 1
        return AIMessage(content=self.text)


class _FakeTool:
    """The two attributes `graph._tools` reads off an advertised tool."""

    description = "Retrieve passages from the discharge note."
    input_schema = {"type": "object", "properties": {}}


def _ask(model, question, manifest, **kwargs):
    from services.agent.engine.mcp_client import MCPToolbox

    box = MCPToolbox(session=None)
    box._tools = {"rag_search": _FakeTool()}

    async def call(name, arguments):
        return {"hadm_id": arguments["hadm_id"], "passages": []}

    box.call = call
    with patch.object(model_gateway, "build_llm", lambda name, **_kw: model):
        return asyncio.run(graph.ask(
            box, question, hadm_id=90000058, model="test",
            admission_context=manifest, **kwargs,
        ))


MANIFEST = (
    '<admission_metadata hadm_id="90000058">\n'
    "- length_of_stay_days: 17.2917\n"
    "</admission_metadata>"
)


def test_an_administrative_answer_is_not_sent_looking_for_note_evidence():
    """The manifest already IS the evidence; a forced search can only replace it.

    This is the defect that shipped and was caught on the demo screen: the graph
    demanded a retrieval after a correct tool-less answer, the notes could not
    contain a length of stay, and the second reply ("the discharge note does not
    document this") became the settled answer because only the last message counts.
    """
    model = _AnsweringModel()

    state = _ask(model, "what is the patient length of stay?", MANIFEST)

    assert model.calls == 1, "the turn was forced into a retrieval it did not need"
    assert state["tool_calls"] == []
    assert graph.final_text(state).startswith("The length of stay was 17.29 days.")


def test_a_clinical_question_still_has_its_retrieval_demanded():
    """The guard the change must not weaken: chart answers still have to read the chart."""
    model = _AnsweringModel("She was anxious throughout.")

    _ask(model, "What did the discharge note say about her anxiety?", MANIFEST)

    assert model.calls == 2, "a tool-less chart answer must still be sent to the notes"


def test_without_a_manifest_nothing_is_skipped():
    model = _AnsweringModel()

    _ask(model, "what is the patient length of stay?", "")

    assert model.calls == 2


# --- the same rule for a driver drill-down -----------------------------------

DRIVER_QUESTION = (
    "What in this patient's chart explains prior inpatient visits as a "
    "readmission risk driver?"
)

DRIVER_TURNS = [{
    "question": "What is this patient's readmission risk?",
    "tool_calls": [{
        "name": "predict_readmission",
        "args": {"hadm_id": 90000058},
        "payload": {
            "probability": 0.62,
            "threshold": 0.5,
            "decision": 1,
            "factors": [
                {"label": "prior inpatient visits", "contribution": 0.11},
            ],
        },
    }],
    "answer": "The probability is 0.62, above the 0.5 threshold.",
}]


def test_a_declared_driver_drilldown_answers_from_the_replayed_score():
    """The score and its factors are the evidence; a forced search replaces them.

    A clicked driver bar declares `intent: risk_driver`, and the turn it opens is a
    follow-up whose replay already holds the scoring call. Demanding a retrieval
    cannot improve that answer and costs it: the forced round's reply becomes the
    settled answer, so `demand_retrieval` must not fire here.
    """
    model = _AnsweringModel("Prior admissions contributed most of the estimate.")

    state = _ask(
        model, DRIVER_QUESTION, MANIFEST,
        turns=DRIVER_TURNS, intent="risk_driver",
    )

    assert model.calls == 1, "the drill-down was forced into a retrieval it did not need"
    assert state["tool_calls"] == []


def test_the_same_question_undeclared_answers_from_the_recorded_estimate():
    """The estimate is in the session record, so the question is answerable without a search.

    The old rule keyed the exemption on the DECLARATION (`risk_driver_declared`), so the
    identical question asked by hand was sent back for a note search that could not
    contain the answer. What matters is not how the question was submitted but whether the
    session holds what it needs — and `record.prediction` says it does.

    The other side of the same rule is
    `test_a_declaration_without_a_replayed_score_still_retrieves` below: a declaration over
    an empty record earns nothing.
    """
    model = _AnsweringModel("Prior admissions contributed most of the estimate.")

    state = _ask(model, DRIVER_QUESTION, MANIFEST, turns=DRIVER_TURNS)

    assert model.calls == 1, "the turn held the estimate and answered from it"
    assert state["tool_calls"] == []


def test_a_declaration_without_a_replayed_score_still_retrieves():
    """A first-turn declaration has nothing behind it yet, so it reads the chart."""
    model = _AnsweringModel("Prior admissions contributed most of the estimate.")

    _ask(model, DRIVER_QUESTION, MANIFEST, intent="risk_driver")

    assert model.calls == 2


def test_a_machine_float_is_stated_at_the_published_precision():
    """The block states the row at the precision the risk result publishes: two decimals.

    This used to round to one decimal: `"16.0417"` rendered as "16", on the argument that
    four decimals claim a precision neither the record nor the model has, after an answer
    was seen saying "recorded as 16.0417 days" (`agent-00178-2zh`, 2026-10-24).

    It then passed four decimals through exactly, because on Gate 3 (`00d`)
    `holdout_t5_02` was scored a fidelity failure for printing `24.7` where the expected
    value is `24.6667` — the manifest had already rounded it, and the answer repeated what
    it was shown.

    Both halves cost something, and the 2026-11-20 smoke showed the pair: 90000069's
    briefing said "length of stay was 42.4583 days" from this block and "the recorded value
    was 42.46" from the risk result, one number at two precisions in one answer. The
    published precision is two decimals (`prediction._clinical_value`) and every layer now
    writes it: the block, the risk projection, the guardrail and the prose.

    A DURATION keeps its fraction, and that is the correction this rule needed twice. It
    was rounded whole on 2026-11-20 ("a fraction of a day is not a number of days"), and the
    rounding then made the manifest disagree with the number the model was handed:
    `dev_d5_slash_01` was docked for stating prior inpatient days as 5 when the risk result
    said 4.75, and it had been shown the 5 (2026-11-24). So a day count keeps two decimals
    like any other measurement, and only a count of things you can count one at a time —
    admissions, orders, procedures, ED visits — is written whole.
    """
    block = admission_context.render(
        90000078, {"prior_inpatient_days": "16.0417",
                   "prior_admission_count": "4",
                   "admission_type": "Emergency (EW EMER.)"},
    )

    assert "prior_inpatient_days: 16.04" in block
    assert "prior_admissions: 4" in block
    # A non-numeric column keeps its words and loses the warehouse code beside them.
    assert "admission_type: Emergency" in block
    assert "EW EMER." not in block


def test_a_numeric_float_is_stated_at_the_same_precision():
    block = admission_context.render(90000078, {"prior_inpatient_days": 16.0417})

    assert "prior_inpatient_days: 16.04" in block


def test_a_length_of_stay_keeps_its_fraction():
    """A duration is a measurement, so the row's fraction is the number that is stated.

    2026-11-20 rounded it whole so that the manifest and the risk result agreed; on
    2026-11-24 the rounding was found to be the disagreement — 4.75 days stated as 5 — and
    the two now agree on the served value instead.
    """
    block = admission_context.render(90000078, {"index_los_days": "4.46"})

    assert "length_of_stay_days: 4.46" in block
    assert admission_context.clinical_value("index_los_days", 42.46) == 42.46
    # And a feature whose NAME promises a tally keeps its fraction too, because the
    # encoder put a rate in the column. `medication_order_count` is served as 4.85 and as
    # 13.64; rounding either whole states a count the risk result does not hold, which is
    # what the judge docked on 2026-11-24 (`dev_d2_risk_01`). Whole is what was served
    # whole, not what the name suggests: 14.0 is 14, and 13.64 stays 13.64.
    assert admission_context.clinical_value("medication_order_count", 4.85) == 4.85
    assert admission_context.clinical_value("medication_order_count", 13.64) == 13.64
    assert admission_context.clinical_value("medication_order_count", 14.0) == 14
    assert admission_context.clinical_value("prior_admission_count", 0.0) == 0


def test_recent_ed_visits_renders_without_ungrounded_prior_year_window():
    block = admission_context.render(90000023, {"recent_ed_visits": "3"})

    assert "- recent_ed_visits: 3" in block
    assert "ed_visits_prior_year" not in block
