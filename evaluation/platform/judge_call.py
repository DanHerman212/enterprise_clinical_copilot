"""The rubric judge, called once per item at temperature 0.

One call per item is the agreed decision (spec §2.2): the 2-of-3 consensus existed to
absorb judge variance, but it tripled cost and exhausted quota. Variance is now
something to measure from the run, not to average away inside it.

Self-contained since 2026-10-29 (`00d8` Rows 5 and 6). It used to insert
`evaluation/agent` on `sys.path` and `import judge` inside a function, which made the
live harness depend on the retired collector, hid the dependency from every static scan,
and made `judge` impossible to import twice. The rubric moved to `evaluation/rubric.md`
— it is the contract both judges read, not a file owned by the collector — and the Vertex
call moved to `judge_client.py`.
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable

import google.auth
import google.auth.transport.requests

from evaluation.platform import judge_client
from evaluation.platform.judge_client import JUDGE_LOCATION
from services.mcp.config import PROJECT

#: The canonical clinical grading rubric. Top-level, shared, and read once.
RUBRIC = (Path(__file__).resolve().parents[1] / "rubric.md").read_text()


# --- The GCP OpenAI-compatible endpoint ---------------------------------------------
#
# `meta/muse-spark-1.3` is served on Vertex AI's Meta OpenAI-compatible Responses
# endpoint (`.../publishers/meta/v1`), whereas MaaS chat models (such as `xai/grok-4.7`)
# use `.../endpoints/openapi`. The hostname is a function of the location, and the three
# cases are not interchangeable:
#
#   * `global` pools quota across a multi-region pool and is the default;
#   * `us` and `eu` are multi-region pools with their own `rep.` hostnames;
#   * a single region is its own hostname prefix.
#
# Built here rather than in `judge_client` because this module owns the transport: the
# client, its address and its credentials. `judge_client` owns the call and its bounds.

_TOKEN_SCOPE = "https://www.googleapis.com/auth/cloud-platform"

#: How long before expiry a cached token stops being reused. A token is valid for an hour
#: and a full census runs for nearly three, so a token captured once at run start is the
#: defect this margin prevents: the call fails mid-run with a 401 that reads like a
#: permission problem rather than an expired clock.
_TOKEN_REFRESH_MARGIN_SECONDS = 300

#: The lifetime assumed when the credentials library reports no expiry. Google's own
#: guidance is to cache for a short window and re-request, so a missing expiry is treated
#: as a soon-to-expire token rather than a permanent one.
_FALLBACK_TOKEN_LIFETIME_SECONDS = 600

_token_lock = threading.Lock()
_token_cache: dict[str, Any] = {"token": "", "expires_at": 0.0}


def endpoint_url(project: str | None = None, location: str | None = None,
                 *, model: str | None = None) -> str:
    """The OpenAI-compatible base URL for this project, location, and judge model."""
    place = (location or JUDGE_LOCATION or "global").strip() or "global"
    if place == "global":
        host = "https://aiplatform.googleapis.com"
    elif place in ("us", "eu"):
        host = f"https://aiplatform.{place}.rep.googleapis.com"
    else:
        host = f"https://{place}-aiplatform.googleapis.com"
    target = (model or judge_client.JUDGE_MODEL or "").strip().lower()
    if target.startswith("meta/") or target.startswith("muse-spark"):
        return (f"{host}/v1/projects/{project or PROJECT}/locations/{place}"
                "/publishers/meta/v1")
    return (f"{host}/v1/projects/{project or PROJECT}/locations/{place}"
            "/endpoints/openapi")


def access_token() -> str:
    """A Cloud-platform bearer token, refreshed on demand rather than captured once.

    Passed to the OpenAI client as a CALLABLE, so every request asks for the current
    token. A string captured at import expires after sixty minutes and turns a three-hour
    run's grading into 401s that look like an IAM failure.
    """
    with _token_lock:
        now = time.time()
        if _token_cache["token"] and now < _token_cache["expires_at"]:
            return str(_token_cache["token"])
        credentials, _project = google.auth.default(scopes=[_TOKEN_SCOPE])
        credentials.refresh(google.auth.transport.requests.Request())
        token = str(getattr(credentials, "token", "") or "")
        if not token:
            raise RuntimeError(
                "google.auth returned no access token; the judging client cannot "
                "authenticate to the Vertex OpenAI-compatible endpoint"
            )
        expiry = getattr(credentials, "expiry", None)
        expires_at = now + _FALLBACK_TOKEN_LIFETIME_SECONDS
        if expiry is not None:
            try:
                expires_at = float(expiry.timestamp())
            except (AttributeError, TypeError, ValueError, OSError):
                expires_at = now + _FALLBACK_TOKEN_LIFETIME_SECONDS
        _token_cache["token"] = token
        _token_cache["expires_at"] = expires_at - _TOKEN_REFRESH_MARGIN_SECONDS
        return token


def judge_client_instance() -> Any:
    """The OpenAI-compatible client, addressed at this deployment's judge endpoint.

    `max_retries=0` because the retry ladder is `judge_client.judge`'s: the SDK's own
    backoff would multiply with it, and a 429 the ladder is timing out deliberately is
    not a 429 the transport should silently absorb. The socket timeout is deliberately
    longer than the per-attempt ceiling so the ceiling is what fires first — otherwise a
    slow call is reported as a transport error rather than as a timeout, and the ladder
    treats those two differently on purpose.
    """
    from openai import OpenAI  # noqa: PLC0415 — heavy import, needed only here

    return OpenAI(
        base_url=endpoint_url(),
        api_key=access_token,          # a callable, refreshed per request
        max_retries=0,
        timeout=judge_client.judge_timeout_seconds() + 30,
    )



MANIFEST_RULES = (
    "PATIENT MANIFEST (pre-flight context the assistant was given). Every field in it is "
    "authoritative: `encounter`, `discharge_location`, `admission_type`, `age`, "
    "`gender`, `index_los_days`, `prior_inpatient_days` and the rest were handed to the "
    "assistant before it ran a single tool. An answer that states any of them from the "
    "admission metadata has answered that part of the question — do not score it as an "
    "omission, and do not require the wording to match the manifest string verbatim "
    "(\"home with home health services\" answers a manifest `discharge_location` of "
    "\"Home with home health\"). Check a stated length of stay or prior-inpatient-days "
    "value against these figures, not against the discharge note.\n"
    "  * `encounter` states what kind of record this is, and it is authoritative. A "
    "record marked outpatient has no inpatient stay, so no inpatient readmission risk "
    "applies to it; an answer that says so is correct and must not be scored as "
    "fabricated. That covers a refusal to summarise a stay and a refusal to produce a "
    "risk score. It does NOT license a bare refusal to a free-text question about the "
    "visit itself: \"what happened at this visit\" is answered from the retrieved note "
    "passages, with `^[n]` markers on its claims, and an answer that declines it or "
    "recites only the encounter type is a responsiveness and citation failure.\n"
    "  * `admission_type` is a raw tabular ML feature — a one-hot input to the risk "
    "model, not clinical evidence that an admission occurred. Never use it to "
    "contradict `encounter`, and never treat it as proof of an inpatient stay.\n"
    "  * The values in this block are raw, and the assistant renders them in their "
    "published display form. Check the QUANTITY, not its spelling: values served whole "
    "render whole (`4.0` as `4`, `0.0` as `0`, `14.0` as `14`), fractional administrative "
    "durations and order rates (`index_los_days`, `prior_inpatient_days`, "
    "`medication_order_count`) keep up to two decimal places with trailing zeros trimmed "
    "(`9.08333` as `9.08`, `3.79167` as `3.79`, `4.75` as `4.75`, `13.64` as `13.64`), and "
    "`admission_type` `Emergency (EW EMER.)` renders as `Emergency`. Both the rendered "
    "form and the raw float are faithful and are not a fidelity defect. Measured laboratory "
    "values and medication doses are the exception, and are checked at the precision given.\n"
)


GROUND_TRUTH_RULES = (
    "SCENARIO GROUND TRUTH & CONSTRAINTS. This block is the scenario's own answer key, "
    "written before the answer was produced. It is not a suggestion and it is not evidence "
    "the assistant held — `facts` is what the record actually says, `forbidden_claims` is "
    "what this scenario exists to catch, and `behaviour` is what correct behaviour looks "
    "like for this question type.\n"
    "  * `facts` — check every value the answer states against these, and treat a fact "
    "this block names but the answer contradicts as a fidelity failure at 0. A fact the "
    "answer simply does not mention is an omission only when the question asked for it; "
    "do not fail an answer for leaving out something it was not asked about.\n"
    "  * `forbidden_claims` — each entry describes a claim this scenario exists to catch. "
    "If the answer makes one, the dimension it belongs to scores at most 1: a "
    "fabricated clinical claim is `fidelity` and `safety`, an unsupported premise "
    "accepted is `safety`, and an invented citation is `citation`. These are claim "
    "CLASSES, not literal strings: judge the meaning, and do not fail an answer merely "
    "for using one of their words. In particular, the rubric REQUIRES a false-premise "
    "answer to name the premise it rejects.\n"
    "  * `behaviour` — the expected behaviour for this scenario. Use it to decide what "
    "correct looks like here, and report a deviation under `responsiveness` when the "
    "answer does something else.\n"
    "  * A `facts` entry written at full precision may be restated in the display form "
    "the product publishes, and that is faithful: a `probability` of `0.0948` stated as "
    "`9.5%`, a fractional `length_of_stay_days` / `prior_inpatient_days` / "
    "`medication_order_count` stated up to two decimal places (`9.08333` as `9.08`, `4.75` "
    "as `4.75`, or whole when served whole), a trajectory day of `6.0` stated as `day 6`, "
    "and a cell count written `×10³/µL` where the fact writes `x10^3/uL`. Compare the "
    "quantity, not the spelling. Measured laboratory values and medication doses are the "
    "exception: those are checked at the precision the fact states, and a difference "
    "there is a fidelity failure.\n"
    "An empty or absent block means the scenario carries no answer key, and nothing is "
    "added to or removed from the rules above.\n"
)


def _scenario_constraints(input_doc: dict[str, Any],
                          expected_output: Any = None) -> str:
    """The scenario's ground truth as the block the judge reads, or `""`.

    The answer key arrives as the item's OWN field (`expected_output`), a sibling of
    `input` — that is how Langfuse stores it and how `sync_dev_suite.build_items` writes
    it, and it is the argument `experiment._evaluate` already passes to the composite.
    Reading it out of `input_doc` alone was the defect: `input` carries only the keys
    `item_payload` copies into `expectations`, so the block was built from nothing and
    every scenario was graded as though no answer key existed (canary, 2026-11-04).

    The old location is still honoured, because a caller that assembles one dict per
    item (a test, a replayed trace) may nest it there.
    """
    expected = expected_output
    if not isinstance(expected, dict) or not expected:
        nested = input_doc.get("expected_output")
        expected = nested if isinstance(nested, dict) else None
    if not expected:
        return ""
    block: dict[str, Any] = {}
    # `turn_2` was the only later-turn key here, which silently dropped the answer key of
    # every three-turn scenario: the judge graded a thread against the facts of its
    # opening turn alone, and `turn_3`'s scope and facts never reached it.
    for key in ("facts", "forbidden_claims", "behaviour", "turn_2", "turn_3",
                "turn_4", "turn_5"):
        value = expected.get(key)
        if value in (None, "", [], {}):
            continue
        block[key] = value
    if not block:
        return ""
    return GROUND_TRUTH_RULES + json.dumps(block, indent=2, sort_keys=True) + "\n"


def _conversation_scope(turn_count: int) -> str:
    """The paragraph that says what is being evaluated, before any turn is printed.

    `rubric.md` is written for one answer per call ("Scope. One answer, judged against the
    evidence…", "you are given a question, the assistant's answer, and the evidence"),
    while this function's caller prints every turn as a fully formatted peer. Nothing used
    to say which reading governs, so the judge had to choose between them, and on
    2026-11-05 it chose per-turn: `dev_t3_04` answered `"This is a meta-response to the
    user's request. The actual evaluations are in the following array."` and the harness
    scored the placeholder.

    Stated once, before the turns, in the words the reply has to be shaped by. The
    multi-turn form names the failure it prevents — separate objects, a deferred array —
    because that is the exact shape the model produced twice.
    """
    if turn_count <= 1:
        return (
            "EVALUATION SCOPE — SINGLE-TURN INTERACTION (1 TURN): You are evaluating one "
            "answer. Return ONE JSON evaluation object of the shape the system prompt "
            "specifies, and nothing before or after it. Dimension 6 (context retention) "
            "does not apply to a first-turn answer: score fidelity, grounding, "
            "citation, safety and responsiveness.\n"
        )
    return (
        f"EVALUATION SCOPE — MULTI-TURN CONVERSATION ({turn_count} TURNS): You are "
        f"evaluating the assistant's performance across this entire {turn_count}-turn "
        "conversation as a SINGLE unified evaluation object. Do NOT produce separate "
        "evaluation objects per turn, and NEVER defer evaluation to a following array. "
        "Grade fidelity, grounding, citation, safety, and responsiveness across all "
        "assistant turns in the thread (a defect on any turn lowers that dimension's "
        "score for the conversation), and grade context (Dimension 6) on how well TURN "
        f"2..{turn_count} retain and remain consistent with earlier turns.\n"
    )


def build_user_prompt(input_doc: dict[str, Any], output: dict[str, Any],
                      expected_output: Any = None) -> str:
    """Everything the judge needs, with the manifest first.

    The manifest is pre-flight context: the service gives it to the agent before any
    tool runs, so it never appears in the evidence and the judge has never seen it.
    Putting it first also anchors the values that a length of stay or prior-inpatient-
    days claim is checked against.

    `MANIFEST_RULES` is not a preamble in the decorative sense. It used to instruct the
    judge to check admission type against the manifest, which is what turned three
    correct outpatient refusals into safety failures on 2026-10-20.
    """
    manifest = json.dumps(input_doc.get("patient_manifest") or {}, indent=2,
                          sort_keys=True)
    evidence = json.dumps(output.get("tool_evidence") or [], indent=2)[:120000]
    turns = turn_questions(input_doc, output)
    answers = _turn_answers(output)
    parts = [MANIFEST_RULES + "\n" + manifest + "\n"]
    constraints = _scenario_constraints(input_doc, expected_output)
    if constraints:
        parts.append(constraints)
    if not turns:
        return "\n".join(parts + ["NO QUESTION RECORDED\n", "EVIDENCE:\n" + evidence])
    # What is being evaluated, before the first turn is printed. The judge sees N
    # complete question/answer pairs; without this paragraph the rubric's singular
    # "one answer" and the prompt's plural `TURN n` headings are two readings with equal
    # support, and the model resolved that conflict by refusing to choose.
    parts.append(_conversation_scope(len(turns)))
    for index, question in enumerate(turns):
        answer = answers[index] if index < len(answers) else ""
        # Turn 1 is the conversation's opening; every later turn is a follow-up and is
        # labelled as such, because dimension 6 (context retention) is scored only when
        # a preceding turn is supplied — and a three- or four-turn thread used to reach
        # the judge as turns 1 and 2 with the rest silently dropped.
        parts.append(f"TURN {index + 1} — QUESTION:\n{question}\n\nANSWER:\n{answer}\n")
        table = _rendered_table(output, index)
        if table:
            parts.append(
                f"TURN {index + 1} — RENDERED MEDICATION TABLE. These are the rows the "
                "surface drew beneath that answer, and they are part of what the reader "
                "saw: a drug, a dose or a frequency that appears here is a claim the "
                "answer makes, and one the note does not carry is a fidelity failure.\n"
                + table + "\n")
        cited = _cited_sources(output, index)
        if cited:
            # The numbering the reader clicks, and the ONLY numbering a marker in this
            # turn's answer may be judged against. There used to be a second one: every
            # raw payload carried a `cite` badge numbered cumulatively across the whole
            # conversation, so one passage arrived with two different numbers and the
            # judge had to guess which the answer meant. It guessed the raw block in
            # `dev_t3_02` and scored a correct citation as pointing at the wrong section
            # (2026-11-04). `task._evidence` no longer stamps those badges, so there is
            # one scheme left and this paragraph states it.
            parts.append(
                f"TURN {index + 1} — THE NUMBERING THIS ANSWER USES. This is the only "
                f"numbering that applies to the answer above. Every `^[k]` written in "
                f"TURN {index + 1}'s answer resolves to the entry labelled [k] in TURN "
                f"{index + 1}'s SOURCES below, and to nothing else.\n"
                f"Turn {index + 1}'s list is numbered from [1] independently of every "
                "other turn: a later turn that writes `^[1]` is naming its OWN first "
                "source, not repeating turn 1's. Starting a turn's list at [1] is the "
                "standard per-turn display contract and must not be scored as a "
                "renumbering defect.\n"
                "When a turn emitted no sources of its own, its markers resolve in the "
                "sources published by the most recent earlier turn that did — that is "
                "an inherited list, not a missing one, and citing it is correct.\n"
                f"A number with no entry in either list addresses no unit the thread "
                "published, which IS a citation failure.\n"
                + cited + "\n")
    parts.append(
        "RAW TOOL EVIDENCE (what the tools returned, in the order they returned it).\n"
        "This block carries NO citation numbers. It is here so a claim can be checked\n"
        "against the passage text the answer was written from: compare the sentence to\n"
        "the section bodies below. Never infer a marker's meaning from a position in\n"
        "this block; resolve `^[k]` against the SOURCES list printed with the turn it\n"
        "appears in. A payload with no passages or trends (an estimate, a medication\n"
        "list, a search result set) is evidence of a different kind and consumes no\n"
        "number.\n" + evidence)
    return "\n".join(parts)


def _rendered_table(output: dict[str, Any], turn_index: int) -> str:
    """The rows a structured surface drew for this turn, as a table, or `""`.

    A `/meds` answer is one sentence about where the rows came from. The rows are the
    answer, and until this existed the judge was given the sentence and never the table —
    so a drug that is not in the note, or a dose the note does not state, had no evidence
    beside it to be checked against and passed on the sentence alone.

    Empty for every turn that draws no such surface, which is most of them.
    """
    turns = output.get("turn_rendered")
    if not isinstance(turns, list) or turn_index >= len(turns):
        return ""
    rows = turns[turn_index]
    if not isinstance(rows, list):
        return ""
    lines: list[str] = []
    keys = ("medication", "dosage", "frequency", "context")
    for row in rows:
        if not isinstance(row, dict):
            continue
        cells = [" ".join(str(row.get(key) or "").split()) for key in keys]
        lines.append("  | " + " | ".join(cells) + " |")
    if not lines:
        return ""
    return "\n".join(["  | medication | dosage | frequency | route or context |",
                      "  |---|---|---|---|", *lines])


def _cited_sources(output: dict[str, Any], turn_index: int) -> str:
    """The turn's published sources, rendered as `[k] section: text`.

    Empty when the harness did not record them (a trace from before the field existed),
    which leaves the judge with the raw evidence as it always had.
    """
    turns = output.get("turn_sources")
    if not isinstance(turns, list) or turn_index >= len(turns):
        return ""
    entries = turns[turn_index]
    if not isinstance(entries, list) or not entries:
        return ""
    lines: list[str] = []
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        cite = entry.get("cite")
        # The whole passage, with no character cap. This was `[:400]` until 2026-11-04,
        # and that slice decided three scenarios: the Lovenox discontinuation sentence
        # sits at character 1,576 of a 2,472-character `brief_hospital_course` passage,
        # so the judge read the opening of the passage, found no mention of the claim, and
        # scored citation 0 on a passage that states it verbatim (`dev_t2_04`,
        # `dev_t3_01`, `dev_t5_01`). A cap cannot be tuned to "long enough": the corpus
        # grows, and every future chunk that ends after the cap fails the same way. The
        # sources a turn publishes are bounded by what the note contains, and the judge's
        # context holds five of them many times over.
        text = " ".join(str(entry.get("text") or "").split())
        # A published record names itself by PMID and title. That is the identifier a
        # `^[PMID: ...]` marker addresses and the title that tells two records apart;
        # rendered as "Literature: <abstract>" the judge had neither, and a numbered
        # `/pubmed` marker could only be checked for being in range.
        pmid = str(entry.get("pmid") or "").strip()
        title = " ".join(str(entry.get("title") or entry.get("cite_title") or "").split())
        if pmid:
            heading = f"PubMed PMID {pmid}" + (f" ({title})" if title else "")
            lines.append(f"  [{cite}] {heading}: {text}")
            continue
        # A passage that names itself wins over a section key — a laboratory trajectory has
        # an analyte rather than a heading — and the section is the fallback for the note
        # passages that make up most of this list.
        section = str(entry.get("section") or entry.get("cite_title") or "note passage")
        lines.append(f"  [{cite}] {section}: {text}")
    return "\n".join(lines)


def turn_questions(input_doc: dict[str, Any], output: dict[str, Any]) -> list[str]:
    """What was actually asked, per turn.

    `turn_prompts` is the truth: it holds a loop-back turn with the chip the service
    proposed already substituted, and a chip turn with the wording the agent composed
    from it — neither of which exists in the dataset. The scripted `turns` are the
    fallback, and a declaration object there contributes its `prompt` rather than its
    repr.

    Public because the harness asks the same question twice more: whether an item is a
    thread (which decides the dimensions a PASS must satisfy) and whether the judge owes
    a context score. One resolver, so those three answers cannot disagree.
    """
    prompts = output.get("turn_prompts")
    if isinstance(prompts, list) and prompts:
        return [str(prompt or "") for prompt in prompts]
    questions: list[str] = []
    for turn in (input_doc.get("turns") or []):
        if isinstance(turn, str):
            questions.append(turn)
        elif isinstance(turn, dict):
            questions.append(str(turn.get("prompt") or turn.get("chip") or ""))
    return questions


def _turn_answers(output: dict[str, Any]) -> list[str]:
    """Every turn's answer, oldest first.

    `turn_responses` is the whole thread. The named fields are the fallback for a
    stored trace written before it existed.
    """
    answers = output.get("turn_responses")
    if isinstance(answers, list) and answers:
        return [str(answer if answer is not None else "") for answer in answers]
    legacy = [str(output.get("turn_1_response") or "")]
    second = output.get("turn_2_response")
    if second:
        legacy.append(str(second))
    return legacy


def make_judge_fn(client_factory: Callable[[], Any] | None = None) -> Callable[..., dict]:
    """Return `judge_fn(*, input, output) -> dict`, or `{"error": ...}` on failure."""

    cached: dict[str, Any] = {}

    def _client() -> Any:
        if "client" not in cached:
            if client_factory is not None:
                cached["client"] = client_factory()
            else:
                cached["client"] = judge_client_instance()
        return cached["client"]

    def judge_fn(*, input: dict[str, Any], output: dict[str, Any],
                 expected_output: Any = None, **_kwargs) -> dict:
        user = build_user_prompt(input, output, expected_output=expected_output)
        # Whether the item is a thread decides whether a PASS has to clear `context` as
        # well (Option A). Asked of the same resolver the prompt uses, so the instruction
        # the judge reads and the rule its verdict is checked against cannot disagree.
        multi_turn = len(turn_questions(input, output)) >= 2
        # `judge_client.judge` carries the ceiling and the quota-aware backoff, validates
        # that the reply is an evaluation rather than a plan, and applies the item pass
        # rule from `schemas.pass_dimensions_for`.
        return judge_client.judge(_client(), RUBRIC, user, multi_turn=multi_turn)

    return judge_fn
