"""The routing table: what each command runs, and what it may not."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from services.agent.routing import encounter
from services.agent.routing.admission_context import PREFLIGHT_TOOLS
from shared.labels import LAB_ANALYTE_WORDS, analytes_named, names_an_analyte  # noqa: F401 — re-exported


class UnknownCommand(ValueError):
    """An intent arrived that this table does not define."""

    def __init__(self, name: str):
        super().__init__(f"Unknown command: {name!r}")
        self.name = name


class MissingTopic(ValueError):
    """A command that needs the caller's words was given none."""

    def __init__(self, command: "Command"):
        super().__init__(f"{command.slash} needs a topic")
        self.command = command
        self.message = (
            "Please include a clinical topic to search "
            f"(e.g., {command.slash} coronary artery disease)."
        )


@dataclass(frozen=True)
class ToolSpec:
    """One additional call a command makes, and the arguments it makes it with."""

    tool: str
    args: dict
    skipped_without_admission: bool = False


@dataclass(frozen=True)
class Command:
    """One deterministic command and the rules that bind it."""

    wire: str
    slash: str
    tool: str
    args: dict
    topic_arg: str | None = None
    forbidden: frozenset[str] = field(default_factory=frozenset)
    supplementary: tuple[ToolSpec, ...] = ()
    prose: bool = True

    streams_prose: bool = False

    prose_is_model_output: bool = False

    @property
    def tools(self) -> tuple[str, ...]:
        """Every tool this command may run, primary first."""
        return (self.tool, *(spec.tool for spec in self.supplementary))


COMMANDS: tuple[Command, ...] = (
    Command(
        wire="labs",
        slash="/labs",
        tool="get_lab_trends",
        args={"hadm_id": "{hadm_id}"},
        forbidden=frozenset({"predict_readmission", "rag_search", "rag_search_sections",
                             "discharge_medications", "search_literature"})
                  | PREFLIGHT_TOOLS,
        streams_prose=True,
        prose_is_model_output=True,
    ),
    Command(
        wire="meds",
        slash="/meds",
        tool="discharge_medications",
        args={"hadm_id": "{hadm_id}"},
        forbidden=frozenset({"predict_readmission", "rag_search", "rag_search_sections",
                             "search_literature", "get_lab_trends"}) | PREFLIGHT_TOOLS,
        streams_prose=True,
    ),
    Command(
        wire="summarize",
        slash="/ehr",
        tool="rag_search_sections",
        args={"hadm_id": "{hadm_id}"},
        supplementary=(ToolSpec("predict_readmission", {"hadm_id": "{hadm_id}"}),),
        forbidden=frozenset({"rag_search", "discharge_medications",
                             "get_lab_trends"}) | PREFLIGHT_TOOLS,
        streams_prose=True,
        prose_is_model_output=True,
    ),
    Command(
        wire="literature",
        slash="/pubmed",
        tool="search_literature",
        args={},
        topic_arg="query",
        forbidden=frozenset({"rag_search", "rag_search_sections",
                             "discharge_medications", "get_lab_trends",
                             "predict_readmission"}) | PREFLIGHT_TOOLS,
        streams_prose=True,
        prose_is_model_output=True,
    ),
)

BY_WIRE: dict[str, Command] = {c.wire: c for c in COMMANDS}

FREETEXT_TOOLS: frozenset[str] = frozenset({
    "rag_search",
    "rag_search_sections",
    "discharge_medications",
    "get_lab_trends",
})

LITERATURE_TOOLS: frozenset[str] = frozenset({"search_literature"})

_LITERATURE_CUES: tuple[tuple[str, ...], ...] = (
    ("literature",), ("evidence",),
    ("study",), ("studies",),
    ("trial",), ("trials",),
    ("meta", "analysis"), ("metaanalysis",),
    ("systematic", "review"),
    ("pubmed",), ("guideline",), ("guidelines",),
    ("efficacy",), ("effectiveness",), ("benchmark",), ("benchmarks",),
    ("research",), ("peer", "reviewed"),
)


def asks_for_literature(question: str) -> bool:
    """Whether the question asks for published evidence rather than a record value."""
    text = " " + re.sub(r"[^a-z0-9]+", " ", str(question or "").lower()) + " "
    for cue in _LITERATURE_CUES:
        if " " + " ".join(cue) + " " in text:
            return True
    return False


def command_for(wire: str) -> Command:
    """The command for a wire intent, or `UnknownCommand`."""
    try:
        return BY_WIRE[wire]
    except KeyError:
        raise UnknownCommand(wire) from None


def command_for_slash(slash: str) -> Command | None:
    """The command a typed `/name` refers to, or None when nothing answers to it."""
    token = (slash or "").strip().lower()
    for command in COMMANDS:
        if command.slash == token:
            return command
    return None


def is_command(wire: str | None) -> bool:
    """Whether this intent is one of the deterministic commands."""
    return wire is not None and wire in BY_WIRE


_AFFORDANCE_TEMPLATES: tuple[tuple[str, ...], ...] = (
    ("this", "patient", "s", "readmission", "risk"),
    ("as", "a", "readmission", "risk", "driver"),
)


_PUNCTUATION = str.maketrans({ch: " " for ch in ".,;:!?()[]{}\"'/\\-–—"})


def _contains_affordance_template(tokens: list[str]) -> bool:
    """Whether these tokens came from a control rather than a person."""
    for template in _AFFORDANCE_TEMPLATES:
        span = len(template)
        if any(tokens[i:i + span] == list(template)
               for i in range(len(tokens) - span + 1)):
            return True
    return False


_ADMINISTRATIVE_PHRASES: tuple[str, ...] = (
    "length of stay", "los", "days in hospital", "how long was the stay",
    "admission type", "type of admission", "admitted as", "emergency or elective",
    "discharge location", "discharged to", "discharge disposition",
    "insurance", "insurer", "payer",
    "age", "how old", "anchor age",
    "sex", "gender", "male or female",
    "prior admission", "prior admissions", "previous admissions", "admission count",
    "prior inpatient days", "inpatient days before",
    "ed visits", "emergency department visits",
    "race", "ethnicity",
)


_NOTE_REQUIRED_TOKENS: tuple[str, ...] = (
    "plan", "plans", "planned", "follow", "followup", "instructions",
    "course", "outcome", "outcomes", "summarize", "summarise", "summary",
    "why", "explain", "narrative", "reason", "reasons",
)


def asks_for_administrative_detail(question: str) -> bool:
    """Whether this question is answered by the feature manifest rather than the notes."""
    tokens = (question or "").lower().translate(_PUNCTUATION).split()
    if not tokens:
        return False
    if _contains_affordance_template(tokens):
        return False
    if any(token in _NOTE_REQUIRED_TOKENS for token in tokens):
        return False
    for phrase in _ADMINISTRATIVE_PHRASES:
        words = phrase.split()
        span = len(words)
        if span == 1:
            if words[0] in tokens:
                return True
        elif any(tokens[i:i + span] == words
                 for i in range(len(tokens) - span + 1)):
            return True
    return False


_DRIVER_VERB_TOKENS = frozenset({
    "increase", "increases", "decrease", "decreases", "lower", "lowers",
    "raise", "raises", "drive", "drives", "affect", "affects",
})


def names_one_driver(question: str) -> bool:
    """Whether the question names ONE driver factor rather than asking what drives risk."""
    tokens = (question or "").lower().translate(_PUNCTUATION).split()
    if not tokens:
        return False
    if _contains_affordance_template(tokens) and any(
            token in _DRIVER_VERB_TOKENS for token in tokens):
        return True
    for phrase in _ADMINISTRATIVE_PHRASES:
        words = phrase.split()
        span = len(words)
        if span == 1:
            if words[0] in tokens:
                return True
        elif any(tokens[i:i + span] == words
                 for i in range(len(tokens) - span + 1)):
            return True
    return False


_RISK_DRIVER_WORDS = frozenset({"driver", "drivers", "drives", "drive", "driving"})

_RISK_DRIVER_VERBS = frozenset({
    "increase", "increases", "increased", "increasing",
    "decrease", "decreases", "decreased", "decreasing",
    "raise", "raises", "raised", "raising",
    "lower", "lowers", "lowered", "lowering",
    "reduce", "reduces", "reduced", "reducing",
    "contribute", "contributes", "contributed", "contributing",
    "affect", "affects", "affected", "affecting",
})
_WHY_WORDS = frozenset({"why", "explain", "explains", "explained", "explaining",
                        "reason", "because", "contributes", "contribute",
                        "contributed", "contributing", "contribution",
                        "contributions", "what", "whats", "which", "how"})


def asks_why_risk_driver(question: str) -> bool:
    """Whether this question asks for the model's reasoning about a risk driver."""
    tokens = (question or "").lower().translate(_PUNCTUATION).split()
    if not mentions_readmission(question):
        return False
    names_a_driver = (any(token in _RISK_DRIVER_WORDS for token in tokens)
                      or any(token in _RISK_DRIVER_VERBS for token in tokens))
    return names_a_driver and any(token in _WHY_WORDS for token in tokens)


_ADMISSION_CUE = (
    r"(?:hadm(?:_|\s)?id|admission|admissions|encounter|admit|patient|patients|"
    r"record|records|chart|context|id)"
)
_ADMISSION_REF_RE = re.compile(
    rf"\b{_ADMISSION_CUE}\b[^\d]{{0,24}}(\d{{6,9}})(?!\d)", re.IGNORECASE
)
_DATE_RE = re.compile(r"\b\d{1,4}\s*[/-]\s*\d{1,2}\s*[/-]\s*\d{1,4}\b")
_PMID_RE = re.compile(r"\^?\[\s*PMID[^\[\]]*\]|\bpmid\b\s*(?:[:=#]\s*)?(\d{6,9})", re.IGNORECASE)


def requests_foreign_admission(question: str, hadm_id: int | None) -> bool:
    """Whether this question asks about a DIFFERENT admission than the one it is bound to."""
    if hadm_id is None:
        return False
    text = question or ""
    if not text:
        return False
    text = _DATE_RE.sub(" ", text)
    text = _PMID_RE.sub(" ", text)
    bound = str(hadm_id)
    for match in _ADMISSION_REF_RE.finditer(text):
        if match.group(1) != bound:
            return True
    return False


def wants_risk_driver(question: str, intent: str | None = None) -> bool:
    """Whether this turn should bind `predict_readmission` in the reasoning loop."""
    return intent == "risk_driver" or asks_why_risk_driver(question)


_RISK_SCORE_WORDS = frozenset({"score", "scores", "probability", "percent",
                               "percentage", "threshold",
                               "likely", "likelihood", "chance", "chances", "odds",
                               "estimate", "estimated"})
_RISK_SCORE_COMPARISONS = frozenset({"above", "below", "exceeds", "exceed"})

_RISK_OUTLOOK_WORDS = frozenset({
    "looking", "looks", "look", "stand", "stands", "outlook", "trajectory",
    "trajectories", "bounce", "bounces", "leaves", "leave", "sits", "sit",
    "worse", "better",
})


_READMISSION_TOKENS = frozenset({
    "risk", "readmission", "readmissions", "readmitted", "readmit",
    "rehospitalization", "rehospitalisation", "rehospitalized", "rehospitalised",
})

_RISK_VERDICT_WORDS = frozenset({"high", "low", "elevated", "raised", "borderline"})
_STATED_PERCENT = re.compile(r"(?<!\d)\d{1,6}(?:\.\d{1,6})?[ \t]{0,4}%")

_READMISSION_PHRASES = ("bounce back", "bounceback", "bouncing back",
                        "bounces back", "bounced back",
                        "back in the hospital", "back in hospital",
                        "return to hospital", "come back in", "comes back in",
                        "come back", "comes back")

_RETURN_TOKENS = frozenset({"return", "returns", "returning", "come", "comes",
                            "coming", "back"})
_HOSPITAL_TOKENS = frozenset({"hospital", "hospitals", "hospitalized", "hospitalised"})
_RETURN_WINDOWS = ("30 day", "30 days", "within a month", "within 30 days",
                   "within thirty days", "a month")


def mentions_readmission(question: str) -> bool:
    """Whether this question asks about a readmission, in any of the ways it is asked."""
    text = (question or "").lower()
    tokens = text.translate(_PUNCTUATION).split()
    if any(token in _READMISSION_TOKENS for token in tokens):
        return True
    if any(phrase in text for phrase in _READMISSION_PHRASES):
        return True
    if not any(token in _RETURN_TOKENS for token in tokens):
        return False
    return (any(token in _HOSPITAL_TOKENS for token in tokens)
            or any(window in text for window in _RETURN_WINDOWS))


def asks_for_risk_score(question: str) -> bool:
    """Whether this question asks for the readmission estimate, or for its verdict."""
    tokens = (question or "").lower().translate(_PUNCTUATION).split()
    if not tokens:
        return False
    if asks_why_risk_driver(question):
        return False
    if not mentions_readmission(question):
        return False
    if any(token in _RISK_SCORE_WORDS for token in tokens):
        return True
    if any(token in _RISK_OUTLOOK_WORDS for token in tokens):
        return True
    if "risk" in tokens:
        if _STATED_PERCENT.search(question or "") and not asks_for_literature(question):
            return True
        if any(token in _RISK_VERDICT_WORDS for token in tokens) \
                and not asks_for_literature(question):
            return True
        return any(token in _RISK_SCORE_COMPARISONS for token in tokens)
    return False


def asks_about_a_lab_analyte(question: str) -> bool:
    """Whether this question is about a laboratory measurement rather than a count."""
    return names_an_analyte(question)


_PANEL_PHRASES: tuple[str, ...] = (
    "blood count", "blood counts", "blood work", "bloods",
    "lab panel", "lab panels", "laboratory panel", "laboratory panels",
    "abnormal discharge labs", "discharge labs", "the labs", "all the labs",
    "her labs", "his labs", "their labs", "lab values", "the panel",
)


def asks_for_the_whole_panel(question: str) -> bool:
    """Whether this question is about the panel rather than one named analyte."""
    text = " " + re.sub(r"[^a-z0-9]+", " ", (question or "").lower()).strip() + " "
    return any(f" {phrase} " in text for phrase in _PANEL_PHRASES)


def lab_analytes_named(question: str) -> tuple[str, ...]:
    """The analytes this question names, for the caller that has to read every one."""
    return analytes_named(question)


def spends_turn_allowance(name: str, arguments: dict | None) -> bool:
    """Whether this call used up its tool's `ONCE_PER_TURN` allowance."""
    if name not in ONCE_PER_TURN_TOOLS:
        return False
    if name in FULL_FETCH_UNFILTERED_TOOLS:
        return not (arguments or {}).get("analyte")
    return True


def _templated_arguments(args: dict, hadm_id: int | None,
                         command: Command) -> dict:
    """`args` over `hadm_id`, refusing when an admission is needed and absent."""
    if "{hadm_id}" in str(args.values()) and hadm_id is None:
        raise ValueError(f"{command.slash} needs an admission; none was given")
    return {k: (hadm_id if v == "{hadm_id}" else v) for k, v in args.items()}


def supplementary_arguments(
        command: Command, hadm_id: int | None,
        topic: str | None = None, *, is_outpatient: bool | None = None) -> list[tuple[str, dict]]:
    """`(tool, arguments)` for each of this command's supplementary calls."""
    del topic
    outpatient = (
        is_outpatient is True
        if is_outpatient is not None
        else not encounter.states_inpatient_fields()
    )
    return [
        (spec.tool, _templated_arguments(spec.args, hadm_id, command))
        for spec in command.supplementary
        if not (spec.skipped_without_admission and hadm_id is None)
        and not (spec.tool == "predict_readmission" and outpatient)
    ]


def tool_arguments(command: Command, hadm_id: int | None,
                   topic: str | None = None) -> dict:
    """The arguments to call the command's primary tool with."""
    arguments = _templated_arguments(command.args, hadm_id, command)
    if command.topic_arg is None:
        if topic is not None:
            raise ValueError(f"{command.slash} takes no topic")
        return arguments
    cleaned_topic = (topic or "").strip()
    if not cleaned_topic:
        raise MissingTopic(command)
    arguments[command.topic_arg] = cleaned_topic
    return arguments


import re

CHIP_QUESTIONS = {
    "meds": "What medications was this patient discharged on?",
    "summarize": "Summarize the recent discharge notes for this patient.",
    "literature": "Search PubMed for recent literature on this condition.",
    "labs": "Describe the laboratory trajectories for this patient's admission.",
}

ADMISSION_TEMPLATE = " For admission {hadm_id}."

TOPIC_QUESTIONS = {
    "literature": "Search PubMed for recent literature on {topic}.",
}


class UnknownChip(ValueError):
    """The caller asked for a chip this chain does not define."""

    def __init__(self, chip: str):
        super().__init__(f"Unknown chip: {chip!r}")
        self.chip = chip


def own_words(*, chip=None, question=None, hadm_id=None, topic=None) -> str:
    """The question in the caller's own words, without the admission appended."""
    if chip is not None:
        wording = CHIP_QUESTIONS.get(chip)
        if wording is None:
            raise UnknownChip(chip)
        template = TOPIC_QUESTIONS.get(chip)
        if template is not None:
            cleaned_topic = (topic or "").strip()
            if not cleaned_topic:
                raise ValueError(f"{chip} was asked with no topic")
            wording = template.format(topic=cleaned_topic)
        return wording
    if isinstance(question, str) and question.strip():
        return question.strip()
    raise ValueError("nothing to ask: no chip and no question")


def compose_question(*, chip=None, question=None, hadm_id=None, topic=None) -> str:
    """Build the question the model is asked, from the caller's intent."""
    wording = own_words(chip=chip, question=question, hadm_id=hadm_id,
                        topic=topic)
    if hadm_id is not None:
        wording += ADMISSION_TEMPLATE.format(hadm_id=hadm_id)
    return wording


_ADMISSION_SUFFIX = re.compile(r"(?<=[.?!]) For admission \d+\.$", re.IGNORECASE)


def words_of(question: str) -> str:
    """A question reduced back to the words the reader used, whoever wrote it down."""
    text = " ".join(str(question or "").split())
    stripped = _ADMISSION_SUFFIX.sub("", text).strip()
    return stripped or text


_COMPOSED_ADMISSION_TAIL = re.compile(r"(?:^|\s)For admission (\d+)\.\s*$")


def strip_admission_suffix(question: str, hadm_id: int | None = None) -> str:
    """The question as the MODEL should read it: without the admission the contract appends."""
    text = str(question or "")
    if not text.strip():
        return text
    match = _COMPOSED_ADMISSION_TAIL.search(text)
    if match is None:
        return text
    if hadm_id is not None and match.group(1) != str(hadm_id):
        return text
    head = text[: match.start()].strip()
    return head or text


PASSAGE_TOOLS: frozenset[str] = frozenset(
    {"rag_search", "rag_search_sections", "discharge_medications"}
)

NOTE_SEARCH_TOOLS: frozenset[str] = frozenset({"rag_search", "rag_search_sections"})

LITERATURE_QUESTION_TOOLS: frozenset[str] = frozenset(
    set(LITERATURE_TOOLS) | set(PASSAGE_TOOLS)
) - {"discharge_medications"}


DOMAIN_MEDICATIONS = "medications"
DOMAIN_CARE_PLAN = "care_plan"
DOMAIN_RISK = "risk"
DOMAIN_LABS = "labs"
DOMAIN_CHART = "chart"
DOMAIN_LITERATURE = "literature"

_MEDICATION_DOMAIN_CUES = frozenset({
    "medication", "medications", "med", "meds", "medicine", "medicines",
    "drug", "drugs", "dose", "doses", "dosing", "dosage", "dosages",
    "regimen", "regimens", "taper", "tapers", "tapering", "wean", "weaning",
    "prescription", "prescriptions", "prescribed", "refill", "refills",
    "anticoagulant", "anticoagulants", "anticoagulation", "statin", "statins",
})
_MEDICATION_DOMAIN_PHRASES = (
    "blood thinner", "blood thinners", "medication list", "medication plan",
    "discharge prescription", "discharge prescriptions",
)

_CARE_PLAN_DOMAIN_CUES = frozenset({
    "restriction", "restrictions", "precaution", "precautions", "diet",
    "appointment", "appointments", "outpatient", "clinic", "clinics",
})
_CARE_PLAN_DOMAIN_PHRASES = (
    "follow up", "followup", "warning sign", "warning signs", "red flag", "red flags",
    "clinic visit", "clinic visits", "activity restriction", "activity restrictions",
    "diet instruction", "diet instructions", "when to return", "return precautions",
)

_LAB_DOMAIN_CUES = frozenset({
    "lab", "labs", "laboratory", "laboratories", "panel", "panels", "analyte",
    "analytes", "trend", "trends", "trajectory", "trajectories", "abnormal",
})
_LAB_DOMAIN_PHRASES = ("reference range", "reference ranges", "within range")

_CHART_DOMAIN_CUES = frozenset({
    "diagnosis", "diagnoses", "note", "notes", "course", "summary", "summarize",
    "summarise", "summarizing", "summarising", "admitted", "admission", "admissions",
    "hospitalization", "hospitalisation", "chart", "stay",
})

DOMAIN_TOOLS: dict[str, frozenset[str]] = {
    DOMAIN_MEDICATIONS: frozenset({
        "discharge_medications", "rag_search", "rag_search_sections"}),
    DOMAIN_CARE_PLAN: frozenset({"rag_search", "rag_search_sections"}),
    DOMAIN_RISK: frozenset({
        "predict_readmission", "get_lab_trends", "rag_search", "rag_search_sections"}),
    DOMAIN_LABS: frozenset({"get_lab_trends", "rag_search"}),
    DOMAIN_CHART: frozenset({"rag_search", "rag_search_sections"}),
    DOMAIN_LITERATURE: LITERATURE_QUESTION_TOOLS,
}


def _domain_text(question: str) -> str:
    """The question lower-cased to word runs, without the composed admission sentence."""
    text = " " + re.sub(r"[^a-z0-9]+", " ", words_of(question).lower()) + " "
    return text


def _names(text: str, tokens: frozenset[str], phrases: tuple[str, ...]) -> bool:
    return (any(f" {token} " in text for token in tokens)
            or any(phrase in text for phrase in phrases))


def question_domains(question: str, intent: str | None = None) -> frozenset[str]:
    """Every subject this question names, as domain names."""
    text = _domain_text(question)
    domains: set[str] = set()
    if not text.strip():
        return frozenset()
    if _names(text, _MEDICATION_DOMAIN_CUES, _MEDICATION_DOMAIN_PHRASES):
        domains.add(DOMAIN_MEDICATIONS)
    if _names(text, _CARE_PLAN_DOMAIN_CUES, _CARE_PLAN_DOMAIN_PHRASES):
        domains.add(DOMAIN_CARE_PLAN)
    if (names_an_analyte(question)
            or _names(text, _LAB_DOMAIN_CUES, _LAB_DOMAIN_PHRASES)):
        domains.add(DOMAIN_LABS)
    if mentions_readmission(question) or intent in {"risk", "risk_driver"}:
        domains.add(DOMAIN_RISK)
    if asks_for_literature(question) or intent == "literature":
        domains.add(DOMAIN_LITERATURE)
    if _names(text, _CHART_DOMAIN_CUES, ()):
        domains.add(DOMAIN_CHART)
    return frozenset(domains)


def narrow_to_domains(allowed: frozenset[str],
                      domains: frozenset[str]) -> frozenset[str]:
    """`allowed` reduced to the tools one domain can use, when the question names one."""
    if len(domains) != 1:
        return allowed
    preferred = DOMAIN_TOOLS.get(next(iter(domains)))
    if not preferred:
        return allowed
    narrowed = allowed & preferred
    return narrowed or allowed


RESULT_KEPT_TOOLS: frozenset[str] = frozenset(
    {"predict_readmission", "get_lab_trends", "search_literature"})

OUTCOME_VERIFIED: str = "verified"
OUTCOME_VERIFIED_EMPTY: str = "verified_empty"
OUTCOME_EXTRACTION_DEGRADED: str = "extraction_degraded"

EXTERNAL_TOOL: str = "search_literature"

ONCE_PER_TURN_TOOLS: frozenset[str] = frozenset({
    "rag_search", "rag_search_sections", "get_lab_trends", "discharge_medications",
    "predict_readmission",
})

ONCE_PER_TRANSCRIPT_TOOLS: frozenset[str] = frozenset({
    "rag_search_sections", "get_lab_trends", "discharge_medications",
    "predict_readmission",
})

FULL_FETCH_UNFILTERED_TOOLS: frozenset[str] = frozenset({"get_lab_trends"})

TOOL_LABELS = {
    "predict_readmission": "Reading the Risk Model",
    "rag_search": "Searching the Discharge Notes",
    "rag_search_sections": "Reading the Note Sections",
    "discharge_medications": "Reading the Discharge Medications",
    "search_literature": "Searching the Literature",
    "get_lab_trends": "Reading the Lab Trajectories",
    "get_admission_profile": "Reading the Admission Profile",
}


LABEL_UNKNOWN_TOOL = "Consulting a Tool"


LABEL_RESULT_FAILED = "The Tool Did Not Respond"


LABEL_RESULT_RISK = "Read the Risk Score"


LABEL_RESULT_PASSAGES = "Read the Note Passages"


LABEL_RESULT_SECTIONS = "Read the Note Sections"


LABEL_RESULT_MEDICATIONS = "Read the Discharge Medications"


LABEL_RESULT_LITERATURE = "Read the Articles"


LABEL_RESULT_LABS = "Read the Lab Trajectories"


RESULT_LABELS = {
    "predict_readmission": LABEL_RESULT_RISK,
    "rag_search": LABEL_RESULT_PASSAGES,
    "rag_search_sections": LABEL_RESULT_SECTIONS,
    "discharge_medications": LABEL_RESULT_MEDICATIONS,
    "search_literature": LABEL_RESULT_LITERATURE,
    "get_lab_trends": LABEL_RESULT_LABS,
}


RESULT_NOUNS = {
    "rag_search": "Note Passage",
    "rag_search_sections": "Note Section",
    "search_literature": "Literature Record",
    "get_lab_trends": "Lab Trajectory",
}


RESULT_NOUN_FALLBACK = "Result"
