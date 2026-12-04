"""Section parsing for MIMIC-IV discharge notes.

Why this module exists
----------------------
Discharge notes are semi-structured: a sequence of named sections
("Social History:", "Brief Hospital Course:", ...) whose bodies are free text.
Most of what follows depends on knowing where those boundaries fall.

  * The redaction probe (A1) needs per-section content, so it can report which
    sections are actually usable instead of one meaningless whole-note number.
  * Concept tagging (A3) scopes some concepts to specific sections - clinician
    hedging only counts in Discharge Condition and Brief Hospital Course, where
    a clinician is assessing the patient, not in Discharge Instructions, which
    are saturated with conditional boilerplate aimed at the patient.
  * Chunking (guide section 4) uses sections as the natural chunk boundary, so a
    retrieved passage can be cited as "Social History" rather than as
    "characters 8100-8600".

The bug this module is designed not to repeat
---------------------------------------------
The obvious implementation is one regex per section: start at the header, stop
at the next line that *looks like* a header.

    r"(?s)\\nSocial History:\\n(.*?)\\n[A-Z][A-Za-z ]{2,40}:"

That is wrong, and it was wrong here. MIMIC's Social History contains sub-fields
on their own lines - "Marital status:", "Tobacco:", "Alcohol:", "Occupation:" -
and every one of them matches the "looks like a header" shape. The section
truncates at the first sub-field, so a note whose first line is a redaction
placeholder but which has real content below reads as fully redacted. It
produced a confident, wrong, and conveniently alarming redaction rate.

The fix is to split only on headers we recognise. `KNOWN_HEADINGS` is an
explicit allowlist. A line that matches the generic heading shape but is absent
from that list is *recorded* and otherwise ignored, so it stays part of the
enclosing section's body where it belongs.

That trades one failure mode for a milder one: a real section header we forgot
to list gets absorbed into the preceding section rather than splitting it. So
`ParsedNote` reports `unknown_headings` and `coverage`, and the A1 probe
aggregates both across the corpus. A forgotten header then shows up as a ranked,
countable item instead of as silence. Under-splitting is also the safer error
for a gate: it dilutes sections rather than truncating them.

Dependencies
------------
Pure standard library, deliberately. This module is imported both by the harness
venv (numpy 1.26, xgboost) and by the medspaCy venv (numpy 2.x), so it must not
drag either one in.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

# --- canonical section names -------------------------------------------------
# Call sites refer to sections by these constants, never by raw heading text, so
# that adding an alias never means touching a call site.

NAME = "name"
UNIT_NO = "unit_no"
ADMISSION_DATE = "admission_date"
DISCHARGE_DATE = "discharge_date"
DATE_OF_BIRTH = "date_of_birth"
SEX = "sex"
SERVICE = "service"
ALLERGIES = "allergies"
ATTENDING = "attending"
CHIEF_COMPLAINT = "chief_complaint"
MAJOR_PROCEDURE = "major_procedure"
HISTORY_OF_PRESENT_ILLNESS = "history_of_present_illness"
REVIEW_OF_SYSTEMS = "review_of_systems"
PAST_MEDICAL_HISTORY = "past_medical_history"
PAST_SURGICAL_HISTORY = "past_surgical_history"
SOCIAL_HISTORY = "social_history"
FAMILY_HISTORY = "family_history"
PHYSICAL_EXAM = "physical_exam"
PERTINENT_RESULTS = "pertinent_results"
BRIEF_HOSPITAL_COURSE = "brief_hospital_course"
MEDICATIONS_ON_ADMISSION = "medications_on_admission"
MEDICATIONS_ON_TRANSFER = "medications_on_transfer"
DISCHARGE_MEDICATIONS = "discharge_medications"
DISCHARGE_DISPOSITION = "discharge_disposition"
# The diagnosis the patient was admitted with, and the diagnosis they left with, are two
# different statements about two different moments — and for a `/ehr` summary they answer
# two different questions. They shared one key until 2026-11-03, so a note that documented
# both produced one section whose heading said whichever came first, and a note documenting
# only an admission diagnosis was labelled as if it were a discharge diagnosis.
ADMISSION_DIAGNOSIS = "admission_diagnosis"
DISCHARGE_DIAGNOSIS = "discharge_diagnosis"
DISCHARGE_CONDITION = "discharge_condition"
DISCHARGE_INSTRUCTIONS = "discharge_instructions"
DISCHARGE_SUMMARY = "discharge_summary"
FOLLOWUP_INSTRUCTIONS = "followup_instructions"
FACILITY = "facility"
# Sections the cohort audit (2026-11-03, all 87 notes) found as top-level headings and that
# had no key of their own: they were absorbed into whichever section preceded them, which
# is how an operative complication ended up inside the hospital course and a pathology
# report inside the procedure list.
COMPLICATIONS = "complications"
CONSULTS = "consults"
ASSESSMENT_AND_PLAN = "assessment_and_plan"
PATHOLOGY = "pathology"
INFECTIONS = "infections"
TRANSFUSIONS = "transfusions"
INDICATIONS = "indications"

# The clinical sections a discharge summary draws on, in the order it cites them.
# Defined here, beside the vocabulary it is drawn from, because three layers read it:
# the serving tool that returns the passages, the agent's routing table that declares
# what a summary covers, and the chunker that checks the summary's sections are all
# indexed. A second copy in any of them would let the others disagree about the same
# concept.
#
# It moved here from `chunking.py` (2026-10-13). The agent's image ships this module
# and deliberately does not ship the chunker, so a constant the agent needs could not
# live with the index sets: importing it from there failed at container start, and
# Cloud Run served the previous revision because of it.
#
# `discharge_medications` and `discharge_summary` are deliberately absent. A medications
# list has its own command, and the summary is defined as these four high-signal
# sections (UX Phase 1, 2026-10-12). The names are the parser's, not the document's:
# `hospital_course` is stored as `brief_hospital_course`, and `discharge_diagnoses` as
# `discharge_diagnosis`, because a section name is part of every chunk id in the search
# index.
SUMMARY_SECTIONS = (
    "history_of_present_illness",
    "brief_hospital_course",
    "discharge_diagnosis",
    "discharge_instructions",
)

# Headings that introduce each section. Written as they read; normalisation
# below makes matching case- and punctuation-insensitive, so "Follow-Up
# Instructions" and "followup instructions" both land on FOLLOWUP_INSTRUCTIONS.
KNOWN_HEADINGS: dict[str, tuple[str, ...]] = {
    NAME: ("Name",),
    UNIT_NO: ("Unit No", "Medical Record Number", "MRN"),
    ADMISSION_DATE: ("Admission Date", "Date of Admission"),
    DISCHARGE_DATE: ("Discharge Date", "Date of Discharge"),
    DATE_OF_BIRTH: ("Date of Birth", "DOB"),
    SEX: ("Sex",),
    SERVICE: ("Service",),
    ALLERGIES: ("Allergies", "Allergy", "Allergies to"),
    ATTENDING: ("Attending", "Attending Physician"),
    CHIEF_COMPLAINT: (
        "Chief Complaint",
        # MTSamples uses the reason for admission as its opening statement.
        "Reason for Admission",
        # The cohort audit (2026-11-03): a transfer note states its reason the same way.
        "Reason for Transfer",
    ),
    MAJOR_PROCEDURE: (
        "Major Surgical or Invasive Procedure",
        "Major Surgical or Invasive Procedures",
        # MTSamples procedures sections (deliberate: a procedures block is the
        # closest thing these notes have to the major-procedure line).
        "Procedure",
        "Procedures",
        "Procedures Performed",
        "Operations Performed",
        "Principal Procedure",
        "Principal Procedures",
        "Procedure Performed During This Hospitalization",
        "Procedures During This Hospitalization",
        "Procedures During Hospitalization",
        "Operations and Procedures",
        # The operative-record vocabulary, from the cohort audit (2026-11-03). These were
        # unrecognised, so an operative block was absorbed into whatever preceded it and
        # the operation the admission was FOR arrived inside another section's body.
        "Operation",
        "Operations",
        "Operation Performed",
        "Operative Procedure",
        "Operative Procedures",
        "Procedure Performed",
        "Procedures Done",
        "Operation and Procedure",
    ),
    HISTORY_OF_PRESENT_ILLNESS: (
        "History of Present Illness", "HPI",
        # MTSamples opens its narrative with a bare "History:"/"Brief History:"
        # (or a plain "History of Illness:"). Deliberate: the body is the HPI
        # narrative, not a structured past-medical-history block.
        "History",
        "History of Illness",
        "Brief History",
        "Brief History of Present Illness",
        "Current History",
    ),
    REVIEW_OF_SYSTEMS: ("Review of Systems", "ROS"),
    PAST_MEDICAL_HISTORY: (
        "Past Medical History", "PMH",
        "Past History",
        "Past Medical/Family/Social History",
        "Past Medical, Family, Social History",
        # The cohort audit (2026-11-03): a comorbidity list, whatever moment it names.
        "Secondary Diagnoses Prior to Hospitalization",
        "Postop Comorbidities",
    ),
    PAST_SURGICAL_HISTORY: (
        "Past Surgical History",
        "Surgical History",
    ),
    SOCIAL_HISTORY: ("Social History",),
    FAMILY_HISTORY: ("Family History",),
    PHYSICAL_EXAM: (
        "Physical Exam",
        "Physical Examination",
        "Admission Exam",
        "Admission Physical Exam",
        "Discharge Exam",
        "Discharge Physical Exam",
        # MTSamples discharge-focused physical exam headings.
        "Discharge Physical Examination",
        "Physical Examination at the Time of Discharge",
        "Physical Examination on Discharge",
        # The cohort audit (2026-11-03).
        "Admission Physical",
        "Admission Physical Examination",
    ),
    PERTINENT_RESULTS: (
        "Pertinent Results", "Pertinent Labs",
        # MTSamples laboratory blocks are the pertinent-results equivalent.
        "Laboratory Data",
        "Laboratory Studies",
        "Laboratory",
        "Pertinent Laboratories",
        "Discharge Labs",
        "Laboratories on Admission",
        "Significant Labs and X-Rays",
        "Additional Laboratory Studies",
        # The cohort audit (2026-11-03). `Findings` belongs here rather than in a section
        # of its own: in these notes it heads the reading that supports the diagnosis.
        "Laboratory Findings",
        "Laboratory Values",
        "Laboratory Tests",
        "Laboratory at Discharge",
        "Admission Labs",
        "Pertinent Laboratory Data",
        "Significant Lab and X-Ray",
        "Predischarge Laboratory Findings",
        "Laboratory Data and Diagnostic Studies",
        "Diagnostic Data",
        "Findings",
    ),
    BRIEF_HOSPITAL_COURSE: (
        "Brief Hospital Course", "Hospital Course",
        "Course in the Hospital",
        "History and Hospital Course",
        "Brief Hospital Course Summary",
        "Brief Summary of Hospital Course",
        # MTSamples: "Course on Admission" is the admission hospital course.
        "Course on Admission",
        # The cohort audit (2026-11-03): eleven further forms of the same block.
        "Course in Hospital",
        "Hospital Course and Treatment",
        "Hospital Course Summary",
        "Brief History of Hospital Course",
        "Brief H&P and Hospital Course",
        "History of Present Illness and Hospital Course",
    ),
    MEDICATIONS_ON_ADMISSION: ("Medications on Admission",),
    # A transfer medication list is neither the admission list nor the discharge
    # list, and folding it into either would relabel drugs the patient arrived on as
    # drugs they left on — a clinical error the grid would then present as fact. It
    # gets its own section so the text is kept and labelled, rather than being
    # dropped as an unrecognised heading (added 2026-10-13, from MT-2789-DS).
    # Retrieval will not surface it until the index is rebuilt: the chunk ids carry
    # the section, so a section the index was not built with is unreachable.
    MEDICATIONS_ON_TRANSFER: ("Medications on Transfer",),
    DISCHARGE_MEDICATIONS: (
        "Discharge Medications",
        # MTSamples: a bare "Medications:" in a discharge summary is the
        # discharge list (admission meds are labelled "Medications on
        # Admission:" and hit MEDICATIONS_ON_ADMISSION instead).
        "Medications",
        "Medications on Discharge",
        "Home Medications",
        "New Medications",
        "Current Medications",
        "Medications and Advice on Discharge",
        "Discharge Medications/Instructions",
        # The cohort audit (2026-11-03): the singular form.
        "Discharge Medication",
    ),
    DISCHARGE_DISPOSITION: (
        "Discharge Disposition",
        # MTSamples heading for where the patient went on discharge.
        "Disposition",
    ),
    ADMISSION_DIAGNOSIS: (
        # Everything that states what the patient arrived with. Kept apart from
        # DISCHARGE_DIAGNOSIS (2026-11-03): a summary that reads only one of them is
        # reading a different moment, and folding the two together meant a note's
        # admission and final diagnoses competed for one key.
        "Admission Diagnosis",
        "Admission Diagnoses",
        "Admitting Diagnosis",
        "Admitting Diagnoses",
        "Diagnosis at Admission",
        "Diagnosis on Admission",
        "Diagnoses on Admission",
        "Preoperative Diagnosis",
        "Preoperative Diagnoses",
        "Preliminary Diagnoses",
        "Transfer Diagnoses",
    ),
    DISCHARGE_DIAGNOSIS: (
        "Discharge Diagnosis", "Discharge Diagnoses",
        "Diagnoses on Discharge",
        "Postoperative Diagnosis",
        "Postoperative Diagnoses",
        "Primary Discharge Diagnoses",
        "Secondary Discharge Diagnoses",
        "Additional Discharge Diagnoses",
        "Final Diagnosis",
        "Final Diagnoses",
        "Final Diagnosis/Reason for Admission",
        # MTSamples lists secondary and primary diagnoses; with no moment named they are
        # the document's own diagnosis block.
        "Secondary Diagnosis",
        "Secondary Diagnoses",
        "Primary Diagnoses",
        "Primary Diagnosis",
        "Principal Diagnosis",
        "Diagnosis",
        "Diagnoses",
    ),
    DISCHARGE_CONDITION: (
        "Discharge Condition",
        "Condition",
        "Condition on Discharge",
        "Conditions on Discharge",
        "Condition Upon Discharge",
        "Condition at Discharge",
        "Condition of Patient on Discharge",
        "Condition of the Patient at Discharge",
    ),
    DISCHARGE_INSTRUCTIONS: (
        "Discharge Instructions",
        # MTSamples discharge plan/instructions equivalents. Deliberate: a
        # "Discharge Plan:" block is a plan of care (meds, diet, activity,
        # followup) — instructions content, not a condition statement.
        "Discharge Plan",
        "Additional Instructions",
        "Special Instructions",
        "Instructions to Patient",
        "Discharge Diet",
        "Discharge Activities",
        "Physical Activity",
        "Recommendations",
        "Discharge Instructions/Medications",
        # MTSamples 2788-style long-form header (site alias already knows it;
        # adopting it here means parse_note/chunking treat it as discharge
        # instructions instead of burying it inside another section).
        "Instructions Given to the Patient at the Time of Discharge",
        # The cohort audit (2026-11-03). `Transfer Instructions` is the same kind of
        # content at a unit boundary: what the receiving team must do.
        "Instructions",
        "Discharge Instructions and Medications",
        "Transfer Instructions",
    ),
    DISCHARGE_SUMMARY: (
        "Discharge Summary",
        "Discharge Summaries",
        # The cohort audit (2026-11-03): document-level headers. A note that opens with
        # "HISTORY AND PHYSICAL:" or "CLINICAL RESUME:" is naming the document it is,
        # not a section of it — the sections below still split on their own headings.
        "History and Physical",
        "Brief History and Physical",
        "Clinical Resume",
        "Admission Summary",
        "Hospital Summary",
        "Summary",
    ),
    FOLLOWUP_INSTRUCTIONS: (
        "Followup Instructions", "Follow-up Instructions",
        # MTSamples followup headings (plural/abbreviated forms).
        "Followup",
        "Follow Up",
        "Follow-Up",
        "Followup Appointments",
        "Instructions for Followup",
        # The cohort audit (2026-11-03).
        "Follow-Up Appointment",
        "Discharge Followup",
        "Discharge Followup Planning",
    ),
    FACILITY: ("Facility",),
    # --- sections the cohort audit found with no key of their own (2026-11-03) --------
    COMPLICATIONS: (
        # A top-level block in these notes, typically sitting between OPERATIVE
        # PROCEDURES and COURSE ON ADMISSION. Unrecognised, it was absorbed into the
        # procedure list, so "COMPLICATIONS: None." read as part of the operation.
        "Complications",
    ),
    CONSULTS: (
        "Consultations",
        "Consults",
        "Consult",
        "Consulting Services",
    ),
    ASSESSMENT_AND_PLAN: (
        # The SOAP plan of an assessment note, and the imaging impression where a note
        # carries one as a block.
        "Plan",
        "Assessment",
        "Assessment and Discharge Plan",
        "Assessment and Plan",
        "Impression",
    ),
    PATHOLOGY: (
        "Pathology",
        "Pathology Report",
        "Surgical Pathology",
    ),
    INFECTIONS: (
        "Infections",
        "Infection",
    ),
    TRANSFUSIONS: (
        "Blood Transfusions",
        "Blood Transfusion",
        "Transfusions",
    ),
    INDICATIONS: (
        "Indications for the Surgery",
        "Indications for Surgery",
        "Indications",
    ),
}

# A line that could be a heading: starts a line, a handful of words, then a
# colon. Matching this is necessary but not sufficient - see module docstring.
# The first character must be a letter, which excludes numbered list items
# ("1. Diabetes: controlled") without needing a special case.
_HEADING_RE = re.compile(
    r"^[ \t]*([A-Za-z][A-Za-z0-9 /&'\-.]{1,60}?)[ \t]*:",
    re.MULTILINE,
)

# A full line that is exactly a known heading with NO trailing colon. Used for
# the MTSamples numbered-list format ("DISCHARGE DIAGNOSES\n1. ...") where a
# recognised heading carries no colon and _HEADING_RE would miss it.
_BARE_HEADING_RE = re.compile(
    r"^[ \t]*([A-Za-z][A-Za-z0-9 /&'\-]{1,60})[ \t]*$",
    re.MULTILINE,
)

# Runs of underscores are MIMIC's de-identification placeholder.
_PLACEHOLDER_RE = re.compile(r"_{2,}")

_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")


def _normalise_heading(heading: str) -> str:
    """Fold a raw heading to its lookup key: lowercase, alphanumerics only.

    "Follow-Up  Instructions" and "follow up instructions" both fold to
    "follow up instructions".
    """
    return _NON_ALNUM_RE.sub(" ", heading.lower()).strip()


def _build_lookup() -> dict[str, str]:
    """Invert KNOWN_HEADINGS into {normalised heading: canonical name}.

    Raises on a duplicate alias. Two sections claiming one heading would make
    parsing depend on dict ordering, which is exactly the kind of quiet
    arbitrariness this module exists to avoid.
    """
    lookup: dict[str, str] = {}
    for canonical, headings in KNOWN_HEADINGS.items():
        for heading in headings:
            key = _normalise_heading(heading)
            if key in lookup and lookup[key] != canonical:
                raise ValueError(
                    f"heading {heading!r} is claimed by both "
                    f"{lookup[key]!r} and {canonical!r}"
                )
            lookup[key] = canonical
    return lookup


_HEADING_LOOKUP = _build_lookup()


@dataclass(frozen=True)
class Section:
    """One parsed section.

    `start` and `end` are offsets into the *normalised* note text (line endings
    folded to "\\n"), spanning the heading through the end of the body.
    """

    name: str
    heading: str
    body: str
    start: int
    end: int


@dataclass(frozen=True)
class ParsedNote:
    """The result of parsing one note.

    `unknown_headings` and `coverage` exist so that a parse failure is loud.
    A note that comes back with no sections and 0.0 coverage is visibly broken;
    a corpus-wide tally of unknown headings tells us which real headings are
    missing from KNOWN_HEADINGS.
    """

    sections: tuple[Section, ...]
    unknown_headings: tuple[str, ...]
    coverage: float
    length: int

    def get(self, name: str) -> Section | None:
        """First section with this canonical name, or None.

        "First" matters for headings that legitimately repeat: a note often
        carries both an admission and a discharge physical exam. Use `get_all`
        when the distinction matters.
        """
        for section in self.sections:
            if section.name == name:
                return section
        return None

    def get_all(self, name: str) -> tuple[Section, ...]:
        return tuple(s for s in self.sections if s.name == name)

    def body(self, name: str, default: str = "") -> str:
        """Body text of the first matching section, or `default` if absent."""
        section = self.get(name)
        return section.body if section is not None else default

    def __contains__(self, name: object) -> bool:
        return any(s.name == name for s in self.sections)


def parse_note(
    text: str,
    *,
    extra_headings: Mapping[str, Sequence[str]] | None = None,
) -> ParsedNote:
    """Split a discharge note into its named sections.

    Only headings in KNOWN_HEADINGS (plus optional `extra_headings`) split the
    text. Heading-shaped lines that are not recognised are collected into
    `unknown_headings` and left inside the body of the section that contains
    them.
    """
    if not text:
        return ParsedNote(sections=(), unknown_headings=(), coverage=0.0, length=0)

    lookup = _HEADING_LOOKUP
    if extra_headings:
        lookup = dict(_HEADING_LOOKUP)
        for canonical, headings in extra_headings.items():
            for heading in headings:
                lookup.setdefault(_normalise_heading(heading), canonical)

    # Fold line endings first so that offsets and the "^" anchor agree.
    normalised = text.replace("\r\n", "\n").replace("\r", "\n")

    known: list[tuple[re.Match[str], str]] = []
    unknown: list[str] = []
    seen_spans: list[tuple[int, int]] = []
    for match in _HEADING_RE.finditer(normalised):
        raw = match.group(1).strip()
        canonical = lookup.get(_normalise_heading(raw))
        if canonical is None:
            unknown.append(raw)
        else:
            known.append((match, canonical))
            seen_spans.append((match.start(), match.end()))

    # Second pass for the numbered-list format: a full line that is exactly a
    # known heading (no colon) is a heading — but only when the line is fully
    # uppercase, the shape MTSamples actually uses ("DISCHARGE DIAGNOSES").
    # Mixed-case aliases ("History", "Medications", "Follow Up") occur as
    # ordinary lines of prose; treating them as headings split sections at
    # arbitrary body lines. Unknown bare lines stay in the surrounding body,
    # preserving the allowlist design.
    for match in _BARE_HEADING_RE.finditer(normalised):
        if any(match.start() < end and match.end() > start
               for start, end in seen_spans):
            continue
        raw = match.group(1).strip()
        if raw != raw.upper():
            continue
        canonical = lookup.get(_normalise_heading(raw))
        if canonical is None:
            continue
        known.append((match, canonical))
        seen_spans.append((match.start(), match.end()))
    known.sort(key=lambda mc: mc[0].start())

    sections: list[Section] = []
    for index, (match, canonical) in enumerate(known):
        body_start = match.end()
        # The section runs to the next *recognised* heading, not the next
        # heading-shaped line. This is the whole point of the module.
        if index + 1 < len(known):
            body_end = known[index + 1][0].start()
        else:
            body_end = len(normalised)
        sections.append(
            Section(
                name=canonical,
                heading=match.group(1).strip(),
                body=normalised[body_start:body_end].strip(),
                start=match.start(),
                end=body_end,
            )
        )

    covered = sum(s.end - s.start for s in sections)
    coverage = covered / len(normalised) if normalised else 0.0

    return ParsedNote(
        sections=tuple(sections),
        unknown_headings=tuple(unknown),
        coverage=coverage,
        length=len(normalised),
    )


@dataclass(frozen=True)
class RedactionProfile:
    """How much real content survives de-identification in a piece of text.

    MIMIC replaces identifiers with runs of underscores. A section can be
    entirely placeholders ("Social History:\\n___"), entirely absent, or - the
    case the old regex missed - mostly placeholders with real content around
    them ("Marital status: Married\\nTobacco: ___").

    `informative_chars` counts alphanumeric characters that remain once the
    placeholder runs are removed, which is the only one of the three numbers
    that tells us whether the text is worth embedding.
    """

    chars: int
    placeholders: int
    informative_chars: int

    @property
    def is_empty(self) -> bool:
        return self.chars == 0

    @property
    def is_placeholder_only(self) -> bool:
        """Text exists, but every scrap of content in it was redacted."""
        return self.chars > 0 and self.informative_chars == 0


def redaction_profile(text: str) -> RedactionProfile:
    """Measure surviving content in `text`."""
    stripped = text.strip()
    if not stripped:
        return RedactionProfile(chars=0, placeholders=0, informative_chars=0)

    placeholders = len(_PLACEHOLDER_RE.findall(stripped))
    without_placeholders = _PLACEHOLDER_RE.sub(" ", stripped)
    informative = sum(1 for ch in without_placeholders if ch.isalnum())

    return RedactionProfile(
        chars=len(stripped),
        placeholders=placeholders,
        informative_chars=informative,
    )


_ABBREVIATIONS: frozenset[str] = frozenset({
    "mr.", "mrs.", "ms.", "dr.", "prof.", "sr.", "jr.", "st.",
    "p.o.", "p.r.n.", "b.i.d.", "t.i.d.", "q.i.d.", "q.d.", "i.v.", "i.m.", "s.c.",
    "q.h.", "q.12h.", "q.8h.", "q.6h.", "q.4h.", "q.24h.", "q.48h.",
    "e.g.", "i.e.", "vs.", "approx.", "no.", "fig.", "ref.",
})
_ABBREV_TAIL_RE = re.compile(r"([A-Za-z](?:[A-Za-z0-9.]*[A-Za-z0-9])?)\.$")
_DOTTED_INITIALISM_RE = re.compile(r"(?:[A-Za-z]\.)+")
_ET_AL_RE = re.compile(r"\bet\s+al\.$", re.IGNORECASE)


def _looks_like_abbreviation(text: str, stop: int) -> bool:
    """Whether the token ending at `stop` is an abbreviation rather than a sentence end."""
    tail = text[:stop + 1]
    if _ET_AL_RE.search(tail):
        return True
    match = _ABBREV_TAIL_RE.search(tail)
    if not match:
        return False
    token = match.group(1)
    if len(token) == 1 and token.isalpha():
        return True
    dotted = f"{token.lower()}."
    return dotted in _ABBREVIATIONS or bool(_DOTTED_INITIALISM_RE.fullmatch(dotted))


def split_sentence_spans(text: str) -> list[tuple[int, int]]:
    """Return `(start, end)` spans for sentences without breaking decimals or abbreviations."""
    if not text:
        return []
    spans: list[tuple[int, int]] = []
    start = 0
    index = 0
    length = len(text)
    while index < length:
        char = text[index]
        if char not in ".!?":
            index += 1
            continue
        if char == "." and 0 < index < length - 1 \
                and text[index - 1].isdigit() and text[index + 1].isdigit():
            index += 1
            continue
        following = index + 1
        while following < length and text[following] in " \t\n":
            following += 1
        if following >= length:
            break
        if not (text[following].isupper() or text[following].isdigit()
                or text[following] in "\"*'"):
            index += 1
            continue
        if char == "." and _looks_like_abbreviation(text, index):
            index += 1
            continue
        segment = text[start:index + 1]
        if segment.strip():
            leading = len(segment) - len(segment.lstrip())
            trailing = len(segment) - len(segment.rstrip())
            spans.append((start + leading, index + 1 - trailing))
        start = following
        index = following
    tail = text[start:]
    if tail.strip():
        leading = len(tail) - len(tail.lstrip())
        trailing = len(tail) - len(tail.rstrip())
        spans.append((start + leading, length - trailing))
    return spans


def split_sentences(text: str) -> list[str]:
    """Split text into sentences without breaking decimals, initials, or clinical abbreviations."""
    if not text:
        return []
    return [text[start:end] for start, end in split_sentence_spans(text)]
