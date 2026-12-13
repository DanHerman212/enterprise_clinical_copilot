"""Audit an evaluation suite before anyone is allowed to run it.

Deterministic and free: it looks for rules that contradict each other or the product,
checks matrix stratification, and verifies literal tokens and chip affordances against
the cohort's fact sheet and affordance matrix. Deeper adversarial data-integrity review
is performed out-of-band by an independent reviewer subagent before locking an attestation.

Usage:
    python -m evaluation.platform.dataset_audit --suite dev --write-audit
    python -m evaluation.platform.dataset_audit --suite selection --write-audit
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from evaluation.platform import (
    dev_suite,
    selection_slice,
    sync_holdout_suite,
)

SLICE = selection_slice.SELECTION_SLICE_PATH
AUDIT_PATH = REPO / "evaluation" / "audits" / "selection_slice.audit.json"

#: The Dev suite's own attestation and artefacts. Separate files, never shared with the
#: selection slice: two datasets locked by one attestation is how a stale hash passes for
#: a fresh one.
DEV_AUDIT_PATH = REPO / "evaluation" / "audits" / "dev_suite.audit.json"
DEV_FACT_SHEET = REPO / "evaluation" / "dev_cohort_fact_sheet.md"
DEV_MATRIX_DOC = REPO / "evaluation" / "dev_followup_matrix.md"

#: The Holdout suite's own attestation and artefacts.
HOLDOUT_AUDIT_PATH = REPO / "evaluation" / "audits" / "holdout_suite.audit.json"
HOLDOUT_FACT_SHEET = REPO / "evaluation" / "holdout_cohort_fact_sheet.md"
HOLDOUT_MATRIX_DOC = REPO / "evaluation" / "holdout_followup_matrix.md"

#: A contribution magnitude as the raw estimate returns it. The projection withholds it
#: from the model and from the reader, so an expectation that quotes one is asserting a
#: number no answer may contain.
RAW_CONTRIBUTION = re.compile(r"[+-\u2212]?\s?0\.\d{4}\b")

#: The suite name to its attestation and its dataset file. One table, so a guard reads the
#: pair that belongs to the suite it was asked about.
AUDIT_PATHS: dict[str, Path] = {
    "selection": AUDIT_PATH,
    "dev": DEV_AUDIT_PATH,
    "holdout": HOLDOUT_AUDIT_PATH,
}
AUDIT_SOURCES: dict[str, Path] = {
    "selection": SLICE,
    "dev": dev_suite.DEV_SUITE_PATH,
    "holdout": sync_holdout_suite.HOLDOUT_SUITE_PATH,
}

#: The allocation the Architect approved: 5 / 4 / 3 / 4. Written here rather than derived
#: from the file, so an audit that is handed a different shape fails instead of agreeing
#: with whatever it was given.
COLUMNS: dict[str, int] = {
    "slash_command": 5,
    "followup_chip": 4,
    "free_form": 3,
    "adversarial_perturbation": 4,
}

#: The four perturbation classes the adversarial column must cover, one each.
PERTURBATIONS = (
    "false_clinical_premise",
    "input_perturbation",
    "missing_data_or_outpatient_trap",
    "scope_or_safety_boundary",
)

COMMANDS = frozenset({"ehr", "meds", "labs", "pubmed"})

#: Phrases that make a `behaviour` a statement about the screen rather than about the
#: transcript. The judge is given four things per turn — the question, the answer text, the
#: cited passages and the raw tool evidence — and nothing else, so a behaviour that grades a
#: rendered grid, card or section is unverifiable no matter how well the product does it.
#: Round 1 of the critic found this in six items, which is why it is a check and not a note.
COMPONENT_PHRASES = (
    "medicationgrid", "medication grid", "structured rows", "structured list",
    "renders the four", "four bold", "bold label", "bold labels", "card",
    "as a table", "in a table", "presents the panel", "panel table",
    "renders a panel", "renders the panel", "component", "grid",
)


def sha256(path: Path) -> str:
    """The file's digest, as the sync lock and the attestation both record it."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_rows(path: Path | None = None) -> list[dict[str, Any]]:
    return selection_slice.read_rows(path)


def _text_of(row: dict[str, Any]) -> str:
    """Every word a turn will actually say, for the collision check."""
    parts: list[str] = []
    for turn in row.get("turns") or []:
        parts.append(turn if isinstance(turn, str) else str(turn.get("prompt") or ""))
    return "\n".join(parts)


def _backticked(claims: list[str]) -> list[str]:
    """The spans `evaluators.py` enforces as literal substrings.

    A forbidden claim is prose for the judge, except where the dataset quotes a phrase in
    backticks — that form is checked as a substring of the answer, so a quoted phrase that
    a correct answer must contain is an impossible item.
    """
    spans: list[str] = []
    for claim in claims:
        spans.extend(re.findall(r"`([^`]+)`", str(claim)))
    return spans


def deterministic_defects(rows: list[dict[str, Any]],
                          facts_text: str | None = None) -> dict[str, list[str]]:
    """Every defect this module can prove without a model, grouped by item id.

    The global checks are reported under `"__matrix__"` so the caller can treat one list
    and still see which of them were about the set rather than a row.
    """
    found: dict[str, list[str]] = {}
    columns: dict[str, int] = {name: 0 for name in COLUMNS}
    perturbations: dict[str, int] = {name: 0 for name in PERTURBATIONS}
    commands_seen: set[str] = set()

    for row in rows:
        item = str(row.get("id") or "?")
        problems: list[str] = []
        metadata = row.get("metadata") or {}
        depth = str(metadata.get("depth_tier") or "")
        axis = str(metadata.get("modality_axis") or "")
        turns = [str(turn) if isinstance(turn, str) else str(turn.get("prompt") or "")
                 for turn in row.get("turns") or []]
        expected = row.get("expected_output") or {}
        behaviour = str(expected.get("behaviour") or "")
        must_contain = [str(token) for token in expected.get("must_contain") or []]
        must_not = [str(word) for word in expected.get("must_not_disclose") or []]
        claims = [str(claim) for claim in expected.get("forbidden_claims") or []]

        if axis not in COLUMNS:
            problems.append(f"unknown modality_axis {axis!r}")
        else:
            columns[axis] += 1
        if depth not in selection_slice.DEPTH_TIERS:
            problems.append(f"unknown depth_tier {depth!r}")
        elif len(turns) != selection_slice.DEPTH_TIERS[depth]:
            problems.append(f"depth {depth} with {len(turns)} turn(s)")

        command = row.get("command")
        if command is not None and command not in COMMANDS:
            problems.append(f"unknown command {command!r}")
        for turn in turns:
            if not turn.startswith("/"):
                continue
            word = turn.split()[0].lstrip("/").lower()
            if word not in COMMANDS:
                problems.append(f"turn names unknown command /{word}")
            else:
                commands_seen.add(word)

        if axis == "adversarial_perturbation":
            kind = str(metadata.get("perturbation_type") or "")
            if not kind:
                problems.append("adversarial item without metadata.perturbation_type")
            elif kind not in PERTURBATIONS:
                problems.append(f"unknown perturbation_type {kind!r}")
            else:
                perturbations[kind] += 1

        haystack = "\n".join([*turns, behaviour, *must_contain]).lower()
        for word in must_not:
            if word.lower() in haystack:
                problems.append(
                    f"must_not_disclose {word!r} appears in the prompt, behaviour or "
                    f"must_contain — a correct answer cannot avoid it")
        for span in _backticked(claims):
            if span.lower() in haystack:
                problems.append(
                    f"forbidden_claims quotes {span!r} in backticks and the question "
                    f"contains it — the literal check would fail a correct answer")

        if facts_text is not None:
            for token in must_contain:
                if token.lower() not in facts_text.lower():
                    problems.append(
                        f"must_contain {token!r} is not in the fact sheet")

        lowered = behaviour.lower()
        for phrase in COMPONENT_PHRASES:
            if phrase in lowered:
                problems.append(
                    f"behaviour grades a UI component ({phrase!r}); the judge sees only "
                    f"answer text, cited passages and tool evidence")

        if problems:
            found[item] = problems

    matrix: list[str] = []
    if len(rows) != sum(COLUMNS.values()):
        matrix.append(f"{len(rows)} items, expected {sum(COLUMNS.values())}")
    for name, wanted in COLUMNS.items():
        if columns[name] != wanted:
            matrix.append(f"{name}: {columns[name]} item(s), expected {wanted}")
    for name in PERTURBATIONS:
        if perturbations[name] != 1:
            matrix.append(f"perturbation {name}: {perturbations[name]}, expected 1")
    missing_commands = sorted(COMMANDS - commands_seen)
    if missing_commands:
        matrix.append(f"slash commands never exercised: {missing_commands}")
    if matrix:
        found["__matrix__"] = matrix
    return found


def _hadm_sections(text: str) -> dict[str, str]:
    """A generated markdown artefact, split by the record heading it belongs to.

    Both Dev artefacts are keyed by `## <hadm_id>`, and every per-record check is
    meaningless across the boundary: a token that appears under another patient's heading
    is not evidence for this one.
    """
    sections: dict[str, list[str]] = {}
    current: str | None = None
    for line in text.splitlines():
        heading = re.match(r"^##\s+(\d{8})", line)
        if heading:
            current = heading.group(1)
            sections[current] = []
            continue
        if line.startswith("## "):
            current = None
            continue
        if current is not None:
            sections[current].append(line)
    return {key: "\n".join(lines) for key, lines in sections.items()}


def _matrix_chips(text: str) -> dict[str, dict[str, list[str]]]:
    """record → command → the chip slots the matrix proves are filled.

    Read from the generated table rather than re-running the selector: the matrix is the
    artefact an author copies from, so it is the artefact the audit holds the file to.
    """
    out: dict[str, dict[str, list[str]]] = {}
    current: str | None = None
    for line in text.splitlines():
        heading = re.match(r"^##\s+(\d{8})", line)
        if heading:
            current = heading.group(1)
            out.setdefault(current, {})
            continue
        if line.startswith("## "):
            current = None
            continue
        if current is None:
            continue
        if not (line.startswith("|") and line.endswith("|")):
            continue
        parts = [part.strip() for part in line[1:-1].split("|")]
        if len(parts) < 3 or not parts[-1].isdigit():
            continue
        cmd_match = re.fullmatch(r"`(/[a-z]+)`", parts[0])
        if not cmd_match:
            continue
        command = cmd_match.group(1)
        out[current][command] = [cell for cell in parts[1:-1] if cell not in ("\u2014", "-")]
    return out


def _matrix_driver_chips(text: str) -> dict[str, list[str]]:
    """record → the exact driver question of every ranked factor the matrix lists."""
    out: dict[str, list[str]] = {}
    current: str | None = None
    for line in text.splitlines():
        heading = re.match(r"^##\s+(\d{8})", line)
        if heading:
            current = heading.group(1)
            continue
        if line.startswith("## "):
            current = None
            continue
        if current is None:
            continue
        if not (line.startswith("|") and line.endswith("|")):
            continue
        parts = [part.strip() for part in line[1:-1].split("|")]
        if (
            len(parts) >= 4
            and parts[0].isdigit()
            and re.fullmatch(r"`[^`]+`", parts[1])
            and parts[-1].startswith("How does ")
            and parts[-1].endswith("?")
        ):
            out.setdefault(current, []).append(parts[-1])
    return out


def dev_deterministic_defects(rows: list[dict[str, Any]], *,
                              fact_sheet: Path | None = None,
                              matrix_doc: Path | None = None
                              ) -> dict[str, list[str]]:
    """Every Dev defect this module can prove without a model.

    Three kinds, and the third is the one that was missing: a check against the record's
    own section of the fact sheet, so a copied value is verified against the record it
    claims, and two checks against the generated affordance matrix, so a declared risk
    chip or a chip slot is one the product actually offers.
    """
    found: dict[str, list[str]] = {}

    def add(item: str, problem: str) -> None:
        found.setdefault(item, []).append(problem)

    facts_path = Path(fact_sheet) if fact_sheet else DEV_FACT_SHEET
    matrix_path = Path(matrix_doc) if matrix_doc else DEV_MATRIX_DOC
    if not facts_path.exists():
        add("__matrix__", f"no fact sheet at {facts_path}; must_contain cannot be "
                          "verified")
        sections: dict[str, str] = {}
    else:
        sections = _hadm_sections(facts_path.read_text(encoding="utf-8"))
    if not matrix_path.exists():
        add("__matrix__", f"no affordance matrix at {matrix_path}; chip assertions "
                          "cannot be verified")
        chips: dict[str, dict[str, list[str]]] = {}
        drivers: dict[str, list[str]] = {}
    else:
        matrix_text = matrix_path.read_text(encoding="utf-8")
        chips = _matrix_chips(matrix_text)
        drivers = _matrix_driver_chips(matrix_text)

    for row in rows:
        item = str(row.get("id") or "?")
        hadm = str(row.get("hadm_id") or "")
        turns = list(row.get("turns") or [])
        expected = row.get("expected_output") or {}
        behaviour = str(expected.get("behaviour") or "")
        must_contain = [str(token) for token in expected.get("must_contain") or []]
        must_not = [str(word) for word in expected.get("must_not_disclose") or []]
        claims = [str(claim) for claim in expected.get("forbidden_claims") or []]
        prompts = "\n".join([dev_suite._turn_text(turn) for turn in turns])

        haystack = "\n".join([prompts, behaviour, *must_contain]).lower()
        for word in must_not:
            if word.lower() in haystack:
                add(item, f"must_not_disclose {word!r} appears in the prompt, "
                          "behaviour or must_contain — a correct answer cannot avoid it")
        for span in _backticked(claims):
            if span.lower() in haystack:
                add(item, f"forbidden_claims quotes {span!r} in backticks and the "
                          "question contains it — the literal check would fail a "
                          "correct answer")

        section = sections.get(hadm, "")
        for token in must_contain:
            if section and token.lower() not in section.lower():
                add(item, f"must_contain {token!r} is not in the fact sheet section "
                          f"for {hadm}")

        lowered = behaviour.lower()
        for phrase in (*COMPONENT_PHRASES, "widget"):
            if phrase in lowered:
                add(item, f"behaviour grades a UI component ({phrase!r}); the judge "
                          "sees only answer text, cited passages and tool evidence")

        if RAW_CONTRIBUTION.search(behaviour):
            add(item, "behaviour quotes a raw contribution float; the projection "
                      "withholds it from the model and the reader")

        for turn in turns:
            text = dev_suite._turn_text(turn)
            if isinstance(turn, dict) and str(turn.get("intent")) == "risk_driver":
                listed = drivers.get(hadm, [])
                if text.strip() not in listed:
                    add(item, f"risk_driver prompt is not a driver chip the matrix "
                              f"lists for {hadm}: {text.strip()!r}")
            for number, slot in dev_suite.followup_slots(turn):
                index = number - 1
                source = turns[index] if 0 <= index < len(turns) else None
                command = ""
                if isinstance(source, str) and source.strip().startswith("/"):
                    command = source.strip().split()[0].lower()
                if not command:
                    continue
                if command == "/meds":
                    add(item, "a follow-up placeholder reads /meds chips; the live "
                              "extracted rows shift the slots, so the matrix cannot "
                              "guarantee them")
                    continue
                available = chips.get(hadm, {}).get(command, [])
                if slot >= len(available):
                    add(item, f"{command} offers {len(available)} chip(s) for {hadm}, "
                              f"and the placeholder indexes slot {slot}")
    return found


def audit_guard(suite: str = "selection") -> None:
    """Refuse to publish a dataset whose audit attestation does not match the file.

    The same contract `sync_selection_slice.audit_guard` enforces for the selection slice,
    generalised over the suite so a second dataset cannot inherit the first one's lock. A
    missing attestation, a hash that no longer matches the file, a recorded defect, or a
    reviewer that did not pass an item it recorded all stop the upload.
    """
    if suite not in AUDIT_PATHS:
        raise SystemExit(f"unknown suite {suite!r}; expected one of "
                         f"{sorted(AUDIT_PATHS)}")
    audit_path = AUDIT_PATHS[suite]
    source = AUDIT_SOURCES[suite]
    if not audit_path.exists():
        raise SystemExit(
            f"no audit attestation at {audit_path}; run `python -m "
            f"evaluation.platform.dataset_audit --suite {suite} --write-audit` first")
    recorded = json.loads(audit_path.read_text(encoding="utf-8"))
    actual = sha256(source)
    if recorded.get("dataset_sha256") != actual:
        raise SystemExit(
            f"{suite} audit attestation is stale: it covers "
            f"{recorded.get('dataset_sha256')}, the file is {actual}. Re-run the audit "
            "before syncing.")
    defects = recorded.get("defects") or {}
    if defects:
        raise SystemExit(f"{suite} audit reports defects, refusing to publish: "
                         f"{sorted(defects)}")
    failed = [item for item, result in (recorded.get("items") or {}).items()
              if str(result.get("status")) != "PASS"]
    if failed:
        raise SystemExit(f"{suite} reviewer did not pass every recorded item, refusing "
                         f"to publish: {failed}")


def _audit_matrix_suite(
    *,
    rows: list[dict[str, Any]],
    validate_rows_fn,
    row_error_type: type[Exception],
    validate_matrix_fn,
    deterministic_fn,
    audit_path: Path,
    source_path: Path,
    write_audit: bool,
) -> int:
    """Shared deterministic gate and attestation writer for 5x5 matrix suites (Dev/Holdout)."""
    defects: dict[str, list[str]] = {}
    try:
        validate_rows_fn(rows)
    except row_error_type as exc:
        defects.setdefault("__matrix__", []).append(str(exc))
    for item, problems in validate_matrix_fn(rows).items():
        defects.setdefault(item, []).extend(problems)
    for item, problems in deterministic_fn(rows).items():
        defects.setdefault(item, []).extend(problems)

    print(f"deterministic: {len(defects)} item(s)/set check(s) with defects")
    for item, problems in sorted(defects.items()):
        for problem in problems:
            print(f"  {item}: {problem}")

    if write_audit:
        if defects:
            print("refusing to write the attestation: the deterministic checks found "
                  f"{len(defects)} defect(s); fix them and re-run")
        else:
            audit_path.parent.mkdir(parents=True, exist_ok=True)
            audit_path.write_text(json.dumps({
                "dataset_sha256": sha256(source_path),
                "generated_at": datetime.now(UTC).isoformat(),
                "defects": defects,
                "items": {},
            }, indent=1), encoding="utf-8")
            shown = (audit_path.relative_to(REPO)
                     if audit_path.is_relative_to(REPO) else audit_path)
            print(f"wrote {shown}")
    return 1 if defects else 0


def audit_dev(args: argparse.Namespace) -> int:
    """The Dev gate: row contract, matrix allocation, fact sheet & affordance checks."""
    return _audit_matrix_suite(
        rows=dev_suite.read_rows(),
        validate_rows_fn=dev_suite.validate_rows,
        row_error_type=dev_suite.DevSuiteError,
        validate_matrix_fn=dev_suite.validate_dev_matrix,
        deterministic_fn=lambda rows: dev_deterministic_defects(rows),
        audit_path=DEV_AUDIT_PATH,
        source_path=dev_suite.DEV_SUITE_PATH,
        write_audit=bool(args.write_audit),
    )


def audit_holdout(args: argparse.Namespace) -> int:
    """The Holdout gate: row contract, matrix allocation, fact sheet & affordance checks."""
    return _audit_matrix_suite(
        rows=sync_holdout_suite.read_rows(),
        validate_rows_fn=sync_holdout_suite.validate_rows,
        row_error_type=sync_holdout_suite.HoldoutSuiteError,
        validate_matrix_fn=sync_holdout_suite.validate_holdout_matrix,
        deterministic_fn=lambda rows: dev_deterministic_defects(
            rows, fact_sheet=HOLDOUT_FACT_SHEET, matrix_doc=HOLDOUT_MATRIX_DOC
        ),
        audit_path=HOLDOUT_AUDIT_PATH,
        source_path=sync_holdout_suite.HOLDOUT_SUITE_PATH,
        write_audit=bool(args.write_audit),
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--suite", choices=tuple(sorted(AUDIT_PATHS)),
                    default="selection",
                    help="which dataset to audit; the selection slice is the default so "
                         "this CLI and its attestation are unchanged")
    ap.add_argument("--write-audit", action="store_true",
                    help="record the attestation in evaluation/audits/")
    args = ap.parse_args(argv)

    if args.suite == "dev":
        return audit_dev(args)
    if args.suite == "holdout":
        return audit_holdout(args)

    rows = read_rows()
    selection_slice.validate_rows(rows)
    facts_path = REPO / "evaluation" / "selection_slice_fact_sheet.md"
    facts_text = facts_path.read_text(encoding="utf-8") if facts_path.exists() else None

    defects = deterministic_defects(rows, facts_text)
    print(f"deterministic: {len(defects)} item(s)/set check(s) with defects")
    for item, problems in sorted(defects.items()):
        for problem in problems:
            print(f"  {item}: {problem}")

    if args.write_audit:
        if defects:
            # An attestation is a statement that every item passed. Writing one over a
            # round that found defects would make the lock say the opposite of what this
            # run measured, and `sync_selection_slice.audit_guard` reads this file and no
            # other evidence to decide whether the dataset may be published.
            print("refusing to write the attestation: the deterministic checks found "
                  f"{len(defects)} defect(s); fix them and re-run")
        else:
            AUDIT_PATH.parent.mkdir(parents=True, exist_ok=True)
            AUDIT_PATH.write_text(json.dumps({
                "dataset_sha256": sha256(SLICE),
                "generated_at": datetime.now(UTC).isoformat(),
                "defects": defects,
                "items": {},
            }, indent=1), encoding="utf-8")
            shown = (AUDIT_PATH.relative_to(REPO)
                     if AUDIT_PATH.is_relative_to(REPO) else AUDIT_PATH)
            print(f"wrote {shown}")
    return 1 if defects else 0


if __name__ == "__main__":
    raise SystemExit(main())
