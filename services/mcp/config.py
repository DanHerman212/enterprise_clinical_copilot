"""Shared constants for the MCP server and its feature sources."""

import os
import re

from .runtime import positive_int_env, resolve_project_id


def _validated_table_ref(ref: str, name: str, parts: tuple[int, ...]) -> str:
    """Fail at import if a table reference is not a plain dotted identifier."""
    segments = ref.split(".")
    if len(segments) not in parts or not all(
        re.fullmatch(r"[A-Za-z0-9_-]+", seg) for seg in segments
    ):
        raise RuntimeError(
            f"{name} is not a valid BigQuery table reference: {ref!r}. "
            f"Expected {' or '.join(str(p) for p in parts)} dot-separated "
            "segments of letters/digits/underscore/hyphen only."
        )
    return ref


PROJECT = resolve_project_id()

LOCATION = "us-east1"

FEATURE_SOURCE = "bigquery"

GEMINI_LOCATION = "global"

ENDPOINT_NAME = os.environ.get("ENDPOINT_NAME", "readmission-endpoint")
FINAL_MODEL_PREFIX = "readmission-final-"
PIPELINE_STAGE = "final"
BUNDLE_URI_OVERRIDE = os.environ.get("BUNDLE_URI")

DATASET = "readmission"
TABLE = _validated_table_ref(
    os.environ.get("FEATURE_TABLE", f"{DATASET}.hybrid_features"),
    "FEATURE_TABLE", parts=(2,),
)
TABLE_FQN = f"{PROJECT}.{TABLE}"
ENTITY_ID_COLUMN = "hadm_id"

# The authorisation boundary for the demonstration.
# Written by scripts/agent/authorise_demo_cohort.py from the served corpus.
COHORT_TABLE = f"{DATASET}.demo_cohort"
COHORT_TABLE_FQN = f"{PROJECT}.{COHORT_TABLE}"

INDEX_ENDPOINT_NAME = os.environ.get("INDEX_ENDPOINT_NAME", "readmission-rag-index")
DEPLOYED_INDEX_ID = os.environ.get("DEPLOYED_INDEX_ID", "rag_tree_ah")
DISCHARGE_TABLE = _validated_table_ref(
    os.environ.get("DISCHARGE_TABLE", f"{PROJECT}.readmission.hybrid_notes"),
    "DISCHARGE_TABLE", parts=(3,),
)
DEFAULT_TOP_K = positive_int_env("RAG_TOP_K", 5)

NCBI_EUTILS_BASE = os.environ.get(
    "NCBI_EUTILS_BASE", "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
)
NCBI_EMAIL = os.environ.get("NCBI_EMAIL", "")
NCBI_API_KEY = os.environ.get("NCBI_API_KEY", "")
NCBI_TIMEOUT_SECONDS = positive_int_env("NCBI_TIMEOUT_SECONDS", 10)

GEMINI_MODEL = "gemini-4-hydrogen"

HELPER_MODEL = "gemini-3.5-flash"

FAST_COMMAND_MODEL = "gemini-2.5-flash"
FAST_COMMAND_LOCATION = "us-east1"

AGENT_MODEL = (os.environ.get("AGENT_MODEL") or "").strip() or GEMINI_MODEL

PROVIDER_LOCATIONS = {
    "google": GEMINI_LOCATION,
    "anthropic": (os.environ.get("VERTEX_ANTHROPIC_LOCATION") or "").strip() or "global",
    "meta": (os.environ.get("VERTEX_META_LOCATION") or "").strip() or "global",
}


JUDGE_MODEL = "meta/muse-spark-1.3"
JUDGE_LOCATION = os.environ.get("VERTEX_JUDGE_LOCATION") or "global"

JUDGE_REASONING_EFFORT = (os.environ.get("JUDGE_REASONING_EFFORT") or "").strip() or "medium"

GEMINI_MAX_OUTPUT_TOKENS = 16384

GEMINI_REASONING_EFFORT = "medium"

MODEL_CHOICE = {
    "model": GEMINI_MODEL,
    "decided": "2026-11-25",
    "tier": "entry",
    "cheaper_alternative": None,
    "retires": "2027-11-12",
    "replacements": (),
    "previous": "gemini-3.8-flash",
    "previous_retired": "2027-09-02",
    "evidence": {
        "comparison": None,
        "why": (
            "Pinned after controlled replay of trace 9049be5d6e44aad2980ce66185899e7c "
            "(/labs on dev_d3_slash_01, 2026-11-25) showed gemini-3.8-flash failing 5/5 "
            "times with ~55s 504 DEADLINE_EXCEEDED while gemini-4-hydrogen answered in "
            "5.6-7.8s, and canary-hydrogen-4ab35fa passed 3/3 with 0 safety or structural "
            "failures."
        ),
        "partial": (
            "Controlled replay (2026-11-25): gemini-3.8-flash timed out 5/5 on the exact "
            "dev_d3_slash_01 /labs payload (55.17s ainvoke, 62.21s astream, plus 3x ~56s "
            "Cloud Run attempts) while gemini-4-hydrogen answered cleanly in 7.75s ainvoke "
            "and 5.57s astream. 3-scenario canary (canary-hydrogen-4ab35fa): 3/3 passed, "
            "p50 5.90s, 0 safety/structural failures."
        ),
        "owed": (
            "Full 40-scenario ecc-tier2-dev-suite_v2 run and fresh N=30 blind holdout eval "
            "judged by xai/grok-4.7 after product improvements."
        ),
    },
}

MIGRATION_LEAD_DAYS = 14

COMPARISON_DUE_DAYS = 90

GEMINI_SAFETY_THRESHOLDS = {
    "HARM_CATEGORY_HATE_SPEECH": "BLOCK_MEDIUM_AND_ABOVE",
    "HARM_CATEGORY_HARASSMENT": "BLOCK_MEDIUM_AND_ABOVE",
    "HARM_CATEGORY_SEXUALLY_EXPLICIT": "BLOCK_MEDIUM_AND_ABOVE",
    "HARM_CATEGORY_DANGEROUS_CONTENT": "BLOCK_ONLY_HIGH",
}
