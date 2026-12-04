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
