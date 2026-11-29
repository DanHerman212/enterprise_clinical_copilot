"""Resolve the active serving bundle and cache its feature order manifest."""

import json
import threading
from functools import lru_cache

from ...config import (
    BUNDLE_URI_OVERRIDE,
    FINAL_MODEL_PREFIX,
    LOCATION,
    PIPELINE_STAGE,
    PROJECT,
)

_MANIFEST_LOCK = threading.RLock()


@lru_cache(maxsize=1)
def _discover_locked() -> str:
    if BUNDLE_URI_OVERRIDE:
        return BUNDLE_URI_OVERRIDE.rstrip("/")

    from google.cloud import aiplatform

    aiplatform.init(project=PROJECT, location=LOCATION)
    models = [
        m for m in aiplatform.Model.list(order_by="create_time desc")
        if m.display_name.startswith(FINAL_MODEL_PREFIX)
        and (m.labels or {}).get("stage") == PIPELINE_STAGE
    ]
    if not models:
        raise RuntimeError(
            f"No pipeline-registered '{FINAL_MODEL_PREFIX}*' model found in "
            f"{PROJECT}/{LOCATION} (stage={PIPELINE_STAGE}); run the training "
            "pipeline or set BUNDLE_URI to override."
        )
    return models[0].gca_resource.artifact_uri.rstrip("/")


def bundle_uri() -> str:
    """Return GCS directory of the active serving bundle."""
    with _MANIFEST_LOCK:
        return _discover_locked()


@lru_cache(maxsize=1)
def _load_manifest_locked() -> dict:
    from google.cloud import storage

    uri = _discover_locked()
    bucket_name, _, prefix = uri[len("gs://"):].partition("/")
    blob = storage.Client(project=PROJECT).bucket(bucket_name).blob(f"{prefix}/manifest.json")
    return json.loads(blob.download_as_text())


def manifest() -> dict:
    """Read and cache manifest.json from GCS."""
    with _MANIFEST_LOCK:
        return _load_manifest_locked()


def feature_order() -> list[str]:
    return manifest()["feature_order"]
