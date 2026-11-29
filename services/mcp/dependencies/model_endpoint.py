"""Thread-safe cached Vertex endpoint lookup and retry wrapper."""

from functools import lru_cache
import inspect
import threading
import time
from typing import Any

from google.api_core import exceptions as google_exceptions

from ..config import ENDPOINT_NAME, LOCATION, PROJECT

PREDICT_TIMEOUT_SECONDS = 8.0

TRANSIENT_PREDICT_ERRORS: tuple[type[BaseException], ...] = (
    google_exceptions.ServiceUnavailable,
    google_exceptions.DeadlineExceeded,
    google_exceptions.InternalServerError,
)

_ENDPOINT_LOCK = threading.Lock()


@lru_cache(maxsize=1)
def _lookup_endpoint() -> Any:
    from google.cloud import aiplatform

    aiplatform.init(project=PROJECT, location=LOCATION)
    for ep in aiplatform.Endpoint.list(order_by="create_time desc"):
        if ep.display_name == ENDPOINT_NAME:
            return ep
    raise RuntimeError(
        f"No endpoint with display_name={ENDPOINT_NAME!r} in {PROJECT}/{LOCATION}. "
        "It may have been torn down; redeploy with mlops/serving/deploy_cpr.py."
    )


def endpoint() -> Any:
    """Return the cached readmission Vertex endpoint."""
    with _ENDPOINT_LOCK:
        return _lookup_endpoint()


def _reset_endpoint() -> None:
    with _ENDPOINT_LOCK:
        _lookup_endpoint.cache_clear()


endpoint.cache_clear = _reset_endpoint


def _predict_call(ep: Any, instance: dict[str, float | None]) -> Any:
    """Call `ep.predict` with a bounded RPC timeout when the signature accepts it."""
    try:
        params = inspect.signature(ep.predict).parameters
    except (TypeError, ValueError):
        return ep.predict(instances=[instance])
    accepts_timeout = "timeout" in params or any(
        param.kind == inspect.Parameter.VAR_KEYWORD for param in params.values()
    )
    if accepts_timeout:
        return ep.predict(instances=[instance], timeout=PREDICT_TIMEOUT_SECONDS)
    return ep.predict(instances=[instance])


def predict_one(instance: dict[str, float | None]) -> tuple[dict[str, Any], str]:
    """Run one named-feature prediction and return (prediction, deployed_model_id)."""
    last: BaseException | None = None
    for pause in (0.0, 0.5, 1.5):
        if pause:
            time.sleep(pause)
            endpoint.cache_clear()
        try:
            response = _predict_call(endpoint(), instance)
        except TRANSIENT_PREDICT_ERRORS as exc:
            last = exc
            continue
        if not response.predictions:
            raise RuntimeError("Endpoint returned a response with no predictions.")
        return response.predictions[0], getattr(response, "deployed_model_id", "") or ""
    raise last if last is not None else RuntimeError("Endpoint prediction failed.")
