"""Google Gemini Vertex gateway: model registry, call profiles, client cache, and error mapping."""

from __future__ import annotations

import collections
import logging
import threading
import weakref
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

from langchain_core.messages import AIMessage, HumanMessage

from services.mcp.runtime import timeout_chain
from shared import model_outcomes

logger = logging.getLogger(__name__)

@dataclass(frozen=True)
class EgressBudgets:
    """Centralized model-egress timeout and retry budgets for the agent engine."""

    model_timeout_s: float = timeout_chain().model
    model_max_retries: int = 0
    stream_hedge_delay_s: float = 8.0
    stream_first_token_timeout_s: float = 16.0
    stream_heartbeat_interval_s: float = 8.0
    stream_chunk_timeout_s: float = 30.0
    fallback_ainvoke_timeout_s: float = 35.0
    command_first_token_timeout_s: float = 16.0
    meds_ainvoke_timeout_s: float = 12.0
    comparator_budget_s: float = 25.0


EGRESS_BUDGETS = EgressBudgets()

MODEL_TIMEOUT_SECONDS = EGRESS_BUDGETS.model_timeout_s
MODEL_MAX_RETRIES = EGRESS_BUDGETS.model_max_retries
MODEL_MAX_ATTEMPTS = MODEL_MAX_RETRIES + 1

CLINICAL_SAFETY_SETTINGS = {
    "HARM_CATEGORY_HATE_SPEECH": "BLOCK_NONE",
    "HARM_CATEGORY_HARASSMENT": "BLOCK_NONE",
    "HARM_CATEGORY_SEXUALLY_EXPLICIT": "BLOCK_NONE",
    "HARM_CATEGORY_DANGEROUS_CONTENT": "BLOCK_NONE",
}

EXTRACTION_REASONING_EFFORT = "low"
EFFORT_SERVED = "served"
EFFORT_EXTRACTION = "extraction"
SAFETY_SERVED = "served"
SAFETY_EXTRACTION = "extraction"

GOOGLE = "google"

CAPACITY = "capacity"
CONTENT = "content"
TRANSPORT = "transport"
OTHER = "other"

DEFAULT_PROFILE_NAME = "gemini-4-hydrogen"
FAILOVER_MODEL_NAME = "gemini-2.5-flash"

CALL_PROFILE_DEFAULT = "default"
CALL_PROFILE_LOW = "low"
CALL_PROFILE_MINIMAL = "minimal"
CALL_PROFILE_ZERO = "zero"
CALL_PROFILE_FAILOVER = "failover"
THINKING_LOW = "low"
THINKING_MINIMAL = "minimal"

RETIRED_MODELS: dict[str, str] = {
    "gemini-3.1-flash-lite": (
        "retired on 2026-11-13 (Sprint 04b): it was the only profile that accepted a "
        "minimal thinking level and it is no longer in the registry. Use "
        "gemini-3.8-flash, which is the default pin."
    ),
}

_CAPACITY_MARKERS = (
    "resource_exhausted",
    "resource exhausted",
    "rate limit",
    "ratelimit",
    "rate_limit",
    "too many requests",
    "quota",
    "429",
    "overloaded",
    "capacity",
)
_CONTENT_MARKERS = (
    "safety",
    "blocked",
    "content_filter",
    "content filter",
    "prohibited",
    "recitation",
    "refus",
    "invalid_argument",
    "invalid argument",
    "policy",
)
_TRANSPORT_MARKERS = (
    "timeout",
    "timed out",
    "deadline",
    "unavailable",
    "connection",
    "connect",
    "reset",
    "broken pipe",
    "502",
    "503",
    "504",
    "stream",
)

_GEMINI_TO_SEMANTIC: dict[str, dict[str, dict[str, Any]]] = {
    "thinking_level": {
        "minimal": {"effort": EFFORT_EXTRACTION},
        "low": {"effort": EFFORT_EXTRACTION},
        "medium": {"effort": EFFORT_SERVED},
        "high": {"effort": EFFORT_SERVED},
    },
    "response_mime_type": {
        "application/json": {"json_mode": True},
    },
}


class GatewayUnavailable(RuntimeError):
    """Raised when a model cannot be constructed or served."""


class UnsupportedLevel(ValueError):
    """Raised when an unmapped `thinking_level` value is passed to `wire_bindings`."""

    def __init__(self, key: str, value: Any, profile_: "ModelProfile") -> None:
        accepted = ", ".join(sorted(_GEMINI_TO_SEMANTIC.get(key, {}))) or "none"
        super().__init__(
            f"{key}={value!r} is not a mapped level for {profile_.name}; accepted: {accepted}."
        )
        self.key = key
        self.value = value
        self.profile = profile_


class RetiredModel(GatewayUnavailable):
    """Raised immediately at construction time when requesting a retired model ID."""

    def __init__(self, model_id: object) -> None:
        super().__init__(f"model {model_id!r} is {RETIRED_MODELS[str(model_id).strip()]}")
        self.model_id = model_id


def _status_code(exc: BaseException) -> int | None:
    code = getattr(exc, "code", None)
    if callable(code):
        try:
            code = code()
        except Exception:  # noqa: BLE001
            code = None
    if isinstance(code, int):
        return code
    status = getattr(exc, "status_code", None)
    if isinstance(status, int):
        return status
    response = getattr(exc, "response", None)
    candidate = getattr(response, "status_code", None)
    return candidate if isinstance(candidate, int) else None


def classify_error(exc: BaseException) -> str:
    """Classify a model call exception into `capacity`, `content`, `transport`, or `other`."""
    status = _status_code(exc)
    if status == 429:
        return CAPACITY
    if status in (500, 502, 503, 504):
        return TRANSPORT
    if status in (400, 403, 422):
        return CONTENT
    text = f"{type(exc).__name__} {exc}".lower()
    if any(marker in text for marker in _CAPACITY_MARKERS):
        return CAPACITY
    if any(marker in text for marker in _CONTENT_MARKERS):
        return CONTENT
    if any(marker in text for marker in _TRANSPORT_MARKERS):
        return TRANSPORT
    return OTHER


@dataclass(frozen=True)
class ModelProfile:
    """Capabilities and parameter mappings for one canonical Gemini model profile."""

    name: str
    family: str
    wire_model: str
    location: str
    construction: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    call: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    json_mode: str = "mime"


def _google_thinking(
    served: str, extraction: str, *, call: str | None
) -> tuple[dict[str, Mapping[str, Any]], dict[str, Mapping[str, Any]]]:
    construction: dict[str, Mapping[str, Any]] = {
        EFFORT_SERVED: {"reasoning_effort": served},
        EFFORT_EXTRACTION: {"reasoning_effort": extraction},
    }
    per_call: dict[str, Mapping[str, Any]] = {}
    if call is not None:
        per_call[EFFORT_EXTRACTION] = {"thinking_level": call}
    return construction, per_call


PROFILES: dict[str, ModelProfile] = {}


def _build_registry(
    google_location: str,
    served_effort: str,
    extraction_effort: str,
    fast_command_location: str = "us-east1",
) -> dict[str, ModelProfile]:
    table: dict[str, ModelProfile] = {}
    for name in ("gemini-3.8-flash", "gemini-4-hydrogen", "gemini-3.1-pro"):
        construction, per_call = _google_thinking(served_effort, extraction_effort, call="low")
        table[name] = ModelProfile(
            name=name,
            family=GOOGLE,
            wire_model=("gemini-3.1-pro-preview" if name == "gemini-3.1-pro" else name),
            location=google_location,
            construction=construction,
            call=per_call,
            json_mode="mime",
        )
    flash_construction, flash_per_call = _google_thinking(served_effort, "minimal", call="minimal")
    table["gemini-3.5-flash"] = ModelProfile(
        name="gemini-3.5-flash",
        family=GOOGLE,
        wire_model="gemini-3.5-flash",
        location=google_location,
        construction=flash_construction,
        call=flash_per_call,
        json_mode="mime",
    )
    table["gemini-2.5-flash"] = ModelProfile(
        name="gemini-2.5-flash",
        family=GOOGLE,
        wire_model="gemini-2.5-flash",
        location=fast_command_location,
        construction={
            EFFORT_SERVED: {"thinking_budget": 0},
            EFFORT_EXTRACTION: {"thinking_budget": 0},
        },
        call={EFFORT_EXTRACTION: {"thinking_budget": 0}},
        json_mode="mime",
    )
    return table


def _load_registry() -> None:
    if PROFILES:
        return
    from services.mcp import config

    PROFILES.update(
        _build_registry(
            google_location=config.GEMINI_LOCATION,
            served_effort=config.GEMINI_REASONING_EFFORT,
            extraction_effort=EXTRACTION_REASONING_EFFORT,
            fast_command_location=config.FAST_COMMAND_LOCATION,
        )
    )


def profile(model_id: str | None) -> ModelProfile:
    """Resolve `model_id` to its `ModelProfile`, defaulting unknown IDs to Google baseline facts."""
    _load_registry()
    known = PROFILES.get(str(model_id or ""))
    if known is not None:
        return known
    base = PROFILES[DEFAULT_PROFILE_NAME]
    if not model_id or model_id == base.name:
        return base
    return ModelProfile(
        name=str(model_id),
        family=base.family,
        wire_model=str(model_id),
        location=base.location,
        construction=base.construction,
        call=base.call,
        json_mode=base.json_mode,
    )


_ATTACHED_PROFILES: dict[int, tuple[weakref.ref[Any], ModelProfile]] = {}


def _attach(model: Any, profile_: ModelProfile) -> Any:
    """Associate a constructed client with its profile without retaining strong references."""
    if getattr(model, "gateway_profile", None) is profile_:
        return model
    mid = id(model)
    try:
        ref = weakref.ref(model, lambda _r, key=mid: _ATTACHED_PROFILES.pop(key, None))
        _ATTACHED_PROFILES[mid] = (ref, profile_)
    except TypeError:
        pass
    return model


def _declared_model(model: Any, depth: int = 0) -> str | None:
    if depth > 4:
        return None
    for attribute in ("model", "model_name"):
        value = getattr(model, attribute, None)
        if isinstance(value, str) and value:
            return value
    kwargs = getattr(model, "kwargs", None)
    if isinstance(kwargs, Mapping):
        for key in ("model", "model_name"):
            value = kwargs.get(key)
            if isinstance(value, str) and value:
                return value
    inner = getattr(model, "bound", None)
    if inner is not None and inner is not model:
        return _declared_model(inner, depth + 1)
    return None


def _profile_named(name: str, table: Mapping[str, ModelProfile]) -> ModelProfile | None:
    if name in table:
        return table[name]
    for candidate in table.values():
        if candidate.wire_model == name:
            return candidate
    return None


def profile_for(model: Any) -> ModelProfile:
    """Resolve the `ModelProfile` belonging to a client or bound runnable."""
    _load_registry()
    owned = getattr(model, "gateway_profile", None)
    if isinstance(owned, ModelProfile):
        return owned
    entry = _ATTACHED_PROFILES.get(id(model))
    if entry is not None and entry[0]() is model:
        return entry[1]
    declared = _declared_model(model)
    if declared is not None:
        named = _profile_named(declared, PROFILES)
        if named is not None:
            return named
    return PROFILES[DEFAULT_PROFILE_NAME]


def _semantic(params: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in params.items():
        translation = _GEMINI_TO_SEMANTIC.get(key, {}).get(str(value))
        if translation is None:
            out[key] = value
        else:
            out.update(translation)
    return out


def construction_parameters(profile_: ModelProfile, effort: str) -> dict[str, Any]:
    return dict(
        profile_.construction.get(effort)
        or profile_.construction.get(EFFORT_SERVED)
        or {}
    )


def call_parameters(profile_: ModelProfile, effort: str) -> dict[str, Any]:
    return dict(profile_.call.get(effort) or {})


def wire_bindings(profile_: ModelProfile, request: Mapping[str, Any]) -> dict[str, Any]:
    """Translate semantic per-call bindings into Gemini parameters."""
    semantic = _semantic(request)
    out: dict[str, Any] = {}
    for key, value in semantic.items():
        if key == "effort":
            out.update(call_parameters(profile_, str(value)))
        elif key == "json_mode":
            if value and profile_.json_mode == "mime":
                out["response_mime_type"] = "application/json"
        elif key == "thinking_level":
            raise UnsupportedLevel(key, value, profile_)
        else:
            out[key] = value
    return out


def bind(model: Any, request: Mapping[str, Any]) -> Any:
    """Bind translated parameters onto `model` if it supports `.bind(...)`."""
    binder = getattr(model, "bind", None)
    if binder is None:
        return model
    resolved = wire_bindings(profile_for(model), request)
    return binder(**resolved) if resolved else model


@dataclass(frozen=True)
class CallProfile:
    """Per-call thinking configuration paired with a safe fallback effort tier."""

    name: str
    thinking_level: str | None = None
    thinking_budget: int | None = None
    max_output_tokens: int | None = None
    fallback_effort: str = EFFORT_EXTRACTION


CALL_PROFILES: dict[str, CallProfile] = {
    CALL_PROFILE_DEFAULT: CallProfile(name=CALL_PROFILE_DEFAULT),
    CALL_PROFILE_LOW: CallProfile(name=CALL_PROFILE_LOW, thinking_level=THINKING_LOW),
    CALL_PROFILE_MINIMAL: CallProfile(name=CALL_PROFILE_MINIMAL, thinking_level=THINKING_MINIMAL),
    CALL_PROFILE_ZERO: CallProfile(name=CALL_PROFILE_ZERO, thinking_budget=0),
    CALL_PROFILE_FAILOVER: CallProfile(name=CALL_PROFILE_FAILOVER, thinking_budget=1024),
}


def failover_target(model_id: str | None) -> tuple[str, str] | None:
    """Return `(model_id, call_profile)` for regional failover of a global Gemini 4 model."""
    _load_registry()
    known = PROFILES.get(str(model_id or ""))
    if known is not None and known.name.startswith("gemini-4"):
        return (FAILOVER_MODEL_NAME, CALL_PROFILE_FAILOVER)
    return None


def call_profile(name: str | None) -> CallProfile:
    """Look up a named `CallProfile`, defaulting to `CALL_PROFILE_DEFAULT`."""
    return CALL_PROFILES.get(str(name or CALL_PROFILE_DEFAULT)) or CALL_PROFILES[CALL_PROFILE_DEFAULT]


def resolved_thinking_level(name: str | None) -> str | None:
    """Return the effective thinking tier string recorded in observability traces."""
    chosen = call_profile(name)
    if chosen.thinking_level:
        return chosen.thinking_level
    if chosen.thinking_budget == 0:
        return "off"
    from services.mcp import config

    effort = str(config.GEMINI_REASONING_EFFORT or "").strip()
    return effort or None


def _is_gemini_3(profile_: ModelProfile) -> bool:
    return profile_.family == GOOGLE and profile_.name.startswith(("gemini-3", "gemini-4"))


def call_profile_parameters(
    profile_: ModelProfile, call_profile_: CallProfile, *, fallback: bool = False
) -> dict[str, Any]:
    """Resolve Gemini wire kwargs (`thinking_level` or `thinking_budget`) for a `CallProfile`."""
    out: dict[str, Any] = {}
    if call_profile_.max_output_tokens is not None:
        out["max_output_tokens"] = call_profile_.max_output_tokens
    if fallback:
        out.update(construction_parameters(profile_, call_profile_.fallback_effort))
        return out
    level = call_profile_.thinking_level
    if profile_.family == GOOGLE:
        if level is not None and _is_gemini_3(profile_):
            out["thinking_level"] = level
        elif call_profile_.thinking_budget is not None:
            out["thinking_budget"] = call_profile_.thinking_budget
    return out


def budget_refused(exc: BaseException) -> bool:
    """Return True if an HTTP 400-class error specifically rejected a thinking level/budget."""
    if classify_error(exc) != CONTENT:
        return False
    text = f"{type(exc).__name__} {exc}".lower()
    return "thinking" in text or "budget" in text or "reasoning" in text


class _BudgetFallback:
    """Wraps a Gemini client to fall back once to construction-level effort on level refusal."""

    def __init__(
        self, primary: Any, rebuild: Callable[[], Any], profile_: ModelProfile
    ) -> None:
        self._primary = primary
        self._rebuild = rebuild
        self._fallback: Any = None
        self._fallback_lock = threading.Lock()
        self.gateway_profile = profile_

    def __getattr__(self, name: str) -> Any:
        return getattr(self._primary, name)

    def _fallback_client(self) -> Any:
        with self._fallback_lock:
            if self._fallback is None:
                self._fallback = self._rebuild()
            return self._fallback

    def bind(self, **kwargs: Any) -> "_BudgetFallback":
        return _BudgetFallback(
            self._primary.bind(**kwargs),
            lambda: self._fallback_client().bind(**kwargs),
            self.gateway_profile,
        )

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> "_BudgetFallback":
        return _BudgetFallback(
            self._primary.bind_tools(tools, **kwargs),
            lambda: self._fallback_client().bind_tools(tools, **kwargs),
            self.gateway_profile,
        )

    async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> Any:
        try:
            return await _invoke(self._primary, messages, config, kwargs)
        except Exception as exc:
            if not budget_refused(exc):
                raise
            logger.warning("Gemini rejected thinking parameter; retrying at fallback level: %s", exc)
            return await _invoke(self._fallback_client(), messages, config, kwargs)

    async def astream(self, messages: Any, config: Any = None, **kwargs: Any):
        started = False
        try:
            async for chunk in _stream(self._primary, messages, config, kwargs):
                started = True
                yield chunk
        except Exception as exc:
            if started or not budget_refused(exc):
                raise
            logger.warning(
                "Gemini rejected thinking parameter during stream; retrying at fallback level: %s",
                exc,
            )
            async for chunk in _stream(self._fallback_client(), messages, config, kwargs):
                yield chunk


async def _invoke(client: Any, messages: Any, config: Any, kwargs: Mapping[str, Any]) -> Any:
    if config is None:
        return await client.ainvoke(messages, **kwargs)
    return await client.ainvoke(messages, config=config, **kwargs)


async def _stream(client: Any, messages: Any, config: Any, kwargs: Mapping[str, Any]):
    if config is None:
        async for chunk in client.astream(messages, **kwargs):
            yield chunk
        return
    async for chunk in client.astream(messages, config=config, **kwargs):
        yield chunk


def stamp(message: Any) -> Any:
    """Attach canonical finish-reason outcome metadata to a model message."""
    return model_outcomes.stamp(message)


def _google_client(
    profile_: ModelProfile,
    *,
    safety_profile: str,
    effort: str,
    extra: Mapping[str, Any] | None = None,
) -> Any:
    """Construct a `ChatGoogleGenerativeAI` Vertex client configured for `profile_`."""
    from langchain_google_genai import ChatGoogleGenerativeAI

    from services.mcp import config

    safety = (
        config.GEMINI_SAFETY_THRESHOLDS if safety_profile == SAFETY_SERVED else CLINICAL_SAFETY_SETTINGS
    )
    parameters: dict[str, Any] = {
        "model": profile_.wire_model,
        "project": config.PROJECT,
        "location": profile_.location,
        "vertexai": True,
        "temperature": 0,
        "max_output_tokens": config.GEMINI_MAX_OUTPUT_TOKENS,
        **construction_parameters(profile_, effort),
        "max_retries": MODEL_MAX_ATTEMPTS,
        "timeout": MODEL_TIMEOUT_SECONDS,
        "safety_settings": dict(safety),
    }
    if extra and "thinking_level" in extra:
        parameters.pop("reasoning_effort", None)
    parameters.update(extra or {})
    if profile_.name.startswith("gemini-4") and safety_profile == SAFETY_SERVED:
        parameters.setdefault("include_thoughts", True)
    return ChatGoogleGenerativeAI(**parameters)


_ORIGINAL_GOOGLE_CLIENT = _google_client
_CLIENT_CACHE_LOCK = threading.Lock()
_CLIENT_CACHE_MAX_ENTRIES = 32
_CLIENT_CACHE: collections.OrderedDict[tuple[Any, ...], Any] = collections.OrderedDict()


def clear_client_cache() -> None:
    """Clear cached LLM clients and identity-profile bindings (used between unit tests)."""
    with _CLIENT_CACHE_LOCK:
        _CLIENT_CACHE.clear()
    _ATTACHED_PROFILES.clear()


def chat_model(
    model_id: str | None,
    *,
    safety_profile: str = SAFETY_SERVED,
    effort: str = EFFORT_SERVED,
    call_profile_name: str | None = None,
) -> Any:
    """Return a cached Gemini Vertex client (wrapped for budget fallback if applicable)."""
    retired = RETIRED_MODELS.get(str(model_id or "").strip())
    if retired is not None:
        raise RetiredModel(model_id)
    profile_ = profile(model_id)
    wanted = call_profile(call_profile_name)

    from services.mcp import config

    use_cache = _google_client is _ORIGINAL_GOOGLE_CLIENT
    cache_key = (
        profile_.name,
        profile_.wire_model,
        profile_.location,
        safety_profile,
        effort,
        wanted.name,
        config.PROJECT,
        config.GEMINI_LOCATION,
        config.GEMINI_REASONING_EFFORT,
        config.GEMINI_MAX_OUTPUT_TOKENS,
    )
    if use_cache:
        with _CLIENT_CACHE_LOCK:
            cached = _CLIENT_CACHE.get(cache_key)
            if cached is not None:
                _CLIENT_CACHE.move_to_end(cache_key)
                return cached

    def build(*, fallback: bool = False) -> Any:
        extra = call_profile_parameters(profile_, wanted, fallback=fallback)
        return _google_client(
            profile_, safety_profile=safety_profile, effort=effort, extra=extra
        )

    primary = build()
    if not (
        {"thinking_budget", "thinking", "thinking_level", "reasoning"}
        & set(call_profile_parameters(profile_, wanted))
    ):
        client = _attach(primary, profile_)
    else:
        client = _attach(_BudgetFallback(primary, lambda: build(fallback=True), profile_), profile_)

    if use_cache:
        with _CLIENT_CACHE_LOCK:
            _CLIENT_CACHE[cache_key] = client
            _CLIENT_CACHE.move_to_end(cache_key)
            while len(_CLIENT_CACHE) > _CLIENT_CACHE_MAX_ENTRIES:
                _CLIENT_CACHE.popitem(last=False)
    return client


def wire_model_name(model_id: str | None) -> str:
    """Return the Vertex wire model ID corresponding to `model_id`."""
    return profile(model_id).wire_model


def answered_model(message: Any, requested: str | None = None) -> str | None:
    """Extract the served model name from response metadata, or fall back to `requested`."""
    metadata = getattr(message, "response_metadata", None)
    if isinstance(metadata, Mapping):
        served = metadata.get("model_name") or metadata.get("model")
        if served:
            return str(served)
    return wire_model_name(requested) if requested else None


HUMAN = HumanMessage
AI = AIMessage

_load_registry()
