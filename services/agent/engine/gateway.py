"""Google Gemini Vertex gateway: model registry, call profiles, client cache, and error mapping."""

from __future__ import annotations

import collections
import logging
import os
import threading
import weakref
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence

from services.mcp.runtime import timeout_chain
from shared import model_outcomes

logger = logging.getLogger(__name__)

GEMINI_LOCATION = "global"
GEMINI_MODEL = "gemini-4-hydrogen"
HELPER_MODEL = "gemini-3.5-flash"
FAST_COMMAND_LOCATION = "us-east1"
FAST_COMMAND_MODEL = "gemini-2.5-flash"
AGENT_MODEL = (os.environ.get("AGENT_MODEL") or "").strip() or GEMINI_MODEL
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
            "(controlled replay of /labs, 2026-11-25) showed gemini-3.8-flash failing 5/5 "
            "times with ~55s 504 DEADLINE_EXCEEDED while gemini-4-hydrogen answered in "
            "5.6-7.8s, and canary-hydrogen-4ab35fa passed 3/3 with 0 safety or structural "
            "failures."
        ),
        "partial": (
            "Controlled replay (2026-11-25): gemini-3.8-flash timed out 5/5 on a controlled "
            "replay of /labs payload (55.17s ainvoke, 62.21s astream, plus 3x ~56s "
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

MODEL_TIMEOUT_SECONDS = timeout_chain().model
MODEL_MAX_RETRIES = 1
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

DEFAULT_PROFILE_NAME = GEMINI_MODEL

CALL_PROFILE_DEFAULT = "default"
CALL_PROFILE_LOW = "low"
CALL_PROFILE_MINIMAL = "minimal"
CALL_PROFILE_ZERO = "zero"
CALL_PROFILE_EXTRACTION = "extraction"
THINKING_LOW = "low"
THINKING_MINIMAL = "minimal"

RETIRED_MODELS: dict[str, str] = {
    "gemini-3.1-flash-lite": (
        "retired on 2026-11-13 (Sprint 04b): it was the only profile that accepted a "
        "minimal thinking level and it is no longer in the registry. Use "
        f"{DEFAULT_PROFILE_NAME}, which is the default pin."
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

_LEVEL_TO_EFFORT: dict[str, str] = {
    "minimal": EFFORT_EXTRACTION,
    "low": EFFORT_EXTRACTION,
    "medium": EFFORT_SERVED,
    "high": EFFORT_SERVED,
}
_SUPPORTED_THINKING_LEVELS: frozenset[str] = frozenset(_LEVEL_TO_EFFORT)


class GatewayUnavailable(RuntimeError):
    """Raised when a model cannot be constructed or served."""


class UnsupportedLevel(ValueError):
    """Raised when an unmapped `thinking_level` value is passed to a `CallProfile`."""

    def __init__(self, key: str, value: Any, profile_: "ModelProfile") -> None:
        accepted = ", ".join(sorted(_SUPPORTED_THINKING_LEVELS)) if key == "thinking_level" else "none"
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
    construction = {
        EFFORT_SERVED: {"reasoning_effort": served},
        EFFORT_EXTRACTION: {"reasoning_effort": extraction},
    }
    per_call: dict[str, Mapping[str, Any]] = {}
    if call is not None:
        per_call[EFFORT_EXTRACTION] = {"thinking_level": call}
    return construction, per_call


PROFILES: dict[str, ModelProfile] = {}


def _build_registry(
    google_location: str, served_effort: str, extraction_effort: str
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
        location=FAST_COMMAND_LOCATION,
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
    PROFILES.update(
        _build_registry(
            google_location=GEMINI_LOCATION,
            served_effort=GEMINI_REASONING_EFFORT,
            extraction_effort=EXTRACTION_REASONING_EFFORT,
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


def construction_parameters(profile_: ModelProfile, effort: str) -> dict[str, Any]:
    return dict(
        profile_.construction.get(effort)
        or profile_.construction.get(EFFORT_SERVED)
        or {}
    )


def call_parameters(profile_: ModelProfile, effort: str) -> dict[str, Any]:
    return dict(profile_.call.get(effort) or {})


@dataclass(frozen=True)
class CallProfile:
    """Canonical per-call thinking, JSON mode, and token configuration."""

    name: str
    thinking_level: str | None = None
    thinking_budget: int | None = None
    max_output_tokens: int | None = None
    json_mode: bool = False
    effort: str | None = None
    extra: Mapping[str, Any] = field(default_factory=dict)
    fallback_effort: str = EFFORT_EXTRACTION


CALL_PROFILES: dict[str, CallProfile] = {
    CALL_PROFILE_DEFAULT: CallProfile(name=CALL_PROFILE_DEFAULT),
    CALL_PROFILE_LOW: CallProfile(name=CALL_PROFILE_LOW, thinking_level=THINKING_LOW),
    CALL_PROFILE_MINIMAL: CallProfile(name=CALL_PROFILE_MINIMAL, thinking_level=THINKING_MINIMAL),
    CALL_PROFILE_ZERO: CallProfile(name=CALL_PROFILE_ZERO, thinking_budget=0),
    CALL_PROFILE_EXTRACTION: CallProfile(
        name=CALL_PROFILE_EXTRACTION, effort=EFFORT_EXTRACTION, json_mode=True
    ),
}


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
    effort = str(GEMINI_REASONING_EFFORT or "").strip()
    return effort or None


def _is_gemini_3(profile_: ModelProfile) -> bool:
    return profile_.family == GOOGLE and profile_.name.startswith(("gemini-3", "gemini-4"))


def call_profile_parameters(
    profile_: ModelProfile, call_profile_: CallProfile, *, fallback: bool = False
) -> dict[str, Any]:
    """Resolve Gemini wire kwargs (`thinking_level`, `thinking_budget`, MIME, tokens) for a `CallProfile`."""
    out: dict[str, Any] = {}
    if call_profile_.extra:
        out.update(call_profile_.extra)
    if call_profile_.max_output_tokens is not None:
        out["max_output_tokens"] = call_profile_.max_output_tokens
    if fallback:
        out.update(construction_parameters(profile_, call_profile_.fallback_effort))
        return out
    if call_profile_.json_mode and profile_.json_mode == "mime":
        out["response_mime_type"] = "application/json"
    if call_profile_.effort is not None:
        out.update(call_parameters(profile_, call_profile_.effort))
    elif call_profile_.thinking_level is not None:
        level = call_profile_.thinking_level
        if level not in _SUPPORTED_THINKING_LEVELS:
            raise UnsupportedLevel("thinking_level", level, profile_)
        if profile_.family == GOOGLE and _is_gemini_3(profile_):
            out["thinking_level"] = level
    elif (
        call_profile_.thinking_budget is not None
        and profile_.family == GOOGLE
        and not _is_gemini_3(profile_)
    ):
        out["thinking_budget"] = call_profile_.thinking_budget
    return out


def _coerce_call_profile(
    spec: CallProfile | str | Mapping[str, Any], profile_: ModelProfile
) -> CallProfile:
    """Normalize a `CallProfile`, profile name, or semantic/parameter mapping into one `CallProfile`."""
    if isinstance(spec, CallProfile):
        return spec
    if isinstance(spec, str):
        return call_profile(spec)
    effort: str | None = None
    json_mode = False
    max_output_tokens: int | None = None
    thinking_budget: int | None = None
    extra: dict[str, Any] = {}
    for key, value in spec.items():
        if key == "effort":
            effort = str(value)
        elif key == "json_mode":
            json_mode = bool(value)
        elif key == "response_mime_type" and value == "application/json":
            json_mode = True
        elif key == "max_output_tokens":
            max_output_tokens = value
        elif key == "thinking_budget":
            thinking_budget = value
        elif key == "thinking_level":
            mapped = _LEVEL_TO_EFFORT.get(str(value))
            if mapped is None:
                raise UnsupportedLevel(key, value, profile_)
            effort = mapped
        else:
            extra[key] = value
    return CallProfile(
        name="custom",
        effort=effort,
        json_mode=json_mode,
        max_output_tokens=max_output_tokens,
        thinking_budget=thinking_budget,
        extra=extra,
    )


def bind_profile(model: Any, profile_or_request: CallProfile | str | Mapping[str, Any]) -> Any:
    """Bind a `CallProfile` (or compatible parameter spec) onto `model` if it supports `.bind(...)`."""
    binder = getattr(model, "bind", None)
    if binder is None:
        return model
    profile_ = profile_for(model)
    cp = _coerce_call_profile(profile_or_request, profile_)
    resolved = call_profile_parameters(profile_, cp)
    if getattr(model, "gateway_profile", None) is not None and resolved:
        inner = getattr(model, "_primary", model)
        resolved = {k: v for k, v in resolved.items() if getattr(inner, k, None) != v}
    return binder(**resolved) if resolved else model


def budget_refused(exc: BaseException) -> bool:
    """Return True if an HTTP 400-class error specifically rejected a thinking level/budget."""
    if classify_error(exc) != CONTENT:
        return False
    text = f"{type(exc).__name__} {exc}".lower()
    return "thinking" in text or "budget" in text or "reasoning" in text


class _BudgetFallback:
    """Wraps a Gemini client to fall back once to construction-level effort on level refusal."""

    def __init__(
        self,
        primary: Any,
        rebuild: Callable[[], Any],
        profile_: ModelProfile,
        *,
        bound_tools: tuple[tuple[Any, ...], dict[str, Any]] | None = None,
    ) -> None:
        self._primary = primary
        self._rebuild = rebuild
        self._fallback: Any = None
        self._fallback_lock = threading.Lock()
        self.gateway_profile = profile_
        self._bound_tools: tuple[tuple[Any, ...], dict[str, Any]] | None = bound_tools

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
            bound_tools=self._bound_tools,
        )

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> "_BudgetFallback":
        return _BudgetFallback(
            self._primary.bind_tools(tools, **kwargs),
            lambda: self._fallback_client().bind_tools(tools, **kwargs),
            self.gateway_profile,
            bound_tools=(tuple(tools), dict(kwargs)),
        )

    def with_config(self, config: Any = None, **kwargs: Any) -> "_BudgetFallback":
        if not callable(getattr(self._primary, "with_config", None)):
            return self
        return _BudgetFallback(
            self._primary.with_config(config, **kwargs),
            lambda: self._fallback_client().with_config(config, **kwargs),
            self.gateway_profile,
            bound_tools=self._bound_tools,
        )

    async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> Any:
        try:
            return await _invoke(self._primary, messages, config, kwargs)
        except Exception as exc:  # noqa: BLE001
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
        except Exception as exc:  # noqa: BLE001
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
        GEMINI_SAFETY_THRESHOLDS if safety_profile == SAFETY_SERVED else CLINICAL_SAFETY_SETTINGS
    )
    is_gemini_4 = profile_.name.startswith("gemini-4")
    # Preserve Gemini 4's native sampling (`temperature=None`) on served turns while keeping
    # extraction and legacy Flash/Pro models pinned to deterministic `temperature=0`.
    temperature: float | None = (
        None if (is_gemini_4 and safety_profile == SAFETY_SERVED) else 0
    )
    parameters: dict[str, Any] = {
        "model": profile_.wire_model,
        "project": config.PROJECT,
        "location": profile_.location,
        "vertexai": True,
        "temperature": temperature,
        "max_output_tokens": GEMINI_MAX_OUTPUT_TOKENS,
        **construction_parameters(profile_, effort),
        "max_retries": MODEL_MAX_ATTEMPTS,
        "timeout": MODEL_TIMEOUT_SECONDS,
        "safety_settings": dict(safety),
    }
    if extra and "thinking_level" in extra:
        parameters.pop("reasoning_effort", None)
    parameters.update(extra or {})
    if is_gemini_4:
        parameters.setdefault("include_thoughts", safety_profile == SAFETY_SERVED)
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
        GEMINI_LOCATION,
        GEMINI_REASONING_EFFORT,
        GEMINI_MAX_OUTPUT_TOKENS,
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


_load_registry()
