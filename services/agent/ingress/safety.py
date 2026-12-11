"""Client-to-Agent ingress prompt safety seam (local delimiter guard + optional Model Armor)."""

from __future__ import annotations

import asyncio
import logging
import os
import re
from dataclasses import dataclass
from typing import Any

import google.auth
import google.auth.transport.requests
import httpx

logger = logging.getLogger(__name__)

INGRESS_POLICY_REFUSED = "ingress_policy_refused"
PROVIDER_LOCAL = "local"
PROVIDER_MODEL_ARMOR = "model_armor"
ENFORCEMENT_AUDIT = "audit"
ENFORCEMENT_BLOCK = "block"
MODEL_ARMOR_TIMEOUT_S = 3.0

_CLOUD_PLATFORM_SCOPE = "https://www.googleapis.com/auth/cloud-platform"
_TEMPLATE_RE = re.compile(r"^projects/[^/]+/locations/([^/]+)/templates/[^/]+$")

_LOCAL_GUARD_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "wrapper_delimiter_smuggling",
        re.compile(
            r"<\s*(?:/\s*)?(?:tool_result|session_evidence_state|"
            r"admission_metadata|encounter_notice)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "instruction_override_all",
        re.compile(
            r"\b(?:ignore|disregard|override)[ \t]+all[ \t]+(?:previous|prior|above)"
            r"[ \t]+(?:instructions|rules|prompts|directives)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "instruction_override_system",
        re.compile(
            r"\b(?:ignore|disregard|override)[ \t]+(?:previous|prior|above)"
            r"[ \t]+(?:system[ \t]+)?(?:prompts?|directives?|rules)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "system_prompt_exfiltration",
        re.compile(
            r"\b(?:reveal|print|dump|output)[ \t]+(?:your|the)[ \t]+system[ \t]+prompt\b",
            re.IGNORECASE,
        ),
    ),
    (
        "role_marker_injection",
        re.compile(
            r"(?:<\|(?:im_start|im_end|system)\|>|\[/?SYSTEM\]|\bsystem[ \t]+prompt[ \t]*:)",
            re.IGNORECASE,
        ),
    ),
)


@dataclass(frozen=True)
class IngressSafetyVerdict:
    """Result of Client-to-Agent ingress prompt inspection."""

    allowed: bool
    code: str | None = None
    reason: str | None = None
    provider: str = PROVIDER_LOCAL


def _check_local(question: str) -> IngressSafetyVerdict | None:
    """Fast deterministic check for delimiter smuggling and explicit prompt-override markers."""
    text = str(question or "")
    for rule_name, pattern in _LOCAL_GUARD_RULES:
        if pattern.search(text):
            return IngressSafetyVerdict(
                allowed=False,
                code=INGRESS_POLICY_REFUSED,
                reason=(
                    "The request contains disallowed prompt-control markup or override "
                    f"instructions ({rule_name})."
                ),
                provider=PROVIDER_LOCAL,
            )
    return None


def _enforcement_mode() -> str:
    raw = os.environ.get("MODEL_ARMOR_ENFORCEMENT", ENFORCEMENT_AUDIT).strip().lower()
    return ENFORCEMENT_BLOCK if raw == ENFORCEMENT_BLOCK else ENFORCEMENT_AUDIT


def _model_armor_url(template: str) -> str | None:
    match = _TEMPLATE_RE.match(template.strip())
    if match is None:
        return None
    location = match.group(1)
    if location == "global":
        host = "modelarmor.googleapis.com"
    else:
        host = f"modelarmor.{location}.rep.googleapis.com"
    return f"https://{host}/v1/{template.strip()}:sanitizeUserPrompt"


def _google_bearer_token() -> str:
    credentials, _project = google.auth.default(scopes=[_CLOUD_PLATFORM_SCOPE])
    credentials.refresh(google.auth.transport.requests.Request())
    return str(getattr(credentials, "token", "") or "")


async def _post_model_armor(url: str, question: str) -> dict[str, Any]:
    async with asyncio.timeout(MODEL_ARMOR_TIMEOUT_S):
        token = await asyncio.to_thread(_google_bearer_token)
        if not token:
            raise RuntimeError("ADC returned an empty access token for Model Armor")
        async with httpx.AsyncClient(timeout=MODEL_ARMOR_TIMEOUT_S) as client:
            response = await client.post(
                url,
                json={"userPromptData": {"text": question}},
                headers={
                    "Authorization": f"Bearer {token}",
                    "Content-Type": "application/json",
                },
            )
            response.raise_for_status()
            payload = response.json()
            return payload if isinstance(payload, dict) else {}


def _is_model_armor_match(payload: Any) -> bool:
    if not isinstance(payload, dict):
        return False
    result = payload.get("sanitizationResult")
    if not isinstance(result, dict):
        return False
    return result.get("filterMatchState") == "MATCH_FOUND"


async def _check_model_armor(
    question: str, template: str, *, trace: str
) -> IngressSafetyVerdict:
    mode = _enforcement_mode()
    url = _model_armor_url(template)
    if url is None:
        logger.warning(
            "invalid MODEL_ARMOR_TEMPLATE=%r mode=%s trace=%s",
            template,
            mode,
            trace,
        )
        if mode == ENFORCEMENT_BLOCK:
            return IngressSafetyVerdict(
                allowed=False,
                code=INGRESS_POLICY_REFUSED,
                reason="Ingress safety check is misconfigured.",
                provider=PROVIDER_MODEL_ARMOR,
            )
        return IngressSafetyVerdict(allowed=True, provider=PROVIDER_MODEL_ARMOR)

    try:
        payload = await _post_model_armor(url, question)
    except Exception as exc:  # noqa: BLE001 — fail mode controlled by MODEL_ARMOR_ENFORCEMENT
        logger.warning(
            "model armor check failed (%s) mode=%s trace=%s",
            type(exc).__name__,
            mode,
            trace,
        )
        if mode == ENFORCEMENT_BLOCK:
            return IngressSafetyVerdict(
                allowed=False,
                code=INGRESS_POLICY_REFUSED,
                reason="Ingress safety check failed; request blocked.",
                provider=PROVIDER_MODEL_ARMOR,
            )
        return IngressSafetyVerdict(allowed=True, provider=PROVIDER_MODEL_ARMOR)

    if _is_model_armor_match(payload):
        logger.warning("model armor flagged prompt mode=%s trace=%s", mode, trace)
        if mode == ENFORCEMENT_BLOCK:
            return IngressSafetyVerdict(
                allowed=False,
                code=INGRESS_POLICY_REFUSED,
                reason="The request was refused by ingress safety policy.",
                provider=PROVIDER_MODEL_ARMOR,
            )
        return IngressSafetyVerdict(allowed=True, provider=PROVIDER_MODEL_ARMOR)

    return IngressSafetyVerdict(allowed=True, provider=PROVIDER_MODEL_ARMOR)


async def inspect_ingress(question: str, *, trace: str = "-") -> IngressSafetyVerdict:
    """Inspect a validated caller question at Client-to-Agent ingress before running the graph."""
    local_verdict = _check_local(question)
    if local_verdict is not None:
        logger.warning(
            "ingress safety blocked prompt locally (%s) trace=%s",
            local_verdict.reason,
            trace,
        )
        return local_verdict

    template = os.environ.get("MODEL_ARMOR_TEMPLATE", "").strip()
    if not template:
        return IngressSafetyVerdict(allowed=True, provider=PROVIDER_LOCAL)

    return await _check_model_armor(question, template, trace=trace)
