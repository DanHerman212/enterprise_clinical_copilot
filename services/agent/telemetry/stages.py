"""What the agent tells the caller while a question is still in flight."""

import logging
from collections.abc import Callable
from typing import Any

from services.agent.routing.routing import (
    LABEL_RESULT_FAILED,
    LABEL_RESULT_RISK,
    LABEL_UNKNOWN_TOOL,
    RESULT_LABELS,
    RESULT_NOUN_FALLBACK,
    RESULT_NOUNS,
    TOOL_LABELS,
)

logger = logging.getLogger(__name__)

STAGE_PLANNING = "planning"
STAGE_REVIEWING = "reviewing"
STAGE_TOOL = "tool"
STAGE_RESULT = "result"
STAGE_VERIFY = "verify"
STAGE_ANSWER = "answer"
STAGE_ANSWER_DELTA = "answer_delta"
STAGE_PROSE_SETTLED = "prose_settled"
STAGE_ERROR = "error"

STAGES = (
    STAGE_PLANNING,
    STAGE_REVIEWING,
    STAGE_TOOL,
    STAGE_RESULT,
    STAGE_VERIFY,
    STAGE_ANSWER,
    STAGE_ERROR,
)


SMALL_WORDS = frozenset({
    "a", "an", "the",
    "and", "but", "or", "nor", "for",
    "of", "to", "in", "on", "at", "by", "with", "from", "as",
    "into", "onto", "over", "under", "via", "per",
})

LABEL_PLANNING = "Reading the Question"
LABEL_REVIEWING = "Reviewing the Evidence"
LABEL_VERIFYING = "Checking the Answer Against the Evidence"

QUESTION_KIND_LABELS = {
    "risk": "Reading the Risk Question",
    "meds": "Reading the Medication Question",
    "summarize": "Reading the Summary Request",
    "literature": "Reading the Literature Request",
    "labs": "Reading the Laboratory Question",
}


def _plural(count: int, noun: str) -> str:
    return f"{count} {noun}" if count == 1 else f"{count} {noun}s"


def tool_label(name: str) -> str:
    """Display text for a tool call, or the documented fallback."""
    return TOOL_LABELS.get(name, LABEL_UNKNOWN_TOOL)


def planning_label(kind: str | None) -> str:
    """Display text for the first model turn, which varies with what was asked."""
    return QUESTION_KIND_LABELS.get(kind or "", LABEL_PLANNING)


def planning_event(kind: str | None = None) -> dict[str, Any]:
    """The first model turn: the question is being read."""
    return {"stage": STAGE_PLANNING, "label": planning_label(kind)}


def reviewing_event(
    cite_labels: dict[str, str] | None = None,
    *,
    label: str | None = None,
) -> dict[str, Any]:
    """A later model turn: tool evidence has come back and is being read."""
    event: dict[str, Any] = {
        "stage": STAGE_REVIEWING,
        "label": str(label).strip() if label and str(label).strip() else LABEL_REVIEWING,
    }
    if cite_labels:
        event["cite_labels"] = dict(cite_labels)
    return event


def tool_event(name: str) -> dict[str, Any]:
    """A tool call, emitted immediately before the call is made."""
    return {"stage": STAGE_TOOL, "label": tool_label(name), "tool": name}


def result_event(name: str, response: Any) -> dict[str, Any]:
    """What a tool call returned, emitted immediately after it returns."""
    payload = response if isinstance(response, dict) else {}
    if payload.get("error"):
        return {
            "stage": STAGE_RESULT,
            "label": LABEL_RESULT_FAILED,
            "tool": name,
            "ok": False,
        }

    returned = payload.get("returned")
    if returned is None and isinstance(payload.get("passages"), list):
        returned = len(payload["passages"])
    if isinstance(returned, int):
        noun = RESULT_NOUNS.get(name, RESULT_NOUN_FALLBACK)
        return {
            "stage": STAGE_RESULT,
            "label": f"Found {_plural(returned, noun)}",
            "tool": name,
            "ok": True,
            "returned": returned,
        }

    return {
        "stage": STAGE_RESULT,
        "label": RESULT_LABELS.get(name, LABEL_RESULT_RISK),
        "tool": name,
        "ok": True,
    }


def verify_event() -> dict[str, Any]:
    """The guardrails are about to check the answer against the evidence."""
    return {"stage": STAGE_VERIFY, "label": LABEL_VERIFYING}


def answer_delta_event(text: str) -> dict[str, Any]:
    """A provisional chunk of the answer's prose, in the order it was written."""
    return {"stage": STAGE_ANSWER_DELTA, "text": text, "provisional": True}


def prose_settled_event(swap: str) -> dict[str, Any]:
    """The verdict on the prose a caller watched arrive."""
    return {"stage": STAGE_PROSE_SETTLED, "swap": swap}


def emit(on_event: Callable[[dict[str, Any]], None] | None, event: dict[str, Any]) -> None:
    """Announce a stage, if anyone is listening."""
    if on_event is None:
        return
    if event.get("stage") == STAGE_TOOL and event.get("tool") not in TOOL_LABELS:
        logger.warning(
            "no progress label for tool %r — add it to stages.TOOL_LABELS",
            event.get("tool"),
        )
    try:
        on_event(event)
    except Exception:
        logger.warning("progress callback failed; continuing", exc_info=True)
