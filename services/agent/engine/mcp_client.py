"""MCP transport client with pooled HTTP connections, cached tool schemas, and session recovery."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable
import weakref

from google.genai import types
import httpx2
from langchain_core.tools import BaseTool
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client

from services.agent.engine import tool_executor
from services.agent.engine.tool_executor import (
    MAX_PASSAGE_CHARS,
    MAX_TOOL_CALLS_PER_TURN,
    ONCE_PER_TURN,
    PER_TOOL_CALL_LIMIT,
    RecordedToolCall,
    _DELIMITER_RE,
    _MCPTool,
    _call_key,
    _canonical_analyte,
    _escape_delimiter,
    _execute_tool_calls,
    _is_binary_feature,
    _is_number,
    _passage_total,
    _presented_call,
    _presented_factor,
    _presented_for_model,
    _presented_lab_trends,
    _presented_prediction,
    _presented_value,
    _record_text,
    _render_passage,
    _render_tool_result,
    _with_session_admission,
    normalise_lab_analyte,
    validate_recorded_tool_call,
)
from services.agent.routing import routing
from services.agent.routing.admission_context import PREFLIGHT_TOOLS
from services.mcp.contracts import ToolContractError, validate_tool_result
from services.mcp.runtime import timeout_chain

logger = logging.getLogger(__name__)
REPO_ROOT = Path(__file__).resolve().parents[3]
MCP_TRANSPORT = os.environ.get("MCP_TRANSPORT", "stdio")
MCP_URL = os.environ.get("MCP_URL", "")
EXTERNAL_TOOL = routing.EXTERNAL_TOOL

_ORIGINAL_HTTPX2_CLIENT = httpx2.AsyncClient
_ORIGINAL_STREAMABLE_HTTP_CLIENT = streamable_http_client
_ORIGINAL_CLIENT_SESSION = ClientSession
_POOL_LOCK = threading.Lock()
_POOLED_HTTP_CLIENTS: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, httpx2.AsyncClient] = (
    weakref.WeakKeyDictionary()
)
_POOLED_SESSIONS: weakref.WeakKeyDictionary[
    asyncio.AbstractEventLoop, dict[str, tuple[contextlib.AsyncExitStack, ClientSession]]
] = weakref.WeakKeyDictionary()
_SESSION_LOCKS: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock] = (
    weakref.WeakKeyDictionary()
)
_TOOLS_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_TOOLS_CACHE_TTL_S = 300.0

_TOKEN_LOCK = threading.Lock()
_TOKEN_TTL_SECONDS = 45 * 60
_token_cache: dict[str, tuple[str, float]] = {}

_ALLOWED_SCHEMA_KEYS = {
    "type",
    "format",
    "description",
    "nullable",
    "enum",
    "properties",
    "required",
    "items",
    "minimum",
    "maximum",
}
_CLOSE_MODEL_SCHEMA = False
_WITHHELD_ARGUMENT = "hadm_id"

_TRANSIENT_TRANSPORT_ERRORS: tuple[type[BaseException], ...] = (
    OSError,
    RuntimeError,
    EOFError,
)
_JITTER_FRACTION = 0.25


def clear_pool() -> None:
    """Reset cached tool schemas, sessions, and ID tokens (used across unit tests)."""
    with _POOL_LOCK:
        _TOOLS_CACHE.clear()
        _POOLED_SESSIONS.clear()
        _SESSION_LOCKS.clear()
    with _TOKEN_LOCK:
        _token_cache.clear()


def _external_argument_refusal(name: str, arguments: dict, tool: Any) -> dict | None:
    if name != EXTERNAL_TOOL:
        return None
    declared = sorted((tool.input_schema or {}).get("properties") or {})
    undeclared = sorted(set(arguments or {}) - set(declared))
    if not undeclared:
        return None
    return {
        "error": "undeclared_argument_refused",
        "message": (
            f"The search was not run: the call carried {undeclared}, which this "
            f"tool does not take and which is dropped in transit rather than "
            f"rejected. It takes only {declared}. Call it again with search "
            f"terms and nothing else — no admission, no patient details."
        ),
    }


def _clean_schema(node: Any) -> Any:
    """Recursively strip JSON Schema keys rejected by Gemini while preserving nullable types."""
    if not isinstance(node, dict):
        return node
    if "type" not in node and isinstance(node.get("anyOf"), list):
        branches = [b for b in node["anyOf"] if isinstance(b, dict)]
        non_null = [b for b in branches if b.get("type") != "null"]
        has_null = any(b.get("type") == "null" for b in branches)
        if non_null:
            merged = {**non_null[0], **{k: v for k, v in node.items() if k != "anyOf"}}
            if has_null:
                merged.setdefault("nullable", True)
            node = merged
    cleaned: dict[str, Any] = {}
    for key, value in node.items():
        if key not in _ALLOWED_SCHEMA_KEYS:
            continue
        if key == "properties" and isinstance(value, dict):
            cleaned[key] = {k: _clean_schema(v) for k, v in value.items()}
        elif key == "items":
            cleaned[key] = _clean_schema(value)
        else:
            cleaned[key] = value
    return cleaned


def _closed(schema: Any) -> Any:
    if not _CLOSE_MODEL_SCHEMA or not isinstance(schema, dict):
        return schema
    if schema.get("type") != "object":
        return schema
    return {**schema, "additionalProperties": False}


def _model_schema(name: str, schema: Any) -> Any:
    """Withhold `hadm_id` from model-facing parameter schemas."""
    del name
    cleaned = _clean_schema(schema)
    if not isinstance(cleaned, dict):
        return cleaned
    properties = cleaned.get("properties")
    if not isinstance(properties, dict) or "hadm_id" not in properties:
        return _closed(cleaned)
    remaining = {key: value for key, value in properties.items() if key != "hadm_id"}
    if not remaining:
        return _closed({"type": "object", "properties": {}})
    bound = {key: value for key, value in cleaned.items() if key != "required"}
    bound["properties"] = remaining
    required = [entry for entry in (cleaned.get("required") or []) if entry != "hadm_id"]
    if required:
        bound["required"] = required
    return _closed(bound)


def _model_description(text: str) -> str:
    sentences = re.split(r"(?<=[.!?])\s+", (text or "").strip())
    kept = [s for s in sentences if _WITHHELD_ARGUMENT not in s.lower()]
    return " ".join(kept).strip()


def _unwrap(payload: dict) -> dict:
    if set(payload) == {"result"} and isinstance(payload["result"], dict):
        return payload["result"]
    return payload


def _checked(name: str, payload: dict) -> dict:
    try:
        return validate_tool_result(name, payload)
    except ToolContractError:
        logger.error("MCP tool %s returned a payload outside its contract", name)
        return {
            "error": "invalid_tool_response",
            "message": f"The {name} tool returned a payload outside its contract.",
        }


def _payload(result: Any) -> dict:
    if getattr(result, "structured_content", None):
        return _unwrap(result.structured_content)
    for block in result.content or []:
        text = getattr(block, "text", None)
        if text:
            try:
                return _unwrap(json.loads(text))
            except json.JSONDecodeError:
                return {"result": text}
    return {}


def _transient_transport(exc: BaseException) -> bool:
    if isinstance(exc, asyncio.CancelledError):
        return False
    leaves: list[BaseException] = []

    def collect(error: BaseException) -> None:
        nested = getattr(error, "exceptions", None)
        if nested:
            for inner in nested:
                collect(inner)
        else:
            leaves.append(error)

    collect(exc)
    return bool(leaves) and all(
        isinstance(leaf, (*_TRANSIENT_TRANSPORT_ERRORS, BaseExceptionGroup))
        for leaf in leaves
    )


@dataclass
class MCPToolbox:
    """MCP ClientSession wrapper with contract validation and retry/reconnect support."""

    session: ClientSession
    call_timeout_seconds: float = timeout_chain().tool
    _tools: dict[str, Any] = field(default_factory=dict)
    max_attempts: int = 3
    base_delay_seconds: float = 0.25
    _reconnect: Callable[[], Awaitable[ClientSession]] | None = field(default=None, repr=False)
    _cache_key: str | None = field(default=None, repr=False)

    async def load(self) -> "MCPToolbox":
        if self._cache_key:
            with _POOL_LOCK:
                cached = _TOOLS_CACHE.get(self._cache_key)
                if cached is not None and time.monotonic() < cached[0] and cached[1]:
                    self._tools = dict(cached[1])
                    return self
        result = await self.session.list_tools()
        self._tools = {tool.name: tool for tool in result.tools}
        if not self._tools:
            raise RuntimeError("MCP server advertised no tools")
        if self._cache_key:
            with _POOL_LOCK:
                _TOOLS_CACHE[self._cache_key] = (
                    time.monotonic() + _TOOLS_CACHE_TTL_S,
                    dict(self._tools),
                )
        return self

    @property
    def names(self) -> list[str]:
        return list(self._tools)

    def model_arguments(self, name: str, arguments: dict) -> dict:
        tool = self._tools.get(name)
        if tool is None:
            return arguments
        declared = (tool.input_schema or {}).get("properties") or {}
        if "hadm_id" not in declared:
            return arguments
        schema = _model_schema(name, tool.input_schema)
        properties = schema.get("properties") if isinstance(schema, dict) else None
        if isinstance(properties, dict) and "hadm_id" in properties:
            return arguments
        return {key: value for key, value in (arguments or {}).items() if key != "hadm_id"}

    @property
    def gemini_tool(self) -> types.Tool:
        return types.Tool(
            function_declarations=[
                types.FunctionDeclaration(
                    name=tool.name,
                    description=_model_description(tool.description or ""),
                    parameters=_model_schema(tool.name, tool.input_schema),
                )
                for tool in self._tools.values()
                if tool.name not in PREFLIGHT_TOOLS
            ]
        )

    async def call(self, name: str, arguments: dict) -> dict:
        if name not in self._tools:
            return {"error": "unknown_tool", "message": f"No MCP tool named {name!r}"}
        refusal = _external_argument_refusal(name, arguments, self._tools[name])
        if refusal is not None:
            logger.error("MCP tool %s refused: undeclared argument(s) in the call", name)
            return refusal

        result = await self._call_with_backoff(name, arguments)
        if result is None:
            return {
                "error": "tool_call_failed",
                "message": "The tool call failed before it returned a result.",
            }
        payload = _payload(result)
        if getattr(result, "is_error", False) and "error" not in payload:
            logger.error("MCP tool %s was refused before it ran: %s", name, payload)
            payload = {
                "error": "tool_call_failed",
                "message": "The tool refused the call before it ran.",
            }
        return _checked(name, payload)

    async def _try_reconnect(self) -> None:
        if self._cache_key:
            with _POOL_LOCK:
                _TOOLS_CACHE.pop(self._cache_key, None)
        if self._reconnect is not None:
            try:
                self.session = await self._reconnect()
            except Exception as exc:
                logger.warning("MCP session reconnect failed: %s", exc)

    async def _call_with_backoff(self, name: str, arguments: dict) -> Any | None:
        attempts = max(1, self.max_attempts)
        deadline = time.monotonic() + float(self.call_timeout_seconds)
        for attempt in range(1, attempts + 1):
            remaining = max(1.0, deadline - time.monotonic())
            try:
                return await self.session.call_tool(
                    name, arguments, read_timeout_seconds=min(self.call_timeout_seconds, remaining)
                )
            except asyncio.CancelledError:
                raise
            except BaseExceptionGroup as group:
                if not _transient_transport(group):
                    logger.error("MCP tool %s call failed in a task group", name, exc_info=group)
                    raise
                if attempt >= attempts or time.monotonic() >= deadline - 0.5:
                    logger.error("MCP tool %s call failed after %d attempt(s)", name, attempt, exc_info=group)
                    return None
                delay = self.base_delay_seconds * (2 ** (attempt - 1))
                if delay > 0:
                    delay = min(delay + random.uniform(0.0, delay * _JITTER_FRACTION), max(0.0, deadline - time.monotonic() - 1.0))
                    if delay > 0:
                        await asyncio.sleep(delay)
                logger.warning("MCP tool %s attempt %d/%d failed transiently; reconnecting", name, attempt, attempts)
                await self._try_reconnect()
            except _TRANSIENT_TRANSPORT_ERRORS as exc:
                if attempt >= attempts or time.monotonic() >= deadline - 0.5:
                    logger.error("MCP tool %s call failed after %d attempt(s)", name, attempt, exc_info=exc)
                    return None
                delay = self.base_delay_seconds * (2 ** (attempt - 1))
                if delay > 0:
                    delay = min(delay + random.uniform(0.0, delay * _JITTER_FRACTION), max(0.0, deadline - time.monotonic() - 1.0))
                    if delay > 0:
                        await asyncio.sleep(delay)
                logger.warning("MCP tool %s attempt %d/%d failed transiently; reconnecting: %s", name, attempt, attempts, exc)
                await self._try_reconnect()
            except Exception as exc:
                logger.error("MCP tool %s call failed", name, exc_info=exc)
                return None
        return None


def _mcp_child_environment() -> dict[str, str]:
    return dict(os.environ)


@contextlib.asynccontextmanager
async def stdio_toolbox(python: str | None = None):
    """Run the local MCP server as a subprocess and yield a loaded toolbox."""
    params = StdioServerParameters(
        command=python or sys.executable,
        args=["-m", "services.mcp.server", "--transport", "stdio"],
        cwd=str(REPO_ROOT),
        env=_mcp_child_environment(),
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            yield await MCPToolbox(session).load()


def id_token(audience: str) -> str:
    """Mint a Google Cloud Run identity token (service account in-process, gcloud locally)."""
    import google.auth
    import google.auth.transport.requests
    import google.oauth2.credentials
    import google.oauth2.id_token

    credentials, _ = google.auth.default()
    if not isinstance(credentials, google.oauth2.credentials.Credentials):
        request = google.auth.transport.requests.Request()
        return google.oauth2.id_token.fetch_id_token(request, audience)
    result = subprocess.run(
        ["gcloud", "auth", "print-identity-token"],
        capture_output=True, text=True, check=True, timeout=60,
    )
    return result.stdout.strip()


def _cached_id_token(audience: str) -> str:
    with _TOKEN_LOCK:
        token, fresh_until = _token_cache.get(audience, ("", 0.0))
        if time.monotonic() < fresh_until:
            return token
        token = id_token(audience)
        _token_cache[audience] = (token, time.monotonic() + _TOKEN_TTL_SECONDS)
        return token


def _pooled_http_client(token: str) -> httpx2.AsyncClient | None:
    """Return a shared per-loop httpx2.AsyncClient unless tests patched `httpx2.AsyncClient`."""
    if httpx2.AsyncClient is not _ORIGINAL_HTTPX2_CLIENT:
        return None
    loop = asyncio.get_running_loop()
    with _POOL_LOCK:
        client = _POOLED_HTTP_CLIENTS.get(loop)
        if client is None or getattr(client, "is_closed", False):
            client = httpx2.AsyncClient(timeout=110)
            _POOLED_HTTP_CLIENTS[loop] = client
    client.headers["Authorization"] = f"Bearer {token}"
    return client


def _session_lock_for_loop(loop: asyncio.AbstractEventLoop) -> asyncio.Lock:
    with _POOL_LOCK:
        lock = _SESSION_LOCKS.get(loop)
        if lock is None:
            lock = asyncio.Lock()
            _SESSION_LOCKS[loop] = lock
        return lock


async def close_http_pools() -> None:
    """Close any open pooled MCP sessions and HTTP clients on application shutdown."""
    with _POOL_LOCK:
        session_stacks = [
            stack
            for per_base in list(_POOLED_SESSIONS.values())
            for stack, _session in list(per_base.values())
        ]
        _POOLED_SESSIONS.clear()
        _SESSION_LOCKS.clear()
        clients = list(_POOLED_HTTP_CLIENTS.values())
        _POOLED_HTTP_CLIENTS.clear()
    for stack in session_stacks:
        try:
            await stack.aclose()
        except BaseException:  # noqa: BLE001 — ignore taskgroup teardown errors on shutdown
            pass
    for client in clients:
        if not getattr(client, "is_closed", False):
            await client.aclose()


_ORIGINAL_MCP_TOOLBOX = MCPToolbox


@contextlib.asynccontextmanager
async def http_toolbox(url: str | None = None):
    """Connect to the deployed MCP server over authenticated streamable HTTP."""
    base = (url or MCP_URL).rstrip("/")
    if not base:
        raise RuntimeError("MCP_URL is not set; required when MCP_TRANSPORT=http")

    token = await asyncio.to_thread(_cached_id_token, base)
    pooled_client = _pooled_http_client(token)
    can_pool_session = (
        pooled_client is not None
        and streamable_http_client is _ORIGINAL_STREAMABLE_HTTP_CLIENT
        and ClientSession is _ORIGINAL_CLIENT_SESSION
        and MCPToolbox is _ORIGINAL_MCP_TOOLBOX
    )

    async def _open_session(stack: contextlib.AsyncExitStack, client: Any) -> ClientSession:
        read, write = await stack.enter_async_context(
            streamable_http_client(f"{base}/mcp", http_client=client, terminate_on_close=False)
        )
        session = await stack.enter_async_context(ClientSession(read, write))
        await session.initialize()
        return session

    if can_pool_session:
        loop = asyncio.get_running_loop()
        lock = _session_lock_for_loop(loop)

        async def _get_or_create_session() -> ClientSession:
            async with lock:
                per_base = _POOLED_SESSIONS.get(loop)
                if per_base is not None and base in per_base:
                    return per_base[base][1]
                stack = contextlib.AsyncExitStack()
                await stack.__aenter__()
                try:
                    session = await _open_session(stack, pooled_client)
                except BaseException:
                    try:
                        await stack.aclose()
                    except BaseException:  # noqa: BLE001
                        pass
                    raise
                if loop not in _POOLED_SESSIONS:
                    _POOLED_SESSIONS[loop] = {}
                _POOLED_SESSIONS[loop][base] = (stack, session)
                return session

        async def _reconnect_pooled() -> ClientSession:
            async with lock:
                per_base = _POOLED_SESSIONS.get(loop)
                old_entry = per_base.pop(base, None) if per_base is not None else None
                if old_entry is not None:
                    try:
                        await old_entry[0].aclose()
                    except BaseException:  # noqa: BLE001
                        pass
                fresh_token = await asyncio.to_thread(_cached_id_token, base)
                pooled_client.headers["Authorization"] = f"Bearer {fresh_token}"
                stack = contextlib.AsyncExitStack()
                await stack.__aenter__()
                try:
                    session = await _open_session(stack, pooled_client)
                except BaseException:
                    try:
                        await stack.aclose()
                    except BaseException:  # noqa: BLE001
                        pass
                    raise
                if loop not in _POOLED_SESSIONS:
                    _POOLED_SESSIONS[loop] = {}
                _POOLED_SESSIONS[loop][base] = (stack, session)
                return session

        session = await _get_or_create_session()
        box = await MCPToolbox(
            session, _reconnect=_reconnect_pooled, _cache_key=base
        ).load()
        yield box
        return

    finished = False
    try:
        if pooled_client is not None:
            active_stack = contextlib.AsyncExitStack()
            await active_stack.__aenter__()
            try:
                session = await _open_session(active_stack, pooled_client)

                async def _reconnect() -> ClientSession:
                    nonlocal active_stack
                    await active_stack.aclose()
                    fresh_token = await asyncio.to_thread(_cached_id_token, base)
                    pooled_client.headers["Authorization"] = f"Bearer {fresh_token}"
                    active_stack = contextlib.AsyncExitStack()
                    await active_stack.__aenter__()
                    return await _open_session(active_stack, pooled_client)

                box = await MCPToolbox(
                    session, _reconnect=_reconnect, _cache_key=base
                ).load()
                try:
                    yield box
                except BaseException:
                    raise
                else:
                    finished = True
            finally:
                try:
                    await active_stack.aclose()
                except BaseExceptionGroup as group:
                    if not finished:
                        raise
                    logger.warning("MCP session teardown suppressed (%s)", type(group).__name__)
        else:
            headers = {"Authorization": f"Bearer {token}"}
            async with httpx2.AsyncClient(headers=headers, timeout=110) as http_client:
                async with streamable_http_client(f"{base}/mcp", http_client=http_client) as (read, write):
                    async with ClientSession(read, write) as session:
                        await session.initialize()
                        box = await MCPToolbox(session).load()
                        try:
                            yield box
                        except BaseException:
                            raise
                        else:
                            finished = True
    except BaseExceptionGroup as group:
        if not finished:
            raise
        logger.warning(
            "MCP session teardown failed after turn completed (%s); discarding error",
            type(group).__name__,
        )


@contextlib.asynccontextmanager
async def toolbox(transport: str | None = None, url: str | None = None):
    chosen = (transport or MCP_TRANSPORT).lower()
    if chosen == "stdio":
        async with stdio_toolbox() as box:
            yield box
    elif chosen == "http":
        async with http_toolbox(url) as box:
            yield box
    else:
        raise ValueError(f"Unknown MCP transport {chosen!r}; expected 'stdio' or 'http'")


def _tools(toolbox: MCPToolbox, allowed: frozenset[str] | None = None) -> list[BaseTool]:
    """Build LangChain tool descriptors filtered to `allowed` MCP tools."""
    return [
        _MCPTool(
            name=name,
            description=_model_description(tool.description or ""),
            args_schema=_model_schema(name, tool.input_schema),
            box=toolbox,
        )
        for name, tool in toolbox._tools.items()
        if allowed is None or name in allowed
    ]


__all__ = [
    "EXTERNAL_TOOL",
    "MAX_PASSAGE_CHARS",
    "MAX_TOOL_CALLS_PER_TURN",
    "MCPToolbox",
    "MCP_TRANSPORT",
    "MCP_URL",
    "ONCE_PER_TURN",
    "PER_TOOL_CALL_LIMIT",
    "REPO_ROOT",
    "RecordedToolCall",
    "_DELIMITER_RE",
    "_MCPTool",
    "_call_key",
    "_canonical_analyte",
    "_checked",
    "_clean_schema",
    "_closed",
    "_escape_delimiter",
    "_execute_tool_calls",
    "_external_argument_refusal",
    "_is_binary_feature",
    "_is_number",
    "_model_description",
    "_model_schema",
    "_passage_total",
    "_payload",
    "_presented_call",
    "_presented_factor",
    "_presented_for_model",
    "_presented_lab_trends",
    "_presented_prediction",
    "_presented_value",
    "_record_text",
    "_render_passage",
    "_render_tool_result",
    "_tools",
    "_transient_transport",
    "_unwrap",
    "_with_session_admission",
    "clear_pool",
    "close_http_pools",
    "http_toolbox",
    "id_token",
    "normalise_lab_analyte",
    "stdio_toolbox",
    "tool_executor",
    "toolbox",
    "validate_recorded_tool_call",
]
