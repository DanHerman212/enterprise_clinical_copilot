"""Transport-agnostic MCP server."""

import argparse
import logging
import os
import re
import sys
import threading

from mcp.server import MCPServer
from starlette.requests import Request
from starlette.responses import JSONResponse

from .config import LOCATION, PROJECT
from .config import FEATURE_SOURCE
from .runtime import requires_cloud_run_auth
from . import tools

_REDACTED_QUERY_KEYS = ("api_key", "email")
_REDACTION = re.compile(r"\b(" + "|".join(_REDACTED_QUERY_KEYS) + r")=[^&\s\"]+")


class _RedactRequestSecrets(logging.Filter):
    """Strip credentials out of httpx's request logs."""

    def filter(self, record: logging.LogRecord) -> bool:
        message = record.getMessage()
        redacted = _REDACTION.sub(lambda match: f"{match.group(1)}=<redacted>", message)
        if redacted != message:
            record.msg = redacted
            record.args = ()
        return True


logging.getLogger("httpx").addFilter(_RedactRequestSecrets())

server = MCPServer(
    name="readmission",
    version="0.1.0",
    instructions=(
        "Tools for the MIMIC-IV 30-day readmission model. Use "
        "predict_readmission to score a hospital admission and get the "
        "feature attributions behind the score. Use rag_search to retrieve "
        "cited passages from a patient's discharge notes for a free-text "
        "question. Use rag_search_sections to retrieve one cited passage per "
        "major discharge-note section for summarization. Use "
        "discharge_medications to retrieve the WHOLE discharge medication "
        "section, every chunk of it, when the complete list matters. Use "
        "search_literature "
        "to find recent published evidence on a clinical question; it takes "
        "de-identified search terms and no patient identifier. Use "
        "get_lab_trends to show what a laboratory measurement did across an "
        "admission — an admission-to-discharge series with its reference "
        "interval — when a question is about a lab value or a clicked risk "
        "driver names one. The series is generated from the admission's own "
        "features, and the values the model was scored on are reproduced exactly."
    ),
)
for _name in tools.__all__:
    server.add_tool(getattr(tools, _name))


@server.custom_route("/health", methods=["GET"])
async def health(request: Request) -> JSONResponse:
    """Liveness only — deliberately shallow."""
    return JSONResponse({
        "status": "ok",
        "project": PROJECT,
        "location": LOCATION,
        "feature_source": FEATURE_SOURCE,
        "code_revision": os.getenv("CODE_REVISION") or os.getenv("K_REVISION") or "local",
    })


_REQUIRE_AUTH_HEADER = requires_cloud_run_auth()


def _require_auth_header(app):
    """Reject non-/health HTTP requests that carry no Authorization header."""
    async def guarded(scope, receive, send):
        if scope["type"] == "http" and scope.get("path") != "/health":
            names = {name.lower() for name, _ in scope.get("headers") or []}
            if b"authorization" not in names:
                response = JSONResponse(
                    {"error": "unauthenticated",
                     "message": "This service requires an identity token."},
                    status_code=401,
                )
                await response(scope, receive, send)
                return
        await app(scope, receive, send)

    return guarded


def main() -> None:
    parser = argparse.ArgumentParser(description="Readmission MCP server")
    parser.add_argument("--transport", choices=["stdio", "http"], default="stdio")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8080)),
                        help="HTTP transport only")
    parser.add_argument("--host", default="0.0.0.0",
                        help="HTTP transport only; Cloud Run requires 0.0.0.0")
    parser.add_argument("--stateful", action="store_true",
                        help="keep MCP sessions in memory (single instance only)")
    args = parser.parse_args()

    if args.transport == "stdio":
        server.run("stdio")
    else:
        if FEATURE_SOURCE == "bigquery":
            def _warm_features() -> None:
                try:
                    source = tools.admission_profile._source()
                    warm = getattr(source, "warm_cohort_cache", None)
                    if callable(warm):
                        warm()
                except Exception:  # noqa: BLE001 — non-blocking startup warm
                    pass

            threading.Thread(target=_warm_features, name="bq-cohort-warm", daemon=True).start()
        print(f"Serving MCP over HTTP on {args.host}:{args.port}/mcp", file=sys.stderr)
        app = server.streamable_http_app(
            stateless_http=not args.stateful,
            host=args.host,
        )
        if _REQUIRE_AUTH_HEADER:
            app = _require_auth_header(app)
        import uvicorn

        uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
