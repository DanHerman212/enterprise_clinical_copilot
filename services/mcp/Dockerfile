# Build from the repository root so `services.mcp.*` package paths resolve cleanly.
FROM python:3.12-slim@sha256:e5c9fa26ffb76e11e0f054f30dc2523a2f9693f0c36c0cf1e39b27e152d899fc

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

COPY services/mcp/requirements.lock ./requirements.lock
RUN pip install --no-cache-dir --only-binary :all: --require-hashes -r requirements.lock

# Copy only runtime MCP server code (exclude offline pipelines and ingestion/eval scripts).
COPY services/mcp/__init__.py services/mcp/config.py services/mcp/runtime.py \
     services/mcp/contracts.py services/mcp/server.py services/mcp/rag_config.yaml \
     ./services/mcp/
COPY services/mcp/tools/ ./services/mcp/tools/
COPY services/mcp/dependencies/ ./services/mcp/dependencies/
COPY services/mcp/retrieval/__init__.py services/mcp/retrieval/chunking.py \
     services/mcp/retrieval/embed.py services/mcp/retrieval/sections.py \
     ./services/mcp/retrieval/

USER 1000
EXPOSE 8080

CMD ["python", "-m", "services.mcp.server", "--transport", "http"]
