# Build from the harness root, not from services/agent/: the agent imports
# services.mcp.config for the Gemini and project settings, so both packages must
# be in the context.
#
#   gcloud builds submit --config services/agent/cloudbuild.yaml \
#     --substitutions _IMAGE=...  .

# Pinned by digest (ECC-16): a mutable base tag would make rebuilds
# non-reproducible. Multi-arch manifest-list digest — resolves linux/amd64 on
# Cloud Build and arm64 locally (a single-arch child digest would pin one
# platform and flag a platform mismatch on Apple Silicon).
FROM python:3.12-slim@sha256:e5c9fa26ffb76e11e0f054f30dc2523a2f9693f0c36c0cf1e39b27e152d899fc

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

COPY services/agent/requirements.lock ./requirements.lock
RUN pip install --no-cache-dir --only-binary :all: --require-hashes -r requirements.lock

COPY services/agent/ ./services/agent/

# Only the modules the agent actually imports. The rest of services/mcp
# (features, endpoint, manifest) imports google-cloud-aiplatform and BigQuery,
# which are deliberately not in this image — the agent reaches all of that
# through the MCP server. retrieval/sections.py is the canonical discharge-note
# heading vocabulary used by the citation layer (pure stdlib). contracts.py is
# here because the client checks every tool result against the contract before
# anything downstream sees it — the same file the server enforces, so the two
# sides cannot drift.
COPY services/mcp/__init__.py services/mcp/config.py services/mcp/runtime.py \
     services/mcp/contracts.py ./services/mcp/
COPY services/mcp/retrieval/__init__.py services/mcp/retrieval/sections.py ./services/mcp/retrieval/

# `shared.errors` carries AgentResponseError, which the tool-execution seam in
# engine/mcp_client.py raises when a recorded tool call does not validate. It moved
# there in Phase 7 — it used to be defined in ingress/contracts.py, which the engine
# is no longer allowed to import — so the image has to ship the package. Without this
# COPY the container starts and dies on the import, which is what Cloud Run reports
# as "failed to start and listen on the port".
COPY shared/ ./shared/

USER 1000

EXPOSE 8080

# No --port: Cloud Run injects PORT and services/agent/ingress/http.py reads it.
CMD ["python", "-m", "services.agent.ingress.http"]
