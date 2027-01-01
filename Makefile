VENV ?= .venv
.DEFAULT_GOAL := help

.PHONY: help check-venv setup lint boundaries test check

help:
	@echo "Enterprise Clinical Copilot — Offline Verification Targets (VENV=$(VENV))"
	@echo "  make setup       Install pinned runtime and dev dependencies into $(VENV)"
	@echo "  make lint        Run Ruff lint/complexity and Bandit SAST on services/ and shared/"
	@echo "  make boundaries  Run CI-enforced architecture layer-separation tests"
	@echo "  make test        Run full offline pytest suite (zero cloud credentials required)"
	@echo "  make check       Run lint, boundaries, and test sequentially"

check-venv:
	@test -x "$(VENV)/bin/pytest" || { echo "Error: $(VENV)/bin/pytest not found. Create/activate $(VENV) first (or override VENV=/path/to/venv)." >&2; exit 1; }

setup:
	@test -x "$(VENV)/bin/pip" || { echo "Error: $(VENV)/bin/pip not found. Run 'python3.12 -m venv $(VENV)' first." >&2; exit 1; }
	$(VENV)/bin/pip install --only-binary :all: --no-binary kfp-server-api \
		-r services/agent/requirements.txt \
		-r services/mcp/requirements.txt \
		-r requirements-dev.txt

lint: check-venv
	$(VENV)/bin/ruff check services/ shared/
	$(VENV)/bin/bandit -ll -q --skip B104,B608 -r services/ shared/

boundaries: check-venv
	$(VENV)/bin/pytest tests/agent/test_layer_separation.py -q

# Excludes test_mcp_stdio.py because it spawns an MCP stdio subprocess that reaches
# live BigQuery/Vertex endpoints when local GCP ADC is present on a workstation.
test: check-venv
	$(VENV)/bin/pytest tests -m "not live" --ignore=tests/agent/test_mcp_stdio.py -q

check: lint boundaries test
