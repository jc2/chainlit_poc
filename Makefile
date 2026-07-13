# Handy commands for the Chainlit POC.
# Usage: `make <target>`. Run `make help` to list everything.

COMPOSE := docker compose
APP_TARGET := src/ui/app.py

.DEFAULT_GOAL := help
.PHONY: help install run up down logs ps clean test test-unit test-integration test-view test-install test-evals

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-14s\033[0m %s\n", $$1, $$2}'

## ----------------------------------------------------------------------------
## Local (host) workflow
## ----------------------------------------------------------------------------

install: ## Create the venv and install all dependencies (uv)
	uv sync

run: ## Run the app locally with hot reload
	PYTHONPATH=. uv run chainlit run $(APP_TARGET) -w

## ----------------------------------------------------------------------------
## Docker workflow
## ----------------------------------------------------------------------------

up: ## Build and start the app in the background
	$(COMPOSE) up -d --build

down: ## Stop and remove containers
	$(COMPOSE) down

logs: ## Tail logs from all services
	$(COMPOSE) logs -f

ps: ## Show service status
	$(COMPOSE) ps

clean: ## Stop containers and remove the locally built image
	$(COMPOSE) down --rmi local --remove-orphans

## ----------------------------------------------------------------------------
## Tests
## ----------------------------------------------------------------------------

test-install: ## Install the Playwright Chromium browser
	uv run playwright install chromium

test: ## Run all tests (unit + integration; integration auto-skips without a key)
	# Two invocations on purpose: pytest-playwright's sync driver and pytest-asyncio
	# can't share one process (the browser tests leave a running event loop that
	# breaks async tests collected after them). Running unit and integration as
	# separate processes keeps them isolated without any conftest workaround.
	PYTHONPATH=. uv run pytest tests/unit -v
	PYTHONPATH=. uv run pytest tests/integration -v

test-unit: ## Run only unit tests (no network, no cost)
	PYTHONPATH=. uv run pytest tests/unit -v

test-integration: ## Run only integration tests (live API + MCP; cost $)
	PYTHONPATH=. uv run pytest tests/integration -v

test-view: ## Watch the e2e UI tests in a real browser, slowly, pausing at each end ($)
	PYTHONPATH=. uv run pytest tests/integration/test_ui_e2e.py -v --headed --slowmo 2000

test-evals: ## Simulated-user evals + LLM judge (live API + MCP; cost $$). Knobs: EVALS_REPEAT, EVAL_USER_MODEL, EVAL_JUDGE_MODEL
	RUN_EVALS=1 PYTHONPATH=. uv run pytest tests/evals -v -s
