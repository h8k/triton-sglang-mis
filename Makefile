PYTHON ?= python3

.PHONY: help check format lint test-unit test-triton-cpu compose-config

help:
	@echo "check             Run all CPU checks that do not require Docker"
	@echo "format            Apply Ruff formatting"
	@echo "lint              Run Ruff lint and formatting checks"
	@echo "test-unit         Run CPU-only unit tests"
	@echo "test-triton-cpu   Run real Triton fault injection in Docker"
	@echo "compose-config    Validate all Compose configurations"

check: lint
	bash ci/run_static_tests.sh

format:
	$(PYTHON) -m ruff check --fix .
	$(PYTHON) -m ruff format .

lint:
	$(PYTHON) -m ruff check .
	$(PYTHON) -m ruff format --check .

test-unit:
	$(PYTHON) -m pytest -q tests/unit

test-triton-cpu:
	bash ci/run_standalone_triton_container_test.sh

compose-config:
	docker compose -f deploy/two_container/compose.yml config --quiet
	docker compose -f compose.rpc.yml config --quiet
	docker compose -f deploy/single_container/compose.yml config --quiet
	docker compose -f deploy/python_model_managed/compose.yml config --quiet
	docker compose -f deploy/python_model_managed_single_model/compose.yml config --quiet
