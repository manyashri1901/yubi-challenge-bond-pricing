# One command builds the environment and runs everything: make run
# Requires Python 3.12. Override the interpreter with: make run PYTHON=/path/to/python3.12

ifeq ($(OS),Windows_NT)
PYTHON ?= py -3.12
VENV_PYTHON := .venv/Scripts/python.exe
else
PYTHON ?= python3.12
VENV_PYTHON := .venv/bin/python
endif

PIP := $(VENV_PYTHON) -m pip install --disable-pip-version-check --no-deps
RUNTIME := .venv/runtime.txt
TESTING := .venv/testing.txt
IMAGE := bond-pricing-engine

.PHONY: run test bench docker-run
.DEFAULT_GOAL := run

run: $(RUNTIME)
	$(VENV_PYTHON) -m src.cli demo

test: $(TESTING)
	$(VENV_PYTHON) -m pytest -q tests

bench: $(RUNTIME)
	$(VENV_PYTHON) -m src.benchmarks.run_benchmarks

docker-run:
	docker build -t $(IMAGE) .
	docker run --rm $(IMAGE)

# NumPy is the only runtime dependency; requirements.txt supplies its exact version.
# Marker files are written last, so an interrupted install is repeated.
$(RUNTIME): requirements.txt
	$(PYTHON) -m venv .venv
	$(PIP) -c requirements.txt numpy
	$(VENV_PYTHON) -c "open('$(RUNTIME)', 'w').close()"

$(TESTING): $(RUNTIME)
	$(PIP) -r requirements.txt
	$(VENV_PYTHON) -m pip check
	$(VENV_PYTHON) -c "open('$(TESTING)', 'w').close()"
