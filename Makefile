# Shortcuts for the common runs. Everything else is `weightflow GROUP COMMAND --help`.
PY ?= conda run --no-capture-output -n weightflow python -u
WF = $(PY) -m weightflow

.PHONY: help test test-quick original semantic semantic-pilot

help:
	@$(WF) --help

test:
	$(PY) -m pytest -q tests

test-quick:
	$(PY) -m pytest -q -x tests

original:
	$(WF) pipeline original

semantic:
	$(WF) pipeline semantic

semantic-pilot:
	$(WF) teachers build-semantic
	$(WF) teachers verify
	$(WF) teachers analyze-semantic
