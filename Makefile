PYTHON3 ?= python3
PY = .venv/bin/python
export PYTHONDONTWRITEBYTECODE = 1

.PHONY: test eval report data

test: .venv/installed
	.venv/bin/ruff check .
	$(PY) -m pytest -q
	$(PY) -m residual_flight.report --check

# Scores every detector from the committed data/derived/sequences.npz and rewrites results/ and the README tables.
eval: .venv/installed
	$(PY) -m residual_flight.audit > /dev/null
	$(PY) -m residual_flight.evaluate
	$(PY) -m residual_flight.posthoc
	$(PY) -m residual_flight.report

report: .venv/installed
	$(PY) -m residual_flight.report

# Rebuilds data/derived from the official archive (272 MB download, deleted after extraction).
data: .venv/installed
	$(PY) -m residual_flight.fetch
	$(PY) -m residual_flight.prep

.venv/installed: requirements.txt
	test -x $(PY) || $(PYTHON3) -m venv .venv
	.venv/bin/pip install -q --no-cache-dir -r requirements.txt
	touch $@
