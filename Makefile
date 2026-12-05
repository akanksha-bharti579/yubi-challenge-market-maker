IMAGE ?= yubi-mm:1.0.0
PY    ?= python3

.PHONY: run build venv test eval quick live clean

# One command: build the image, run the invariant suite, run the evaluation,
# write results/REPORT.md + results/report.html on the host.
run: build
	mkdir -p results
	docker run --rm -v "$(CURDIR)/results:/app/results" $(IMAGE)

build:
	docker build -t $(IMAGE) .

# ---- without Docker (Python 3.12-3.13) --------------------------------------
venv:
	$(PY) -m venv .venv && .venv/bin/pip install --no-deps -r requirements-test.txt

test:
	PYTHONPATH=src $(PY) -m pytest -q

eval:
	PYTHONPATH=src $(PY) -m yubimm run

quick:
	PYTHONPATH=src $(PY) -m yubimm run --quick

live:
	PYTHONPATH=src $(PY) -m yubimm live < examples/session.jsonl

clean:
	rm -rf results .pytest_cache .hypothesis
