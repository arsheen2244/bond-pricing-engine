# Yubi Challenge P1: bond pricing engine. `make help` lists targets.
PY ?= python
IMAGE ?= yubi-bond:latest
export PYTHONPATH := src
export PYTHONHASHSEED := 0

.PHONY: help install run api test test-deep parity bench lint sample lock ci docker-build docker-run docker-api docker-test clean

help:          ## list targets
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | sed -E 's/:.*## /\t/'

install:       ## install pinned, hash-verified dependencies
	$(PY) -m pip install --require-hashes --no-deps -r requirements.lock

run:           ## full pipeline (< 3 min): sample, both engines, parity, determinism, benchmarks, results/
	$(PY) -m yubi_bond run

api:           ## HTTP API + UI on http://localhost:8000 (OpenAPI docs at /docs)
	$(PY) -m yubi_bond api

test:          ## unit + golden + Hypothesis property + parity + edge suites
	$(PY) -m pytest

test-deep:     ## 3,000 Hypothesis examples per property, 20,000-bond parity
	HYPOTHESIS_PROFILE=deep PARITY_N=20000 $(PY) -m pytest

parity:        ## fast vs oracle on N bonds (PARITY_N, default 100000), sharded across cores
	$(PY) -m yubi_bond parity -n $${PARITY_N:-100000}

bench:         ## benchmark tables only
	$(PY) -m yubi_bond bench

lint:          ## ruff
	$(PY) -m ruff check src tests

sample:        ## regenerate data/sample (seeded bonds + oracle expected outputs)
	$(PY) -m yubi_bond sample -n 200

lock:          ## regenerate requirements.lock with hashes (needs pip-tools)
	$(PY) -m piptools compile --generate-hashes --allow-unsafe --strip-extras --no-header -o requirements.lock requirements.in

ci: lint test run  ## what CI runs on every commit

docker-build:  ## build the pinned image
	docker build -t $(IMAGE) .

docker-run: docker-build  ## `make run` inside the container
	docker run --rm $(IMAGE)

docker-api: docker-build  ## API + UI from the container on http://localhost:8000
	docker run --rm -p 8000:8000 $(IMAGE) python -m yubi_bond api --host 0.0.0.0

docker-test: docker-build  ## test suite inside the container
	docker run --rm $(IMAGE) python -m pytest

clean:         ## remove generated outputs and tool caches
	$(PY) -c "import shutil; [shutil.rmtree(p, ignore_errors=True) for p in ('results', '.pytest_cache', '.ruff_cache', '.hypothesis')]"
