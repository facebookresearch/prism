# Copyright (c) Meta Platforms, Inc. and affiliates.
# SPDX-License-Identifier: MIT
#
# Install PRISM into a venv and run CI's checks with the tools in that venv, so no
# target needs an activated venv. tests/unit/test_makefile.py fails when `check`
# differs from the check job of .github/workflows/ci.yml, whose nine unit shards and
# coverage job `check` runs as one unit suite run with the coverage floor.

PYTHON ?= python3
VENV ?= .venv
EXTRAS ?= dev
BIN := $(VENV)/bin
UNIT_SUITE := $(BIN)/pytest -q -n auto -m 'not integration' --durations=10 --cov=prism_bench --cov-report=term-missing --cov-fail-under=85

.PHONY: install test check integration docs wheel scan-dist check-pages clean

# The version check comes first, because the pip of a Python 3.9 venv backtracks
# through old releases of the dependencies for more than 10 minutes and never names
# the Python version.
install:
	$(PYTHON) -c 'import sys; sys.exit("PRISM needs Python 3.10 or later: run make PYTHON=python3.10, or name a later Python." if sys.version_info < (3, 10) else 0)'
	test -x $(BIN)/python || $(PYTHON) -m venv $(VENV)
	$(BIN)/pip install -e '.[$(EXTRAS)]'

test:
	$(UNIT_SUITE)

# The check job without its pip install, which install runs, and without
# tools/check_start_here.py, which clones the committed HEAD instead of reading this
# tree (docs/start-here.md#how-this-page-is-checked).
check:
	$(BIN)/ruff check .
	$(BIN)/ruff format --check .
	$(BIN)/mypy --strict src tests tools
	$(UNIT_SUITE)
	$(BIN)/python tools/gen_docs.py --check
	node docs/benchmarks/_shared/check.mjs
	$(BIN)/python tools/check_headers.py
	set -e; for f in tools/*.sh tools/*/*.sh; do bash -n "$$f"; done
	if command -v shellcheck >/dev/null; then shellcheck tools/*.sh tools/*/*.sh; else echo 'shellcheck is not installed, skipped'; fi
	if command -v shellcheck >/dev/null; then shellcheck -s sh src/prism_bench/remote/scripts/*.sh tests/support/fakeslurm/* tests/support/fakeclock/date; else echo 'shellcheck is not installed, skipped'; fi

integration:
	$(BIN)/pytest -q -n auto -m integration --durations=10

docs:
	$(BIN)/python tools/gen_docs.py

# The build package gets its own venv, because .[dev] lacks it and build/wheel-venv
# must hold only the wheel and its dependencies.
wheel:
	rm -rf dist build/build-venv build/wheel-venv
	$(BIN)/python -m venv build/build-venv
	build/build-venv/bin/pip install build
	build/build-venv/bin/python -m build --outdir dist .
	$(MAKE) scan-dist
	$(BIN)/python -m venv build/wheel-venv
	build/wheel-venv/bin/pip install dist/*.whl
	build/wheel-venv/bin/prism --version
	build/wheel-venv/bin/prism list
	$(MAKE) check-pages
	build/wheel-venv/bin/prism plan validate examples/plans/local-smoke.yaml
	rm -rf build/wheel-smoke
	mkdir -p build/wheel-smoke/target
	build/wheel-venv/bin/prism run selftest.sleep --target build/wheel-smoke/target --set ops=10 --set tolerance_ns=1000000000 --out build/wheel-smoke/records
	build/wheel-venv/bin/prism report build/wheel-smoke/records/*.json --out build/wheel-smoke/report

scan-dist:
	rm -rf build/dist-scan
	mkdir -p build/dist-scan
	cp dist/*.tar.gz build/dist-scan/
	$(BIN)/python -m zipfile -e dist/*.whl build/dist-scan/wheel
	$(BIN)/python tools/leakscan.py --denylist tools/leak_patterns.txt build/dist-scan

# The page check unsets PYTHONPATH, which Python searches before site-packages, so a
# source tree on it cannot serve a page that the wheel lacks.
check-pages:
	@set -e; unset PYTHONPATH; \
		scenarios=$$(build/wheel-venv/bin/prism list --json); \
		names=$$(printf '%s\n' "$$scenarios" | build/wheel-venv/bin/python -c 'import json, sys; print(*(s["name"] for s in json.load(sys.stdin)["scenarios"]))'); \
		for name in $$names; do \
			page=$$(build/wheel-venv/bin/prism describe "$$name" --doc); \
			if ! printf '%s\n' "$$page" | (IFS= read -r heading && test "$$heading" = "# $$name"); then \
				printf 'prism describe %s --doc must start with "# %s"\n' "$$name" "$$name" >&2; \
				exit 1; \
			fi; \
		done

# Paths by name, because git clean -X would also remove prism-work/ and its campaigns.
clean:
	rm -rf $(VENV) build dist .coverage .pytest_cache .mypy_cache .ruff_cache .hypothesis
