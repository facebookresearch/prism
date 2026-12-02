# Contributing to PRISM

## Issues

Report a bug, ask a question, or propose a benchmark in a [GitHub issue](https://github.com/facebookresearch/prism/issues/new/choose). The bug and benchmark forms ask for what such an issue needs. The maintainers triage issues and promise no response time.

## Set up

PRISM needs Python 3.10 or later. From the repository root, run:

```bash
make
```

`make` alone runs the `install` target. It creates a venv with `$(PYTHON) -m venv $(VENV)` when `$(VENV)/bin/python` does not exist, and then runs `pip install -e '.[$(EXTRAS)]'` in it. `PYTHON` defaults to `python3`, `VENV` to `.venv`, and `EXTRAS` to `dev`. Set any of them on the command line, as in `make install EXTRAS=dev,torch`, which adds the torch extra that the checkpoint tests need. Keep `VENV` outside the clone or in a directory that `.gitignore` lists, such as `.venv`. `pyproject.toml` sets ruff's `exclude = []`, so `ruff check .` lints every directory of the clone that `.gitignore` does not list. The targets run pip, python, ruff, mypy, and pytest from `$(VENV)/bin`, so none needs an activated venv.

pip installs `prism-storage-bench` beside `prism-bench`, PRISM's earlier distribution name, so a venv that holds `prism-bench` can go on running the older build. To install PRISM where a venv holds `prism-bench`, either recreate the venv, as `make clean` and then `make` do, or first run `python -I -m pip uninstall prism-bench` with the python of that venv. Without `-I`, pip can pick a `prism-bench` that `PYTHONPATH` shows, refuse to remove it because it lies outside the venv, and exit 0 with the venv's copy still installed. Uninstalling `prism-bench` after PRISM is installed beside it removes the files that both distributions install, `bin/prism` among them. Installing PRISM again from the clone makes the `prism` command and `import prism_bench` work again.

The checks in [How to test](AGENTS.md#how-to-test) also run `shellcheck`, which pip does not install. On Debian or Ubuntu, install it with `sudo apt-get install shellcheck`, and on macOS with `brew install shellcheck`.

## Before you open a pull request

Run `make check`. It runs the commands of CI's check job in CI's order, with the tools of the venv that `make install` creates. It leaves out two steps of the job. `make install` runs `pip install -e '.[dev]'`. Only CI runs `python tools/check_start_here.py`, because that check clones the committed HEAD, not your working tree. When shellcheck is not installed, `make check` skips both shellcheck commands and says so. `tests/unit/test_makefile.py` fails when `make check` and the check job differ.

`make test` runs only the unit suite, `make integration` runs the tests marked `integration`, and `make docs` regenerates the generated docs and schemas. `make wheel` builds the sdist in `dist/` and the wheel from that sdist, with the `build` package in a venv of its own, `build/build-venv`. It then runs `make scan-dist`, which unpacks the wheel beside a copy of the sdist in `build/dist-scan` and runs `tools/leakscan.py` with `tools/leak_patterns.txt` over both. It installs the wheel in a fresh venv in `build/wheel-venv`, and from there runs `prism --version` and `prism list`. For each scenario that `prism list --json` names, `prism describe <name> --doc` must exit 0 and print `# <name>` as its first line. It then runs `prism plan validate examples/plans/local-smoke.yaml`, a `selftest.sleep` run, and `prism report --out` on its record. CI's `wheel` job runs `make wheel` on every push and pull request. `make clean` removes the venv, `build`, `dist`, the coverage data, and the tool caches, and keeps `prism-work/`.

[How to test](AGENTS.md#how-to-test) in `AGENTS.md` lists the commands one by one. CI runs the same commands on Python 3.10 to 3.13, its `smoke` job runs each row of `tests/fixtures/smoke_params.json`, at least one per registered scenario, once on two ranks, and its `fault-matrix` job runs the planted faults in twelve shards, as that section describes. That section is also the test bar. Each of the unit suite's nine shards finishes in 240 s on CI's runners, line coverage over all nine stays at 85% or more, and a test that spawns ranks or mounts a bed carries the `integration` marker.

A new scenario follows [How to add a scenario](AGENTS.md#how-to-add-a-scenario).

Keep what the skills and the CLI write, such as site files, plans, job files, records, and selfcheck output, out of your commits. These files hold host names and paths, so `.gitignore` lists the paths that the skills, `prism run`, the agent evals, and the walk-throughs of the docs write them to.

Reviewers check every pull request against [REVIEW.md](REVIEW.md), so read it before you write the change.

## Contributor license agreement

Meta accepts a pull request only after its author has signed Meta's Contributor License Agreement (CLA). Before you open your first pull request, sign the CLA at [code.facebook.com/cla](https://code.facebook.com/cla). The CLA covers all of Meta's open source projects, so you sign it once.

## Code rules

- Every `.py`, `.sh`, `.js`, `.c`, and `.fio` file under `src/`, `tests/`, and `tools/`, outside `tests/golden/`, starts with the two-line license header in its language's comment form, and so does every `#!` script there with no suffix. `python tools/check_headers.py` lists the files that lack it.
- Every module has a docstring, and every public function has a docstring that states its contract.
- Put no internal infrastructure name, personal path, or citation of a private process record in a file, a commit message, or a commit's author and committer. CI's `leaks` job checks each of them against `tools/leak_patterns.txt`. Before each push, a maintainer also runs `python tools/leakscan.py --denylist tools/leak_patterns.txt --denylist DENYLIST --git origin/main..HEAD .`, where `DENYLIST` lists internal infrastructure names and stays outside the repository.
- Keep a comment only for a reason the code cannot show.
- Removing or renaming a field of the record, plan, or summary schema bumps that schema id, for example from `prism.record/v1` to `prism.record/v2`.
- A change to a flag, an exit code, a schema, or a scenario follows [docs/compatibility.md](docs/compatibility.md), which says what PRISM keeps stable between releases.
- A change to a scenario's defaults, op, timed span, or `param_scale` follows B15 of [REVIEW.md](REVIEW.md#changing-a-benchmark): run `python tools/scale_check.py --only <name>`, and say in the commit message what the headline metric measures at 32 nodes of 8 ranks with the defaults and why that is the storage behavior the page claims.

## Dependency floors

Every extra in `pyproject.toml` that names torch, numpy, or fsspec sets the same floor for it. The floors are torch 2.5.0, numpy 1.22.0, and fsspec 2024.5.0, except on Python 3.13, where the torch floor is 2.12.0. Each floor is the oldest version that passes the floor check below on its Python version. One version below each floor fails it:

- torch 2.4.0 fails `tests/unit/test_checkpoint.py`, because `torch.distributed.tensor` exports `DTensor` only from torch 2.5.
- On Python 3.13, torch 2.11.0 fails `tests/unit/test_checkpoint.py`, because a failed DCP save or load reports `cannot pickle code objects` in place of its error.
- numpy 1.21.6 fails `tests/property/test_stats_properties.py`, which calls `numpy.percentile` with `method`.
- fsspec 2024.3.1 fails `tests/unit/test_api_fsspec.py::test_both_apis_do_the_same_work`, because its local filesystem defines no `mv` of its own, so `fs.mv` copies the file and deletes the old one in place of a rename.

CI's `floor-check` job runs the floor check below on Python 3.10 and 3.13. For each version, the job runs the `pip install` line that follows the `# Python <version>` comment, so keep each line right after its comment. It runs each version in two jobs, and `PRISM_TEST_SHARD` gives each job about half the tests of each of the four `pytest` lines, so every test runs once per version. The first line hides torch with `PRISM_TEST_NO_TORCH=1`, because the threads torch starts make the test workers that a process forks after it crash or hang (`tests/conftest.py`). The second line runs the unit tests that use torch, all named for torch, a checkpoint, or the synthetic model, in a session of their own.

When you change a floor, set its pin below to the new floor, and run the floor check in a fresh virtual environment for each Python version. The Python 3.13 command does not pin numpy, because numpy 1.22.0 has no Python 3.13 wheel.

```bash
# Python 3.10
pip install -e '.[dev]' 'torch==2.5.0+cpu' 'numpy==1.22.0' 'fsspec==2024.5.0' --extra-index-url https://download.pytorch.org/whl/cpu
# Python 3.13
pip install -e '.[dev]' 'torch==2.12.0+cpu' 'fsspec==2024.5.0' --extra-index-url https://download.pytorch.org/whl/cpu
# Both
PRISM_TEST_NO_TORCH=1 pytest -q -n auto -m 'not integration'
pytest -q -n auto -m 'not integration' -k 'torch or checkpoint or synthetic_model'
pytest -q tests/integration/test_checkpoint_gloo.py
pytest -q -m integration tests/unit/test_checkpoint.py
```

`tests/unit/test_packaging.py` fails when a floor in `pyproject.toml` differs from its pin for that Python version, or when a Python version in the classifiers gets no floor or two floors for a package.

## Releases

A release sets `__version__` in `src/prism_bench/__init__.py`, adds that version to `CHANGELOG.md`, and runs the `release` workflow with the same version. The version's section of `CHANGELOG.md` takes the entries from under Unreleased, and its heading gives the day of the upload, as in `## 0.1.0 - 2026-12-02`. The workflow builds the sdist and the wheel, runs `make scan-dist` on them, writes their sha256 to `SHA256SUMS`, and uploads the three as the workflow artifact `prism-storage-bench-<version>`, kept 90 days. Its `install` job then downloads that artifact on Python 3.10, 3.11, 3.12, and 3.13, checks `SHA256SUMS`, installs the wheel in a fresh virtual environment, checks that `prism --version` prints `prism <version>`, runs `prism list` and `prism plan validate examples/plans/local-smoke.yaml`, and uploads that environment's `pip freeze` as `prism-storage-bench-<version>-install-<python>`.

The workflow's `publish` input names the package index that receives the release. With `none`, the default, the workflow uploads to no index. With `testpypi` or `pypi`, the job `publish-testpypi` or `publish-pypi` runs after the `build` job and every `install` job have passed. It downloads the artifact, checks `SHA256SUMS`, and uploads the sdist and the wheel, and not `SHA256SUMS`, to [TestPyPI](https://test.pypi.org/) or [PyPI](https://pypi.org/) with `pypa/gh-action-pypi-publish`. An upload job runs only when the workflow was started from the default branch. A run from another branch or from a tag skips it. Neither index replaces a file ([file name reuse](https://docs.pypi.org/publishing/troubleshooting/#why-am-i-getting-a-filename-or-contents-already-exists-or-filename-has-been-previously-used-error)). An upload job fails when the index holds other bytes under one of the two file names. When the index holds the same bytes, the job passes and the index stores nothing (inferred from `_is_duplicate_file` in PyPI's [upload code](https://github.com/pypi/warehouse/blob/main/warehouse/forklift/legacy.py)). A run with `testpypi` rehearses the upload of a version before a run with `pypi` publishes it. `tests/unit/test_makefile.py` fails when an upload job loses one of these rules.

The upload uses [Trusted Publishing](https://docs.pypi.org/trusted-publishers/), so the repository stores no API token of either index. Only the two upload jobs hold `id-token: write`, the permission to ask GitHub for an OIDC token. The index accepts an upload job's token only when its project `prism-storage-bench` has a trusted publisher that names the owner `facebookresearch`, the repository `prism`, and the workflow `release.yml`. Give each publisher the job's environment too, `testpypi` on TestPyPI and `pypi` on PyPI. A publisher that names an environment accepts only a job in that environment. A publisher that names none accepts a job in any environment or in none (both inferred from `_check_environment` in PyPI's [publisher code](https://github.com/pypi/warehouse/blob/main/warehouse/oidc/models/github.py)). An owner of the project adds the publisher in the project's publishing settings on each index. While an index has no project of that name, a user of the index adds the publisher as a [pending publisher](https://docs.pypi.org/trusted-publishers/creating-a-project-through-oidc/) in the account's publishing settings, and the first upload creates the project. Without a matching publisher the upload job fails. GitHub creates an environment, with no protection rule, when a run first uses it ([managing environments](https://docs.github.com/en/actions/how-tos/deploy/configure-and-manage-deployments/manage-environments)), so an upload needs no setup in the repository. The upload jobs' branch condition guards against a mistake and is no access control. A run that someone starts from another branch takes that branch's copy of the workflow, which can drop the condition, and a trusted publisher names no branch ([security model](https://docs.pypi.org/trusted-publishers/security-model/)). To restrict who uploads and from which branch, a repository admin gives the `pypi` environment required reviewers and a deployment branch rule for the default branch. Those rules restrict uploads only when the publisher on PyPI names the `pypi` environment, because a branch's copy of the workflow can drop the job's environment too.

The page of a version on an index shows the long description of its uploaded files ([Making a PyPI-friendly README](https://packaging.python.org/en/latest/guides/making-a-pypi-friendly-readme/)). `tools/pypi_readme.py` builds that description from README.md, with each relative link as a URL of the `main` branch on GitHub and the logo's path as a URL of raw.githubusercontent.com. The page has no copy of the repository's files, so a relative path there leads nowhere. The URLs name the branch, because a release creates no tag. A file that a later change moves or removes leaves a dead link on the page of each version uploaded before it. `tests/unit/test_packaging.py` fails when the description of the built metadata holds a relative link or image path, or when the description or a project URL names a file or directory that the tree lacks. The description is part of the uploaded files, which an index never replaces. After the run with `testpypi`, open the version's page on TestPyPI, `https://test.pypi.org/project/prism-storage-bench/<version>/`, and check that its logo shows and that its links open, before you start the run with `pypi`.

## License

By contributing, you agree that your contributions are licensed under the [MIT License](LICENSE).
