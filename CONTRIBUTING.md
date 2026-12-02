# Contributing

Layout, rules and design decisions are in [AGENTS.md](AGENTS.md); read it first.

- Run `make test lint integration` before sending a change. All three run offline (the integration tests use
  `tools/mock_server.py` on 127.0.0.1). `make bootstrap` sets up a `.venv` with ruff. It first upgrades pip inside
  `.venv` (an old system pip cannot do the editable install of a `pyproject.toml`-only project). There is no
  `requirements.txt`; the dependencies are in `pyproject.toml`.
- A new test goes in the test file named after the module it exercises (`bench/results.py` is tested in
  `tests/test_results.py`); create that file when it is missing. `make coverage` runs both suites under coverage.py
  (the `dev` extra) and prints a per-module table with the missing lines; there is no threshold.
- Python 3.9+, standard library only, no runtime dependencies.
- CI (`.github/workflows/ci.yml`) runs the unit and integration tests on Linux with Python 3.9 to 3.14, on macOS and
  on Windows (3.14 on both; the Windows job is marked `continue-on-error` until its first green run), lint once, the
  unit tests once with an ASCII console, and a wheel check (`tools/check_wheel.py`, then an install in a clean venv).
- No raw transcripts, secrets or personal data in commits. Ask before running anything against a server someone else
  is using.
- Bug reports: include the output of `replay-bench --discover --endpoint URL` for the server in question and a
  scrubbed state file made with `replay-bench --export-state NAME` (add `--no-answers` or `--no-device` if you prefer
  not to share answers or hardware names).
