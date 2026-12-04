#!/bin/sh
# The steps of the container CI job (.github/workflows/ci.yml, job `test`), run from the checkout inside an official
# python:<version>-slim image. CI calls one step per workflow step; `make check-docker` runs `all` in the same images,
# so a local run and CI execute the same commands.
#
#   sh tools/ci_container.sh lint|unit|integration|ascii|install|all
#
# Lint and the ASCII-console unit run happen once, on LINT_PYTHON: the rules do not depend on the interpreter.
set -eu

LINT_PYTHON=3.13
RUFF_VERSION=0.17.6
py=$(python -c 'import sys; print("%d.%d" % sys.version_info[:2])')

step() {
    printf '\n==> %s (python %s)\n' "$1" "$py"
}

lint() {
    if [ "$py" != "$LINT_PYTHON" ]; then
        printf 'lint: runs on python %s only\n' "$LINT_PYTHON"
        return 0
    fi
    step "Lint"
    pip install --quiet --disable-pip-version-check "ruff==$RUFF_VERSION"
    ruff check .
}

unit() {
    step "Unit tests"
    python -m unittest discover -s tests
}

integration() {
    step "Integration tests (mock server on 127.0.0.1)"
    python -m unittest discover -s tests/integration
}

# A console that cannot encode the box-drawing characters must get degraded output, not UnicodeEncodeError.
ascii() {
    if [ "$py" != "$LINT_PYTHON" ]; then
        printf 'ascii: runs on python %s only\n' "$LINT_PYTHON"
        return 0
    fi
    step "Unit tests with an ASCII console"
    PYTHONIOENCODING=ascii python -m unittest discover -s tests
}

install() {
    step "Wheel check, install and dry run"
    dist=$(mktemp -d)
    pip wheel --quiet --disable-pip-version-check --no-deps -w "$dist" .
    python tools/check_wheel.py "$dist"/*.whl
    pip install --quiet --disable-pip-version-check "$dist"/*.whl
    (cd /tmp && replay-bench --dry-run --preset quickstart)
}

case "${1:-}" in
    lint) lint ;;
    unit) unit ;;
    integration) integration ;;
    ascii) ascii ;;
    install) install ;;
    all) lint; unit; integration; ascii; install ;;
    *) echo "usage: sh tools/ci_container.sh lint|unit|integration|ascii|install|all" >&2; exit 2 ;;
esac
