#!/bin/sh
# `make check-docker`: the Linux container job of .github/workflows/ci.yml, run locally in Docker. For each python
# version it starts the official python:<version>-slim image (the one CI uses), installs git, clones HEAD fresh, as
# actions/checkout does, and runs tools/ci_container.sh all. Uncommitted work is left out, as in CI: commit first.
#
#   sh tools/ci_docker.sh 3.9 3.13
#
# Exit 0 when every image is green, 1 when one is red, 2 without a running Docker.
set -eu

[ "$#" -gt 0 ] || set -- 3.9 3.13
if ! docker info >/dev/null 2>&1; then
    echo "error: check-docker needs a running Docker (docker info failed)" >&2
    exit 2
fi

sha=$(git rev-parse HEAD)
short=$(git rev-parse --short HEAD)
# The common git dir also works from a linked worktree, whose .git is only a pointer file.
gitdir=$(cd "$(git rev-parse --git-common-dir)" && pwd)
if [ -n "$(git status --porcelain)" ]; then
    echo "check-docker: testing HEAD $short; uncommitted changes are left out"
fi

# Runs inside the container: $1 is the commit to test.
inner='
apt-get update -qq
apt-get install -y -qq --no-install-recommends git >/dev/null
git config --global --add safe.directory "*"
git clone -q --no-local file:///src.git /work
cd /work
git checkout -q "$1"
sh tools/ci_container.sh all
'

for version in "$@"; do
    echo "==> python:$version-slim at $short"
    if ! docker run --rm -v "$gitdir:/src.git:ro" "python:$version-slim" sh -ec "$inner" sh "$sha"; then
        echo "check-docker: RED on python $version"
        exit 1
    fi
done
echo "check-docker: GREEN (python $*)"
