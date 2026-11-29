"""Helpers that three or more test files shared as identical copies. A test file imports them as `from helpers import
...` (the tests directory is on sys.path, as for `isolation`). Helpers used by one or two files stay in those files."""

import contextlib
import io

import replay_bench


def run_code(*argv, stdout=None, stderr=None):
    """(stdout, stderr, exit code) of main(argv); SystemExit is caught."""
    out, err, code = stdout or io.StringIO(), stderr or io.StringIO(), 0
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            replay_bench.main(list(argv))
        except SystemExit as e:
            code = e.code or 0
    return out.getvalue(), err.getvalue(), code
