"""Secret / personal-data patterns shared by tools/omp_session_pii_scan.py and tools/omp_fixture.py."""
from __future__ import annotations

import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from bench.scrub import PATTERNS, patterns, scan_text  # noqa: E402,F401 re-exported for tools/
