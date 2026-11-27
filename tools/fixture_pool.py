#!/usr/bin/env python3
"""The key a message is stored under in a fixture's message pool, shared by every fixture builder.

Fixture v1 stores each message once in `messages` and refers to it from an entry by index, so the builders
(tools/omp_fixture.py, tools/judge_fixture.py, tools/capture_fixture.py) must key a message identically: two key
functions that disagree store the same message twice, and the stream prefix tests compare different strings.
"""
from __future__ import annotations

import json
from typing import Any


def message_key(m: Any) -> str:
    """The key of one message: canonical JSON with the keys sorted, so equal content always keys equal."""
    return json.dumps(m, sort_keys=True)
