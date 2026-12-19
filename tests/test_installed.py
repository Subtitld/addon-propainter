"""The frozen, installed add-on: the protocol tests against its binary.

Copyright (C) 2026 Subtitld contributors
SPDX-License-Identifier: GPL-3.0-or-later

    PROPAINTER_TEST_BINARY=/path/to/bin/propainter-addon pytest tests/test_installed.py
"""

from __future__ import annotations

import json
import os
import subprocess

import pytest

BINARY = os.environ.get('PROPAINTER_TEST_BINARY')
pytestmark = pytest.mark.skipif(not BINARY, reason='PROPAINTER_TEST_BINARY is not set')

if BINARY:
    from test_protocol import test_cancel, test_errors, test_hello, test_shutdown, test_takes_the_bar_out  # noqa: F401


def test_self_test():
    done = subprocess.run([BINARY, '--self-test'], capture_output=True, text=True, timeout=900)
    assert done.returncode == 0, done.stderr[-2000:]
    report = json.loads(done.stdout.strip().splitlines()[-1])
    assert report['ok'], report
