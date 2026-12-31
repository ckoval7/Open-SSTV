# SPDX-License-Identifier: GPL-3.0-or-later
"""Importing ``open_sstv`` limits OpenBLAS to one thread before NumPy loads."""
from __future__ import annotations

import os
import subprocess
import sys

import pytest

_CHECK = (
    "import sys, open_sstv, os;"
    "assert 'numpy' not in sys.modules, 'numpy loaded before the limit was set';"
    "print(os.environ['OPENBLAS_NUM_THREADS'])"
)


@pytest.mark.parametrize(("preset", "expected"), [(None, "1"), ("4", "4")])
def test_import_limits_openblas_and_keeps_user_value(preset: str | None, expected: str) -> None:
    env = {k: v for k, v in os.environ.items() if k != "OPENBLAS_NUM_THREADS"}
    if preset is not None:
        env["OPENBLAS_NUM_THREADS"] = preset
    env["PYTHONPATH"] = os.pathsep.join(p for p in sys.path if p)
    out = subprocess.run([sys.executable, "-c", _CHECK], env=env, capture_output=True, text=True,
                         check=True)
    assert out.stdout.strip() == expected
