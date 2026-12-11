"""Youssef's standalone pattern-agent scripts (src/pattern_agent_youssef/), run as they are meant
to be run: `python test_x.py` from inside that folder. They write only to its git-ignored data/ and
outputs/ folders. test_triviality trains a model per scenario family (~35 s), so it is opt-in:
set FRAUDSCOPE_SLOW=1 to include it.
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import pytest

FOLDER = Path(__file__).resolve().parents[1] / "src" / "pattern_agent_youssef"
SCRIPTS = sorted(p.name for p in FOLDER.glob("test_*.py"))
SLOW = {"test_triviality.py"}


@pytest.mark.parametrize("script", SCRIPTS)
def test_youssef_script(script: str) -> None:
    if script in SLOW and not os.environ.get("FRAUDSCOPE_SLOW"):
        pytest.skip("slow; set FRAUDSCOPE_SLOW=1")
    r = subprocess.run([sys.executable, script], cwd=FOLDER, capture_output=True, text=True, timeout=300,
                       env={**os.environ, "PYTHONIOENCODING": "utf-8"})
    out = r.stdout + r.stderr
    assert r.returncode == 0, out[-3000:]
    assert "FAIL" not in r.stdout, out[-3000:]
