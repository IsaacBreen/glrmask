"""The documented example is the same script exercised on a real model."""

import os
from pathlib import Path
import re
import subprocess
import sys

import pytest


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "examples/python/constrained_chat_qwen35.py"


def test_worked_example_matches_docs():
    page = (ROOT / "docs/worked-example.md").read_text(encoding="utf-8")
    block, = re.findall(r"^~~~python\n(.*?)^~~~$", page.replace(chr(96), "~"), re.M | re.S)
    assert block.rstrip() == SCRIPT.read_text(encoding="utf-8").rstrip()


@pytest.mark.skipif(
    os.environ.get("GLRMASK_RUN_MODEL_EXAMPLE") != "1",
    reason="opt in to the real CPU model download and inference",
)
def test_worked_example_real_model():
    result = subprocess.run(
        [sys.executable, str(SCRIPT)], cwd=ROOT, capture_output=True,
        text=True, encoding="utf-8", errors="replace", timeout=600,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    match = re.search(r"thinking tokens: (\d+)/256", result.stdout)
    assert match and int(match.group(1)) <= 256
    assert "answer:" in result.stdout
    print(result.stdout)
