"""End-to-end smoke test: run the whole pipeline offline on a tiny fake dataset.

This executes `python train.py --smoke`, which builds a temporary fake dataset,
runs preparation, both training stages, resume, and evaluation on CPU. It must
never touch the real data/checkpoints/outputs (everything is in a temp dir).
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_smoke_pipeline():
    result = subprocess.run(
        [sys.executable, "train.py", "--smoke"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=900,
    )
    if result.returncode != 0:
        print(result.stdout)
        print(result.stderr)
    assert result.returncode == 0, "smoke test failed"
    assert "PASSED" in result.stdout
