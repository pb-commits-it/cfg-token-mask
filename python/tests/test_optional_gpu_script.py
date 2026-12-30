"""CPU dry-run verification tests for the optional GPU decode benchmark harness."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "benchmarks" / "optional_gpu_decode.py"


def test_optional_gpu_script_help_and_dry_run_cpu_zero_cuda_touch() -> None:
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}

    help_proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--help"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert help_proc.returncode == 0, help_proc.stderr
    assert "--dry-run-cpu" in help_proc.stdout

    dry_proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--dry-run-cpu",
            "--vocab-size",
            "32000",
            "--steps",
            "200",
            "--seed",
            "7",
            "--json",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert dry_proc.returncode == 0, dry_proc.stderr
    payload = json.loads(dry_proc.stdout)
    assert payload["mode"] == "dry-run-cpu"
    assert payload["vocab_size"] == 32000
    assert payload["steps"] == 200
    assert payload["invalid_json"] == 0
    assert payload["mask_logits_inplace_us"]["p50"] > 0.0
