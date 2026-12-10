"""Software, hardware and code-version record for experiment outputs."""

from __future__ import annotations

import os
import platform
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path


def _git(*args: str) -> str | None:
    try:
        return subprocess.run(
            ["git", *args], cwd=Path(__file__).parent, capture_output=True,
            text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def environment() -> dict:
    status = _git("status", "--porcelain")
    return {
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": None if status is None else bool(status),
        "python": platform.python_version(),
        "packages": {p: version(p) for p in ("numpy", "scipy", "pyyaml")},
        "system": platform.platform(),
        "processor": platform.machine(),
        "cpu_count": os.cpu_count(),
        "command": sys.argv,
    }
