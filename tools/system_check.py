#!/usr/bin/env python3
"""Check the installation from a terminal, even when the game will not start: `python tools/system_check.py`.
Run it with the game's own Python (venv/bin/python, or venv\\Scripts\\python on Windows). Exit code 1 if something is
broken."""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)                                          # config.yaml is read from the application folder

from app.core.self_check import format_report, run_checks   # noqa: E402  (standard library only at import)

report = run_checks()
print(format_report(report))
sys.exit(1 if report["counts"]["fail"] else 0)
