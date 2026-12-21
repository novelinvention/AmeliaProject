#!/usr/bin/env python3
"""The dialog test-fix-test loop, one pass: replay -> check -> (stop with an issue file) | all clean.

    python tools/dialog_loop.py                    # audit the last 1500 logged narrations + run the dialog regression tests
    python tools/dialog_loop.py --since 2026-11-27 # only this session's play
    python tools/dialog_loop.py --limit 4000

Exit 0: no new problems and the tests pass. Exit 10: it wrote logs/dialog_audit/issue_NNN.md describing what to fix; fix the
cause (see .claude/skills/dialog-triage/SKILL.md), re-run, and repeat until it exits 0. Nothing here calls a model, so a pass
takes seconds and can run as often as needed. DIALOG_LOOP.md explains the whole process.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "logs" / "dialog_audit"
TESTS = "dialog_loop or dialogue or split or speaker or wrong_speaker or brief_reply or tts"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", default="1500")
    ap.add_argument("--since")
    a = ap.parse_args()
    py = sys.executable
    OUT.mkdir(parents=True, exist_ok=True)

    cmd = [py, str(ROOT / "tools" / "dialog_audit.py"), "--limit", a.limit, "--examples", "6", "--save-cases"]
    if a.since:
        cmd += ["--since", a.since]
    audit = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    out = "\n".join(l for l in audit.stdout.splitlines() if "Warning" not in l)
    print(out)

    tests = subprocess.run([py, "-m", "pytest", "tests", "-q", "-p", "no:cacheprovider", "-x", "-k", TESTS],
                           cwd=ROOT, capture_output=True, text=True)
    tail = tests.stdout.strip().splitlines()[-1] if tests.stdout.strip() else "no output"
    print("\nregression tests:", tail)

    if audit.returncode == 0 and tests.returncode == 0:
        print("\nCLEAN: every replayed narration passes the dialog checks and the regression tests pass.")
        return 0

    n = 1 + max([int(p.stem.split("_")[1]) for p in OUT.glob("issue_*.md") if p.stem.split("_")[1].isdigit()] or [0])
    issue = OUT / f"issue_{n:03d}.md"
    issue.write_text(
        f"# Dialog issue {n:03d} ({time.strftime('%Y-%m-%d %H:%M')})\n\n"
        f"Found by tools/dialog_loop.py. Follow .claude/skills/dialog-triage/SKILL.md: decide per finding whether it is a "
        f"splitter/cleanup bug (fix the code, keep the case in tests/fixtures/dialog_cases) or a checker false alarm "
        f"(fix tools/dialog_checks.py, or baseline it with `python tools/dialog_audit.py --update-baseline`).\n\n"
        f"## Audit\n\n```\n{out}\n```\n\n## Regression tests\n\n```\n{tests.stdout[-3000:]}\n```\n")
    print(f"\nissue written: {issue.relative_to(ROOT)}")
    return 10


if __name__ == "__main__":
    sys.exit(main())
