#!/usr/bin/env python3
"""Replay real narrator replies through the game's own text cleanup and check the dialog. No model is called.

    python tools/dialog_audit.py                       # the last 1500 narrations in logs/llm_transcript.jsonl
    python tools/dialog_audit.py --since "2026-11-26"  # only newer ones
    python tools/dialog_audit.py --kinds wrong-speaker,name-for-you --examples 10
    python tools/dialog_audit.py --save-cases          # write each NEW finding as a regression case (see DIALOG_LOOP.md)
    python tools/dialog_audit.py --update-baseline     # accept what is listed now as known (checker false alarms)

How it works: logs/llm_transcript.jsonl holds, for every narration, the prompt the model saw and the raw reply. For each one
this rebuilds the context from the prompt (the player's action, who was present, whether a book script applied), applies
app.agents.narrator.clean_narration_text (the very function the live narrator uses), then tools/dialog_checks.check_dialog.
Findings already in tools/dialog_audit_baseline.json are not shown. Exit code 10 means NEW findings (like the playtest loop).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from app.agents.narrator import (clean_narration_text, find_invented_name, parse_location_confirmation,  # noqa: E402
                                 strip_narration_markup, _SCRIPT_LINE_RE, is_scene_look_action)
from app.world.game_actions import extract_game_actions  # noqa: E402
from dialog_checks import check_dialog  # noqa: E402

TRANSCRIPT = ROOT / "logs" / "llm_transcript.jsonl"
BASELINE = ROOT / "tools" / "dialog_audit_baseline.json"
CASES_DIR = ROOT / "tests" / "fixtures" / "dialog_cases"
REPORT_DIR = ROOT / "logs" / "dialog_audit"


def parse_context(question: str) -> dict:
    """Rebuild what the narrator knew from the prompt it was sent."""
    m = re.search(r"═══ PLAYER ACTION ═══\n(.*?)\n\n", question, re.S)
    action = (m.group(1) if m else "").strip()
    present: list[str] = []
    i = question.find("PHYSICALLY HERE")
    if i != -1:
        for line in question[i:i + 2500].split("\n")[1:]:
            lm = re.match(r"^\s*[•\-\*]\s*(.+?)\s*$", line)
            if lm:
                present.append(lm.group(1))
            elif present and not line.strip():
                break
    pm = re.search(r"Character\s*:\s*(.+?)\s*\(", question)
    script = ""
    j = question.find("THE BOOK'S OWN WORDS")
    if j != -1:
        script = "\n".join(ln for ln in question[j:].split("\n") if _SCRIPT_LINE_RE.match(ln))
    speakers = sorted({m2.group("who").strip() for m2 in _SCRIPT_LINE_RE.finditer(script) if not m2.group("pc")})
    return {"action": action, "present": present, "player_names": [pm.group(1)] if pm else [],
            "script": script, "script_speakers": speakers, "brief": "KEEP THIS REPLY SHORT" in question,
            "scene_resolves": "THIS SCENE ENDS NOW" in question,
            "no_recap": "SETTING (background only" in question and not is_scene_look_action(action) and not script,
            "script_format": "HOW TO WRITE YOUR REPLY (strict)" in question}


def final_text(raw: str, ctx: dict) -> str:
    """What the player is shown for this raw reply: the narrator's own steps, in the narrator's order."""
    text, _tags = extract_game_actions(raw or "")
    text, _loc = parse_location_confirmation(text)
    rendered = False
    if ctx.get("script_format"):
        from app.core.script_format import render_script_reply
        r = render_script_reply(text, ctx["present"], tuple(ctx["player_names"]), ctx["script"], ctx["action"])
        text, rendered = r.text, r.is_script
    text = clean_narration_text(
        text, player_action=ctx["action"], player_names=ctx["player_names"], present_names=ctx["present"],
        book_script=ctx["script"], brief_reply=ctx["brief"], scene_resolves=ctx["scene_resolves"], no_recap=ctx.get("no_recap", False),
        rendered=rendered)
    tokens = {t.lower() for n in ctx["present"] for t in re.findall(r"[A-Za-z']+", n)}
    inv = find_invented_name(text, ctx["present"], tokens)
    if inv:
        name, real = inv
        text = re.sub(re.escape(real) + r"[ \t]+" + re.escape(name), real, text)
        text = re.sub(r"\b" + re.escape(name) + r"\b", real, text)
    return strip_narration_markup(text)


def load_rows(limit: int, since: float | None):
    rows = []
    size = os.path.getsize(TRANSCRIPT)
    with open(TRANSCRIPT, "rb") as f:
        f.seek(max(0, size - 60_000_000))
        f.readline()
        for line in f:
            try:
                d = json.loads(line)
            except ValueError:
                continue
            if d.get("kind") != "stream_chat" or "PHYSICALLY HERE" not in d.get("question", "") or not d.get("response"):
                continue
            if since and float(d.get("ts", 0)) < since:
                continue
            rows.append(d)
    return rows[-limit:]


def signature(kind: str, snippet: str, action: str) -> str:
    norm = re.sub(r"\W+", " ", (snippet or "").lower()).strip()[:80]
    return kind + "|" + hashlib.sha1((norm + "|" + action.lower()[:40]).encode()).hexdigest()[:12]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, default=1500)
    ap.add_argument("--since", help='"YYYY-MM-DD" or "YYYY-MM-DD HH:MM" (local time)')
    ap.add_argument("--kinds", help="comma-separated kinds to show")
    ap.add_argument("--examples", type=int, default=3)
    ap.add_argument("--all", action="store_true", help="include findings already in the baseline")
    ap.add_argument("--include-model", action="store_true", help="also fail on problems only the model's writing can cause")
    ap.add_argument("--save-cases", action="store_true", help="write each new finding as a regression case")
    ap.add_argument("--update-baseline", action="store_true")
    a = ap.parse_args()

    since = None
    if a.since:
        fmt = "%Y-%m-%d %H:%M" if " " in a.since else "%Y-%m-%d"
        since = time.mktime(time.strptime(a.since, fmt))
    baseline = set(json.loads(BASELINE.read_text())) if BASELINE.exists() else set()
    want = set(a.kinds.split(",")) if a.kinds else None

    rows = load_rows(a.limit, since)
    found: list[dict] = []
    for d in rows:
        ctx = parse_context(d["question"])
        if len(ctx["present"]) < 1 or not ctx["action"]:
            continue
        text = final_text(d["response"], ctx)
        for f in check_dialog(ctx["action"], text, ctx["present"], ctx["player_names"], script_speakers=ctx["script_speakers"],
                              brief=ctx["brief"], script=ctx["script"]):
            if want and f.kind not in want:
                continue
            found.append({"kind": f.kind, "severity": f.severity, "detail": f.detail, "snippet": f.snippet, "action": ctx["action"], "ctx": ctx,
                          "raw": d["response"], "final": text, "ts": float(d.get("ts", 0)),
                          "sig": signature(f.kind, f.snippet, ctx["action"])})
    new = [f for f in found if f["sig"] not in baseline and (a.include_model or f["severity"] == "text")]
    model_only = [f for f in found if f["severity"] == "model" and f["sig"] not in baseline]
    shown = found if a.all else (new + (model_only if not a.include_model else []))

    print(f"audited {len(rows)} narrations; {len(found)} findings: {len(new)} NEW that cleanup/attribution code can fix, "
          f"{len(model_only) if not a.include_model else 0} the model's own writing (informational)")
    by = defaultdict(list)
    for f in shown:
        by[f["kind"]].append(f)
    for kind, items in sorted(by.items(), key=lambda kv: -len(kv[1])):
        tag = " (model behaviour: informational)" if items[0]["severity"] == "model" else ""
        print(f"\n== {kind}: {len(items)}{tag}")
        for f in items[-a.examples:]:
            when = time.strftime("%m-%d %H:%M", time.localtime(f["ts"]))
            print(f"  [{when}] action: {f['action'][:70]!r}\n     {f['detail']}\n     …{f['snippet']}")

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    out = REPORT_DIR / f"{time.strftime('%Y%m%d_%H%M%S')}.json"
    out.write_text(json.dumps([{k: v for k, v in f.items() if k != "ctx"} | {"ctx": f["ctx"]} for f in shown], indent=1))
    print(f"\nreport: {out.relative_to(ROOT)}")

    if a.save_cases and new:
        CASES_DIR.mkdir(parents=True, exist_ok=True)
        for f in new:
            cid = f["sig"].replace("|", "_")
            (CASES_DIR / f"{cid}.json").write_text(json.dumps(
                {"id": cid, "kind": f["kind"], "action": f["action"], "present": f["ctx"]["present"],
                 "player_names": f["ctx"]["player_names"], "script": f["ctx"]["script"],
                 "script_speakers": f["ctx"]["script_speakers"], "brief": f["ctx"]["brief"],
                 "scene_resolves": f["ctx"]["scene_resolves"], "raw": f["raw"], "was": f["final"]}, indent=1))
        print(f"saved {len(new)} case(s) to {CASES_DIR.relative_to(ROOT)}")
    if a.update_baseline:
        BASELINE.write_text(json.dumps(sorted(baseline | {f["sig"] for f in found}), indent=1))
        print(f"baseline updated: {len(baseline | {f['sig'] for f in found})} accepted findings")
        return 0
    return 10 if new else 0


if __name__ == "__main__":
    sys.exit(main())
