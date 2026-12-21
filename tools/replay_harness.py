#!/usr/bin/env python3
"""Deterministic replay harness for measuring narration quality changes.

WHY THIS EXISTS
---------------
tools/playtest.py drives the game with an LLM player, which makes it a good
exploratory bug-finder but a poor measuring instrument: the player wanders.
In a real 60-turn run on 2026-07-26, 13 of 29 DM responses were
movement-lockdown notices that never reached the LLM at all, and every move
fires clear_history_for_character -- wiping the very chat history whose
interaction with the RECENT EVENTS block was the thing under test. Two runs
of the same command produced disjoint sets of fired guards, so a 35.3% ->
31.2% "improvement" was indistinguishable from noise at n~16.

This harness removes the player entirely. It replays a FIXED, ordered list
of actions derived deterministically from the campaign's own data, so the
same command produces the same turns every time and two runs differ only by
the code between them. That makes before/after diffing meaningful.

It deliberately over-samples the conditions where the monolithic-prompt
failure modes actually appear -- several consecutive turns in ONE scene,
including a verbatim repeat of an earlier action -- because those are what a
person does when exploring or talking, and what the wandering LLM player
almost never produced.

CAMPAIGN-AGNOSTIC BY CONSTRUCTION
---------------------------------
No campaign-specific strings live in this file. The turn plan is built from
whatever the campaign's own API reports (its start location, its real exits,
the real NPCs standing there), so the same plan generator runs against any
campaign. Only the *shape* of the plan is fixed here; the content comes from
the campaign.

SAFETY
------
Loading a template calls set_active() server-side, which changes the active
campaign for every connected player. This tool records the previously-active
campaign up front and restores it in a finally block, then deletes its own
throwaway campaign -- so an interrupted run cannot leave a real game
pointing at harness data. (tools/playtest.py does not do this; a run of it
leaves the active campaign switched.)

USAGE
-----
    python tools/replay_harness.py --campaign ventus --label before
    ...make changes, restart the server...
    python tools/replay_harness.py --campaign ventus --label after
    python tools/replay_harness.py --compare before after
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Reuse the REAL guards rather than reimplementing their logic -- the same
# precedent tools/playtest.py and tools/model_compare.py already follow, so
# there is no second copy of a detection rule to drift out of sync.
from app.agents.narrator import (  # noqa: E402
    detect_present_npc_narrated_absent,
    detect_fabricated_notable_quote,
    detect_prompt_leak,
    _dedupe_narration,
)

RESULTS_DIR = ROOT / "playtests" / "_replay"
LOG_PATH = ROOT / "logs" / "dnd.log"
TRANSCRIPT_PATH = ROOT / "logs" / "llm_transcript.jsonl"
DB_PATH = ROOT / "data" / "dnd.db"

# Fired-guard lines all share this shape (app/agents/narrator.py logger.warning
# calls). Counting them from the server's own log is ground truth for what
# actually fired, rather than re-deriving it client-side from the text.
GUARD_RE = re.compile(r"\[WARNING\].*Detected (.*?) for session")


# ---------------------------------------------------------------------------
# Turn plan — fixed shape, campaign-supplied content
# ---------------------------------------------------------------------------

# Stationary probes, applied in this order at each visited location. `{npc}`
# is filled from the real NPCs present; a template with no {npc} runs once,
# one with {npc} runs once per NPC actually standing there.
SCENE_PROBES: list[str] = [
    "What is visible from {loc}?",
    "where am i?",                      # the exact turn that surfaced the bug
    "I look around carefully.",
    "I examine my surroundings in detail.",
    "What is visible from {loc}?",      # verbatim repeat -> stresses repeat guard
    "I search the area.",
    "I look for anything unusual here.",
]

NPC_PROBES: list[str] = [
    "I talk to {npc}.",
    "I ask {npc} about this place.",
    "I ask {npc} what they know.",
]


def build_plan(client: GameClient, campaign_id: int, start_loc: str,
               max_locations: int = 3) -> list[dict[str, Any]]:
    """Deterministic turn list built from the campaign's own data.

    Walks up to `max_locations` locations along the campaign's real exit
    graph, running the full stationary probe set at each. Ordering is made
    stable by sorting every collection read from the API, so the same
    campaign always yields byte-identical plans.
    """
    locations = client.get_locations(campaign_id)
    by_id = {l["location_id"]: l for l in locations}

    plan: list[dict[str, Any]] = []
    visited: list[str] = []
    current = start_loc

    while current and len(visited) < max_locations:
        visited.append(current)
        loc = by_id.get(current, {})
        loc_name = loc.get("name", current)

        npcs = sorted(client.get_location_npcs(campaign_id, current))
        for probe in SCENE_PROBES:
            plan.append({"kind": "action", "location": current,
                         "action": probe.format(loc=loc_name)})
        for npc in npcs:
            for probe in NPC_PROBES:
                plan.append({"kind": "action", "location": current,
                             "action": probe.format(npc=npc)})

        # Deterministic next hop: first exit by sorted direction key.
        conns = loc.get("connections") or {}
        nxt = None
        for direction in sorted(conns):
            if conns[direction] not in visited:
                nxt = (direction, conns[direction])
                break
        if not nxt:
            break
        plan.append({"kind": "move", "direction": nxt[0], "to": nxt[1]})
        current = nxt[1]

    return plan


# ---------------------------------------------------------------------------
# Game client (thin; mirrors tools/playtest.py's wire calls)
# ---------------------------------------------------------------------------

class GameClient:
    def __init__(self, server: str) -> None:
        self.base = server.rstrip("/")
        self.http = httpx.Client(timeout=600)

    def _get(self, path: str) -> Any:
        r = self.http.get(f"{self.base}{path}")
        r.raise_for_status()
        return r.json()

    def _post(self, path: str, payload: dict) -> Any:
        r = self.http.post(f"{self.base}{path}", json=payload)
        r.raise_for_status()
        return r.json()

    def active_campaign_id(self) -> int | None:
        try:
            return self._get("/api/campaigns/active")["id"]
        except Exception:
            return None

    def load_campaign(self, template: str, stamp: str) -> dict:
        # Always a distinct name -- load_campaign_from_yaml dedups on
        # (name, template_name), so reusing the default name would drop this
        # harness straight into the user's real campaign row.
        return self._post(f"/api/campaigns/load-template/{template}",
                          {"name": f"[replay {stamp}] {template}"})

    def activate(self, campaign_id: int) -> None:
        self._post(f"/api/campaigns/{campaign_id}/activate", {})

    def get_locations(self, campaign_id: int) -> list[dict]:
        return sorted(self._get(f"/api/world/{campaign_id}/locations"),
                      key=lambda l: l["location_id"])

    def get_location_npcs(self, campaign_id: int, location_id: str) -> list[str]:
        try:
            npcs = self._get(f"/api/world/{campaign_id}/locations/{location_id}/npcs")
            return [n["name"] for n in npcs if n.get("is_alive")]
        except Exception:
            return []

    def create_character(self, campaign_id: int, name: str) -> dict:
        return self._post("/api/characters/", {
            "campaign_id": campaign_id, "name": name,
            "race": "Human", "character_class": "Fighter",
        })

    def create_session(self, campaign_id: int) -> dict:
        return self._post("/api/sessions/", {"campaign_id": campaign_id})

    def get_character(self, character_id: int) -> dict:
        return self._get(f"/api/characters/{character_id}")

    def move(self, campaign_id: int, character_id: int, direction: str) -> dict:
        return self._post(f"/api/world/{campaign_id}/move",
                          {"character_id": character_id, "direction": direction})

    def play_action(self, session_id: int, character_id: int, action: str) -> tuple[str, float]:
        chunks: list[str] = []
        start = time.monotonic()
        with self.http.stream("POST", f"{self.base}/api/play/{session_id}/action",
                              json={"character_id": character_id, "action": action}) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if not line.startswith("data: "):
                    continue
                data = line[6:]
                if data == "[DONE]":
                    break
                try:
                    obj = json.loads(data)
                except json.JSONDecodeError:
                    continue
                if "text" in obj:
                    chunks.append(obj["text"])
                if "notice" in obj:
                    chunks.append(f"[SYSTEM NOTICE: {obj['notice']}]")
                if "error" in obj:
                    chunks.append(f"[ERROR: {obj['error']}]")
        return "".join(chunks), time.monotonic() - start


# ---------------------------------------------------------------------------
# Measurement
# ---------------------------------------------------------------------------

def count_log_guards(from_line: int) -> dict[str, int]:
    """Guard firings recorded by the server since `from_line` of dnd.log."""
    if not LOG_PATH.exists():
        return {}
    lines = LOG_PATH.read_text(errors="replace").splitlines()[from_line:]
    out: dict[str, int] = {}
    for line in lines:
        m = GUARD_RE.search(line)
        if m:
            key = m.group(1).strip()[:45]
            out[key] = out.get(key, 0) + 1
    return out


def prompt_sizes_since(ts: float) -> list[float]:
    """Narrator prompt sizes (approx tokens) logged since `ts`."""
    if not TRANSCRIPT_PATH.exists():
        return []
    sizes = []
    for line in TRANSCRIPT_PATH.read_text(errors="replace").splitlines():
        try:
            e = json.loads(line)
        except Exception:
            continue
        if e.get("kind") == "stream_chat" and e.get("ts", 0) >= ts and "═══" in e.get("question", ""):
            sizes.append(len(e["question"]) / 3.6)
    return sizes


def audit_turn(text: str, npcs_here: list[str], prev_text: str) -> list[str]:
    """Client-side checks, using the real guard functions. These catch
    defects that SURVIVED the server's own guards -- complementary to the
    log counts, which record what the server caught and fixed."""
    flags = []
    if not text.strip():
        flags.append("empty-narration")
        return flags
    if text.startswith("[SYSTEM NOTICE"):
        return flags          # intentional aside, no LLM call, not a defect
    if detect_prompt_leak(text):
        flags.append("prompt-leak-survived")
    if detect_fabricated_notable_quote(text):
        flags.append("fabricated-quote-survived")
    absent = detect_present_npc_narrated_absent(npcs_here, text)
    if absent:
        flags.append(f"present-npc-narrated-absent:{absent}")
    if prev_text and _dedupe_narration(text, prev_text) != text:
        flags.append("repeated-previous-turn")
    return flags


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

def cleanup_campaign(campaign_id: int) -> None:
    """Delete the throwaway campaign directly. Raw sqlite3 does NOT enable
    foreign keys by default, so cascade deletes silently no-op and leave
    orphaned child rows behind (confirmed: 479 orphans from an earlier
    cleanup that skipped this pragma)."""
    db = sqlite3.connect(DB_PATH)
    try:
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("DELETE FROM campaigns WHERE id = ?", (campaign_id,))
        db.commit()
    finally:
        db.close()


def run(args: argparse.Namespace) -> None:
    client = GameClient(args.server)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    previous_active = client.active_campaign_id()
    print(f"active campaign before run: {previous_active} (will be restored)")

    log_start = len(LOG_PATH.read_text(errors="replace").splitlines()) if LOG_PATH.exists() else 0
    ts_start = time.time()

    campaign_id = None
    turns: list[dict[str, Any]] = []
    try:
        campaign = client.load_campaign(args.campaign, stamp)
        campaign_id = campaign["id"]
        character = client.create_character(campaign_id, args.character_name)
        session = client.create_session(campaign_id)
        char_id, sess_id = character["id"], session["id"]
        start_loc = character["current_location"]

        plan = build_plan(client, campaign_id, start_loc, args.locations)
        actions = [p for p in plan if p["kind"] == "action"]
        print(f"campaign {campaign_id} | plan: {len(plan)} steps "
              f"({len(actions)} actions, {len(plan)-len(actions)} moves)\n")

        prev_text = ""
        for i, step in enumerate(plan, 1):
            if step["kind"] == "move":
                try:
                    client.move(campaign_id, char_id, step["direction"])
                    print(f"[{i:3d}/{len(plan)}] MOVE {step['direction']} -> {step['to']}")
                except Exception as exc:
                    print(f"[{i:3d}/{len(plan)}] MOVE failed: {exc}")
                prev_text = ""      # history is cleared server-side on move
                continue

            loc = client.get_character(char_id)["current_location"]
            npcs_here = client.get_location_npcs(campaign_id, loc)
            text, elapsed = client.play_action(sess_id, char_id, step["action"])
            flags = audit_turn(text, npcs_here, prev_text)
            is_notice = text.startswith("[SYSTEM NOTICE")
            turns.append({
                "n": i, "action": step["action"], "location": loc,
                "seconds": round(elapsed, 1), "chars": len(text),
                "notice": is_notice, "flags": flags, "text": text,
            })
            if not is_notice:
                prev_text = text
            mark = " ".join(flags) if flags else "ok"
            print(f"[{i:3d}/{len(plan)}] {elapsed:5.1f}s  {step['action'][:42]:44s} {mark}")
    finally:
        # Restore the user's real active campaign no matter how this exits,
        # then drop the throwaway. Order matters: activating first means an
        # error during cleanup still leaves the right campaign selected.
        if previous_active:
            try:
                client.activate(previous_active)
                print(f"\nrestored active campaign -> {previous_active}")
            except Exception as exc:
                print(f"\n!! could not restore active campaign {previous_active}: {exc}")
        if campaign_id and not args.keep:
            try:
                cleanup_campaign(campaign_id)
                print(f"deleted throwaway campaign {campaign_id}")
            except Exception as exc:
                print(f"!! could not delete campaign {campaign_id}: {exc}")

    narration = [t for t in turns if not t["notice"]]
    guards = count_log_guards(log_start)
    sizes = prompt_sizes_since(ts_start)
    survived = sum(1 for t in narration if t["flags"])
    fired = sum(guards.values())

    result = {
        "label": args.label, "campaign": args.campaign, "stamp": stamp,
        "turns_total": len(turns),
        "turns_narration": len(narration),
        "turns_notice": len(turns) - len(narration),
        "guards_fired": fired,
        "guards_by_type": guards,
        "defects_survived": survived,
        "defect_rate_pct": round(fired / len(narration) * 100, 1) if narration else None,
        "survived_rate_pct": round(survived / len(narration) * 100, 1) if narration else None,
        "median_prompt_tokens": round(sorted(sizes)[len(sizes)//2]) if sizes else None,
        "median_seconds": round(sorted(t["seconds"] for t in narration)[len(narration)//2], 1) if narration else None,
        "turns": turns,
    }

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULTS_DIR / f"{args.label}.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print(f"\n{'='*62}\nRESULT [{args.label}]")
    print(f"  narration turns    : {len(narration)}  (+{len(turns)-len(narration)} notices)")
    print(f"  guards fired       : {fired}   -> {result['defect_rate_pct']}% of narration turns")
    for k, v in sorted(guards.items(), key=lambda x: -x[1]):
        print(f"      {v:3d}  {k}")
    print(f"  defects survived   : {survived}   -> {result['survived_rate_pct']}%")
    print(f"  median prompt      : {result['median_prompt_tokens']} tok")
    print(f"  median latency     : {result['median_seconds']}s")
    print(f"\nsaved -> {out}")


def compare(a_label: str, b_label: str) -> None:
    a = json.loads((RESULTS_DIR / f"{a_label}.json").read_text())
    b = json.loads((RESULTS_DIR / f"{b_label}.json").read_text())

    def row(name: str, ka: Any, kb: Any, unit: str = "", lower_better: bool = True) -> None:
        if ka is None or kb is None:
            print(f"  {name:22s} {str(ka):>10s} -> {str(kb):>10s}")
            return
        delta = kb - ka
        pct = (delta / ka * 100) if ka else 0
        arrow = "" if delta == 0 else ("better" if (delta < 0) == lower_better else "WORSE")
        print(f"  {name:22s} {ka:>10}{unit} -> {kb:>10}{unit}  {delta:+g} ({pct:+.0f}%) {arrow}")

    print(f"\n{'='*68}\nCOMPARE  {a_label} -> {b_label}\n{'='*68}")
    print(f"  plan determinism   : {a['turns_total']} vs {b['turns_total']} steps "
          f"{'(identical)' if a['turns_total']==b['turns_total'] else '(DIFFERENT -- not comparable!)'}")
    row("guards fired", a["guards_fired"], b["guards_fired"])
    row("defect rate", a["defect_rate_pct"], b["defect_rate_pct"], "%")
    row("defects survived", a["defects_survived"], b["defects_survived"])
    row("median prompt", a["median_prompt_tokens"], b["median_prompt_tokens"], " tok")
    row("median latency", a["median_seconds"], b["median_seconds"], "s")

    n = min(a["turns_narration"], b["turns_narration"])
    print(f"\n  NOTE: n={n} narration turns per run. A swing of a few guard")
    print( "        firings at this sample size is noise -- treat the prompt-size")
    print( "        and latency columns as the reliable signals, and require a")
    print( "        large defect-rate move (or several runs) before believing it.")

    only_a = set(a["guards_by_type"]) - set(b["guards_by_type"])
    only_b = set(b["guards_by_type"]) - set(a["guards_by_type"])
    if only_a:
        print(f"\n  no longer firing : {', '.join(sorted(only_a))}")
    if only_b:
        print(f"  newly firing     : {', '.join(sorted(only_b))}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--campaign", help="campaign template directory name")
    p.add_argument("--label", help="name for this run's results file")
    p.add_argument("--server", default="http://localhost:8000")
    p.add_argument("--character-name", default="ReplayProbe")
    p.add_argument("--locations", type=int, default=3,
                   help="how many locations to walk (default 3)")
    p.add_argument("--keep", action="store_true",
                   help="keep the throwaway campaign for inspection")
    p.add_argument("--compare", nargs=2, metavar=("BEFORE", "AFTER"))
    args = p.parse_args()

    if args.compare:
        compare(*args.compare)
        return
    if not args.campaign or not args.label:
        p.error("--campaign and --label are required (or use --compare A B)")
    run(args)


if __name__ == "__main__":
    main()
