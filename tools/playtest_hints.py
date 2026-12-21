#!/usr/bin/env python3
"""Play a story-mode campaign by following its own hints, and report.

WHY THIS IS A GOOD TEST
-----------------------
The story-mode hint is machine-readable by design -- it names a place to go or
a person and subject to ask about. So a script can play the campaign purely by
reading hints and doing what they say. If a script can reach the end, a player
following the same instructions can too; if it gets stuck, that is a beat a
player would also be stuck on, and the log says exactly which one.

It halts on the first beat it cannot satisfy rather than skipping it, because
a skipped beat would hide the very failure the run is looking for.

Usage:
    python tools/playtest_hints.py --campaign-id 1000011 [--max-beats 60]
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
import time
from collections import deque
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / "data" / "dnd.db"
SERVER = "http://127.0.0.1:8000"

#: Attempts allowed per beat before declaring it impassable. More than one
#: because a single narration turn can legitimately fail to trigger (the model
#: may answer a conversation without the topic landing), but a beat that
#: resists three directed attempts is genuinely stuck.
MAX_ATTEMPTS = 6        # a talk beat can need several exchanges (advance_when.min_exchanges)


class Log:
    def __init__(self, path: Path):
        self.path = path
        self.lines: list[str] = []

    def __call__(self, text: str = "") -> None:
        print(text, flush=True)
        self.lines.append(text)

    def save(self) -> None:
        self.path.write_text("\n".join(self.lines), encoding="utf-8")


def sse_text(body: str) -> tuple[str, list[str]]:
    """(narration, notices) out of an SSE response body."""
    text, notices = [], []
    full = None
    for line in body.splitlines():
        if not line.startswith("data: "):
            continue
        payload = line[6:]
        if payload.strip() == "[DONE]":
            continue
        try:
            data = json.loads(payload)
        except json.JSONDecodeError:
            continue
        if "tts_text" in data:
            full = data["tts_text"]          # the whole reply, sent first when the server skips its typewriter reveal
        elif "text" in data:
            text.append(data["text"])
        elif "notice" in data:
            notices.append(data["notice"])
    return (full if full is not None else "".join(text)).strip(), notices


def location_graph(campaign_id: int) -> tuple[dict[str, str], dict[str, set[str]]]:
    con = sqlite3.connect(DB)
    con.row_factory = sqlite3.Row
    names, adj = {}, {}
    for row in con.execute(
        "SELECT location_id, name, connections FROM locations WHERE campaign_id = ?",
        (campaign_id,),
    ):
        names[row["location_id"]] = row["name"]
        try:
            conns = json.loads(row["connections"] or "{}")
        except (TypeError, ValueError):
            conns = {}
        adj.setdefault(row["location_id"], set())
        for target in conns.values():
            if target:
                adj[row["location_id"]].add(target)
                adj.setdefault(target, set()).add(row["location_id"])
    con.close()
    return names, adj


def story_points(client, campaign_id: int) -> int:
    """Completed story beats -- the authoritative 'did the story advance?'
    signal (see /api/world/{id}/story-progress)."""
    try:
        r = client.get(f"/api/world/{campaign_id}/story-progress")
        return int(r.json().get("done", 0)) if r.status_code == 200 else -1
    except Exception:
        return -1


def resolve_pending_encounter(client, campaign_id: int, sid: int, cid: int) -> str | None:
    """A `{location, encounter}` story beat only advances once that encounter
    is RESOLVED, not merely triggered -- and the hint harness otherwise has
    no way to resolve one. Mirror the frontend: try the non-combat
    alt_approach first (the "Attempt Diplomacy" button), and if that isn't
    available or fails, begin the encounter and fight it to a finish (the
    "Begin Encounter" button + auto-attack). Returns a short status string,
    or None if there was nothing pending to resolve.
    """
    tag = ""

    def active():
        r = client.get(f"/api/combat/active/{sid}")
        return r.json() if r.status_code == 200 else None

    # What does the pending encounter here say about a failed alt_approach?
    con = sqlite3.connect(DB)
    con.row_factory = sqlite3.Row
    loc = con.execute("SELECT current_location FROM player_characters WHERE id=?",
                      (cid,)).fetchone()[0]
    strow = con.execute("SELECT state FROM locations WHERE campaign_id=? AND location_id=?",
                        (campaign_id, loc)).fetchone()
    con.close()
    pend = None
    try:
        for e in json.loads(strow["state"] or "{}").get("encounters", []):
            if not e.get("resolved") and e.get("trigger", "on_enter") == "on_enter":
                pend = e
                break
    except Exception:
        pass
    forces_combat = True
    if pend:
        forces_combat = (pend.get("alt_approach") or {}).get("failure_forces_combat", True)

    alt = client.post("/api/combat/attempt-alt-approach", json={
        "session_id": sid, "campaign_id": campaign_id, "character_id": cid})
    if alt.status_code == 200:
        if alt.json().get("success"):
            return "alt_approach succeeded"
        tag = "alt_approach failed -> "
        if active() is None and not forces_combat:
            # Author ruled out combat on failure; the failure narration IS
            # the resolution. Do not start a fight.
            return f"{tag}(failure_forces_combat false)"
    # No alt, or a failed alt whose author wants combat -> begin & fight it.
    if active() is None:
        beg = client.post("/api/combat/start-location-encounter", json={
            "session_id": sid, "campaign_id": campaign_id, "character_id": cid})
        if beg.status_code == 404:
            return None if not tag else f"{tag}(nothing to begin)"
        if beg.status_code != 200 and active() is None:
            return f"{tag}could not begin encounter (HTTP {beg.status_code})"
    if active() is None:
        return f"{tag}resolved without combat"

    for _ in range(40):
        act = client.get(f"/api/combat/active/{sid}")
        if act.status_code != 200:
            return f"{tag}combat resolved"
        enc = act.json()
        if enc.get("is_over"):
            return f"{tag}combat over (victor={enc.get('victor')})"
        eid = enc["encounter_id"]
        tgt = next((c["combatant_id"] for c in enc["combatants"]
                    if c["combatant_type"] == "npc" and c["is_alive"]), None)
        if not tgt:
            return f"{tag}no live target"
        # The action endpoint resolves the player's swing AND runs the
        # NPC turns that follow it, so one POST per loop is enough.
        r = client.post(f"/api/combat/{eid}/action", json={
            "character_id": cid, "action_type": "attack", "target_id": tgt})
        if r.status_code != 200:
            time.sleep(0.3)
    return f"{tag}combat did not finish in 40 swings"


def path_between(adj: dict[str, set[str]], start: str, goal: str) -> list[str] | None:
    if start == goal:
        return []
    seen, queue = {start}, deque([(start, [])])
    while queue:
        node, route = queue.popleft()
        for nxt in sorted(adj.get(node, ())):
            if nxt in seen:
                continue
            if nxt == goal:
                return route + [nxt]
            seen.add(nxt)
            queue.append((nxt, route + [nxt]))
    return None


def parse_hint(text: str) -> dict:
    """Pull the structured parts back out of the rendered hint.

    story_hint() (app/world/story_progress.py) emits markdown -- **chapter**,
    **Next:** <desc>, "  → <direction>", *(quest)* -- but the /hint SSE
    route runs every text chunk through strip_narration_markup(), which
    deletes every '*'. So by the time it reaches here the lines read:
        Harrow Gate
        Next: <desc>
          → <direction>
        (quest)
    Match the post-strip shapes, and tolerate the old markdown form too in
    case the strip is ever removed.
    """
    out = {"chapter": "", "next": "", "quest": "", "directions": [], "raw": text}
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("→"):
            out["directions"].append(line[1:].strip())
        elif line.startswith("**Next:**") or line.startswith("Next:"):
            out["next"] = line.split(":", 1)[1].strip()
        elif (line.startswith("*(") and line.endswith(")*")):
            out["quest"] = line[2:-2].strip()
        elif line.startswith("(") and line.endswith(")"):
            out["quest"] = line[1:-1].strip()
        elif line.startswith("**") and line.endswith("**"):
            out["chapter"] = line.strip("*").strip()
        elif not out["next"]:
            # A bare line before "Next:" is the (markup-stripped) chapter title.
            out["chapter"] = line
    return out


def action_for(direction: str, names: dict[str, str]) -> tuple[str, str] | None:
    """('move', location_id) or ('say', action text) for one hint direction."""
    m = re.match(r"Talk to (.+?) about (.+?)\.?$", direction)
    if m:
        who, subject = m.group(1).strip(), m.group(2).strip()
        return ("say", f"Ask {who} about {subject}")
    m = re.match(r"Talk to (.+?)\.?$", direction)
    if m:
        return ("say", f"Talk to {m.group(1).strip()}")
    # "Go to The Platform.", "Go to The Platform to find Pip." and
    # "Go to The Hound (via The Smiths' Row)." -- the second form is
    # emitted when the target NPC is elsewhere, the third when the target
    # isn't an immediate exit (story_hint's _go_to_phrase adds the route).
    # A parser that swallowed either trailing clause as part of the place
    # name matched nothing, silently skipped the move, and made the beat
    # look impassable when it wasn't.
    m = re.match(
        r"Go to (.+?)(?:\s*\(via [^)]*\))?(?:\s+to find\s+.+?)?\.?$", direction)
    if m:
        want = m.group(1).strip().rstrip(".")
        for loc_id, name in names.items():
            if name.lower() == want.lower():
                return ("move", loc_id)
        return None
    if "right place" in direction:
        return ("say", "I look around and take stock.")
    m = re.match(r"Get hold of the (.+?)\.?$", direction)
    if m:
        return ("take", m.group(1).strip())
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign-id", type=int, default=1000011)
    ap.add_argument("--max-beats", type=int, default=60)
    ap.add_argument("--out", default=None)
    ap.add_argument("--protagonist", default="Rolf", help="character name to play (and the story protagonist to claim)")
    ap.add_argument("--character-class", default="Fighter")
    args = ap.parse_args()

    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_path = Path(args.out) if args.out else (
        ROOT / "playtests" / f"hint_run_{stamp}.md")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    log = Log(out_path)

    client = httpx.Client(base_url=SERVER, timeout=300.0)
    names, adj = location_graph(args.campaign_id)

    log(f"# Hint-driven playtest — campaign {args.campaign_id}")
    log(f"_{time.strftime('%Y-%m-%d %H:%M:%S')}_\n")

    char = client.post("/api/characters/", json={
        "campaign_id": args.campaign_id, "name": args.protagonist, "race": "Human",
        "character_class": args.character_class, "level": 6,
        "protagonist_source_name": args.protagonist,
    }).json()
    session = client.post("/api/sessions/",
                          json={"campaign_id": args.campaign_id}).json()
    cid, sid = char["id"], session["id"]
    log(f"character {cid} ({char['name']}), session {sid}\n")

    def hint() -> dict:
        r = client.post(f"/api/play/{sid}/hint", json={"character_id": cid})
        text, _ = sse_text(r.text)
        return parse_hint(text)

    def act(text: str) -> tuple[str, list[str]]:
        r = client.post(f"/api/play/{sid}/action",
                        json={"character_id": cid, "action": text, "tts_autoread": True})   # no 0.07 s/word typewriter delay
        return sse_text(r.text)

    def here() -> str:
        con = sqlite3.connect(DB)
        row = con.execute(
            "SELECT current_location FROM player_characters WHERE id = ?", (cid,)
        ).fetchone()
        con.close()
        return row[0] if row else ""

    beats_done: list[str] = []
    stuck: dict | None = None
    turns = 0

    for beat_no in range(1, args.max_beats + 1):
        # A real party rests between story beats; a lone playtest character
        # with no healer otherwise grinds down across back-to-back fights
        # and a combat loss respawns them at the campaign start. This is a
        # test of whether the STORY SPINE is traversable, not of combat
        # attrition, so keep the character topped up. Ignored (400) mid-fight.
        try:
            client.post(f"/api/characters/{cid}/rest/long")
        except Exception:
            pass
        h = hint()
        pts_before = story_points(client, args.campaign_id)
        if not h["next"]:
            log(f"\n## No further hint — story complete after {len(beats_done)} beats.")
            break

        log(f"\n## Beat {beat_no}  ({h['quest']})")
        if h["chapter"]:
            log(f"*{h['chapter']}*")
        log(f"**Hint:** {h['next']}")
        for d in h["directions"]:
            log(f"  → {d}")
        if not h["directions"]:
            log("  → (no actionable direction given)")

        advanced = False
        for attempt in range(1, MAX_ATTEMPTS + 1):
            acted = False
            for direction in h["directions"] or ["(none)"]:
                plan = action_for(direction, names)
                if plan is None:
                    continue
                kind, value = plan
                if kind == "move":
                    route = path_between(adj, here(), value)
                    if route is None:
                        log(f"  ! no route from {here()} to {value}")
                        continue
                    for step in route:
                        mv = client.post(
                            f"/api/world/{args.campaign_id}/move",
                            json={"character_id": cid, "direction": step},
                        )
                        if mv.status_code != 200:
                            log(f"  ! move to {step} failed HTTP {mv.status_code}")
                            break
                        log(f"  moved → {names.get(step, step)}")
                    narration, notices = act("I look around and take stock.")
                    turns += 1
                elif kind == "take":
                    # an evidence item lying in the room: pick it up like the Take button, then look at it
                    loc_now = here()
                    items = client.get(f"/api/world/{args.campaign_id}/locations/{loc_now}/items").json()
                    hit = next((i for i in items if i["name"].lower() == value.lower()), None)
                    if hit is None:
                        log(f"  ! '{value}' is not lying in {loc_now}")
                        continue
                    tk = client.post(f"/api/items/{hit['id']}/take", json={"character_id": cid})
                    log(f"  took {hit['name']} (HTTP {tk.status_code})")
                    narration, notices = act(f"I read the {value}.")
                    turns += 1
                else:
                    narration, notices = act(value)
                    turns += 1
                    log(f"  > {value}")
                acted = True
                log(f"  DM: {narration[:300]}")
                for n in notices:
                    log(f"  [{n}]")
                # A `{location, encounter}` beat needs the encounter
                # RESOLVED, not just entered/narrated -- and the hint for it
                # is often "you are in the right place, act here", not a
                # move. So if the story hasn't ticked yet, always try to
                # resolve a pending encounter (diplomacy, else a fight)
                # before calling the beat impassable.
                if story_points(client, args.campaign_id) <= pts_before:
                    er = resolve_pending_encounter(
                        client, args.campaign_id, sid, cid)
                    if er:
                        log(f"  encounter: {er}")
                        narration, notices = act("I take stock of what just happened.")
                        turns += 1
                        for n in notices:
                            log(f"  [{n}]")
                # The "story moves forward" notice can fire on the
                # alt_approach / combat response rather than the following
                # `act()` -- so the authoritative check is the story-point
                # count itself, not scanning narration for a phrase.
                if story_points(client, args.campaign_id) > pts_before:
                    advanced = True
                    break
                if any("moves forward" in n or "Story complete" in n
                       for n in notices):
                    advanced = True
                    break
            if advanced:
                break
            if not acted:
                log(f"  ! attempt {attempt}: hint gave nothing actionable")
                break
            log(f"  ! attempt {attempt} did not advance the story")

        if not advanced:
            stuck = {"beat": beat_no, "hint": h}
            log(f"\n### HALTED — could not get past beat {beat_no}")
            break
        client.post(f"/api/world/{args.campaign_id}/advance-scene", json={"character_id": cid})   # the Continue button
        beats_done.append(h["next"])

    # ── report ────────────────────────────────────────────────────────
    log("\n---\n## Report")
    log(f"- beats completed: **{len(beats_done)}**")
    log(f"- narration turns: {turns}")
    if stuck:
        log(f"- **HALTED at beat {stuck['beat']}**")
        log(f"  - objective: {stuck['hint']['next']}")
        log(f"  - quest: {stuck['hint']['quest']}")
        log(f"  - directions offered: {stuck['hint']['directions'] or 'NONE'}")
    else:
        log("- ran to completion without getting stuck")
    log("\n### Beats completed, in order")
    for i, b in enumerate(beats_done, 1):
        log(f"{i}. {b}")

    log.save()
    print(f"\nlog -> {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
