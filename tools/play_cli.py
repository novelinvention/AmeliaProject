#!/usr/bin/env python3
"""
play_cli.py — drive a DND_LLM session turn-by-turn from the command line,
so a human (or Claude in an agent session) can be the PLAYER while a chosen
Ollama model is the DM. No player-brain LLM, no API key. Config.yaml is
never touched -- the DM model is passed per-turn via ActionRequest.model.

State (campaign/session/character ids + the DM model) lives in a small
JSON file so each invocation is one turn.

  python tools/play_cli.py start --campaign example_campaign --dm-model phi4-mini:3.8b
  python tools/play_cli.py look
  python tools/play_cli.py go "next"                 # move along an exit
  python tools/play_cli.py do "I ask the innkeeper about the wraith"
  python tools/play_cli.py encounter                 # begin a pending on-enter encounter
  python tools/play_cli.py fight npc_3               # one combat attack
  python tools/play_cli.py end                       # delete the test campaign, restore the old active one
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from playtest import GameClient  # noqa: E402
from continuity import ContinuityChecker, ContinuityLedger  # noqa: E402
import httpx  # noqa: E402

STATE = Path(__file__).resolve().parent.parent / "playtests" / ".play_cli_state.json"
CAMPAIGNS_DIR = Path(__file__).resolve().parent.parent / "campaigns"
SERVER = "http://localhost:8000"


def _load() -> dict:
    return json.loads(STATE.read_text()) if STATE.exists() else {}


def _save(s: dict) -> None:
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(s, indent=1))


def _client(s: dict) -> GameClient:
    return GameClient(SERVER, dm_model=s.get("dm_model"))


def _http() -> httpx.Client:
    return httpx.Client(base_url=SERVER, timeout=300)


def cmd_start(a) -> None:
    h = _http()
    prev = h.get("/api/campaigns/active")
    prev_id = prev.json().get("id") if prev.status_code == 200 else None
    g = GameClient(SERVER, dm_model=a.dm_model)
    camp = g.load_campaign(a.campaign)
    cid = camp["id"]
    char = g.create_character(cid, a.character_name)
    sess = g.create_session(cid)
    s = {"campaign_id": cid, "character_id": char["id"], "session_id": sess["id"],
         "dm_model": a.dm_model, "campaign": a.campaign, "prev_active_id": prev_id,
         "character_name": a.character_name, "turn": 0, "continuity_ledger": {}}
    _save(s)
    print(f"campaign {cid}  char {char['id']}  session {sess['id']}  DM={a.dm_model or 'config default'}")
    cmd_look(a)


def _current_location(g: GameClient, s: dict) -> str:
    return g.get_character(s["character_id"]).get("current_location", "")


def _chapter_order(campaign_slug: str) -> list[str]:
    """Chapter titles in book order, from the campaign.yaml (for the
    continuity checker's chapter-gate ordering). [] if none / unreadable."""
    try:
        import yaml
        data = yaml.safe_load((CAMPAIGNS_DIR / campaign_slug / "campaign.yaml").read_text())
        out = []
        for c in data.get("chapters") or []:
            t = c.get("title") if isinstance(c, dict) else c
            if t:
                out.append(str(t))
        return out
    except Exception:
        return []


def _run_continuity(s: dict, narration: str, loc_id: str) -> None:
    """Cross-check a turn's narration against the live campaign data and
    print any story-continuity flags. Never raises -- a checker failure
    must not break play. Ledger persists in the state file."""
    try:
        h = _http()
        cid = s["campaign_id"]
        npcs = h.get(f"/api/npcs/campaign/{cid}").json()
        locs = h.get(f"/api/world/{cid}/locations").json()
        try:
            prog = h.get(f"/api/world/{cid}/story-progress").json()
            done = prog.get("done") if isinstance(prog, dict) else None
        except Exception:
            done = None
        try:
            chp = h.get(f"/api/world/{cid}/chapter").json()
            chapter = chp.get("chapter") if isinstance(chp, dict) else None
        except Exception:
            chapter = None
        checker = ContinuityChecker(
            npcs=npcs,
            locations=locs if isinstance(locs, list) else locs.get("locations", []),
            protagonist_name=s.get("character_name", ""),
            chapter_order=_chapter_order(s.get("campaign", "")),
        )
        try:
            npcs_here = _client(s).get_location_npcs(cid, loc_id)
        except Exception:
            npcs_here = []
        ledger = ContinuityLedger.from_json(s.get("continuity_ledger"))
        flags = checker.check(
            turn=s.get("turn", 0), narration=narration, current_loc=loc_id,
            npcs_here=npcs_here, story_done=done, current_chapter=chapter,
            ledger=ledger,
        )
        s["continuity_ledger"] = ledger.to_json()
        _save(s)
        for f in flags:
            print(f"  ⚠ CONTINUITY  {f}")
    except Exception as exc:  # pragma: no cover - diagnostics only
        print(f"  (continuity check skipped: {exc})")


def cmd_look(a) -> None:
    s = _load()
    g = _client(s)
    loc_id = _current_location(g, s)
    loc = g.get_location_state(s["campaign_id"], loc_id)
    npcs = g.get_location_npcs(s["campaign_id"], loc_id)
    ch = g.get_character(s["character_id"])
    combat = g.get_active_combat(s["session_id"])
    obj = _http().get(f"/api/world/{s['campaign_id']}/current-objective").json()
    print(f"\n=== {loc.get('name', loc_id)} ({loc_id}) ===")
    print(loc.get("description", ""))
    print(f"exits: {loc.get('connections', {})}")
    print(f"NPCs here: {npcs or '(none)'}")
    print(f"HP {ch.get('hp')}/{ch.get('max_hp')}  XP {ch.get('xp')}  loc {ch.get('current_location')}")
    print(f"objective: {obj.get('objective')}")
    if combat:
        cs = [f"{c['combatant_id']}={c['name']}(hp{c.get('hp')})" for c in combat.get("combatants", [])]
        print(f"** IN COMBAT ** encounter {combat.get('encounter_id') or combat.get('id')}: {cs}")
    # The location's own prose is as load-bearing as any DM turn -- the
    # phi4 Hunter miss was a bad location description + encounter
    # `situation`, not a bad reply.
    static_text = [loc.get("description", "")]
    for enc in (loc.get("state", {}) or {}).get("encounters", []) or []:
        static_text += [enc.get("situation", ""), enc.get("canon_note", "")]
    _run_continuity(s, "  ".join(t for t in static_text if t), loc_id)


def cmd_go(a) -> None:
    s = _load()
    g = _client(s)
    try:
        g.move(s["campaign_id"], s["character_id"], a.direction)
    except httpx.HTTPStatusError as e:
        print(f"move failed: {e.response.status_code} {e.response.text[:200]}")
        return
    s["turn"] = s.get("turn", 0) + 1
    _save(s)
    cmd_look(a)


def cmd_do(a) -> None:
    s = _load()
    g = _client(s)
    narration = g.play_action(s["session_id"], s["character_id"], a.text)
    s["turn"] = s.get("turn", 0) + 1
    _save(s)
    print(f"\n[turn {s['turn']}] > {a.text}\n")
    print(narration or "(no narration returned)")
    _run_continuity(s, narration or "", _current_location(g, s))


def cmd_encounter(a) -> None:
    s = _load()
    g = _client(s)
    r = g.begin_pending_encounter(s["session_id"], s["campaign_id"], s["character_id"])
    print(json.dumps(r, indent=1) if r else "(nothing pending)")
    cmd_look(a)


def cmd_fight(a) -> None:
    s = _load()
    g = _client(s)
    combat = g.get_active_combat(s["session_id"])
    if not combat:
        print("not in combat")
        return
    enc = combat.get("encounter_id") or combat.get("id")
    narration, upd = g.combat_action(enc, s["character_id"], a.target)
    print(narration or "(no narration)")
    if upd:
        print(f"[state_update] {json.dumps(upd)[:300]}")
    _run_continuity(s, narration or "", _current_location(g, s))
    cmd_look(a)


def cmd_timeline(a) -> None:
    """Print the first-appearance ledger for the current session so the
    order people/places/things were introduced can be eyeballed against
    the source material."""
    s = _load()
    ledger = ContinuityLedger.from_json(s.get("continuity_ledger"))
    checker = ContinuityChecker(npcs=[], protagonist_name=s.get("character_name", ""))
    print(checker.report(ledger))


def cmd_end(a) -> None:
    s = _load()
    cmd_timeline(a)
    h = _http()
    if s.get("campaign_id"):
        h.delete(f"/api/campaigns/{s['campaign_id']}")
    if s.get("prev_active_id"):
        h.post(f"/api/campaigns/{s['prev_active_id']}/activate")
    STATE.unlink(missing_ok=True)
    print(f"ended; deleted campaign {s.get('campaign_id')}, restored active {s.get('prev_active_id')}")


def main() -> None:
    p = argparse.ArgumentParser(prog="play_cli")
    sub = p.add_subparsers(dest="cmd", required=True)
    ps = sub.add_parser("start"); ps.add_argument("--campaign", required=True)
    ps.add_argument("--dm-model", default=None)
    ps.add_argument("--character-name", default="Alden")
    ps.set_defaults(fn=cmd_start)
    sub.add_parser("look").set_defaults(fn=cmd_look)
    pg = sub.add_parser("go"); pg.add_argument("direction"); pg.set_defaults(fn=cmd_go)
    pd = sub.add_parser("do"); pd.add_argument("text"); pd.set_defaults(fn=cmd_do)
    sub.add_parser("encounter").set_defaults(fn=cmd_encounter)
    pf = sub.add_parser("fight"); pf.add_argument("target"); pf.set_defaults(fn=cmd_fight)
    sub.add_parser("timeline").set_defaults(fn=cmd_timeline)
    sub.add_parser("end").set_defaults(fn=cmd_end)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
