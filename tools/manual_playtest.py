#!/usr/bin/env python3
"""
manual_playtest.py — Interactive-session playtester (no API credits)
=======================================================================
Same audited transcript/report as playtest.py, but the "player brain" is
whoever is driving this script one command at a time — typically an AI
coding assistant (e.g. Claude Code) reasoning inside its own session, which
costs no separate LLM API credits. Only the DM's local Ollama calls happen.

Each invocation is one step. State (campaign/session/character ids, audit
history) persists to a small JSON file between calls.

Usage
-----
  # Server must be running:  uvicorn main:app
  python tools/manual_playtest.py --init --campaign example_campaign --character-name "Aria"
  python tools/manual_playtest.py --action "I greet Fenorzel Ulisa and ask about the illness."
  python tools/manual_playtest.py --action "I walk to Ivanlen's cabin and search it."
  python tools/manual_playtest.py --peek
  python tools/manual_playtest.py --finish --critique-file notes.txt

Outputs (same shape as playtest.py):
  playtests/<timestamp>_<campaign>_manual/transcript.md
  playtests/<timestamp>_<campaign>_manual/report.md
  playtests/<timestamp>_<campaign>_manual/state.json   (internal — driver state)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from playtest import GameClient, Auditor  # noqa: E402

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except (OSError, ValueError):
            pass

STATE_POINTER = Path("playtests") / ".manual_current"


# ---------------------------------------------------------------------------
# State persistence
# ---------------------------------------------------------------------------

def _state_path() -> Path:
    if not STATE_POINTER.exists():
        sys.exit("No active manual playtest. Run with --init first.")
    return Path(STATE_POINTER.read_text(encoding="utf-8").strip())


def _load_state() -> dict:
    path = _state_path()
    if not path.exists():
        sys.exit(f"State file missing: {path}. Run --init again.")
    return json.loads(path.read_text(encoding="utf-8"))


def _save_state(state: dict) -> None:
    out_dir = Path(state["out_dir"])
    path = out_dir / "state.json"
    path.write_text(json.dumps(state, indent=2), encoding="utf-8")
    STATE_POINTER.parent.mkdir(parents=True, exist_ok=True)
    STATE_POINTER.write_text(str(path), encoding="utf-8")


def _log(state: dict, line: str) -> None:
    path = Path(state["out_dir"]) / "transcript.md"
    with open(path, "a", encoding="utf-8") as f:
        f.write(line + "\n")
    print(line)


def _make_auditor(state: dict) -> Auditor:
    a = Auditor()
    a.issues = state.get("issues", [])
    a._last_narrations = state.get("last_narrations", [])
    a._stuck_moves = state.get("stuck_moves", 0)
    return a


def _persist_auditor(state: dict, auditor: Auditor) -> None:
    state["issues"] = auditor.issues
    state["last_narrations"] = auditor._last_narrations[-3:]
    state["stuck_moves"] = auditor._stuck_moves


def _move_character(game: GameClient, character_id: int, location_id: str) -> None:
    """Directly relocate a character (used to keep the spectator co-located,
    since the browser's party stream only renders events for viewers in the
    same location_id as the acting character)."""
    if not location_id:
        return
    game.http.patch(f"{game.base}/api/characters/{character_id}/location",
                     json={"location": location_id})


def _clear_existing_characters(game: GameClient, campaign_id: int) -> int:
    """Delete every character currently in this campaign.

    Playtest campaigns get reused across runs (same template -> same
    campaign row), so without this, the "party in room" panel accumulates
    every past run's throwaway characters and spectators indefinitely, and
    old sessions' memories can bleed into new ones via co-located party
    context. Historical events/encounters are detached, not deleted -- see
    CharacterRepository.delete().
    """
    party = game.http.get(f"{game.base}/api/campaigns/{campaign_id}/party").json()
    for char in party:
        game.http.delete(f"{game.base}/api/characters/{char['id']}")
    return len(party)


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------

def cmd_init(args: argparse.Namespace) -> None:
    game = GameClient(args.server)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path("playtests") / f"{stamp}_{args.campaign}_manual"
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        campaign = game.load_campaign(args.campaign)
    except Exception as exc:
        sys.exit(f"Cannot load campaign template '{args.campaign}': {exc}\n"
                  f"Is the server running?  uvicorn main:app")

    if not args.keep_existing:
        removed = _clear_existing_characters(game, campaign["id"])
        if removed:
            print(f"[cleanup] Removed {removed} leftover character(s) from previous "
                  f"playtest runs in this campaign (pass --keep-existing to skip this).")

    character = game.create_character(campaign["id"], args.character_name)
    session = game.create_session(campaign["id"])
    goal = args.goal or f"experience the adventure '{campaign['name']}' and complete its main quest"

    spectator = None
    if args.spectator_name:
        spectator = game.create_character(campaign["id"], args.spectator_name)

    state = {
        "server": args.server,
        "out_dir": str(out_dir),
        "campaign_id": campaign["id"],
        "campaign_name": campaign["name"],
        "character_id": character["id"],
        "character_name": character["name"],
        "session_id": session["id"],
        "goal": goal,
        "turn": 0,
        "recent_actions": [],
        "issues": [],
        "last_narrations": [],
        "stuck_moves": 0,
        "spectator_id": spectator["id"] if spectator else None,
        "spectator_name": spectator["name"] if spectator else None,
    }
    if spectator and spectator.get("current_location") != character.get("current_location"):
        _move_character(game, spectator["id"], character.get("current_location", ""))

    _save_state(state)

    _log(state, f"# Playtest Transcript — {args.campaign} (manual / interactive-session driver)")
    _log(state, f"- Date: {datetime.now().isoformat(timespec='seconds')}")
    _log(state, f"- Player brain: interactive-session (no API credits used)")
    _log(state, f"- Server: {args.server}")
    _log(state, "")
    _log(state, f"Campaign: **{campaign['name']}** (id {campaign['id']})")
    _log(state, f"Character: **{character['name']}** id {character['id']}, "
                f"starting at `{character.get('current_location', '?')}`")
    _log(state, f"Session: {session['id']}  |  Goal: {goal}")
    if spectator:
        _log(state, f"Spectator character: **{spectator['name']}** id {spectator['id']} — "
                    f"select this character in the browser to watch live "
                    f"(it will auto-follow {character['name']} between locations).")
    _log(state, "")
    _log(state, f"*{character['name']} arrives at "
                f"{character.get('current_location', 'the starting location')}. "
                f"The adventure '{campaign['name']}' begins.*")
    print(f"\n[init complete] out_dir={out_dir}")
    print("Now call:  python tools/manual_playtest.py --action \"...\"")


def cmd_action(args: argparse.Namespace) -> None:
    state = _load_state()
    game = GameClient(state["server"])
    auditor = _make_auditor(state)
    state["turn"] += 1
    turn = state["turn"]

    char_before = game.get_character(state["character_id"])

    combat = game.get_active_combat(state["session_id"])
    if combat and combat.get("is_active"):
        _log(state, f"\n## Turn {turn} — COMBAT (round {combat['round_number']})")
        enemies = [c for c in combat["combatants"]
                   if c["combatant_type"] == "npc" and c["is_alive"]]
        if not enemies:
            _log(state, "*(no living enemies found — combat should be ending)*")
            _save_state(state)
            return
        target = min(enemies, key=lambda c: c["hp"])
        t0 = time.time()
        narration, update = game.combat_action(
            combat["encounter_id"], state["character_id"], target["combatant_id"])
        dt = time.time() - t0
        _log(state, f"**{state['character_name']} attacks {target['name']}**")
        _log(state, f"> {narration.strip() or '(no combat narration)'}")
        if update.get("combat_over"):
            _log(state, f"**Combat over — victor: {update.get('victor')}**")
        if not narration.strip():
            auditor.flag(turn, "empty-combat-narration", "combat turn produced no text")
        if dt > 120:
            auditor.flag(turn, "slow-turn", f"combat turn took {dt:.0f}s")
        _persist_auditor(state, auditor)
        _save_state(state)
        print(f"\n[NOTE] Combat is active — this turn auto-attacked {target['name']}. "
              f"Your supplied action text was not used. Call --action again to continue.")
        return

    action = args.action
    state["recent_actions"].append(action)
    _log(state, f"\n## Turn {turn}")
    _log(state, f"**{state['character_name']}:** {action}")

    t0 = time.time()
    try:
        narration = game.play_action(state["session_id"], state["character_id"], action)
    except Exception as exc:
        auditor.flag(turn, "http-error", str(exc))
        _persist_auditor(state, auditor)
        _save_state(state)
        _log(state, f"> [HTTP ERROR: {exc}]")
        return
    dt = time.time() - t0

    char_after = game.get_character(state["character_id"])
    loc_state = game.get_location_state(
        state["campaign_id"], char_after.get("current_location", ""))
    dm_notes = (loc_state.get("state") or {}).get("dm_notes", "") if loc_state else ""
    npcs_here = game.get_location_npcs(state["campaign_id"], char_after.get("current_location", ""))

    _log(state, f"**DM** ({dt:.0f}s): {narration.strip()}")
    _log(state, f"*[state: {char_after.get('current_location')} | "
                f"HP {char_after.get('hp')}/{char_after.get('max_hp')} | "
                f"XP {char_after.get('xp')}]*")

    flags = auditor.check_turn(turn, action, narration, dt, char_before, char_after, dm_notes, npcs_here)
    for f in flags:
        _log(state, f"*⚑ AUDIT: {f}*")

    if state.get("spectator_id"):
        _move_character(game, state["spectator_id"], char_after.get("current_location", ""))

    _persist_auditor(state, auditor)
    _save_state(state)


def cmd_peek(args: argparse.Namespace) -> None:
    state = _load_state()
    game = GameClient(state["server"])
    char = game.get_character(state["character_id"])
    combat = game.get_active_combat(state["session_id"])
    print(f"Campaign: {state['campaign_name']}  |  Turn: {state['turn']}  |  Goal: {state['goal']}")
    print(f"Character: {state['character_name']}  |  Location: {char.get('current_location')}  |  "
          f"HP {char.get('hp')}/{char.get('max_hp')}  |  XP {char.get('xp')}")
    if combat and combat.get("is_active"):
        print(f"COMBAT ACTIVE — round {combat['round_number']}, "
              f"current turn: {combat.get('current_turn_name')}")
        for c in combat["combatants"]:
            status = "alive" if c["is_alive"] else "DOWN"
            print(f"  {c['name']} ({c['combatant_type']}): {c['hp']}/{c['max_hp']} hp [{status}]")
    else:
        print("No active combat.")
    print(f"Issues flagged so far: {len(state.get('issues', []))}")


def cmd_finish(args: argparse.Namespace) -> None:
    state = _load_state()
    out_dir = Path(state["out_dir"])

    by_kind: dict[str, list[dict]] = {}
    for issue in state.get("issues", []):
        by_kind.setdefault(issue["kind"], []).append(issue)

    r_lines = [
        f"# Playtest Report — {state['campaign_name']} (manual / interactive-session driver)",
        f"- Date: {datetime.now().isoformat(timespec='seconds')}",
        f"- Turns played: {state['turn']}  |  Player brain: interactive-session (no API credits)",
        f"- Issues detected: {len(state.get('issues', []))}",
        "",
        "## Heuristic findings",
    ]
    if not state.get("issues"):
        r_lines.append("No heuristic issues detected.")
    for kind, items in sorted(by_kind.items()):
        r_lines.append(f"\n### {kind}  ({len(items)}x)")
        for it in items[:10]:
            r_lines.append(f"- turn {it['turn']}: {it['detail']}")

    critique = args.critique or ""
    if args.critique_file:
        critique = Path(args.critique_file).read_text(encoding="utf-8")
    r_lines.append("\n## Driver critique\n")
    r_lines.append(critique or "(no critique provided — pass --critique or --critique-file)")

    (out_dir / "report.md").write_text("\n".join(r_lines), encoding="utf-8")

    print(f"\n=== Manual playtest finished ===")
    print(f"Transcript: {out_dir / 'transcript.md'}")
    print(f"Report:     {out_dir / 'report.md'}")
    print(f"Issues:     {len(state.get('issues', []))} "
          f"({', '.join(f'{k}x{len(v)}' for k, v in sorted(by_kind.items())) or 'none'})")

    if STATE_POINTER.exists():
        STATE_POINTER.unlink()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        prog="manual_playtest",
        description="Drive a DND_LLM playtest one step at a time — no LLM API credits used.",
    )
    parser.add_argument("--server", default="http://localhost:8000")

    parser.add_argument("--init", action="store_true", help="Start a new manual playtest session")
    parser.add_argument("--campaign", default=None, help="Required with --init")
    parser.add_argument("--character-name", default="Aria the Curious")
    parser.add_argument("--goal", default=None)
    parser.add_argument("--spectator-name", default=None,
                        help="Also create a second character you can select in the browser "
                             "to watch the AI's turns stream live (auto-follows between locations)")
    parser.add_argument("--keep-existing", action="store_true",
                        help="Don't remove leftover characters from previous playtest runs "
                             "in this campaign before starting (default: clean slate each run)")

    parser.add_argument("--action", default=None, help="Take this action as the current turn")
    parser.add_argument("--peek", action="store_true", help="Show current state without acting")

    parser.add_argument("--finish", action="store_true", help="Write the final report and end")
    parser.add_argument("--critique", default=None, help="Your closing critique text")
    parser.add_argument("--critique-file", default=None, help="Path to a file with your critique")

    args = parser.parse_args()

    if args.init:
        if not args.campaign:
            sys.exit("--campaign is required with --init")
        cmd_init(args)
    elif args.peek:
        cmd_peek(args)
    elif args.finish:
        cmd_finish(args)
    elif args.action is not None:
        cmd_action(args)
    else:
        parser.error("Specify one of --init, --action, --peek, --finish")


if __name__ == "__main__":
    main()
