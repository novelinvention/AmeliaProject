#!/usr/bin/env python3
"""
playtest.py — Automated LLM playtester for DND_LLM
====================================================
An LLM plays the game as a player character through the real HTTP API,
producing a fully auditable transcript plus an issues report so you can
witness the playthrough and find engine problems.

The player "brain" can be:
  --player ollama    (default; local, uses config.yaml model or --player-model)
  --player claude    (needs ANTHROPIC_API_KEY env var)
  --player openai    (needs OPENAI_API_KEY env var)

Usage
-----
  # Server must be running:  uvicorn main:app
  python tools/playtest.py --campaign example_campaign --turns 20
  python tools/playtest.py --campaign example_campaign --player claude --turns 30
  python tools/playtest.py --campaign example_campaign --goal "find the cure for frigid woe"

Outputs (also streamed live to the console):
  playtests/<timestamp>_<campaign>/transcript.md   — every turn, verbatim
  playtests/<timestamp>_<campaign>/report.md       — detected issues + LLM critique
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prompt_loader import load_prompt  # noqa: E402
from continuity import ContinuityChecker, ContinuityLedger  # noqa: E402
from playtest_invariants import Turn as InvTurn, TurnInvariants  # noqa: E402

# Reuse the exact production guard/matching logic -- no duplicated regex
# between the live guards and this harness's auditor (same reasoning as
# tools/model_compare.py's identical import).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.agents.narrator import (  # noqa: E402
    detect_present_npc_narrated_absent,
    detect_fabricated_notable_quote,
    detect_dm_notes_leak,
)

# Windows consoles fall back to cp1252 when piped; force UTF-8
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except (OSError, ValueError):
            pass


# ---------------------------------------------------------------------------
# Player brains (pluggable LLM backends)
# ---------------------------------------------------------------------------

PLAYER_SYSTEM = load_prompt("playtest_player_system.txt")


class PlayerBrain:
    """Base class — subclasses implement complete(system, transcript_tail, recent)."""

    name = "base"

    def next_action(self, system: str, narration: str, recent_actions: list[str]) -> str:
        recent = "\n".join(f"- {a}" for a in recent_actions[-4:]) or "- (none yet)"
        user = (
            f"DM narration:\n{narration[:2500]}\n\n"
            f"Your recent actions (do NOT repeat these):\n{recent}\n\n"
            f"Your next action:"
        )
        raw = self._complete(system, user) or ""
        # Sanitize: single line, strip quotes/meta. `raw` can legitimately
        # come back empty (confirmed live: the ollama player-brain
        # occasionally returns "" for a call) -- splitlines() on an empty
        # string is [], and [][0] raised a real "list index out of range"
        # observed during a playtest run, so this must not assume a line
        # exists.
        lines = raw.strip().splitlines()
        action = lines[0].strip().strip('"').strip() if lines else ""
        return action[:300] or "I look around carefully."

    def critique(self, transcript_tail: str) -> str:
        system = (
            "You are a QA analyst reviewing a playtest transcript of an AI Dungeon Master game engine. "
            "List concrete problems you observe (repetition, ignored actions, rule errors, secrets leaked, "
            "broken movement, inconsistent narration) and improvement opportunities. "
            "Be specific; cite turn numbers. Output a concise markdown bullet list."
        )
        return self._complete(system, transcript_tail[:12000]) or "(no critique produced)"

    def _complete(self, system: str, user: str) -> str:
        raise NotImplementedError


class OllamaBrain(PlayerBrain):
    name = "ollama"

    def __init__(self, base_url: str, model: str, timeout: float | None = 180) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        #: None = wait as long as the model takes (used by --player human-llm).
        self.timeout = timeout

    def _complete(self, system: str, user: str) -> str:
        resp = httpx.post(
            f"{self.base_url}/api/chat",
            json={
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "stream": False,
                "options": {"temperature": 0.8, "num_predict": 300, "num_ctx": 8192},
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return resp.json().get("message", {}).get("content", "")


class ClaudeBrain(PlayerBrain):
    name = "claude"

    def __init__(self, model: str = "claude-sonnet-5") -> None:
        self.model = model
        self.api_key = os.environ.get("ANTHROPIC_API_KEY", "")
        if not self.api_key:
            sys.exit("ANTHROPIC_API_KEY environment variable is required for --player claude")

    def _complete(self, system: str, user: str) -> str:
        resp = httpx.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json={
                "model": self.model,
                "max_tokens": 400,
                "system": system,
                "messages": [{"role": "user", "content": user}],
            },
            timeout=120,
        )
        resp.raise_for_status()
        blocks = resp.json().get("content", [])
        return "".join(b.get("text", "") for b in blocks if b.get("type") == "text")


class OpenAIBrain(PlayerBrain):
    name = "openai"

    def __init__(self, model: str = "gpt-4o-mini") -> None:
        self.model = model
        self.api_key = os.environ.get("OPENAI_API_KEY", "")
        if not self.api_key:
            sys.exit("OPENAI_API_KEY environment variable is required for --player openai")

    def _complete(self, system: str, user: str) -> str:
        resp = httpx.post(
            "https://api.openai.com/v1/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={
                "model": self.model,
                "max_tokens": 400,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            },
            timeout=120,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]


# ---------------------------------------------------------------------------
# Game client — drives the real HTTP API
# ---------------------------------------------------------------------------

class GameClient:
    def __init__(self, server: str, dm_model: str | None = None) -> None:
        self.base = server.rstrip("/")
        self.http = httpx.Client(timeout=300)
        # Per-turn DM narration model override (ActionRequest.model). None
        # = whatever config.yaml has. Config is never touched. NOTE: this
        # overrides NARRATIVE-action narration only; combat narration has
        # no per-request override and stays on the config model.
        self.dm_model = dm_model

    def _post(self, path: str, payload: dict) -> dict:
        r = self.http.post(f"{self.base}{path}", json=payload)
        r.raise_for_status()
        return r.json()

    def _get(self, path: str) -> dict | list:
        r = self.http.get(f"{self.base}{path}")
        r.raise_for_status()
        return r.json()

    def load_campaign(self, template: str) -> dict:
        # load_campaign_from_yaml (app/campaign_loader/loader.py) dedups on
        # (name, template_name) so that restarting the SAME template keeps
        # reusing one continuous campaign row rather than piling up
        # duplicates -- exactly right for normal play, but disastrous here:
        # calling this with no name override reuses whatever real campaign
        # the user already has loaded from this template (same id, same
        # shared NPCs/locations/quest-discovery state), so a playtest bot
        # can silently play inside -- and mutate -- someone's actual game.
        # Confirmed live once (2026-07-21): this collided with a user's
        # real in-progress "an example campaign" campaign (id 51).
        # Always pass a distinct, timestamped name so this tool only ever
        # creates its own throwaway campaign instance.
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return self._post(f"/api/campaigns/load-template/{template}",
                           {"name": f"[playtest {stamp}] {template}"})

    def move(self, campaign_id: int, character_id: int, direction: str) -> dict:
        """Move to an adjacent location. Real movement is buttons-only in
        the actual app (app/agents/narrator.py's movement-lockdown gate
        rejects typed phrasing like "I go north" with a notice instead of
        narrating it -- confirmed live 2026-07-21: a playtest whose player
        brain only ever called play_action() got stuck in the starting
        location for its entire run, since every movement-sounding action
        it tried was correctly refused). This calls the same real /move
        endpoint the frontend's exit buttons use, so the orchestrator can
        actually traverse the map instead of only ever talking in place."""
        return self._post(f"/api/world/{campaign_id}/move",
                           {"character_id": character_id, "direction": direction})

    def begin_pending_encounter(self, session_id: int, campaign_id: int, character_id: int) -> dict | None:
        """Start combat from a just-triggered on-enter encounter, mirroring
        the frontend's "Begin Encounter" button (app.js) -- narration alone
        only ever reports an encounter is pending, never auto-starts it.
        Returns None (not an error) when nothing is actually pending."""
        try:
            return self._post("/api/combat/start-location-encounter", {
                "session_id": session_id, "campaign_id": campaign_id, "character_id": character_id,
            })
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 404:
                return None
            raise

    def attempt_alt_approach(self, session_id: int, campaign_id: int, character_id: int) -> dict | None:
        """Try a pending encounter's non-combat alt_approach (app/api/
        combat.py's attempt-alt-approach), mirroring the frontend's own
        "Attempt Diplomacy" button (app.js). None if there's nothing
        pending, or the pending encounter has no alt_approach at all --
        both real, expected outcomes (a 404), not errors.

        Confirmed real, live: this playtester previously had NO path to
        this endpoint at all -- every single pending encounter, including
        ones authored with a real, working non-combat resolution (e.g. a
        CIA director whose own failure text was never physical violence),
        went straight to forced combat via begin_pending_encounter, the
        one and only encounter action this bot knew how to take. That's
        not this project's own gap -- a real player has always been able
        to click "Attempt Diplomacy" instead -- but it meant this tool's
        own playthroughs never actually exercised that path, and skewed
        every finding toward "this fight is unwinnable" for encounters a
        real player could simply have talked their way through.
        """
        try:
            return self._post("/api/combat/attempt-alt-approach", {
                "session_id": session_id, "campaign_id": campaign_id, "character_id": character_id,
            })
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 404:
                return None
            raise

    def _genre_appropriate_class(self, campaign_id: int) -> str:
        """The first class GET /character-options actually offers for this
        campaign's genre -- mirrors static/js/app.js's populateCharacterOptions,
        which only ever lets a real player pick from this same list.

        Confirmed real: this used to be a hardcoded "Fighter" here, which a
        real player could never actually submit for a non-fantasy campaign
        in the first place (the frontend's own dropdown never offers it) --
        POSTing it directly, bypassing that dropdown, 422s against
        app/api/characters.py's own genre validation the moment ANY
        non-fantasy campaign (a modern-thriller campaign, modern; any sci-fi/horror
        campaign) is playtested. Falls back to "Fighter" only if this
        lookup itself fails, so a fantasy campaign (or one whose endpoint
        is somehow unreachable) behaves exactly as before.
        """
        try:
            options = self._get(f"/api/campaigns/{campaign_id}/character-options")
            classes = options.get("classes") or []
            if options.get("default_class"):
                return options["default_class"]
            if classes:
                return classes[0]["value"]
        except Exception:
            pass
        return "Fighter"

    @staticmethod
    def _attributes_payload(suggested: dict | None) -> dict:
        """Real STR/DEX/CON/INT/WIS/CHA numbers to send in a character-create
        POST body -- mirrors what static/js/app.js actually submits.

        Confirmed real: CharacterCreate's use_standard_array/roll_stats
        fields (tools/import_adventure.py's older sibling bug, same shape)
        are accepted by the API but read by nothing in app/api/characters.py
        -- the real frontend never relies on the backend to expand them; it
        computes concrete numbers client-side (useStandardArray() fills
        [15,14,13,12,10,8] into the str/dex/con/int/wis/cha inputs in that
        exact order) and submits those. Sending the flag alone, as this
        playtest tool used to, silently produced flat-10 stats for every
        character it ever created -- not a game bug, just this tool never
        doing the client-side half of the real submission.
        """
        if suggested and all(k in suggested for k in ("str_score", "dex_score", "con_score", "int_score", "wis_score", "cha_score")):
            return {
                "STR": suggested["str_score"], "DEX": suggested["dex_score"],
                "CON": suggested["con_score"], "INT": suggested["int_score"],
                "WIS": suggested["wis_score"], "CHA": suggested["cha_score"],
            }
        std = [15, 14, 13, 12, 10, 8]
        return dict(zip(("STR", "DEX", "CON", "INT", "WIS", "CHA"), std))

    def create_character(self, campaign_id: int, name: str) -> dict:
        """Mirrors static/js/app.js's createCharacter(): a story-mode campaign
        with a detected protagonist (e.g. Alden of Vale, HP 150 in the
        source material) is offered that role pre-filled at a level derived
        from the NPC's own HP -- app/core/advancement.py's level_from_npc_hp
        -- rather than everyone starting as a generic level-1 adventurer.

        Confirmed live: a playtest run through the bare /api/characters/
        call below created a fresh level-1, 10-HP "Playtest Hunter" in a
        campaign whose own canonical protagonist is level 20 / 144 HP. Every
        combat the playtest hit read as brutally, suspiciously lethal --
        not because the encounters or narration were wrong, but because the
        character embodying them was the wrong character entirely. Checking
        the suggestion endpoint first (a no-op, returning None, for every
        module-mode campaign -- an example module, an example module, an example novel's non-protagonist
        path, etc. -- so this changes nothing there) fixes that for any
        future protagonist-driven playtest.
        """
        suggestion = None
        try:
            suggestion = self._get(f"/api/campaigns/{campaign_id}/protagonist-suggestion")
        except Exception:
            pass

        if suggestion and suggestion.get("mode") == "claim":
            return self.get_character(suggestion["character_id"])

        if suggestion and suggestion.get("mode") == "create":
            char = self._post("/api/characters/", {
                "campaign_id": campaign_id,
                "name": suggestion.get("name") or name,
                "race": suggestion.get("race") or "Human",
                "character_class": self._genre_appropriate_class(campaign_id),
                "personality_traits": suggestion.get("personality_traits", ""),
                "ideals": suggestion.get("ideals", ""),
                "bonds": suggestion.get("bonds", ""),
                "flaws": suggestion.get("flaws", ""),
                "protagonist_source_name": suggestion.get("name"),
                "level": suggestion.get("suggested_level", 1),
                "attributes": self._attributes_payload(suggestion.get("suggested_attributes")),
            })
            try:
                self._post(f"/api/npcs/{suggestion['npc_id']}/absorb-into-character",
                           {"character_id": char["id"]})
            except Exception as exc:
                print(f"  (warning: could not absorb protagonist NPC record: {exc})")
            return char

        return self._post("/api/characters/", {
            "campaign_id": campaign_id,
            "name": name,
            "race": "Human",
            "character_class": self._genre_appropriate_class(campaign_id),
            "attributes": self._attributes_payload(None),
        })

    def create_session(self, campaign_id: int) -> dict:
        return self._post("/api/sessions/", {"campaign_id": campaign_id})

    def get_character(self, character_id: int) -> dict:
        return self._get(f"/api/characters/{character_id}")

    def get_location_state(self, campaign_id: int, location_id: str) -> dict:
        try:
            return self._get(f"/api/world/{campaign_id}/locations/{location_id}")
        except httpx.HTTPError:
            return {}

    def get_location_npcs(self, campaign_id: int, location_id: str) -> list[str]:
        """Names of NPCs the game itself considers physically present here
        right now -- for the auditor's present-NPC-narrated-absent check."""
        try:
            npcs = self._get(f"/api/world/{campaign_id}/locations/{location_id}/npcs")
            return [n["name"] for n in npcs if n.get("is_alive")]
        except httpx.HTTPError:
            return []

    def get_objective(self, campaign_id: int) -> str:
        try:
            return str((self._get(f"/api/world/{campaign_id}/current-objective") or {}).get("objective") or "")
        except httpx.HTTPError:
            return ""

    def get_location_item_names(self, campaign_id: int, location_id: str) -> list[str]:
        try:
            return [i["name"] for i in self._get(f"/api/world/{campaign_id}/locations/{location_id}/items")]
        except (httpx.HTTPError, KeyError, TypeError):
            return []

    def get_active_combat(self, session_id: int) -> dict | None:
        try:
            return self._get(f"/api/combat/active/{session_id}")
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 404:
                return None
            raise

    def combat_action(self, encounter_id: int, character_id: int, target_id: str) -> tuple[str, dict]:
        """Resolve one combat attack; returns (narration, state_update)."""
        narration, state_update = [], {}
        with self.http.stream(
            "POST",
            f"{self.base}/api/combat/{encounter_id}/action",
            json={"character_id": character_id, "action_type": "attack", "target_id": target_id},
        ) as resp:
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
                    narration.append(obj["text"])
                if "state_update" in obj:
                    state_update = obj["state_update"]
                if "error" in obj:
                    narration.append(f"[ERROR: {obj['error']}]")
        return "".join(narration), state_update

    def play_action(self, session_id: int, character_id: int, action: str) -> str:
        """Send a narrative action; collect the streamed DM narration."""
        chunks = []
        body = {"character_id": character_id, "action": action}
        if self.dm_model:
            body["model"] = self.dm_model
        with self.http.stream(
            "POST",
            f"{self.base}/api/play/{session_id}/action",
            json=body,
        ) as resp:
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
                    # A real, intentional system aside (e.g. the movement-
                    # lockdown notice) -- app/api/sessions.py sends this
                    # under its own "notice" key, distinct from "text", so
                    # without this branch it silently vanished here and the
                    # transcript/auditor misread a correctly-handled notice
                    # as a total engine failure (empty-narration).
                    chunks.append(f"[SYSTEM NOTICE: {obj['notice']}]")
                if "error" in obj:
                    chunks.append(f"[ERROR: {obj['error']}]")
        return "".join(chunks)


# ---------------------------------------------------------------------------
# Issue detection (heuristic audit)
# ---------------------------------------------------------------------------

class Auditor:
    def __init__(self) -> None:
        self.issues: list[dict] = []
        self._last_narrations: list[str] = []
        self._stuck_moves = 0

    def flag(self, turn: int, kind: str, detail: str) -> None:
        self.issues.append({"turn": turn, "kind": kind, "detail": detail})

    def check_turn(
        self,
        turn: int,
        action: str,
        narration: str,
        seconds: float,
        char_before: dict,
        char_after: dict,
        dm_notes: str,
        npcs_here: list[str] | None = None,
    ) -> list[str]:
        """Run all heuristics; returns list of flags raised this turn."""
        raised: list[str] = []

        def _flag(kind: str, detail: str) -> None:
            self.flag(turn, kind, detail)
            raised.append(f"{kind}: {detail}")

        if not narration.strip():
            _flag("empty-narration", "DM returned no text at all")
        elif len(narration.strip()) < 40:
            _flag("thin-narration", f"only {len(narration.strip())} chars")

        if "[ERROR" in narration or "The Dungeon Master pauses" in narration:
            _flag("engine-error", "error text surfaced in narration")

        # Prompt leakage: internal context markers should never reach players.
        # The section-header markers (═══ etc.) catch a wholesale prompt dump;
        # the per-line labels below catch the narrower case confirmed live
        # (Phase 39, turn 39) -- the model paraphrasing a single LOCATION
        # MECHANICS line's raw "KIND: name" label (e.g. "HAZARD: Feature")
        # into player-facing prose without copying the whole section.
        for marker in ("═══", "GAME STATE", "DM NOTES", "LOCATION MECHANICS",
                       "WORLD EVENTS", "[DICE RESULTS]",
                       "HAZARD:", "TRAP:", "LOCK:", "DECEASED:",
                       "ENCOUNTER (untriggered):",
                       "ALREADY TAKEN (no longer here):"):
            if marker in narration:
                _flag("prompt-leakage", f"internal marker {marker!r} appeared in narration")
                break

        # Secret leakage: a specific-enough run of dm_notes wording showing
        # up in the narration -- app.agents.narrator.detect_dm_notes_leak,
        # the same production guard, not a separate whole-blob word-overlap
        # heuristic (the previous version of this check required over half
        # of every unique long word in the *entire* dm_notes field to
        # reappear, which a long dm_notes covering several unrelated facts
        # can never reach even when one specific sentence leaks completely
        # -- confirmed live playing an example novel, a hidden-threat sentence leaked
        # word-for-word and this check still reported nothing).
        if dm_notes and detect_dm_notes_leak(dm_notes, narration):
            _flag("secret-leakage", "dm_notes content leaked into narration")

        # A real, physically-present NPC narrated as absent or as someone
        # never met before -- see app.agents.narrator.
        # detect_present_npc_narrated_absent's docstring.
        if npcs_here:
            contradicted = detect_present_npc_narrated_absent(npcs_here, narration)
            if contradicted:
                _flag("npc-presence-contradiction",
                      f"'{contradicted}' is physically here per real data but the "
                      f"narration claimed otherwise")

        # A fabricated "notable quote" dressed up in the game's own
        # citation format -- see app.agents.narrator.
        # detect_fabricated_notable_quote's docstring.
        if detect_fabricated_notable_quote(narration):
            _flag("fabricated-notable-quote",
                  "a bracketed, labelled quote appeared that isn't the documented format "
                  "for a genuine offered quote")

        # Repetition vs the previous two narrations
        for prev in self._last_narrations[-2:]:
            if prev and difflib.SequenceMatcher(None, prev, narration).ratio() > 0.8:
                _flag("repetition", "narration nearly identical to a previous turn")
                break
        self._last_narrations.append(narration)

        # Movement stagnation: move-intent actions that never change location
        move_intent = bool(re.search(
            r"\b(go|walk|head|travel|enter|leave|move|north|south|east|west)\b",
            action, re.IGNORECASE))
        if move_intent and char_before.get("current_location") == char_after.get("current_location"):
            self._stuck_moves += 1
            if self._stuck_moves >= 4:
                _flag("movement-stuck",
                      f"4+ movement actions without location change "
                      f"(still at {char_after.get('current_location')})")
                self._stuck_moves = 0
        elif char_before.get("current_location") != char_after.get("current_location"):
            self._stuck_moves = 0

        # State sanity
        if char_after.get("hp", 0) > char_after.get("max_hp", 0):
            _flag("state-anomaly", f"hp {char_after['hp']} exceeds max_hp {char_after['max_hp']}")
        if char_after.get("hp", 1) < 0:
            _flag("state-anomaly", f"negative hp {char_after['hp']}")

        if seconds > 120:
            _flag("slow-turn", f"{seconds:.0f}s response time")

        return raised


# ---------------------------------------------------------------------------
# Playthrough orchestrator
# ---------------------------------------------------------------------------

def run_playtest(args: argparse.Namespace) -> None:
    # Player brain
    if args.player == "human":
        from human_persona import HumanBrain
        brain = HumanBrain(seed=getattr(args, "seed", 7))
    elif args.player == "human-llm":
        # Scripted intents voiced by an LLM. Defaults to the router's "import"
        # group (config.yaml ollama.import_*), which runs on the P100s -- not
        # the narrator's card -- so the persona never competes with the DM.
        from human_persona import _llm_voiced
        _cfg = _import_ollama_defaults()
        brain = _llm_voiced(OllamaBrain)(
            _cfg[0] if args.ollama_url == "http://localhost:11434" and _cfg else args.ollama_url,
            args.player_model or (_cfg[1] if _cfg else _default_ollama_model()),
            seed=getattr(args, "seed", 7))
    elif args.player == "claude":
        brain: PlayerBrain = ClaudeBrain(args.player_model or "claude-sonnet-5")
    elif args.player == "openai":
        brain = OpenAIBrain(args.player_model or "gpt-4o-mini")
    else:
        model = args.player_model or _default_ollama_model()
        brain = OllamaBrain(args.ollama_url, model)

    game = GameClient(args.server, dm_model=args.dm_model)
    auditor = Auditor()
    continuity_ledger = ContinuityLedger()
    invariants = TurnInvariants()
    prev_sig = {"sig": None, "same": 0}

    # Output folder
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path("playtests") / f"{stamp}_{args.campaign}"
    out_dir.mkdir(parents=True, exist_ok=True)
    transcript_path = out_dir / "transcript.md"
    report_path = out_dir / "report.md"

    t_lines: list[str] = [
        f"# Playtest Transcript — {args.campaign}",
        f"- Date: {datetime.now().isoformat(timespec='seconds')}",
        f"- Player brain: {brain.name} ({getattr(brain, 'model', '?')})",
        f"- DM narration model: {args.dm_model or 'config.yaml default'}"
        + ("" if args.dm_model is None else "  (narrative turns only; combat narration stays on the config model)"),
        f"- Server: {args.server}",
        f"- Max turns: {args.turns}",
        "",
    ]

    def log(line: str, echo: bool = True) -> None:
        t_lines.append(line)
        if echo:
            print(line)
        transcript_path.write_text("\n".join(t_lines), encoding="utf-8")

    # ── Setup ──────────────────────────────────────────────────────────
    print(f"\n=== DND_LLM Playtest: {args.campaign} | player={brain.name} ===\n")
    try:
        campaign = game.load_campaign(args.campaign)
    except httpx.HTTPError as exc:
        sys.exit(f"Cannot load campaign template '{args.campaign}': {exc}\n"
                 f"Is the server running?  uvicorn main:app")

    character = game.create_character(campaign["id"], args.character_name)
    session = game.create_session(campaign["id"])
    goal = args.goal or f"experience the adventure '{campaign['name']}' and complete its main quest"

    system = PLAYER_SYSTEM.format(
        char_name=character["name"],
        char_race=character["race"],
        char_class=character["character_class"],
        goal=goal,
    )

    log(f"Campaign: **{campaign['name']}** (id {campaign['id']})")
    log(f"Character: **{character['name']}** id {character['id']}, "
        f"starting at `{character.get('current_location', '?')}`")
    log(f"Session: {session['id']}  |  Goal: {goal}")
    log("")

    # Story-continuity checker: cross-references each turn's narration
    # against the campaign's own NPC roster/gates. Added 2026-09-05 after a
    # manual playtest missed a character (Corvin) narrated as present at
    # the wrong location -- a fidelity bug the progression-focused audit
    # never looked for.
    try:
        _cont_npcs = game._get(f"/api/npcs/campaign/{campaign['id']}")
        _cont_locs = game._get(f"/api/world/{campaign['id']}/locations")
        _cont_chapters = [
            (c.get("title") if isinstance(c, dict) else c)
            for c in (campaign.get("chapters") or [])
        ]
        continuity = ContinuityChecker(
            npcs=_cont_npcs,
            locations=_cont_locs if isinstance(_cont_locs, list) else _cont_locs.get("locations", []),
            protagonist_name=character["name"],
            chapter_order=[c for c in _cont_chapters if c],
        )
    except Exception as exc:
        log(f"*[continuity checker unavailable: {exc}]*")
        continuity = None

    def _continuity_flags(turn_no: int, text: str, loc_id: str, npcs_here: list[str]) -> None:
        if not continuity or not text:
            return
        try:
            done = game._get(f"/api/world/{campaign['id']}/story-progress").get("done")
        except Exception:
            done = None
        try:
            chap = game._get(f"/api/world/{campaign['id']}/chapter").get("chapter")
        except Exception:
            chap = None
        for f in continuity.check(turn_no, text, loc_id, npcs_here, done, chap, continuity_ledger):
            auditor.flag(turn_no, "story-continuity", f)
            log(f"*⚑ CONTINUITY: {f}*")

    narration = (
        f"You are {character['name']}, arriving at "
        f"{character.get('current_location', 'the starting location')}. "
        f"The adventure '{campaign['name']}' begins. What do you do?"
    )
    recent_actions: list[str] = []
    # Alternates narrative turns with real forced moves (see the "MOVE" branch
    # below) -- starts True so the very first turn is a look-around/talk turn
    # at the starting location before pressing onward (a move only fires when
    # this is False, i.e. right after the previous turn was narrative).
    just_moved = True

    # ── Turn loop ──────────────────────────────────────────────────────
    for turn in range(1, args.turns + 1):
        char_before = game.get_character(character["id"])

        # If combat is active, resolve it mechanically before narrating on
        combat = game.get_active_combat(session["id"])
        if combat and combat.get("is_active"):
            log(f"\n## Turn {turn} — COMBAT (round {combat['round_number']})")
            enemies = [c for c in combat["combatants"]
                       if c["combatant_type"] == "npc" and c["is_alive"]]
            if enemies:
                target = min(enemies, key=lambda c: c["hp"])
                t0 = time.time()
                try:
                    combat_narration, state_update = game.combat_action(
                        combat["encounter_id"], character["id"], target["combatant_id"])
                except httpx.HTTPStatusError as exc:
                    # Confirmed live (2026-07-21): an otherwise-valid attack
                    # occasionally 400s on the first attempt (a real, if rare,
                    # transient condition -- a manual retry of the exact same
                    # request succeeded immediately after) and this crashed
                    # the whole multi-hour run over one flaky turn. Log and
                    # move on instead -- the next loop iteration re-fetches
                    # active combat state fresh, so a genuinely stuck
                    # encounter still gets retried rather than silently
                    # abandoned.
                    auditor.flag(turn, "combat-action-error", str(exc))
                    log(f"*[COMBAT ACTION ERROR (continuing): {exc}]*")
                    continue
                dt = time.time() - t0
                log(f"**{character['name']} attacks {target['name']}**")
                log(f"> {combat_narration.strip() or '(no combat narration)'}")
                if state_update.get("combat_over"):
                    log(f"**Combat over — victor: {state_update.get('victor')}**")
                if not combat_narration.strip():
                    auditor.flag(turn, "empty-combat-narration", "combat turn produced no text")
                if dt > 120:
                    auditor.flag(turn, "slow-turn", f"combat turn took {dt:.0f}s")
                narration = combat_narration or narration
                _cloc = game.get_character(character["id"]).get("current_location", "")
                _continuity_flags(turn, combat_narration or "", _cloc,
                                  game.get_location_npcs(campaign["id"], _cloc))
            continue

        # Real forced movement (alternates with narrative turns below).
        # Movement is buttons-only in the real app -- typed phrasing like
        # "I head north" is intentionally refused with a notice, never
        # narrated (app/agents/narrator.py's movement-lockdown gate) -- so a
        # player brain that only ever calls play_action() can never actually
        # leave the starting location no matter how it phrases things
        # (confirmed live 2026-07-21: a run got stuck at turn 1's location
        # for its entire budget). This calls the real /move endpoint instead,
        # same as clicking an exit button, so the playthrough actually
        # covers more than one location.
        loc_state = game.get_location_state(campaign["id"], char_before.get("current_location", ""))
        connections = (loc_state or {}).get("connections") or {}
        if not just_moved and connections:
            direction = connections.get("next") or next(iter(connections.values()))
            log(f"\n## Turn {turn} — MOVE ({direction})")
            try:
                new_loc = game.move(campaign["id"], character["id"], direction)
                dest = new_loc.get("name") or new_loc.get("location_id") or direction
                log(f"**{character['name']} moves ({direction}) -> `{dest}`**")
                narration = f"You arrive at {dest}. What do you do?"
                just_moved = True
            except httpx.HTTPError as exc:
                auditor.flag(turn, "move-error", str(exc))
                log(f"*[MOVE ERROR: {exc}]*")
                just_moved = True  # don't retry the same broken move forever
            continue
        just_moved = False

        # Normal narrative turn: player brain chooses an action
        if hasattr(brain, "set_context"):
            _loc = char_before.get("current_location", "")
            brain.set_context(
                game.get_location_npcs(campaign["id"], _loc),
                game.get_location_item_names(campaign["id"], _loc),
                prev_sig["same"],
            )
        try:
            action = brain.next_action(system, narration, recent_actions)
        except Exception as exc:
            auditor.flag(turn, "player-brain-error", str(exc))
            action = "I look around and consider my options."
        recent_actions.append(action)

        log(f"\n## Turn {turn}")
        log(f"**{character['name']}:** {action}")

        t0 = time.time()
        try:
            narration = game.play_action(session["id"], character["id"], action)
        except httpx.HTTPError as exc:
            auditor.flag(turn, "http-error", f"{exc}")
            log(f"> [HTTP ERROR: {exc}]")
            continue
        dt = time.time() - t0

        char_after = game.get_character(character["id"])
        loc_state = game.get_location_state(
            campaign["id"], char_after.get("current_location", ""))
        dm_notes = (loc_state.get("state") or {}).get("dm_notes", "") if loc_state else ""
        npcs_here = game.get_location_npcs(campaign["id"], char_after.get("current_location", ""))

        log(f"**DM** ({dt:.0f}s): {narration.strip()}")
        log(f"*[state: {char_after.get('current_location')} | "
            f"HP {char_after.get('hp')}/{char_after.get('max_hp')} | "
            f"XP {char_after.get('xp')}]*")

        flags = auditor.check_turn(
            turn, action, narration, dt, char_before, char_after, dm_notes, npcs_here)
        for f in flags:
            log(f"*⚑ AUDIT: {f}*")
        _continuity_flags(turn, narration, char_after.get("current_location", ""), npcs_here)
        _objective = game.get_objective(campaign["id"])
        _sig = "|".join(str(x) for x in (char_after.get("current_location"), _objective,
                                         char_after.get("hp"), char_after.get("xp")))
        prev_sig["same"] = prev_sig["same"] + 1 if _sig == prev_sig["sig"] else 0
        prev_sig["sig"] = _sig
        for f in invariants.check(InvTurn(
                n=turn, action=action, narration=narration,
                location_id=char_after.get("current_location", ""),
                location_name=(loc_state or {}).get("name", ""),
                location_description=(loc_state or {}).get("description", ""),
                objective=_objective, seconds=dt, state_sig=_sig,
                present_names=tuple(n.get("name", "") if isinstance(n, dict) else str(n) for n in npcs_here or []),
                player_names=(str(char_after.get("name", "")),))):
            auditor.flag(f.turn, f.kind, f.detail)
            log(f"*⚑ INVARIANT: {f.kind}: {f.detail}*")
        # The destination location's own static prose/situation is as
        # player-facing as any DM turn -- check it on arrival too.
        if action == "" or char_before.get("current_location") != char_after.get("current_location"):
            _static = [(loc_state or {}).get("description", "")]
            for _e in ((loc_state or {}).get("state") or {}).get("encounters", []) or []:
                _static += [_e.get("situation", ""), _e.get("canon_note", "")]
            _continuity_flags(turn, "  ".join(t for t in _static if t),
                              char_after.get("current_location", ""), npcs_here)

        # Give a pending encounter's non-combat alt_approach an honest shot
        # FIRST, mirroring the frontend's "Attempt Diplomacy" button --
        # exactly what a real player has always been able to do, but this
        # bot never tried before (see attempt_alt_approach's own
        # docstring). A 404 (nothing pending, or this encounter has no
        # alt_approach at all) is the normal case, not an error -- combat
        # is still tried below exactly as before, so an encounter with no
        # diplomatic option, or one whose failure still requires a fight,
        # behaves identically to the old bot.
        try:
            resolved = game.attempt_alt_approach(session["id"], campaign["id"], character["id"])
        except httpx.HTTPStatusError as exc:
            auditor.flag(turn, "alt-approach-error", str(exc))
            log(f"*[ALT-APPROACH ERROR (continuing): {exc}]*")
            resolved = None
        if resolved is not None:
            outcome = "succeeded" if resolved.get("success") else "failed"
            log(f"*🗣 Attempted diplomacy — {outcome}: {resolved.get('narration', '')}*")

        # A location's on-enter encounter only ever gets reported by
        # narration, never auto-started (mirrors the frontend's "Begin
        # Encounter" button, app.js) -- try it every turn; a 404 (nothing
        # pending -- including "diplomacy just resolved it") is the normal
        # case, not an error. begin_pending_encounter itself already treats
        # 404 as a normal None return; anything else (e.g. the character
        # was somehow unconscious) shouldn't kill the whole run either.
        try:
            started = game.begin_pending_encounter(session["id"], campaign["id"], character["id"])
        except httpx.HTTPStatusError as exc:
            auditor.flag(turn, "begin-encounter-error", str(exc))
            log(f"*[BEGIN ENCOUNTER ERROR (continuing): {exc}]*")
            started = None
        if started:
            enemies = ", ".join(c["name"] for c in started.get("combatants", [])
                                 if c.get("combatant_type") == "npc")
            log(f"**⚔ Encounter begins: {character['name']} vs {enemies}**")
            for hint in started.get("leading_npc_hints", []):
                log(f"*(leading NPC turn) {hint}*")

    # ── Report ─────────────────────────────────────────────────────────
    log("\n---\n\nPlaythrough finished. Generating report…")

    by_kind: dict[str, list[dict]] = {}
    for issue in auditor.issues:
        by_kind.setdefault(issue["kind"], []).append(issue)

    r_lines = [
        f"# Playtest Report — {args.campaign}",
        f"- Date: {datetime.now().isoformat(timespec='seconds')}",
        f"- Turns played: {args.turns}  |  Player brain: {brain.name}",
        f"- Issues detected: {len(auditor.issues)}",
        "",
        "## Heuristic findings",
    ]
    if not auditor.issues:
        r_lines.append("No heuristic issues detected.")
    for kind, items in sorted(by_kind.items()):
        r_lines.append(f"\n### {kind}  ({len(items)}×)")
        for it in items[:10]:
            r_lines.append(f"- turn {it['turn']}: {it['detail']}")

    r_lines.append("\n## Story-continuity: first-appearance order\n")
    r_lines.append("```\n" + ContinuityChecker(npcs=[]).report(continuity_ledger) + "\n```")

    r_lines.append("\n## Player-LLM critique\n")
    try:
        critique = brain.critique("\n".join(t_lines[-400:]))
    except Exception as exc:
        critique = f"(critique failed: {exc})"
    r_lines.append(critique)

    report_path.write_text("\n".join(r_lines), encoding="utf-8")
    print(f"\n=== Playtest complete ===")
    print(f"Transcript: {transcript_path}")
    print(f"Report:     {report_path}")
    print(f"Issues:     {len(auditor.issues)} "
          f"({', '.join(f'{k}×{len(v)}' for k, v in sorted(by_kind.items())) or 'none'})")


def _import_ollama_defaults() -> tuple[str, str] | None:
    """(import_base_url, import_model) from config.yaml, or None."""
    try:
        import yaml
        cfg = yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8")) or {}
        o = cfg.get("ollama", {})
        if o.get("import_base_url") and o.get("import_model"):
            return o["import_base_url"], o["import_model"]
    except Exception:
        pass
    return None


def _default_ollama_model() -> str:
    try:
        import yaml
        cfg_path = Path(__file__).parent.parent / "config.yaml"
        with open(cfg_path, encoding="utf-8") as f:
            return (yaml.safe_load(f) or {}).get("ollama", {}).get("model", "qwen2.5:7b")
    except Exception:
        return "qwen2.5:7b"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        prog="playtest",
        description="LLM plays the game as a player; produces an audited transcript + issues report.",
    )
    parser.add_argument("--campaign", required=True,
                        help="Campaign template folder name (e.g. example_campaign)")
    parser.add_argument("--server", default="http://localhost:8000",
                        help="Running DND_LLM server URL (default: http://localhost:8000)")
    parser.add_argument("--player", choices=["ollama", "claude", "openai", "human", "human-llm"], default="ollama",
                        help="Who plays the character (default: ollama). 'human' is a scripted, "
                             "seeded persona that types casually like the developer does -- no LLM")
    parser.add_argument("--seed", type=int, default=7, help="Seed for --player human")
    parser.add_argument("--player-model", default=None,
                        help="Model for the player brain (defaults: config.yaml model / "
                             "claude-sonnet-5 / gpt-4o-mini)")
    parser.add_argument("--dm-model", default=None,
                        help="Override the Ollama model the DM uses for narrative-turn "
                             "narration (ActionRequest.model), per turn, without touching "
                             "config.yaml. Combat narration has no such override and stays "
                             "on the config model.")
    parser.add_argument("--ollama-url", default="http://localhost:11434")
    parser.add_argument("--turns", type=int, default=20, help="Max turns to play (default 20)")
    parser.add_argument("--goal", default=None, help="Objective given to the player LLM")
    parser.add_argument("--character-name", default="Testa the Bold")
    args = parser.parse_args()

    run_playtest(args)


if __name__ == "__main__":
    main()
