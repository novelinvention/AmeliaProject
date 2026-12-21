#!/usr/bin/env python3
"""
companion.py — On-demand LLM party companion for DND_LLM
==========================================================
Runs an LLM-controlled character that joins YOUR party for as long as this
script is running. It stays quiet until you address it by name, then either:

  • ANSWERS you in character via party chat  ("Bram, what do you make of this?")
  • TAKES a real game action of its own      ("Bram, search the chest")

It is not a permanent role: start the script when you want the companion at
the table, press Ctrl+C to dismiss it. By default it also follows you from
room to room so it stays in earshot.

Player brains (same as playtest.py):
  --player ollama   (default; local)
  --player claude   (needs ANTHROPIC_API_KEY)
  --player openai   (needs OPENAI_API_KEY)

Usage
-----
  # Server must be running:  uvicorn main:app
  python tools/companion.py --name Bram
  python tools/companion.py --name Bram --player claude --race Dwarf --class Cleric
  python tools/companion.py --name Bram --no-follow

Then, in the game UI, just include the companion's name in what you type:
  "Bram, do you recognize these runes?"        → it answers in party chat
  "Bram, guard the door while I search"        → it performs the action
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import httpx

# Reuse the player brains from the playtest harness
sys.path.insert(0, str(Path(__file__).parent))
from playtest import OllamaBrain, ClaudeBrain, OpenAIBrain, PlayerBrain, _default_ollama_model  # noqa: E402
from prompt_loader import load_prompt  # noqa: E402

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except (OSError, ValueError):
            pass


COMPANION_SYSTEM = load_prompt("companion_system.txt")


class Companion:
    def __init__(
        self,
        server: str,
        brain: PlayerBrain,
        name: str,
        race: str,
        char_class: str,
        follow: bool,
    ) -> None:
        self.http = httpx.Client(base_url=server.rstrip("/"), timeout=300)
        self.brain = brain
        self.name = name
        self.race = race
        self.char_class = char_class
        self.follow = follow

        self.campaign_id: int = 0
        self.session_id: int = 0
        self.char_id: int = 0
        self.leader_name: str = "the party leader"

        # Rolling memory of what the companion has witnessed
        self.transcript: list[str] = []

        # Buffer for the human's in-flight turn (start → chunks → done)
        self._live_action: str = ""
        self._live_chunks: list[str] = []
        self._live_location: str = ""

    # ------------------------------------------------------------------
    # Setup / teardown
    # ------------------------------------------------------------------

    def join(self) -> None:
        campaign = self.http.get("/api/campaigns/active").json()
        if not campaign or not campaign.get("id"):
            sys.exit("No active campaign. Load one in the UI first (Host: Set Campaign).")
        self.campaign_id = campaign["id"]

        sessions = self.http.get(f"/api/sessions/campaign/{self.campaign_id}").json()
        active = [s for s in sessions if s.get("is_active")]
        if not active:
            sys.exit("No active session for this campaign. Start playing first, then summon the companion.")
        self.session_id = active[-1]["id"]

        # Reuse an existing companion character of the same name, else create
        party = self.http.get(f"/api/campaigns/{self.campaign_id}/party").json()
        existing = next((p for p in party if p["name"].lower() == self.name.lower()), None)
        humans = [p for p in party if p["name"].lower() != self.name.lower()]
        if humans:
            self.leader_name = humans[0]["name"]

        if existing:
            self.char_id = existing["id"]
            print(f"Reusing existing character '{self.name}' (id {self.char_id})")
        else:
            created = self.http.post("/api/characters/", json={
                "campaign_id": self.campaign_id,
                "name": self.name,
                "race": self.race,
                "character_class": self.char_class,
                "use_standard_array": True,
            })
            created.raise_for_status()
            self.char_id = created.json()["id"]
            print(f"Created companion '{self.name}' (id {self.char_id})")

        # Stand next to the leader
        if humans and self.follow:
            self._move_to(humans[0]["current_location"])

        self._say(f"*{self.name} the {self.race} {self.char_class} joins the party.* "
                  f"Just say my name if you need me.")
        print(f"\n{self.name} has joined campaign {self.campaign_id}, session {self.session_id}.")
        print(f"Address it by name in your actions or party chat. Ctrl+C to dismiss.\n")

    def dismiss(self) -> None:
        try:
            self._say(f"*{self.name} waves farewell and departs.*")
        except Exception:
            pass
        print(f"\n{self.name} has left the party.")

    # ------------------------------------------------------------------
    # Event loop
    # ------------------------------------------------------------------

    def run(self) -> None:
        url = f"/api/campaigns/{self.campaign_id}/events?character_id={self.char_id}"
        while True:
            try:
                with self.http.stream("GET", url, timeout=None) as resp:
                    resp.raise_for_status()
                    for line in resp.iter_lines():
                        if line.startswith("data: "):
                            try:
                                event = json.loads(line[6:])
                            except json.JSONDecodeError:
                                continue
                            self.handle_event(event)
            except KeyboardInterrupt:
                raise
            except Exception as exc:
                print(f"[event stream dropped: {exc} — reconnecting in 3s]")
                time.sleep(3)

    def handle_event(self, event: dict) -> None:
        etype = event.get("type", "")

        if etype == "party_action_start":
            self._live_action = event.get("action", "")
            self._live_chunks = []
            self._live_location = event.get("location_id", "")

        elif etype == "party_action_chunk":
            self._live_chunks.append(event.get("text", ""))

        elif etype == "party_action_done":
            action = self._live_action
            narration = "".join(self._live_chunks).strip()
            self._remember(f"{self.leader_name}: {action}")
            if narration:
                self._remember(f"DM: {narration}")
            print(f"[witnessed] {self.leader_name}: {action[:80]}")

            if self.follow and self._live_location:
                self._follow_leader()

            if self._addressed(action):
                self.respond(action, narration)

        elif etype == "party_chat":
            speaker = event.get("character_name", "someone")
            message = event.get("message", "")
            self._remember(f"{speaker} (chat): {message}")
            print(f"[chat] {speaker}: {message[:80]}")
            if self._addressed(message):
                self.respond(message, "")

    # ------------------------------------------------------------------
    # Decision + response
    # ------------------------------------------------------------------

    def _addressed(self, text: str) -> bool:
        return bool(re.search(rf"\b{re.escape(self.name)}\b", text, re.IGNORECASE))

    def respond(self, trigger_text: str, narration: str) -> None:
        system = COMPANION_SYSTEM.format(
            name=self.name, race=self.race, char_class=self.char_class,
            leader=self.leader_name,
        )
        recent = "\n".join(self.transcript[-12:])
        user = (
            f"Recent events you have witnessed:\n{recent[-3000:]}\n\n"
            f"{self.leader_name} just said/did: {trigger_text}\n"
            + (f"The DM narrated: {narration[-800:]}\n" if narration else "")
            + "\nYour JSON response:"
        )

        try:
            raw = self.brain._complete(system, user) or ""
        except Exception as exc:
            print(f"[{self.name} brain error: {exc}]")
            return

        mode, content = _parse_decision(raw)
        if not content:
            return

        if mode == "act":
            print(f"[{self.name} ACTS] {content}")
            self._remember(f"{self.name} (action): {content}")
            try:
                self._play_action(content)
            except Exception as exc:
                print(f"[{self.name} action failed: {exc}]")
        else:
            print(f"[{self.name} SAYS] {content}")
            self._remember(f"{self.name} (chat): {content}")
            try:
                self._say(content)
            except Exception as exc:
                print(f"[{self.name} chat failed: {exc}]")

    # ------------------------------------------------------------------
    # Game API helpers
    # ------------------------------------------------------------------

    def _say(self, message: str) -> None:
        self.http.post(
            f"/api/campaigns/{self.campaign_id}/party-chat",
            json={"character_id": self.char_id, "message": message},
        ).raise_for_status()

    def _play_action(self, action: str) -> None:
        """Take a real game turn; the DM narration streams to all players."""
        chunks = []
        with self.http.stream(
            "POST",
            f"/api/play/{self.session_id}/action",
            json={"character_id": self.char_id, "action": action},
        ) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if line.startswith("data: "):
                    data = line[6:]
                    if data == "[DONE]":
                        break
                    try:
                        obj = json.loads(data)
                    except json.JSONDecodeError:
                        continue
                    if "text" in obj:
                        chunks.append(obj["text"])
        narration = "".join(chunks).strip()
        if narration:
            self._remember(f"DM (to {self.name}): {narration}")
            print(f"[DM → {self.name}] {narration[:200]}")

    def _move_to(self, location_id: str) -> None:
        self.http.patch(
            f"/api/characters/{self.char_id}/location",
            json={"location": location_id},
        )

    def _follow_leader(self) -> None:
        try:
            me = self.http.get(f"/api/characters/{self.char_id}").json()
            party = self.http.get(f"/api/campaigns/{self.campaign_id}/party").json()
            leader = next((p for p in party if p["id"] != self.char_id), None)
            if leader and leader["current_location"] != me.get("current_location"):
                self._move_to(leader["current_location"])
                print(f"[{self.name} follows to {leader['current_location']}]")
        except Exception as exc:
            print(f"[follow error: {exc}]")

    def _remember(self, line: str) -> None:
        self.transcript.append(line)
        if len(self.transcript) > 60:
            self.transcript = self.transcript[-60:]


def _parse_decision(raw: str) -> tuple[str, str]:
    """Parse the brain's JSON decision; tolerate stray text around it."""
    m = re.search(r"\{[\s\S]*\}", raw)
    if m:
        try:
            data = json.loads(m.group())
            mode = str(data.get("mode", "say")).lower()
            content = str(data.get("content", "")).strip()
            return ("act" if mode == "act" else "say"), content
        except json.JSONDecodeError:
            pass
    # Fallback: treat the raw text as speech
    text = raw.strip().strip('"')
    return "say", text[:400]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        prog="companion",
        description="Summon an LLM-controlled companion into your running game. Ctrl+C dismisses it.",
    )
    parser.add_argument("--server", default="http://localhost:8000")
    parser.add_argument("--name", default="Bram", help="Companion's name — address it by this name in game")
    parser.add_argument("--race", default="Dwarf")
    parser.add_argument("--class", dest="char_class", default="Cleric")
    parser.add_argument("--player", choices=["ollama", "claude", "openai"], default="ollama")
    parser.add_argument("--player-model", default=None)
    parser.add_argument("--ollama-url", default="http://localhost:11434")
    parser.add_argument("--no-follow", action="store_true",
                        help="Don't automatically follow the leader between locations")
    args = parser.parse_args()

    if args.player == "claude":
        brain: PlayerBrain = ClaudeBrain(args.player_model or "claude-sonnet-5")
    elif args.player == "openai":
        brain = OpenAIBrain(args.player_model or "gpt-4o-mini")
    else:
        brain = OllamaBrain(args.ollama_url, args.player_model or _default_ollama_model())

    companion = Companion(
        server=args.server,
        brain=brain,
        name=args.name,
        race=args.race,
        char_class=args.char_class,
        follow=not args.no_follow,
    )

    companion.join()
    try:
        companion.run()
    except KeyboardInterrupt:
        companion.dismiss()


if __name__ == "__main__":
    main()
