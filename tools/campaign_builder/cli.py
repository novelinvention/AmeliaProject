"""The workshop conversation on the command line. Its result is an approved campaigns/<name>/_build/brief.yaml,
which build.py turns into a campaign."""
from __future__ import annotations

import os
import shlex
import subprocess
import tempfile
import textwrap
from pathlib import Path
from typing import Callable

import yaml

from . import draft as d
from . import workshop as w
from .project import Project

HELP = """Type a change in plain words ("make the baron a woman"), or:
  /show            the whole draft
  /edit            edit the draft in your editor ($EDITOR)
  /rewrite [FILE]  replace it with your own story
  /lock N, /unlock N   keep item N as it is
  /reroll N        a different suggestion for item N
  /remove N        throw item N out
  /undo            go back one version
  /done            stop the questions and review
  /quit            leave; --resume picks up where you were"""


class Quit(Exception):
    pass


class Session(Project):
    def __init__(self, llm: w.LLM, root: Path, name: str = "",
                 ask: Callable[[str], str] = input, say: Callable[[str], None] = print):
        super().__init__(llm, root, name)
        self.ask, self.say = ask, say

    def undo(self) -> None:
        self.say("Went back one version." if self.step_back() else "Nothing to undo.")

    # ---- display -----------------------------------------------------
    def numbered(self) -> list[str]:
        return [i for i, _ in self.draft.ordered()]

    def show(self, only: list[str] | None = None) -> None:
        for n, (item_id, item) in enumerate(self.draft.ordered(), 1):
            if only is not None and item_id not in only:
                continue
            section = item_id.partition(":")[0].replace("_", " ")
            added = " + added" if item.get("expanded") else ""
            head = f"{n:>3}. [{item['source']}{added}{', locked' if item['locked'] else ''}] {section}"
            if item["name"]:
                head += f": {item['name']}"
            self.say(head)
            self.say(textwrap.fill(item["text"], 100, initial_indent="       ", subsequent_indent="       "))

    def report(self, changed: list[str], held: list[dict]) -> None:
        """Show what changed, and ask before touching anything of the user's."""
        for op in held:
            old = self.draft.items[op["id"]]
            self.say(f"\nThis would change something of yours ({op['id']}):")
            self.say(f"  now:  {old['text']}")
            self.say(f"  new:  {op['text'] if op['op'] == 'set' else '(removed)'}")
            if self._line("Allow it? [y/N] ").lower() in ("y", "yes"):
                d.apply_held(self.draft, op)
                changed.append(op["id"])
        gone = [i for i in changed if i not in self.draft.items]
        if gone:
            self.say("Removed: " + ", ".join(gone))
        kept = [i for i in changed if i in self.draft.items]
        if kept:
            self.say("\nChanged:")
            self.show(kept)
        elif not gone:
            self.say("Nothing changed.")

    # ---- input -------------------------------------------------------
    def _line(self, prompt: str) -> str:
        try:
            return self.ask(prompt).strip()
        except EOFError:
            raise Quit

    def read_story(self, prompt: str) -> str:
        self.say(prompt + " End with a line holding only a period.")
        lines: list[str] = []
        while True:
            try:
                line = self.ask("")
            except EOFError:
                break
            if line.strip() == ".":
                break
            lines.append(line)
        return "\n".join(lines).strip()

    # ---- starting ----------------------------------------------------
    def start(self, text: str = "") -> None:
        while not text:
            text = self.read_story("Tell me your idea or your story, as much or as little as you like.")
            if not text:
                raise Quit
        chosen = ""
        if w.is_thin(text):
            self.say("Thinking up some directions...")
            options = w.pitches(self.llm, text)
            for n, p in enumerate(options, 1):
                self.say(f"\n{n}. {p.get('title', '')}\n" + textwrap.fill(p["summary"], 100))
            if options:
                pick = self._line("\nPick a number, describe a mix, or press Enter to let me decide: ")
                if pick.isdigit() and 1 <= int(pick) <= len(options):
                    chosen = f"{options[int(pick) - 1].get('title', '')}: {options[int(pick) - 1]['summary']}"
                elif pick:
                    text = f"{text}\n\n{pick}"
                    chosen = "\n".join(p["summary"] for p in options)
                else:
                    chosen = options[0]["summary"]
        self.say("Writing the draft...")
        self.draft = w.new_draft(self.llm, text, chosen)
        self.save()
        self.show()

    def rewrite(self, path: str = "") -> None:
        if path:
            try:
                text = Path(path).expanduser().read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError) as exc:
                self.say(f"Could not read {path}: {exc}")
                return
        else:
            text = self.read_story("Write your version.")
        if not text.strip():
            self.say("Nothing to replace it with.")
            return
        self.say("Reading your story...")
        self.draft = w.new_draft(self.llm, text)
        self.save()
        self.show()

    def edit(self) -> None:
        rows = [{"id": i, "name": v["name"], "text": v["text"]} for i, v in self.draft.ordered()]
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False, encoding="utf-8") as fh:
            fh.write("# Change any text. Delete an entry to remove it; add one as  - {id: 'place:x', name: X, text: ...}\n")
            yaml.safe_dump(rows, fh, sort_keys=False, allow_unicode=True, width=100)
            path = Path(fh.name)
        editor = os.environ.get("EDITOR") or ("notepad" if os.name == "nt" else "nano")
        try:
            subprocess.call(shlex.split(editor) + [str(path)])
            self.apply_edit(yaml.safe_load(path.read_text(encoding="utf-8")))
        except (OSError, yaml.YAMLError) as exc:
            self.say(f"Edit not applied: {exc}")
        finally:
            path.unlink(missing_ok=True)

    def apply_edit(self, rows: object) -> None:
        changed = self.edit_rows(rows)
        if isinstance(changed, str):
            self.say(f"Edit not applied: {changed}")
            return
        if changed:
            self.save()
        self.report(changed, [])

    # ---- commands ----------------------------------------------------
    def command(self, line: str) -> str:
        """Handle a /command. Returns "done" to go to the review, else ""."""
        word, _, arg = line.partition(" ")
        word, arg = word.lower(), arg.strip()
        ids = self.numbered()
        if word == "/show":
            self.show()
        elif word == "/done":
            return "done"
        elif word == "/quit":
            raise Quit
        elif word == "/undo":
            self.undo()
        elif word == "/edit":
            self.edit()
        elif word == "/rewrite":
            self.rewrite(arg)
        elif word in ("/lock", "/unlock", "/reroll", "/remove"):
            if not (arg.isdigit() and 1 <= int(arg) <= len(ids)):
                self.say(f"{word} needs an item number from /show.")
                return ""
            item_id = ids[int(arg) - 1]
            if word in ("/lock", "/unlock"):
                self.draft.items[item_id]["locked"] = word == "/lock"
                self.draft.items[item_id]["settled"] = True
                self.say(f"{word[1:]}ed {item_id}")
            elif word == "/remove":
                self.draft.remove(item_id)
                self.say(f"Removed {item_id}")
            elif self.draft.protected(item_id):
                self.say("That one is yours or locked. Change it in your own words instead.")
                return ""
            else:
                self.report(w.reroll(self.llm, self.draft, item_id), [])
            self.save()
        else:
            self.say(HELP)
        return ""

    def request(self, text: str) -> None:
        changed, held = w.change(self.llm, self.draft, text)
        self.report(changed, held)
        self.save()

    # ---- the conversation --------------------------------------------
    def question_round(self) -> str:
        """Ask one round. Returns "done" (review now), "open" (ask again) or "settled" (nothing left to ask)."""
        questions = w.next_questions(self.llm, self.draft)
        if not questions:
            return "settled"
        replies: list[tuple[dict, str]] = []

        def send() -> None:
            changed, held = self.answer(replies)
            if changed or held:
                self.report(changed, held)
            self.save()

        for n, q in enumerate(questions, 1):
            self.say("\n" + textwrap.fill(f"Question {n}: {q['question']}", 100))
            for k, option in enumerate(q["options"], 1):
                self.say(f"   {k}) {option}")
            reply = self._line("Answer (Enter = you decide, /help): ")
            while reply.split(" ")[0].lower() in ("/show", "/help"):
                self.command(reply)
                reply = self._line("Answer (Enter = you decide, /help): ")
            if reply.startswith("/"):
                send()      # keep what was answered before the command
                return "done" if self.command(reply) == "done" else "open"
            replies.append((q, reply))
        send()
        return "open"

    def review(self) -> bool:
        """The specifics, then the permission question. True when approved."""
        w.fill(self.llm, self.draft)
        self.save()
        missing = self.draft.missing()
        self.say("\n===== What I will build =====")
        self.show()
        count = lambda s: sum(1 for i in self.draft.items if i.startswith(s + ":"))
        self.say(f"\n{count('act')} act(s), {count('character')} characters, {count('place')} places, "
                 f"{count('ending')} endings. Fights: {self.draft.items.get('fights', {}).get('text', 'not set')}")
        for c in w.contradictions(self.llm, self.draft):
            self.say(f"\nThese do not agree: {c['problem']}")
            if c["fix"]:
                self.say(f"  Suggested fix: {c['fix']}")
            reply = self._line("Your fix (Enter = use the suggestion, s = leave it): ")
            if reply.lower() != "s" and (reply or c["fix"]):
                self.request(reply or f"Settle this: {c['problem']} {c['fix']}")
                return False
        if missing:
            self.say("\nStill missing: " + ", ".join(missing) + ". Add them, or /quit.")
            reply = self._line("> ")
        else:
            reply = self._line("\nProceed with building this? [yes / no, or type a change] ")
            if reply.lower() in ("y", "yes"):
                self.approve()
                return True
        if reply.startswith("/"):
            self.command(reply)
        elif reply.lower() not in ("", "n", "no"):
            self.request(reply)
        elif not missing:
            change = self._line("What would you like to change? (/help, /quit) ")
            if change.startswith("/"):
                self.command(change)
            elif change:
                self.request(change)
        return False

    def approve(self) -> None:
        path = super().approve()
        self.say(f"\nApproved. Saved to {path}")
        self.say(f"Build the first act with: python tools/build_campaign.py --build --name {self.name}")

    def run(self, text: str = "", resume: bool = False) -> bool:
        if resume:
            if not self.load():
                self.say(f"No saved draft in {self.build_dir}")
                return False
            self.show()
        else:
            self.start(text)
        self.say("\n" + HELP)
        rounds, reviewing = 0, False
        while True:
            try:
                if reviewing:
                    if self.review():
                        return True
                    continue
                state = self.question_round()
                rounds += 1
                if state == "done" or state == "settled":
                    reviewing = True
                elif rounds % 3 == 0:
                    reply = self._line("\nReview it now? [y/N, or type a change] ")
                    if reply.lower() in ("y", "yes"):
                        reviewing = True
                    elif reply.startswith("/"):
                        reviewing = self.command(reply) == "done"
                    elif reply.lower() not in ("", "n", "no"):
                        self.request(reply)
            except RuntimeError as exc:      # model server trouble: the last version is saved
                self.say(f"\nThe model call failed: {exc}")
                if self._line("Enter to try again, /quit to leave: ") == "/quit":
                    raise Quit
