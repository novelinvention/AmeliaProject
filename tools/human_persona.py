"""A scripted "human" player for tools/playtest.py (--player human).

Built from how the developer actually plays (verbatim lines in the memory
note real-player-phrasing.md; recorded sessions under logs/sessions/): casual
and in character, greeting NPCs by name, answering the narrator's last
question, paying and handing things over by TYPING (never the Take button),
claiming "I already got X", pressing the same NPC with the same question,
and giving up with filler when nothing moves.

No LLM, seeded, so two runs differ only by the code under test. That is the
point: the older LLM player followed hints and buttons, so it never produced
the typed-vs-recorded mismatches that real play hit.
"""

from __future__ import annotations

import random
import re

#: Filler replies to a narrator's closing question.
REPLIES = [
    "Just learning stuff, y'know.",
    "Yeah, I think so.",
    "Not really sure honestly.",
    "Sure, why not.",
    "hm. okay.",
]
EMOTIONAL = [
    "thank you, ill remember that for next time, hey, do you think {other} is going to wind up "
    "okay? Because with how things are going...im not so sure anyone is going to be okay anymore...",
    "Can you tell the others I'm sorry for letting them down, if something happens to me?",
]
STUCK = ["ughhhhhhhh", "ok... what am I supposed to do now?", "hello?? anyone??"]


class HumanBrain:
    name = "human"
    model = "scripted"

    def __init__(self, seed: int = 7) -> None:
        self.rng = random.Random(seed)
        self.npcs: list[str] = []
        self.items: list[str] = []
        self.no_progress = 0
        self._turn = 0
        self._pressed: dict[str, int] = {}
        self._paid_for: str | None = None

    # The runner refreshes this before every turn.
    def set_context(self, npcs: list[str], items: list[str], no_progress: int = 0) -> None:
        self.npcs, self.items, self.no_progress = list(npcs), list(items), no_progress

    @staticmethod
    def _first(name: str) -> str:
        return re.sub(r"^(?:the|a|an)\s+", "", name, flags=re.I).split()[0]

    def next_action(self, system: str, narration: str, recent_actions: list[str]) -> str:
        self._turn += 1
        npc = self.npcs[0] if self.npcs else None
        who = self._first(npc) if npc else None

        if self.no_progress >= 3:
            return self.rng.choice(STUCK)
        if self._paid_for:
            item, self._paid_for = self._paid_for, None
            return f"I already got the {item} from him"
        if not npc:
            return "I look around."
        if self._turn == 1:
            return f"hi, {who}"

        # Press one NPC with the same worry until it answers differently.
        spoken = re.findall(r"[\"“][^\"”]{8,}[\"”]", narration or "")
        n = self._pressed.get(npc, 0)
        if spoken and n < 3 and self._turn % 3 == 0:
            self._pressed[npc] = n + 1
            return f"{who}, are you okay? whats wrong?"

        if self.items and self._turn % 4 == 0:
            self._paid_for = self.items[0]
            return (f'I hand {who} the payment for the {self.items[0]}. '
                    f'"Thanks, {who}! how much do I owe ya?"')
        if (narration or "").rstrip().endswith("?") and self._turn % 2 == 0:
            return self.rng.choice(REPLIES)
        pool = [
            f"Hey, {who}.",
            f"Give {who} a big, warm hug.",
            f"You alright {who.lower()}?",
            self.rng.choice(EMOTIONAL).format(other=self._first(self.npcs[-1])),
        ]
        return self.rng.choice(pool)

    def critique(self, transcript_tail: str) -> str:
        return "(scripted persona: no critique -- see the heuristic and invariant findings)"


# ---------------------------------------------------------------------------
# LLM-voiced variant
# ---------------------------------------------------------------------------

REAL_LINES = [
    "hi, Yolanda",
    "Just learning stuff, y'know.",
    "Hey, Macho!!! Thanks Brumir; how much do I owe 'ya?",
    "I already got the sweets from him",
    "Who? Are you okay sir..ma'am..person..god..goddess?",
    "Maria? Is that whom youre talking about??",
    "Give her a big, warm hug.",
    "You alright maria?",
    "Are you okay...both of you i mean? Osawyn you still look on edge,,whats wrong?",
    "ughhhhhhhh",
]

VOICE_SYSTEM = (
    "You are a real person casually playing a text adventure, typing quickly on a keyboard. "
    "You write short, informal, in-character lines: sometimes just a greeting, sometimes a "
    "question or a feeling, with lowercase starts, loose punctuation and the odd typo. "
    "You do NOT write like a game script, you never narrate in third person, and you never "
    "explain yourself. Real examples of what you type:\n"
    + "\n".join(f"- {l}" for l in REAL_LINES)
    + "\n\nYou will be shown what just happened and an INTENT for this turn. "
    "Type ONE line (at most two short sentences) that does what the INTENT says, reacting to "
    "what was actually just said to you. Output only the line you typed."
)


def _llm_voiced(base_cls):
    class HumanLLMBrain(base_cls):
        """Scripted intent (HumanBrain) + an LLM that phrases it like a person.

        The intents keep the bug-hunting behaviours (typed handoffs, "I
        already got X", pressing an NPC, giving up); the LLM makes each line
        react to what the NPC actually just said. Any LLM failure falls back to
        the scripted line, so a flaky card never stalls a run.
        """

        name = "human-llm"

        def __init__(self, base_url: str, model: str, seed: int = 7) -> None:
            base_cls.__init__(self, base_url, model, timeout=None)
            self.script = HumanBrain(seed=seed)

        def set_context(self, npcs, items, no_progress=0):
            self.script.set_context(npcs, items, no_progress)

        def next_action(self, system, narration, recent_actions):
            intent = self.script.next_action(system, narration, recent_actions)
            user = (
                f"What just happened:\n{(narration or '')[:1800]}\n\n"
                f"Your last few lines: {' | '.join(recent_actions[-3:]) or '(none yet)'}\n\n"
                f"INTENT this turn (do this, in your own casual words): {intent}\n\n"
                "Your line:"
            )
            try:
                raw = (self._complete(VOICE_SYSTEM, user) or "").strip()
            except Exception:
                raw = ""
            line = raw.splitlines()[0].strip().strip('"') if raw else ""
            return line[:300] or intent

    return HumanLLMBrain
