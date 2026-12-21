#!/usr/bin/env python3
"""
Deterministic story-continuity checks for a live play session.

Motivation (2026-09-05): a manual play_cli playtest of the phi4:14b
Hunter import missed a real bug -- the Old Tavern scene narrated Alden
as "deep in discussion" with Castellan Corvin, a character who lives at
a different location (corvins_office) and whom the player has not met
yet. The playtest was scoped to "can the player progress past the
soft-lock"; a character appearing in the wrong place at the wrong time is
a *fidelity* failure, not a *progression* failure, so nothing in the
harness was watching for it.

These checks cross-reference each turn's narration against the campaign's
own data -- no LLM, no source text needed:

  * absent-npc-present   an NPC is named as present/acting at a location
                         that is not their home and where the engine does
                         not list them (not JIT-placed either)
  * premature-npc        an NPC gated to a later story beat / chapter is
                         referenced before that gate is reached
  * dead-npc-active      an NPC the game knows is dead is named as acting
  * first-appearance     a ledger of when/where each entity was first
                         mentioned, for an end-of-session order review

Detection is deliberately broad (it quotes the offending sentence so a
human or agent can adjudicate); it never mutates game state.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")

# Leading words that are titles/articles, not part of the distinctive name.
_NAME_TITLE_WORDS = frozenset({
    "the", "a", "an", "castellan", "king", "queen", "prince", "princess",
    "lord", "lady", "sir", "dame", "master", "mistress", "captain",
    "commander", "sergeant", "guard", "elder", "old", "young", "high",
    "chief", "brother", "sister", "father", "mother", "saint", "doctor",
    "professor", "general", "colonel", "major", "lieutenant", "baron",
    "baroness", "count", "countess", "duke", "duchess", "emperor",
})

# Cues that a named entity is *acting in the scene* -- verbs it would be
# the subject of. Checked in a window AFTER the name ("Corvin says...",
# "the wraith lunges..."), which is what separates a present actor from a
# topic reference ("discuss the wraith", "the road to Corvin's keep") --
# a topic noun sits after the verb, an actor before it.
_ACTOR_CUE_RE = re.compile(
    r"^\W*(?:\w+\s+){0,6}?\b("
    r"say|says|said|asks?|asked|repl(?:y|ies|ied)|answers?|answered|"
    r"mutters?|muttered|growls?|growled|whispers?|whispered|shouts?|shouted|"
    r"hisses?|hissed|snaps?|snapped|barks?|barked|"
    r"nods?|nodded|shrugs?|shrugged|turns?|turned|steps?|stepped|"
    r"stands?|stood|sits?|sat|leans?|leaned|glances?|glanced|glares?|glared|"
    r"stares?|stared|smiles?|smiled|frowns?|frowned|scowls?|scowled|"
    r"gestures?|gestured|draws?|drew|raises?|raised|grabs?|grabbed|lunges?|"
    r"lunged|approaches?|approached|rises?|rose|greets?|greeted|"
    r"eyes?|watches?|watched|regards?|regarded|"
    r"discuss(?:es|ed|ing)?|talking|speaking|conversing|arguing|chatting|"
    r"(?:is|are|was|were)\s+(?:deep\s+)?(?:in\s+)?(?:conversation|discussion|talks)|"
    r"is here|are here|is with you|walks?|walked|moves?|moved)\b",
    re.IGNORECASE,
)
# Cues that PRECEDE the name and stage it as present ("beside you stands
# Corvin", "you see the innkeeper", "here is ...").
_PRE_NAME_CUE_RE = re.compile(
    r"\b(here (?:is|stands?)|you see|before you (?:is|stands?)|"
    r"beside you|next to you|in front of you|accompanied by|"
    r"standing (?:here|there|nearby)|waiting (?:here|for you))\W*$",
    re.IGNORECASE,
)
# A topic preposition right before the name means it's the OBJECT of a
# verb, not an actor ("about the wraith", "hunt for Corvin").
_TOPIC_PREP_RE = re.compile(
    r"\b(about|of|regarding|concerning|for|against|toward|towards|"
    r"mention(?:ed|s)?|hunt|kill|slay|find|seek(?:ing)?|reach|the tale of|"
    r"rumou?rs? of|news of|story of)\s+(?:the\s+|a\s+)?\W*$",
    re.IGNORECASE,
)


def _entity_is_present(sentence: str, m: re.Match) -> bool:
    """True if the name match `m` in `sentence` reads as an entity acting
    in / staged in the scene, not merely referred to as a topic."""
    before = sentence[:m.start()]
    after = sentence[m.end():]
    if _TOPIC_PREP_RE.search(before):
        return False
    if _PRE_NAME_CUE_RE.search(before):
        return True
    return bool(_ACTOR_CUE_RE.match(after))


def _distinctive_tokens(name: str) -> list[str]:
    words = [w for w in re.findall(r"[a-zA-Z']+", name or "")]
    kept = [w for w in words if w.lower() not in _NAME_TITLE_WORDS and len(w) > 2]
    return kept or [w for w in words if len(w) > 2] or words


def _name_pattern(name: str) -> re.Pattern | None:
    toks = _distinctive_tokens(name)
    if not toks:
        return None
    if len(toks) == 1:
        if len(toks[0]) < 4:
            return None
        return re.compile(r"\b" + re.escape(toks[0]) + r"\b", re.IGNORECASE)
    # multi-word: the whole distinctive phrase OR the last token alone
    phrase = r"\s+".join(re.escape(t) for t in toks)
    last = re.escape(toks[-1])
    return re.compile(r"\b(?:" + phrase + r"|" + last + r")\b", re.IGNORECASE)


@dataclass
class _NpcInfo:
    name: str
    home: str
    scene_locations: list[str]
    present_from_order: int | None
    present_from_chapter: str | None
    is_alive: bool
    pattern: re.Pattern | None


@dataclass
class ContinuityLedger:
    """Serialisable first-appearance record, carried across turns."""
    seen: dict = field(default_factory=dict)  # name -> {"turn", "loc", "gate_order", "gate_chapter"}

    def to_json(self) -> dict:
        return {"seen": self.seen}

    @classmethod
    def from_json(cls, d: dict | None) -> "ContinuityLedger":
        return cls(seen=dict((d or {}).get("seen", {})))


class ContinuityChecker:
    """Build once per session from the live campaign data; call check() each
    turn. Cheap enough to rebuild every turn from local API calls."""

    def __init__(
        self,
        npcs: list[dict],
        locations: list[dict] | None = None,
        protagonist_name: str = "",
        chapter_order: list[str] | None = None,
    ) -> None:
        self.protagonist = (protagonist_name or "").strip().lower()
        self.chapter_order = [c.lower() for c in (chapter_order or [])]
        self._loc_name_to_id = {}
        for loc in locations or []:
            lid = loc.get("id") or loc.get("location_id")
            nm = (loc.get("name") or "").strip().lower()
            if lid and nm:
                self._loc_name_to_id[nm] = lid
        self.npcs: list[_NpcInfo] = []
        for n in npcs or []:
            nm = (n.get("name") or "").strip()
            if not nm or nm.lower() == self.protagonist:
                continue
            pfo = n.get("present_from_order")
            self.npcs.append(_NpcInfo(
                name=nm,
                home=(n.get("location") or "").strip(),
                scene_locations=[s for s in (n.get("scene_locations") or []) if s],
                present_from_order=int(pfo) if isinstance(pfo, (int, float)) else None,
                present_from_chapter=(n.get("present_from_chapter") or None),
                is_alive=bool(n.get("is_alive", True)),
                pattern=_name_pattern(nm),
            ))

    def _chapter_reached(self, gate: str | None, current: str | None) -> bool:
        """True if a chapter gate is satisfied by the current chapter marker."""
        if not gate:
            return True
        g, c = gate.strip().lower(), (current or "").strip().lower()
        if not self.chapter_order or g not in self.chapter_order:
            return True  # can't order it -> don't flag
        if c not in self.chapter_order:
            return False
        return self.chapter_order.index(c) >= self.chapter_order.index(g)

    def check(
        self,
        turn: int,
        narration: str,
        current_loc: str,
        npcs_here: list[str] | None,
        story_done: int | None,
        current_chapter: str | None,
        ledger: ContinuityLedger,
    ) -> list[str]:
        """Return a list of human-readable continuity flags for this turn.
        Updates `ledger` in place with any first appearances."""
        flags: list[str] = []
        if not narration:
            return flags
        here = {h.strip().lower() for h in (npcs_here or [])}
        sentences = _SENTENCE_SPLIT_RE.split(narration)
        # current beat: story-progress "done" is the count of completed
        # beats, so the beat now in play is done+1 (1-indexed order).
        current_beat = (story_done + 1) if isinstance(story_done, int) else None

        for npc in self.npcs:
            if npc.pattern is None:
                continue
            hit_sentence = hit_match = None
            for s in sentences:
                m = npc.pattern.search(s)
                if m:
                    hit_sentence, hit_match = s, m
                    break
            if hit_sentence is None:
                continue

            present_cued = _entity_is_present(hit_sentence, hit_match)

            # ---- ledger: first appearance (only when actually staged) ----
            if present_cued and npc.name not in ledger.seen:
                ledger.seen[npc.name] = {
                    "turn": turn, "loc": current_loc,
                    "gate_order": npc.present_from_order,
                    "gate_chapter": npc.present_from_chapter,
                }

            # ---- dead NPC acting ----
            if not npc.is_alive and present_cued:
                flags.append(
                    f"dead-npc-active: {npc.name} is dead per game data but is "
                    f"narrated as acting -- \"{hit_sentence.strip()[:160]}\""
                )

            # ---- absent NPC narrated present ----
            at_home = npc.home and npc.home == current_loc
            jit_here = current_loc in npc.scene_locations
            engine_here = npc.name.lower() in here
            if present_cued and not (at_home or jit_here or engine_here):
                where = npc.home or "an unspecified location"
                flags.append(
                    f"absent-npc-present: {npc.name} (belongs at {where}) is "
                    f"narrated as present at {current_loc} -- "
                    f"\"{hit_sentence.strip()[:160]}\""
                )

            # ---- premature reference: story-beat gate ----
            if (npc.present_from_order is not None and current_beat is not None
                    and npc.present_from_order > current_beat and present_cued):
                flags.append(
                    f"premature-npc: {npc.name} is gated to story beat "
                    f"{npc.present_from_order} but appears at beat {current_beat} -- "
                    f"\"{hit_sentence.strip()[:140]}\""
                )

            # ---- premature reference: chapter gate ----
            if (present_cued and npc.present_from_chapter
                    and not self._chapter_reached(npc.present_from_chapter, current_chapter)):
                flags.append(
                    f"premature-npc: {npc.name} is gated to chapter "
                    f"{npc.present_from_chapter!r} but appears in "
                    f"{current_chapter!r} -- \"{hit_sentence.strip()[:140]}\""
                )

        return flags

    def report(self, ledger: ContinuityLedger) -> str:
        """End-of-session summary: the first-appearance order, and any
        entity whose first appearance preceded its own declared gate."""
        if not ledger.seen:
            return "continuity: no tracked entities appeared."
        rows = sorted(ledger.seen.items(), key=lambda kv: kv[1]["turn"])
        lines = ["First-appearance order:"]
        for name, info in rows:
            gate = ""
            if info.get("gate_order"):
                gate += f"  [gate: beat {info['gate_order']}]"
            if info.get("gate_chapter"):
                gate += f"  [gate: ch {info['gate_chapter']!r}]"
            lines.append(f"  turn {info['turn']:>3}  {name:<24} @ {info['loc']}{gate}")
        return "\n".join(lines)
