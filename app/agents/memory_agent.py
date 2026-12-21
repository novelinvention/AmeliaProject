"""Memory Agent — retrieves relevant campaign memories to enrich narrator context.

Responsibilities:
- Retrieve semantically relevant memories for the current player action
- Retrieve relevant lore entries
- Store new events as memories after narration completes
- Detect and flag significant decisions for high-importance storage
"""

from __future__ import annotations
import logging
import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from app.memory.campaign_memory import CampaignMemory

logger = logging.getLogger(__name__)

#: Marks a stored player statement ("Name SAID: "...""), used to keep the
#: statement ledger out of the general event-memory list.
_SAID_MARK = ' SAID: '
#: Marks a stored NPC line ("Name SAID TO YOU: "..."" ), kept out of the general event-memory list too.
_TOLD_MARK = ' SAID TO YOU: '
_HEARD_RE = re.compile(r"\[heard by: ([^\]]*)\]")
_NOBODY = "no one"


def heard_by(statement: str) -> list[str] | None:
    """NPC names recorded as present when `statement` was said.

    [] means nobody was there; None means the statement predates the tag
    (unknown), which callers must treat as 'heard by no NPC' -- an NPC
    only knows what it is recorded they heard.
    """
    m = _HEARD_RE.search(statement or "")
    if not m:
        return None
    names = [n.strip() for n in m.group(1).split(",") if n.strip()]
    return [] if names == [_NOBODY] else names

# Keywords that indicate a significant/high-importance event worth storing
_HIGH_IMPORTANCE = re.compile(
    r"\b(kill|killed|defeat|defeated|died|dead|betray|betrayed|ally|allied|"
    r"reveal|revealed|secret|discovered|found|took|stolen|destroyed|completed|"
    r"failed|swore|oath|promise|quest|joined|left|refused|accepted)\b",
    re.IGNORECASE,
)

_DECISION_KEYWORDS = re.compile(
    r"\b(decide|chose|choose|agree|refuse|betray|ally|trust|accuse|spare|kill|"
    r"let go|accepted|declined|swore|vow)\b",
    re.IGNORECASE,
)


# Things the player says that commit them to something or tell the world
# something about them: always high importance, always worth citing back.
_COMMITMENT = re.compile(
    r"\b(promise|swear|vow|i will|i'll|i won't|i will not|i refuse|my name is|i am called|"
    r"call me|i told|i lied|i lie|i owe|i'm (?:a|an|the|from)|i am (?:a|an|the|from)|"
    r"i'm looking for|i want|i need|i never|i always|remember)\b",
    re.IGNORECASE,
)

# The player asking the game to remember or quote something.
_RECALL_ASK = re.compile(
    r"\b(remember|recall|what did i (?:say|tell|promise|ask)|did i (?:say|tell|mention|promise)|"
    r"i (?:told|said|promised|mentioned)|as i said|like i said|earlier|before|last time|"
    r"you said|they said|what was (?:it|that)|remind me)\b",
    re.IGNORECASE,
)


def is_recall_request(player_action: str) -> bool:
    """True when the player is asking about, or leaning on, earlier talk."""
    return bool(_RECALL_ASK.search(player_action or ""))


class MemoryAgent:
    """Retrieves and stores memories for a campaign."""

    def __init__(self, campaign_memory: "CampaignMemory") -> None:
        self.memory = campaign_memory

    async def get_context_block(
        self,
        player_action: str,
        n_memories: int = 5,
        n_lore: int = 3,
        current_location_name: str = "",
        present_npcs: list[str] | None = None,
    ) -> str:
        """Build a formatted context block of relevant memories for the narrator prompt.

        Retrieval (CampaignMemory.retrieve) is pure semantic similarity to
        `player_action`, with no location awareness at all -- confirmed
        real: a "greet" action retrieved an earlier scene's own physical
        description (a room's props) purely because the two were
        semantically close, and the model narrated those props as present
        in the CURRENT, unrelated room -- worse, the NPC actually in the
        current room (who was never at that other place) was written
        reacting to it as though they'd witnessed it, which no amount of
        "don't describe the wrong furniture" fixes: the deeper problem is
        POV, not props. store_event below now tags every stored memory
        with the location it happened at (see its own docstring), so a
        stale one is at least visibly "elsewhere" here -- and when
        `current_location_name` is given and at least one retrieved memory
        is tagged with a DIFFERENT place, an explicit rule is appended
        covering both: neither that memory's physical details NOR any
        present NPC's awareness of it may leak into the current scene,
        since an NPC who wasn't there has no way to know it happened.
        Deliberately not a hard filter on retrieval itself: a memory from
        elsewhere is still often exactly the right context (what the
        PLAYER already knows, decided, or was told) -- it's what an NPC
        who wasn't there can be written knowing or reacting to that must
        stay at zero.
        """
        recall = is_recall_request(player_action)
        async def _statements() -> list[str]:
            fn = getattr(self.memory, "retrieve_statements", None)
            if fn is None:
                return []
            return await fn(player_action, n_results=12 if recall else 5, recent=6 if recall else 4)

        memories, lore, statements = await _gather(
            self.memory.retrieve(player_action, n_results=n_memories * (2 if recall else 1)),
            self.memory.retrieve_lore(player_action, n_results=n_lore),
            _statements(),
        )
        # The statement ledger has its own section below; keep the general
        # event list from repeating the same lines.
        memories = [m for m in memories if _SAID_MARK not in m and _TOLD_MARK not in m]

        parts: list[str] = []

        if statements:
            parts.append("═══ WHAT THE PLAYER HAS SAID (their own words, earliest first) ═══")
            for i, st in enumerate(statements, 1):
                parts.append(f"  [{i}] {st}")
            parts.append(
                "  (These are the character's real earlier words. Treat them as established: "
                "if the player asks what they said, promised, claimed or asked earlier, quote "
                "the exact words above and never invent or soften them. NPCs are NOT "
                "omniscient: an NPC knows a statement ONLY if listed in its \"[heard by: ...]\" "
                "tag (they were in the room when it was said). An NPC not listed -- or any "
                "statement with no tag -- was never told it: they must not repeat, allude to, "
                "or act on it, even though the player remembers it. For an NPC who DID hear "
                "it, let it shape the response -- they remember it, hold the player to a "
                "promise, notice a contradiction or a lie, or use a name or fact given.)"
            )
            if present_npcs:
                for n in present_npcs:
                    heard = [i for i, st in enumerate(statements, 1)
                             if n in (heard_by(st) or [])]
                    parts.append(
                        f"  {n} (here now) heard statement(s): "
                        f"{', '.join(f'[{i}]' for i in heard) if heard else 'NONE of the above'}."
                    )

        told: dict[str, list[str]] = {}
        fn = getattr(self.memory, "recent_npc_lines", None)
        if fn is not None and present_npcs:
            try:
                told = await fn(list(present_npcs))
            except Exception:
                logger.warning("NPC speech lookup failed", exc_info=True)
        if told:
            parts.append("═══ WHAT THE PEOPLE HERE HAVE SAID TO THE PLAYER (their real earlier words, oldest first) ═══")
            for n, turns in told.items():
                parts.append(f"  {n}: " + "  |  ".join(turns))
            parts.append(
                "  (These are the exact words each person spoke in earlier turns. If the player asks someone to repeat, "
                "explain or take back what they said, that person repeats one of THEIR OWN lines above, or its gist, in "
                "their own voice. Never give them words they did not say, and never hand them another person's line.)"
            )

        if memories:
            parts.append("═══ RELEVANT MEMORIES ═══")
            for i, m in enumerate(memories, 1):
                parts.append(f"  [{i}] {m}")
            if current_location_name and any(
                m.startswith("(at ") and not m.startswith(f"(at {current_location_name})")
                for m in memories
            ):
                parts.append(
                    f"  (Memories tagged \"(at X)\" happened at a DIFFERENT place than "
                    f"where the character is right now ({current_location_name}). The "
                    f"PLAYER may still know/recall this -- but NO ONE ELSE IN THE CURRENT "
                    f"SCENE WAS THERE: an NPC present now has no way to know it happened "
                    f"and must never react to it, reference it, or behave as if aware of "
                    f"it. Also never describe that memory's props, furniture, or physical "
                    f"surroundings as present in the CURRENT scene.)"
                )

        if lore:
            parts.append("═══ WORLD LORE ═══")
            for entry in lore:
                parts.append(f"  • {entry}")

        return "\n".join(parts) if parts else ""

    async def store_event(
        self,
        player_action: str,
        narration: str,
        session_id: int,
        character_name: str,
        location_name: str = "",
        present_npcs: list[str] | None = None,
        npc_lines: list[tuple[str, str]] | None = None,
    ) -> None:
        """Store the player action + narration summary as a new memory.

        Tagged with WHERE it happened ("(at <location>) ...") when
        `location_name` is given, so a later semantic-similarity retrieval
        (get_context_block above) at least carries the information needed
        to tell the model this memory is from a different place -- plain
        content strings otherwise carry no location signal at all
        (CampaignMemory.store's vector-store metadata doesn't include one
        either, so this is deliberately baked into the text itself rather
        than left as metadata a plain-string retrieve() would drop).
        """
        # Compress to a single meaningful sentence
        narration_snippet = _first_sentence(narration)
        where = f"(at {location_name}) " if location_name else ""
        content = f"{where}{character_name}: {player_action} → {narration_snippet}"

        # The player's own words, verbatim and on their own, so they can be
        # quoted back later (the event memory above keeps only a one-sentence
        # summary of the reply, and the chat history is a few turns long).
        said = (player_action or "").strip()
        # Who was in the room and so could hear it; nobody else may know it.
        heard = (f"[heard by: {', '.join(present_npcs) if present_npcs else _NOBODY}] "
                 if present_npcs is not None else "")
        if len(said.split()) >= 3 or '"' in said or "“" in said:
            await self.memory.store(
                content=f'{where}{heard}{character_name}{_SAID_MARK}"{said}"',
                memory_type="statement",
                session_id=session_id,
                importance=9 if _COMMITMENT.search(said) else 6,
            )

        # What each NPC said this turn, in their own words (the event memory above keeps one sentence of the reply).
        by_npc: dict[str, list[str]] = {}
        for who, words in npc_lines or []:
            if who and words and who != "player":
                by_npc.setdefault(who, []).append(words)
        for who, words in by_npc.items():
            quoted = " ".join('"' + w.replace('"', "'") + '"' for w in words)
            await self.memory.store(content=f"{where}{who}{_TOLD_MARK}{quoted}", memory_type="npc_said",
                                    session_id=session_id, importance=4)

        importance = _score_importance(player_action, narration)
        memory_type = "decision" if _DECISION_KEYWORDS.search(player_action) else "event"

        await self.memory.store(
            content=content,
            memory_type=memory_type,
            session_id=session_id,
            importance=importance,
        )

    async def store_npc_context(
        self, npc_id: int, npc_name: str, description: str
    ) -> None:
        """Index an NPC's description for retrieval."""
        await self.memory.index_npc(npc_id, npc_name, description)

    async def store_lore(self, key: str, content: str) -> None:
        await self.memory.store_lore(key, content)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

async def _gather(*coros):
    import asyncio
    return await asyncio.gather(*coros)


def _first_sentence(text: str) -> str:
    """Extract the first meaningful sentence from a narration block."""
    text = text.strip()
    for delim in (".", "!", "?"):
        idx = text.find(delim)
        if idx > 40:
            return text[: idx + 1]
    return text[:200]


def _score_importance(action: str, narration: str) -> int:
    """Heuristically score how important this event is (1–10)."""
    combined = action + " " + narration
    hits = len(_HIGH_IMPORTANCE.findall(combined))
    if hits >= 3:
        return 9
    if hits == 2:
        return 7
    if hits == 1:
        return 6
    return 5
