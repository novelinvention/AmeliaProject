"""NPC Agent — retrieves NPC context and tracks encounter history.

Responsibilities:
- Detect NPC names mentioned in a player action
- Fetch NPC personality, goals, secrets, and relationship data from the DB
- Fetch past encounter history between the character and that NPC
- Format a concise NPC context block for the narrator prompt
- Record each encounter in the DB after narration
- Update NPC knowledge when they learn new information
"""

from __future__ import annotations
import difflib
import json
import logging
import random
import re
from typing import Any

from app.db.database import get_db
from app.world.memory import recall
from app.world.world_engine import _strip_outer_quote_marks

logger = logging.getLogger(__name__)

# A companion character whose player-chosen name lands too close to an
# existing NPC's gets a lampshade the first time that NPC actually meets
# them -- otherwise it reads as the game simply not noticing two named
# people share a face. Not offered to a story-mode protagonist stand-in:
# they're deliberately playing an existing named role (app.models.character
# .Character.protagonist_source_name), so a name coincidence there is the
# intended premise, not an accident worth joking about.
_LOOKALIKE_LINES: tuple[str, ...] = (
    "You look familiar but I just can't place you.",
    "Nice haircut.",
    "Nice shoes.",
    "You look like a slightly more tired version of me.",
    "Where did you say you were from?",
    "What was your name again?",
    "If you play an instrument, we should start a band.",
    "I thought cloning was illegal.",
    "One word keeps popping up in my thoughts but I do not know what it "
    "means... Multiplicity?",
)

_LOOKALIKE_THRESHOLD = 0.8


def _name_similarity(a: str, b: str) -> float:
    """Fuzzy 0-1 similarity between two names, case/whitespace-insensitive."""
    return difflib.SequenceMatcher(None, a.strip().lower(), b.strip().lower()).ratio()


def _join_text(value: Any, limit: int | None = None) -> str:
    """Normalise a goals/secrets field into display text.

    Handles both the structured list shape (LLM-importer output) and the
    plain-string shape (hand-authored campaigns) so callers never need to
    know which one a given campaign used. ', '.join(a_plain_string) would
    silently mangle it character-by-character rather than crash, so this
    is checked explicitly rather than left to duck typing.
    """
    if isinstance(value, list):
        items = value[:limit] if limit else value
        return "; ".join(str(v) for v in items if v)
    if isinstance(value, str):
        return value.strip()
    return ""


def _npc_is_physically_here(
    npc: dict[str, Any], current_location: str | None,
    campaign_chapters: list[str], current_chapter_index: int,
) -> bool:
    """Shared by _format_npc's own presence line and build_context_block's
    pre-pass (for cross-referencing known_relationships against who else
    is actually in the scene this turn) -- kept as one function so the two
    can never quietly disagree about what "here" means."""
    from app.world.chapters import npc_chapter_gate_passes
    npc_location = npc.get("location") or ""
    location_matches = bool(current_location) and npc_location == current_location
    chapter_ok = npc_chapter_gate_passes(
        npc.get("present_from_chapter"), campaign_chapters or [], current_chapter_index
    )
    return location_matches and chapter_ok


def _chapter_reached(chapter: Any, campaign_chapters: list[str], current_chapter_index: int,
                     unknown_passes: bool = True) -> bool:
    """Has the campaign reached `chapter`? No chapter (or a campaign with no
    chapters) always passes; a title the campaign doesn't declare passes
    only when `unknown_passes` -- a relationship's own gate fails open like
    an NPC's present_from_chapter, but a LATER development never shows on
    a gate nobody can check (it would be a spoiler)."""
    if not chapter or not campaign_chapters:
        return True
    if chapter not in campaign_chapters:
        return unknown_passes
    return campaign_chapters.index(chapter) <= current_chapter_index


_MAX_RELATIONSHIP_LINES = 4


def _relationship_lines(
    npc: dict[str, Any], present_now_names: set[str], acting_names: set[str],
    mentioned_names: set[str], campaign_chapters: list[str], current_chapter_index: int,
) -> list[str]:
    """This NPC's known_relationships worth showing this turn: to the acting
    character (always first -- the relationship a player feels), to anyone
    else physically here, and to anyone the player just named. Each is
    gated on its since_chapter; the latest later-development whose chapter
    has been reached is appended; the form of address rides along."""
    to_player: list[str] = []
    to_others: list[str] = []
    for rel in npc.get("known_relationships") or []:
        if not isinstance(rel, dict):
            continue
        other = str(rel.get("npc", "")).strip()
        desc = str(rel.get("description", "")).strip()
        if not other or not desc or other == npc["name"]:
            continue
        is_player = other in acting_names
        if not (is_player or other in present_now_names or other in mentioned_names):
            continue
        if not _chapter_reached(rel.get("since_chapter"), campaign_chapters, current_chapter_index):
            continue
        text = desc
        latest = ""
        # A later development can change the form of address too -- the
        # mechanic who called him "XO" calls him "Captain" once he is one.
        address = str(rel.get("address_as") or "").strip()
        for change in rel.get("later") or []:
            if (isinstance(change, dict) and str(change.get("description") or "").strip()
                    and _chapter_reached(change.get("since_chapter"), campaign_chapters,
                                         current_chapter_index, unknown_passes=False)):
                latest = str(change["description"]).strip()
                address = str(change.get("address_as") or "").strip() or address
        if latest:
            text += f" Since then: {latest}"
        if is_player and rel.get("known_before_story") is True:
            text = "They go back a long way -- this is not a first meeting. " + text
        if address:
            text += f' Calls them "{address}".'
        (to_player if is_player else to_others).append(f"  Relationship to {other}: {text}")
    return (to_player + to_others)[:_MAX_RELATIONSHIP_LINES]


# Levels of detail (NPC_AND_EVENTS_PLAN.md step 1): who answers gets a full profile, others present get short notes.
_MAX_ANSWERING = 3          # full profiles in one turn
_MAX_UNSURE = 2             # spoken aloud, nobody named and no partner: this many get a full profile
_MAX_SHORT = 6              # short notes; anyone beyond is listed by name and role only


def _first_sentence_of(value: Any, limit: int = 140) -> str:
    text = _join_text(value).strip()
    head = text.split(". ")[0].rstrip(".")
    return head[:limit]


def _presence_line(npc: dict[str, Any], current_location: str | None, campaign_chapters: list[str],
                   current_chapter_index: int) -> str:
    from app.world.chapters import npc_chapter_gate_passes

    npc_location = npc.get("location") or ""
    location_matches = bool(current_location) and npc_location == current_location
    # Story-mode chapter gate: even standing at the right location doesn't count as present if the campaign hasn't
    # reached this NPC's present_from_chapter yet (confirmed real: an example novel' naval officer,
    # present_from_chapter "Chapter Twelve", shouldn't be staged as here just because his location happens to match
    # early in the story).
    chapter_ok = npc_chapter_gate_passes(npc.get("present_from_chapter"), campaign_chapters, current_chapter_index)
    if not npc_location:
        return "  Presence  : location unknown -- do NOT stage them as physically here unless another real signal (e.g. a combatant list) says so."
    if location_matches and chapter_ok:
        return "  Presence  : PHYSICALLY HERE with you right now."
    if location_matches:
        return ("  Presence  : NOT here -- their story hasn't brought them to this location yet, even though their "
                "recorded location matches. Do not narrate them as physically present in this scene.")
    return (f"  Presence  : NOT here -- last known at '{npc_location}', not the player's current location. The player is "
            f"asking/thinking about them, not meeting them face-to-face -- do not narrate them as physically arriving "
            f"or present in this scene.")


def _anger_line(att: dict[str, Any]) -> str:
    """How angry this person is with the player right now; "" when they are not."""
    level = att.get("level", 0)
    if level >= 0:
        return ""
    if level <= -2:
        return "  Anger     : HOSTILE (angrier than annoyed) -- wants conflict, may cut in or turn violent."
    return "  Anger     : ANNOYED -- short-tempered with the player, not yet looking for a fight."


class NPCAgent:
    """Manages NPC context retrieval and encounter recording."""

    async def choose_answering(self, campaign_id: int, character_id: int, present: list[str],
                               spoken_to: list[str], group: bool) -> list[str]:
        """Who the player's spoken words are for: the people named or being talked with, in that order. To the whole
        room, or with nobody identified, the list is filled with those who have the most history with the player."""
        chosen = [n for n in dict.fromkeys(spoken_to) if n in present][:_MAX_ANSWERING]
        want = _MAX_ANSWERING if group else (len(chosen) or _MAX_UNSURE)
        if len(chosen) >= want:
            return chosen
        async with get_db() as db:
            async with db.execute(
                    "SELECT n.name, COUNT(e.npc_id) AS c FROM npcs n LEFT JOIN npc_encounters e "
                    "ON e.npc_id = n.id AND e.character_id = ? WHERE n.campaign_id = ? GROUP BY n.id",
                    (character_id, campaign_id)) as cur:
                history = {r["name"]: r["c"] for r in await cur.fetchall()}
        rest = sorted((n for n in present if n not in chosen), key=lambda n: -history.get(n, 0))   # ties keep room order
        return chosen + rest[:want - len(chosen)]

    async def _named_npc(self, campaign_id: int, name: str) -> dict[str, Any] | None:
        async with get_db() as db:
            async with db.execute("SELECT id FROM npcs WHERE campaign_id = ? AND name = ? AND is_alive = 1",
                                  (campaign_id, name)) as cur:
                row = await cur.fetchone()
        return await self._get_npc(row["id"]) if row else None

    async def _format_npc_short(self, npc: dict[str, Any], character_id: int, current_location: str | None,
                                campaign_chapters: list[str], current_chapter_index: int, said: str = "") -> str:
        """Enough to keep someone in character without their goals, secrets or private background."""
        personality = npc.get("personality") or {}
        traits = personality.get("traits", "") if isinstance(personality, dict) else personality
        presence = _presence_line(npc, current_location, campaign_chapters, current_chapter_index)
        here = "PHYSICALLY HERE" in presence
        lines = [f"\n[Also {'here' if here else 'mentioned'}: {npc['name']} | {npc['race']} {npc['npc_class'] or ''}]", presence]
        if _first_sentence_of(traits):
            lines.append(f"  Traits    : {_first_sentence_of(traits)}")
        if not here:
            return "\n".join(lines)
        if _first_sentence_of(npc.get("voice")):
            lines.append(f"  Voice     : {_first_sentence_of(npc.get('voice'))}")
        attitude = await self._get_relationship_summary(npc["id"], character_id)
        if attitude:
            lines.append(f"  Attitude  : {attitude}")
        try:
            from app.world.attitude import attitude_for_npc, manner_toward_player
            async with get_db() as db:
                att = await attitude_for_npc(db, npc["id"], character_id)
            lines.append("  Manner    : " + manner_toward_player(
                att["score"], att["known"], "evil" in str(npc.get("alignment") or "").lower()))
            if _anger_line(att):
                lines.append(_anger_line(att))
        except Exception:
            logger.debug("manner line skipped", exc_info=True)
        memories = await recall(npc["id"], character_id, 2, said)
        if memories:
            lines.append("  Remembers : " + "; ".join(memories))
        else:
            last = await self._get_encounter_history(npc["id"], character_id, limit=1)
            if last:
                lines.append(f"  Remembers : {last[0]['description'][:120]}")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # NPC detection
    # ------------------------------------------------------------------

    async def detect_npcs(
        self, campaign_id: int, text: str
    ) -> list[dict[str, Any]]:
        """Return NPC records whose names appear in *text*."""
        async with get_db() as db:
            try:
                async with db.execute(
                    "SELECT id, name, appearance FROM npcs "
                    "WHERE campaign_id = ? AND is_alive = 1",
                    (campaign_id,),
                ) as cur:
                    rows = await cur.fetchall()
            except Exception:  # column predates an old DB -- fall back
                async with db.execute(
                    "SELECT id, name FROM npcs WHERE campaign_id = ? AND is_alive = 1",
                    (campaign_id,),
                ) as cur:
                    rows = await cur.fetchall()

        # Match the full name, any distinctive name-part (first name,
        # surname), or a close misspelling of one -- the same resolver the
        # narrator's "who was addressed" check uses. Requiring the
        # full-name substring made the campaign's most-used NPC unreachable
        # whenever the player typed the name the source actually calls them
        # ("Hello Marilrek" for "Marilrek Cardenas") or fat-fingered it:
        # detection returned nothing, so the narrator got zero grounding on
        # personality/goals/quotes and invented an unrelated
        # characterization.
        from app.agents.narrator import npc_alias_in_text

        found = []
        for row in rows:
            appearance = row["appearance"] if "appearance" in row.keys() else ""
            if npc_alias_in_text(row["name"], text, appearance):
                full = await self._get_npc(row["id"])
                if full:
                    found.append(full)
        return found

    # ------------------------------------------------------------------
    # Context building
    # ------------------------------------------------------------------

    async def build_context_block(
        self,
        campaign_id: int,
        character_id: int,
        action: str,
        current_location: str | None = None,
        character_name: str | None = None,
        is_protagonist: bool = False,
        present_npcs: list[str] | None = None,
        protagonist_source_name: str | None = None,
        answering: list[str] | None = None,
    ) -> tuple[str, list[dict[str, Any]]]:
        """Return (formatted NPC context block, offered notable quotes).

        `current_location` (the acting character's real current_location) is
        used only to annotate each matched NPC as physically here or
        elsewhere -- detect_npcs itself matches by name anywhere in the
        player's own action text, campaign-wide, with no location filter at
        all (an NPC across town can be "detected" just by being mentioned).
        Without that annotation the narrator had zero signal distinguishing
        "this NPC is standing right here" from "the player is merely asking
        about someone who isn't," and would sometimes narrate an elsewhere
        NPC as physically present in the current scene.

        `character_name`/`is_protagonist` are optional: the caller already
        has the acting Character loaded (app/agents/narrator.py), so passing
        them here avoids a redundant lookup just for the lookalike-name
        check in `_format_npc`. Callers that don't care about that check
        (e.g. existing tests) can omit them -- it simply never fires.

        The second return value is the list of `{npc_id, location, text}`
        dicts for each notable quote offered this turn (at most one per
        NPC, story-mode only) -- the caller (app/agents/narrator.py) checks
        which of these actually made it into the final narration and marks
        only those used, so an offered-but-unused quote stays eligible for
        a future turn instead of being burned the moment it's merely shown
        as available context.
        """
        npcs = await self.detect_npcs(campaign_id, action)

        # `answering` set: the player is speaking to someone. Those people get the full profile (whether or not they
        # were named); anyone else mentioned or present gets short notes. None: the player is doing something else,
        # and the choice below is unchanged.
        others: list[dict[str, Any]] = []
        names_only: list[str] = []
        if answering is not None:
            full: list[dict[str, Any]] = []
            for name in answering[:_MAX_ANSWERING]:
                record = await self._named_npc(campaign_id, name)
                if record:
                    full.append(record)
            taken = {n["name"] for n in full}
            others = [n for n in npcs if n["name"] not in taken]        # mentioned: may well not be here
            taken |= {n["name"] for n in others}
            for name in present_npcs or []:
                if name in taken:
                    continue
                record = await self._named_npc(campaign_id, name) if len(others) < _MAX_SHORT else None
                if record:
                    others.append(record)
                else:
                    names_only.append(name)
            mentioned = npcs
            npcs = full

        # When the player named nobody but there are people physically in
        # the scene, ground them anyway -- a bare "hello there" or "so what
        # have you got" is still aimed at whoever is standing there, and
        # without their profile the narrator invents a personality from the
        # room's atmosphere (confirmed live: a warm ally rendered as a
        # gravelly stonewaller because the briefing room reads as tense).
        # Capped at 3, same as the detected path below.
        if answering is None and present_npcs and not npcs:
            have = {n["name"] for n in npcs}
            for name in present_npcs[:3]:
                if name in have:
                    continue
                async with get_db() as db:
                    async with db.execute(
                        "SELECT id FROM npcs WHERE campaign_id = ? AND name = ? AND is_alive = 1",
                        (campaign_id, name),
                    ) as cur:
                        row = await cur.fetchone()
                if row:
                    full = await self._get_npc(row["id"])
                    if full:
                        npcs.append(full)

        if not npcs and not others and not names_only:
            return "", []

        # Story-mode chapter gate (app/world/chapters.py) -- a no-op pair
        # ([], 0) for any campaign that doesn't set `chapters:`. Fetched
        # once for however many NPCs matched this turn, not once each.
        from app.world.chapters import get_campaign_chapters, get_current_chapter_index

        async with get_db() as db:
            campaign_chapters = await get_campaign_chapters(db, campaign_id)
            current_chapter_index = (
                await get_current_chapter_index(db, campaign_id) if campaign_chapters else 0
            )

        # Who's actually physically here this turn, by name -- used below
        # so known_relationships only ever surfaces a relationship to
        # someone ALSO in the scene right now, never to someone offstage
        # (see app.models.character.NPCRelationship's own docstring for
        # why: nothing useful to add, and a real spoiler risk otherwise).
        present_now_names = {
            npc["name"] for npc in npcs[:3]
            if _npc_is_physically_here(npc, current_location, campaign_chapters, current_chapter_index)
        }
        # Everyone the scene has physically here counts, not only the (at
        # most three) NPCs this turn's action happened to name -- otherwise
        # talking to one of two people in a room never surfaced how the two
        # of them relate (the "characters act like strangers" playtest).
        present_now_names |= {n for n in (present_npcs or []) if n}
        # Someone the player names this turn may be offstage; how the NPC
        # here relates to them is exactly what the player is asking about,
        # and naming them already rules out a spoiler of their existence.
        mentioned_names = {npc["name"] for npc in (npcs if answering is None else mentioned)}
        # A protagonist stand-in who plays under a different name is still
        # the person every relationship entry names.
        acting_names = {n for n in (character_name, protagonist_source_name) if n}

        parts = ["═══ NPC CONTEXT ═══"]
        offered_quotes: list[dict[str, Any]] = []
        for npc in npcs[:3]:  # cap at 3 NPCs per turn
            text, quote = await self._format_npc(
                npc, character_id, current_location, campaign_chapters, current_chapter_index,
                character_name=character_name, is_protagonist=is_protagonist,
                present_now_names=present_now_names,
                acting_names=acting_names, mentioned_names=mentioned_names, said=action,
            )
            if answering is not None and len(npcs) + len(others) > 1:
                text += "\n  This turn  : the player is speaking to them."
            parts.append(text)
            if quote:
                offered_quotes.append(quote)

        for npc in others[:_MAX_SHORT]:
            parts.append(await self._format_npc_short(
                npc, character_id, current_location, campaign_chapters, current_chapter_index, said=action))
        if names_only:
            parts.append(f"\n[Also here, in the background: {', '.join(names_only)}]")

        return "\n".join(parts), offered_quotes

    async def _ensure_belongings(self, npc: dict[str, Any]) -> None:
        """Give a person with no belongings at all a small everyday kit, once (a marker records it, so a person who
        later gives everything away is not refilled)."""
        async with get_db() as db:
            async with db.execute("SELECT campaign_id FROM npcs WHERE id = ?", (npc["id"],)) as cur:
                row = await cur.fetchone()
            if not row:
                return
            campaign_id = row["campaign_id"]
            key = f"npc_belongings_{npc['id']}"
            async with db.execute("SELECT 1 FROM world_state WHERE campaign_id = ? AND key = ?", (campaign_id, key)) as cur:
                if await cur.fetchone():
                    return
            async with db.execute("SELECT 1 FROM items WHERE owner_type = 'npc' AND owner_id = ? LIMIT 1", (npc["id"],)) as cur:
                has_items = await cur.fetchone()
            if not has_items:
                from app.agents.genre_classifier import get_campaign_genre
                from app.core.loot import npc_belongings
                genre = await get_campaign_genre(db, campaign_id)
                for it in npc_belongings(genre, npc["id"]):
                    await db.execute(
                        "INSERT INTO items (campaign_id, name, description, item_type, properties, value_cp, owner_type, owner_id) "
                        "VALUES (?, ?, ?, 'misc', '{}', ?, 'npc', ?)",
                        (campaign_id, it["name"], it["description"], it["value_cp"], npc["id"]))
            await db.execute("INSERT OR IGNORE INTO world_state (campaign_id, key, value) VALUES (?, ?, '1')", (campaign_id, key))
            await db.commit()

    async def _format_npc(
        self,
        npc: dict[str, Any],
        character_id: int,
        current_location: str | None = None,
        campaign_chapters: list[str] | None = None,
        current_chapter_index: int = 0,
        character_name: str | None = None,
        is_protagonist: bool = False,
        present_now_names: set[str] | None = None,
        acting_names: set[str] | None = None,
        mentioned_names: set[str] | None = None, said: str = "") -> tuple[str, dict[str, Any] | None]:
        # personality/goals/secrets are stored as JSON and come back either
        # structured (dict for personality, list for goals/secrets -- the
        # shape produced by the LLM-driven importer passes) or as a single
        # plain string (hand-authored campaigns, e.g. example_campaign, write
        # "personality: >- Gruff, blunt, ..." directly). Treating the string
        # case as a dict/list previously crashed with AttributeError, which
        # silently dropped this NPC's entire context block -- the narrator
        # then had zero grounding and invented an unrelated characterization.
        personality = npc.get("personality") or {}
        encounters = await self._get_encounter_history(npc["id"], character_id, limit=3)
        relationship = await self._get_relationship_summary(npc["id"], character_id)

        if isinstance(personality, dict):
            traits_line = personality.get("traits", "—")
            ideals_line = personality.get("ideals", "—")
        else:
            traits_line = str(personality).strip() or "—"
            ideals_line = "—"

        location_matches = bool(current_location) and (npc.get("location") or "") == current_location
        presence_line = _presence_line(npc, current_location, campaign_chapters or [], current_chapter_index)
        is_physically_here = "PHYSICALLY HERE" in presence_line

        lines = [
            f"\n[NPC: {npc['name']} | {npc['race']} {npc['npc_class'] or ''} | "
            f"{npc['alignment']} | HP {npc['hp']}/{npc['max_hp']} | AC {npc['armor_class']}]",
            presence_line,
            f"  Faction   : {npc['faction'] or 'None'}",
            f"  Traits    : {traits_line}",
            f"  Ideals    : {ideals_line}",
            f"  Goals     : {_join_text(npc.get('goals')) or '—'}",
        ]
        # How they talk, from their own lines in the book (`tools/cast_guide.py`) --
        # performance guidance, not a secret.
        voice_text = str(npc.get("voice") or "").strip()
        if voice_text:
            lines.append(f"  Voice     : {voice_text}")

        secrets_text = _join_text(npc.get("secrets"), limit=2)
        if secrets_text:
            lines.append(f"  Secrets   : {secrets_text}")

        # GM-only background (see app.models.character.NPCCreate.dm_notes
        # for the real gap this closes -- this used to be silently dropped
        # at load time, never reaching the database at all). Same "shapes
        # behavior, never stated outright" rule as Goals/Secrets above --
        # see narrator_system.txt.
        # `history` (who they are when the story opens -- the Cast Guide's
        # background, or hand-authored) was loaded but never shown; it
        # belongs under the same secret Background line.
        history_text = str(npc.get("history") or "").strip()
        dm_notes_text = str(npc.get("dm_notes") or "").strip()
        background = " ".join(t for t in (history_text, dm_notes_text) if t)
        if background:
            lines.append(f"  Background: {background}")

        # Deterministic, aggregated across EVERY recorded encounter (not
        # just the 3 shown verbatim below) -- gives the narrator a settled
        # "big picture" read even once the itemized history has scrolled
        # past its display cap. None on a genuine first meeting.
        if relationship:
            lines.append(f"  Attitude  : {relationship}")
        # How they may speak to the player, from their real attitude: a non-hostile NPC must not say something snide or
        # insubordinate that sours things for no reason (see app/world/attitude.py).
        if is_physically_here:
            try:
                from app.world.attitude import attitude_for_npc, manner_toward_player
                async with get_db() as _adb:
                    _att = await attitude_for_npc(_adb, npc["id"], character_id)
                lines.append("  Manner    : " + manner_toward_player(
                    _att["score"], _att["known"], "evil" in str(npc.get("alignment") or "").lower()))
                if _anger_line(_att):
                    lines.append(_anger_line(_att))
            except Exception:
                logger.debug("manner line skipped", exc_info=True)

        # Facts about how this NPC relates to OTHER named NPCs (app.models
        # .character.NPCRelationship) -- only surfaced when both (a) THIS
        # npc is physically here and (b) the named other party is ALSO
        # "in the scene" this turn. That other party is either another
        # detected NPC (present_now_names, built once by build_context_
        # block's pre-pass) OR the acting character themselves.
        #
        # The character case matters a lot more than it looks: a story-
        # mode protagonist stand-in (e.g. "Sam Reed") is HARD-DELETED
        # from the npcs table the moment a player embodies them (see
        # NPCRepository.absorb_into_character -- one source of truth, by
        # design) -- so a relationship entry naming the protagonist could
        # otherwise never match present_now_names at all, since that
        # identity no longer exists as a separate queryable NPC. Without
        # this, EVERY relationship an NPC has to the protagonist -- the
        # single most important one for narration, and the exact axis a
        # playtester who knew these characters from the books flagged as
        # missing -- would be silently unreachable. character_name is
        # always "in the scene" for their own turn by construction, no
        # presence check needed the way an NPC's own location does.
        #
        # A relationship to someone genuinely offstage still has nothing
        # to add to this turn's scene and risks naming/spoiling a
        # character the player hasn't met yet -- see NPCRelationship's
        # own docstring.
        if is_physically_here and npc.get("known_relationships"):
            lines.extend(_relationship_lines(
                npc, set(present_now_names or ()),
                set(acting_names or ()) | ({character_name} if character_name else set()),
                set(mentioned_names or ()), campaign_chapters or [], current_chapter_index,
            ))

        # Story-mode only (tools/import_adventure.py's story_chunk_extract
        # QUOTE block) -- only eligible when the NPC is actually physically
        # here AND the quote was spoken at this same location in the source
        # material, so a line from one scene never leaks into an unrelated
        # one, and only if not already used (each notable quote surfaces at
        # most once per playthrough -- see NPCRepository.mark_quote_used).
        # Exactly one is picked at random from whatever's eligible rather
        # than showing every match, so a well-quoted character doesn't dump
        # its whole line list into one turn's context. See
        # narrator_system.txt for the usage rule this pairs with: still
        # optional, verbatim if used at all, citation shown to the player
        # -- the engine controls WHICH single line is offered and that it's
        # never repeated, the model still judges whether saying it fits
        # this exact moment.
        offered_quote: dict[str, Any] | None = None
        if is_physically_here:
            eligible = [
                q for q in (npc.get("notable_quotes") or [])
                if q.get("location") == current_location and q.get("text") and not q.get("used")
            ]
            if eligible:
                q = random.choice(eligible)
                citation = f" ({q['citation']})" if q.get("citation") else ""
                # Some notable_quotes were extracted/authored WITH their own
                # surrounding quote marks already in q["text"] -- wrapping
                # that again below produced a doubled ""..."" in the prompt
                # (and, since the model is told to use it verbatim, in the
                # actual narration the player saw). `match_text` is what the
                # model will actually echo (the stripped version shown in
                # the prompt), used below only to detect that the quote was
                # used; mark_quote_used still gets the ORIGINAL q["text"]
                # so it matches the DB row exactly.
                match_text = _strip_outer_quote_marks(q["text"])
                lines.append(f"  Notable quote (use verbatim only if it truly fits; cite if used): "
                             f"\"{match_text}\"{citation}")
                offered_quote = {
                    "npc_id": npc["id"], "location": q["location"],
                    "text": q["text"], "match_text": match_text,
                }

            # A companion whose name lands too close to this NPC's own gets
            # noticed the first time they actually meet face to face -- not
            # every turn after (nobody keeps remarking on it once they've
            # placed the resemblance). `encounters` above already covers
            # "first time": it's this pair's prior history, fetched before
            # this turn's own encounter gets recorded (see
            # record_encounters_from_action in app/agents/narrator.py, which
            # runs after narration, not before). Skipped entirely for a
            # story-mode protagonist stand-in -- they're deliberately
            # playing an existing named role, so a name match there is the
            # intended premise, not a coincidence worth a joke.
            if (
                not is_protagonist
                and character_name
                and not encounters
                and _name_similarity(character_name, npc["name"]) >= _LOOKALIKE_THRESHOLD
            ):
                line = random.choice(_LOOKALIKE_LINES)
                lines.append(
                    f"  Uncanny resemblance: you are meeting {character_name} for the very "
                    f"first time, and their name is suspiciously close to your own. Work a "
                    f"moment of noticing this into your reaction, verbatim if it fits: "
                    f"\"{line}\""
                )

        # What this person actually owns, so a shopkeeper knows exactly what is on his shelves (and what it costs)
        # instead of making goods up. Shown only for someone who is here. Everyone owns something: a person with no
        # belongings yet gets a small everyday kit the first time they are in a scene.
        if location_matches:
            try:
                from app.core.currency import format_currency
                from app.core.rules import cp_to_currency
                await self._ensure_belongings(npc)
                async with get_db() as _db:
                    async with _db.execute(
                            "SELECT name, quantity, value_cp, item_type, properties FROM items "
                            "WHERE owner_type = 'npc' AND owner_id = ? ORDER BY name LIMIT 16", (npc["id"],)) as _cur:
                        _stock = [dict(r) for r in await _cur.fetchall()
                                  if '"evidence": true' not in (r["properties"] or "") and r["item_type"] != "currency"]
                if _stock:
                    def _price(x):
                        return format_currency(cp_to_currency(int(x["value_cp"] or 0) * int(x["quantity"] or 1))) if x["value_cp"] else "price by agreement"
                    lines.append(
                        "  Belongings: " + "; ".join(
                            f"{x['name']}{' x' + str(x['quantity']) if (x['quantity'] or 1) > 1 else ''} ({_price(x)})" for x in _stock)
                        + " -- this is everything they own and carry. They know it exactly, can show, trade, sell, give or drop "
                          "any of it, and never claim to have anything else.")
                elif npc.get("name"):
                    lines.append("  Belongings: nothing on them right now.")
            except Exception as _exc:
                logger.debug("NPC stock lookup failed: %s", _exc)

        memories = await recall(npc["id"], character_id, 6, said)
        if memories:
            lines.append("  Remembers (true, and theirs. If the player asks about any of this, they ANSWER by saying what it was; otherwise they raise it only when it fits):")
            lines.extend(f"    • {m}" for m in memories)
            encounters = [e for e in encounters if e["sentiment"] != "neutral"]
        if encounters:
            lines.append("  Past encounters:")
            for enc in encounters:
                lines.append(
                    f"    • {enc['timestamp'][:10]} ({enc['sentiment']}): {enc['description'][:120]}"
                )

        return "\n".join(lines), offered_quote

    # ------------------------------------------------------------------
    # Encounter recording
    # ------------------------------------------------------------------

    async def record_encounter(
        self,
        npc_id: int,
        character_id: int,
        session_id: int,
        campaign_id: int,
        description: str,
        sentiment: str = "neutral",
    ) -> None:
        """Log a new encounter between a character and an NPC."""
        async with get_db() as db:
            await db.execute(
                """INSERT INTO npc_encounters
                   (npc_id, character_id, session_id, campaign_id, description, sentiment)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (npc_id, character_id, session_id, campaign_id,
                 description[:500], sentiment),
            )
            await db.execute(
                "UPDATE npcs SET last_encountered = datetime('now') WHERE id = ?",
                (npc_id,),
            )
            await db.commit()

    async def record_encounters_from_action(
        self,
        campaign_id: int,
        character_id: int,
        session_id: int,
        action: str,
        narration: str,
        present_names: list[str] | None = None,
    ) -> None:
        """Detect NPCs in the action, record an encounter for each. `present_names` (who is in the room) lets a line
        spoken to the whole room ("good morning everyone") count for everyone there."""
        npcs = await self.detect_npcs(campaign_id, action)
        if present_names and _GROUP_ADDRESS_RE.search(action or ""):
            # "good morning everyone": it was said to everyone in the room, so each of them hears it.
            seen = {n["id"] for n in npcs}
            for npc in await self.detect_npcs(campaign_id, ", ".join(present_names)):
                if npc["id"] not in seen:
                    npcs.append(npc)
                    seen.add(npc["id"])
        if not npcs:
            return

        snippet = narration[:200].replace("\n", " ")
        # How it went (warmer / colder / hostile) is judged by the model when the game is idle (app/world/mood.py),
        # never from the words of the action. The encounter itself is still remembered.
        sentiment = "neutral"

        for npc in npcs:
            await self.record_encounter(
                npc_id=npc["id"],
                character_id=character_id,
                session_id=session_id,
                campaign_id=campaign_id,
                description=snippet,
                sentiment=sentiment,
            )

    # ------------------------------------------------------------------
    # NPC knowledge update
    # ------------------------------------------------------------------

    async def teach_npc(self, npc_id: int, campaign_id: int, key: str, value: str) -> None:
        """Record something an NPC has learned."""
        async with get_db() as db:
            await db.execute(
                """INSERT INTO npc_knowledge (npc_id, campaign_id, key, value)
                   VALUES (?, ?, ?, ?)
                   ON CONFLICT(npc_id, key) DO UPDATE SET value = excluded.value,
                   learned_at = datetime('now')""",
                (npc_id, campaign_id, key, value),
            )
            await db.commit()

    async def get_npc_knowledge(self, npc_id: int) -> dict[str, str]:
        async with get_db() as db:
            async with db.execute(
                "SELECT key, value FROM npc_knowledge WHERE npc_id = ?", (npc_id,)
            ) as cur:
                rows = await cur.fetchall()
        return {r["key"]: r["value"] for r in rows}

    # ------------------------------------------------------------------
    # Companion requests (app/world/companions.py)
    # ------------------------------------------------------------------

    async def build_companion_judgment_context(
        self, npc_id: int, character_id: int,
    ) -> dict[str, Any]:
        """Everything app/world/companions.py's judgment call needs about
        one NPC's relationship to one character: their own profile
        (personality/goals/secrets -- what they'd actually weigh) and the
        SAME aggregated relationship summary _format_npc already shows the
        narrator ("wary of you -- your past encounters have been tense or
        hostile"), reused here rather than recomputed, so a companion
        judgment can never disagree with what the narrator itself already
        believes about this relationship.
        """
        npc = await self._get_npc(npc_id)
        if not npc:
            return {}
        relationship = await self._get_relationship_summary(npc_id, character_id)
        return {
            "name": npc["name"],
            "race": npc.get("race", "Human"),
            "npc_class": npc.get("npc_class", ""),
            "personality": npc.get("personality") or {},
            "goals": npc.get("goals") or [],
            "secrets": npc.get("secrets") or [],
            "relationship_summary": relationship or "No real history yet -- this would be their first real test of trust.",
        }

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    async def _get_npc(self, npc_id: int) -> dict[str, Any] | None:
        async with get_db() as db:
            async with db.execute(
                "SELECT * FROM npcs WHERE id = ?", (npc_id,)
            ) as cur:
                row = await cur.fetchone()
        if not row:
            return None
        return {
            "id": row["id"],
            "name": row["name"],
            "race": row["race"],
            "npc_class": row["npc_class"],
            "faction": row["faction"],
            "alignment": row["alignment"],
            "personality": json.loads(row["personality"]),
            "goals": json.loads(row["goals"]),
            "secrets": json.loads(row["secrets"]),
            "history": row["history"],
            "dm_notes": (row["dm_notes"] if "dm_notes" in row.keys() else ""),
            "voice": (row["voice"] if "voice" in row.keys() else ""),
            "hp": row["hp"],
            "max_hp": row["max_hp"],
            "armor_class": row["armor_class"],
            "is_alive": bool(row["is_alive"]),
            "location": row["location"],
            "notable_quotes": json.loads(row["notable_quotes"]),
            "known_relationships": (
                json.loads(row["known_relationships"]) if "known_relationships" in row.keys() else []
            ),
            "present_from_chapter": row["present_from_chapter"],
        }

    async def _get_encounter_history(
        self, npc_id: int, character_id: int, limit: int = 3
    ) -> list[dict[str, Any]]:
        async with get_db() as db:
            async with db.execute(
                """SELECT description, sentiment, timestamp
                   FROM npc_encounters
                   WHERE npc_id = ? AND character_id = ?
                   ORDER BY timestamp DESC LIMIT ?""",
                (npc_id, character_id, limit),
            ) as cur:
                rows = await cur.fetchall()
        return [
            {"description": r["description"], "sentiment": r["sentiment"],
             "timestamp": r["timestamp"]}
            for r in rows
        ]

    async def _get_relationship_summary(
        self, npc_id: int, character_id: int
    ) -> str | None:
        """A cheap, deterministic one-line read on how this specific
        character's encounters with this NPC have gone overall, aggregated
        across every recorded npc_encounters row for the pair (not just the
        3 shown verbatim by _get_encounter_history) -- so a relationship
        that soured 10 encounters ago still colors the NPC's attitude even
        after it's scrolled off the itemized list. None on a genuine first
        meeting (nothing recorded yet), so no "Attitude" line is shown at
        all rather than a hollow "no opinion" one.

        Deliberately just an aggregate COUNT/GROUP BY over sentiment
        values _detect_sentiment already writes on every recorded
        encounter -- no new LLM call, no new table, no new write path.
        """
        async with get_db() as db:
            # The kept mood level wins over counting, so this can never contradict the mood the player is shown.
            async with db.execute(
                    "SELECT 1 FROM world_state w JOIN npcs n ON n.campaign_id = w.campaign_id "
                    "WHERE n.id = ? AND w.key = ?", (npc_id, f"npc_mood:{npc_id}:{character_id}")) as cur:
                has_level = await cur.fetchone()
            if has_level:
                from app.world.attitude import attitude_for_npc
                att = await attitude_for_npc(db, npc_id, character_id)
                n = att["encounters"]
                tone = {-2: "hostile to you", -1: "annoyed with you", 0: "neutral towards you",
                        1: "warm toward you", 2: "friendly toward you"}[att["level"]]
                return f"{tone} right now" + (f" ({n} prior encounter{'' if n == 1 else 's'})" if n else "")
            async with db.execute(
                """SELECT sentiment, COUNT(*) as n FROM npc_encounters
                   WHERE npc_id = ? AND character_id = ? GROUP BY sentiment""",
                (npc_id, character_id),
            ) as cur:
                rows = await cur.fetchall()
        counts = {r["sentiment"]: r["n"] for r in rows}
        total = sum(counts.values())
        if total == 0:
            return None

        hostile = counts.get("hostile", 0)
        positive = counts.get("positive", 0)
        negative = counts.get("negative", 0)
        if hostile and hostile >= positive:
            tone = "wary of you -- your past encounters have been tense or hostile"
        elif positive and positive > negative:
            tone = "warm toward you -- your past encounters have gone well"
        elif negative and negative >= positive:
            tone = "cool toward you -- your past encounters haven't gone well"
        else:
            tone = "familiar with you, though nothing has strongly swayed their opinion either way"
        plural = "encounter" if total == 1 else "encounters"
        return f"{tone} ({total} prior {plural})"


#: Words that address everyone present rather than one person.
_GROUP_ADDRESS_RE = re.compile(r"\b(?:everyone|everybody|all of you|you all|y'all|folks|team|crew|guys)\b", re.I)


