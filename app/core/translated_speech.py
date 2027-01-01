"""Translate a narration without losing who speaks each line.

Speaker detection (app/core/dialogue_split.py) reads English wording, so on translated text it mostly finds nobody
and every line is read in the narrator's voice. So the speakers are worked out on the English narration, which the
engine has already checked, and carried across by position: the translator is told to keep each quoted line in its
own pair of straight quotes, in order, and the n-th translated line belongs to the n-th English line's speaker.
The result is the same {quote -> speaker} map the voices already take (`forced`), so nothing downstream changes.

If the translation does not come back with the same number of quoted lines, no map is made: a line read by the
narrator is better than a line read by the wrong character.
"""
from __future__ import annotations

import logging
import re

from app.core.dialogue_split import _QUOTE_RE, _norm_name, _norm_quote, _quote_inner, split_dialogue

logger = logging.getLogger(__name__)

_GUILLEMETS = re.compile(r"«\s*([^«»]*?)\s*»")
_OTHER_QUOTES = re.compile(r"[“”„«»「」『』＂]")


def straight_quotes(text: str) -> str:
    """The quotation marks of other languages as straight ones, which the transcript and the voices understand."""
    return _OTHER_QUOTES.sub('"', _GUILLEMETS.sub(r'"\1"', text or ""))


def line_speakers(english: str, npcs: list[dict], forced: dict[str, str] | None = None) -> list[str]:
    """The speaker of each quoted line of `english`, in order; "narrator" where nobody in the cast says it.
    `npcs` are the voice cast's rows (app/api/tts.py::_cast_npcs), read the way the read-aloud engine reads them."""
    from app.core.voice_cast import guess_gender
    from app.world.npc_identity import appearance_alias_map
    roster = [n for n in npcs if n.get("name") and not n.get("is_protagonist")]
    protagonist = next((n.get("name") for n in npcs if n.get("is_protagonist") and n.get("name")), None)
    present = [n["name"] for n in roster if n.get("present", True)]
    segments = split_dialogue(
        english, [n["name"] for n in roster], {n["name"]: guess_gender(n) for n in roster}, forced=forced,
        npc_aliases=appearance_alias_map(roster, present), present=present, protagonist=protagonist)
    speakers = []
    for match in _QUOTE_RE.finditer(english):
        start, _ = _quote_inner(match)
        segment = next((s for s in segments if s.start <= start < s.end), None)
        who = segment.speaker if segment is not None and segment.role == "speaker" else None
        # The player's character stays theirs even if an NPC shares the name's spelling in another case.
        speakers.append(protagonist if who and protagonist and _norm_name(who) == _norm_name(protagonist)
                        else who or "narrator")
    return speakers


def carry_speakers(translated: str, speakers: list[str]) -> dict[str, str]:
    """{translated quoted line -> speaker}, or {} when the lines do not pair up one for one."""
    lines = [translated[slice(*_quote_inner(m))] for m in _QUOTE_RE.finditer(translated)]
    if len(lines) != len(speakers):
        if speakers:
            logger.info("Translation has %d quoted lines, English has %d: speakers not carried over",
                        len(lines), len(speakers))
        return {}
    found: dict[str, str] = {}
    unclear: set[str] = set()
    for line, who in zip(lines, speakers):
        key = _norm_quote(line)
        if key and found.setdefault(key, who) != who:
            unclear.add(key)          # two people say the same words: no telling which is which
    return {k: v for k, v in found.items() if k not in unclear}


async def translate_narration(english: str, target_lang: str, llm, *, campaign_id: int,
                              location_id: str | None = None,
                              forced: dict[str, str] | None = None) -> tuple[str, dict[str, str]]:
    """(the narration in `target_lang`, its {quote -> speaker} map). The map is also remembered for the campaign, so
    every later reading of these lines (app/core/forced_speaker_memory.py) gives them the same voices."""
    from app.agents.translation import translate_from_english
    speakers: list[str] = []
    if _QUOTE_RE.search(english or ""):
        try:
            from app.api.tts import _cast_npcs
            speakers = line_speakers(english, await _cast_npcs(campaign_id, location_id), forced)
        except Exception:
            logger.warning("Could not work out the speakers before translating", exc_info=True)
    translated = straight_quotes(await translate_from_english(english, target_lang, llm))
    speaker_map = carry_speakers(translated, speakers) if speakers else {}
    if speaker_map:
        from app.core.forced_speaker_memory import remember
        remember(campaign_id, speaker_map)
    return translated, speaker_map
