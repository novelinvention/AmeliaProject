"""Assign a distinct, consistent voice to each speaking character.

Goal (per the developer's request): quoted dialogue spoken in a voice
that is NOT the narrator's, in the SAME language, and that fits the
character's gender and, as far as the engine allows, their personality.

The pick is deterministic from (campaign_id, speaker name) so a character
sounds the same on every turn and in every session, and it avoids reusing
a voice already given to someone else in the campaign where it can.
"""
from __future__ import annotations

import hashlib
import re
import threading

from app.core.tts import _LANG_BY_PREFIX, _voice_meta  # noqa: F401  (shared metadata)

_FEMALE = re.compile(
    r"\b(she|her|hers|herself|\w*(?:woman|women|lady|ladies|girl|girls)|female|mistress|madam|"
    r"madame|dame|hostess|queen|princess|duchess|countess|baroness|marchioness|maiden|"
    r"mother|sister|daughter|widow|priestess|sorceress|witch|nun|abbess|"
    r"actress|waitress|barmaid|seamstress|matron|crone|hag|wife|aunt|niece|"
    r"granddaughter|grandmother|heroine|goddess|maid|governess)\b", re.IGNORECASE)
_MALE = re.compile(
    r"\b(he|him|his|himself|man|men|male|lord|lords|sir|master|king|prince|"
    r"duke|count|baron|marquis|earl|landlord|father|brother|son|widower|priest|monk|"
    r"friar|sorcerer|wizard|warlock|actor|waiter|barman|grandfather|grandson|"
    r"uncle|nephew|husband|fellow|lad|boy|gentleman|guy|hero|god|manservant)\b",
    re.IGNORECASE)
_NAME_FEMALE = re.compile(
    r"\b(lady|queen|princess|duchess|countess|baroness|mistress|dame|sister|"
    r"mother|madam|abbess|priestess|hostess|\w*(?:woman|women|lady|ladies|girl|girls))\b", re.IGNORECASE)
_NAME_MALE = re.compile(
    r"\b(lord|king|prince|duke|count|baron|sir|master|brother|father|friar|landlord|"
    r"monk)\b", re.IGNORECASE)

# Coarse tone buckets from a character's personality text. Kokoro voices
# carry no documented tone, so this is a best-effort curated hint plus a
# stable fallback -- the important guarantees are gender, consistency, and
# "not the narrator".
_TONE_CUES = {
    "gruff": re.compile(
        r"\b(gruff|harsh|blunt|gravelly|hardened|grizzled|brutal|aggressive|"
        r"menacing|cruel|cold|stern|grim|weary|bitter|rough|surly|dour|"
        r"hostile|violent|ruthless|hard-bitten|scarred|old|aged|elderly)\b", re.I),
    "bright": re.compile(
        r"\b(cheerful|bright|eager|young|youthful|timid|nervous|shy|earnest|"
        r"kind|gentle|warm|hopeful|naive|naïve|curious|lively|bubbly|sweet|"
        r"innocent|anxious|meek|childlike)\b", re.I),
    "regal": re.compile(
        r"\b(proud|noble|commanding|haughty|imperious|dignified|aloof|regal|"
        r"authoritative|calculating|sly|cunning|formal|arrogant|scheming|"
        r"stately|refined|eloquent|theatrical|dramatic)\b", re.I),
}
# Curated voice-tone leanings (subjective; used only as a soft preference).
_VOICE_TONE = {
    "gruff":  {"am_onyx", "am_fenrir", "am_eric", "bm_george", "bm_daniel", "af_kore"},
    "bright": {"am_puck", "am_echo", "af_sky", "af_nova", "af_river", "bf_lily", "af_jessica"},
    "regal":  {"bm_fable", "am_adam", "af_bella", "bf_isabella", "bf_alice", "af_aoede"},
}


# Beast-men growl rather than talk. A list of animals, not any "...man": a boatman, a frogman (a diver) or a Hoffman
# talks like anyone else.
_NAME_BEAST = re.compile(
    r"\b(?:wolf|were|lizard|snake|serpent|rat|fish|beast|boar|pig|goat|hyena|jackal|gator|crocodile|spider|insect)"
    r"[- ]?(?:man|men|woman|women)\b|\bwerewol(?:f|ves)\b", re.IGNORECASE)


def is_beast(name: str) -> bool:
    return bool(_NAME_BEAST.search(name or ""))


def _flatten(v) -> str:
    if isinstance(v, dict):
        return " ".join(str(x) for x in v.values())
    if isinstance(v, (list, tuple)):
        return " ".join(str(x) for x in v)
    return str(v or "")


def _profile_blob(npc: dict | None) -> str:
    if not npc:
        return ""
    return " ".join(_flatten(npc.get(k)) for k in (
        "name", "race", "npc_class", "role", "personality", "history",
        "goals", "secrets", "faction",
    ))


# A gendered word immediately followed by a possessive 's names a
# RELATION to that gender, not the subject -- "the king's sister".
_POSSESSIVE = re.compile(r"[’']s\b")


def _count_gender(blob: str) -> tuple[int, int]:
    # drop possessive phrases so "king's sister" doesn't read as male
    blob = re.sub(r"\b\w+[’']s\b", " ", blob)
    # Count PRESENCE per sentence, not raw occurrences -- a personality
    # blob often narrates the NPC's own single reaction ("she gives him a
    # look") in the same sentence as the PLAYER CHARACTER's line ("when he
    # says he has..."), and a third-person narrator naturally repeats the
    # player's pronoun much more than the NPC's own. Confirmed real, this
    # session: Ulensa Ivusa's own text has exactly one "she" (her) against
    # three "he"/"him" (all the player character, referred to three times
    # in the same sentence) -- raw word-counting called her male. Capping
    # each sentence at one vote per gender keeps a single honest pronoun
    # for the NPC from being outvoted by someone else's repeated pronoun
    # in the same clause.
    f = m = 0
    for sentence in re.split(r"(?<=[.!?])\s+", blob):
        if _FEMALE.search(sentence):
            f += 1
        if _MALE.search(sentence):
            m += 1
    return f, m


def guess_gender(npc: dict | None, extra_text: str = "", pronoun: str | None = None) -> str:
    # A pronoun in the dialogue tag ("he asks" / "she said") is decisive.
    if pronoun in ("he",):
        return "male"
    if pronoun in ("she",):
        return "female"
    name = (npc or {}).get("name", "") or ""
    if _NAME_FEMALE.search(name):
        return "female"
    if _NAME_MALE.search(name):
        return "male"
    f, m = _count_gender(_profile_blob(npc) + " " + extra_text)
    if f and f > m:
        return "female"
    if m and m > f:
        return "male"
    return "unknown"


def guess_tone(npc: dict | None) -> str | None:
    blob = _profile_blob(npc)
    scores = {k: len(rx.findall(blob)) for k, rx in _TONE_CUES.items()}
    best = max(scores, key=scores.get)
    return best if scores[best] else None


class VoiceCast:
    """Per-engine cache of speaker -> voice, so a character's voice is
    stable for the life of the process and voices aren't needlessly
    doubled up within one campaign."""

    def __init__(self, voice_ids_provider):
        self._voice_ids = voice_ids_provider  # callable -> list[str]
        self._by_campaign: dict[int, dict[str, str]] = {}
        self._used: dict[int, set[str]] = {}
        # Serializes the check-then-compute-then-write below across
        # concurrent narration calls (this session's own eager pre-warm
        # racing a client's request for a different turn, or two party
        # members' actions overlapping) -- see app/core/tts_piper.py's
        # PiperTTSEngine._pick_voice, which has the identical shared-cache
        # shape and hit this live: two fragments of the SAME speaker's line
        # came back in two different voices because a second, concurrent
        # miss overwrote the cache between them.
        self._pick_lock = threading.Lock()

    def reset(self) -> None:
        self._by_campaign.clear()
        self._used.clear()

    def pick(self, campaign_id: int, speaker: str, narrator_voice: str,
             npc: dict | None, pronoun: str | None = None) -> str:
        campaign_id = int(campaign_id or 0)
        key = re.sub(r"\s+", " ", (speaker or "").strip().lower())
        cache = self._by_campaign.setdefault(campaign_id, {})
        if key in cache:
            return cache[key]
        with self._pick_lock:
            return self._pick_locked(campaign_id, key, narrator_voice, npc, pronoun)

    def peek(self, campaign_id: int, speaker: str) -> str | None:
        """The voice already assigned to `speaker`, or None if they
        haven't been cast yet -- read-only, never picks or caches a new
        one. Lets a narration MENTION of a character (not just their own
        line) be colored the same as their voice, without inventing a
        cast decision purely from a passing mention."""
        key = re.sub(r"\s+", " ", (speaker or "").strip().lower())
        return self._by_campaign.get(int(campaign_id or 0), {}).get(key)

    def _pick_locked(self, campaign_id: int, key: str, narrator_voice: str,
                      npc: dict | None, pronoun: str | None) -> str:
        cache = self._by_campaign.setdefault(campaign_id, {})
        nlang = narrator_voice[0]
        foreign = nlang not in ("a", "b")     # "a" and "b" are the US and UK English voices
        if key in cache and not (foreign and cache[key][0] != nlang):
            return cache[key]

        all_ids = list(self._voice_ids() or [])
        if not all_ids:
            return narrator_voice
        pool = [v for v in all_ids if v[0] == nlang and v != narrator_voice]
        if not pool:  # narrator's language has only this one voice
            if foreign:
                return narrator_voice   # only a voice that is fluent in the language may read it
            pool = [v for v in all_ids if v[0] in ("a", "b") and v != narrator_voice] or all_ids

        gender = guess_gender(npc, pronoun=pronoun)
        gendered = [v for v in pool if v[1] == {"female": "f", "male": "m"}.get(gender)]
        gpool = gendered or pool

        tone = guess_tone(npc)
        toned = [v for v in gpool if v in _VOICE_TONE.get(tone or "", ())]

        # Prefer the narrowest fit, but escalate to a wider tier before
        # doubling up a voice already used by another character.
        tiers = [sorted(t) for t in (toned, gpool, pool) if t]
        used = self._used.setdefault(campaign_id, set())
        h = int(hashlib.sha1(f"{campaign_id}|{key}".encode()).hexdigest(), 16)

        chosen = None
        for tier in tiers:
            n = len(tier)
            for i in range(n):
                cand = tier[(h + i) % n]
                if cand not in used:
                    chosen = cand
                    break
            if chosen:
                break
        if chosen is None:  # every voice already used -- stable hash pick
            tier = tiers[0]
            chosen = tier[h % len(tier)]

        used.add(chosen)
        cache[key] = chosen
        return chosen
