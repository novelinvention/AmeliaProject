"""Runtime translation at the narrator turn boundary (Option A: translate
at the boundary, keep the engine English internally).

The entire game engine -- every movement/pickup/speech/search/steal/drop
intent regex, every NPC-name/addressing match, every hallucination guard
built into app/agents/narrator.py -- only works in English. Rewriting all
of that to be language-agnostic would mean redoing that entire body of
work per language. Instead, translation happens ONLY at the two edges of
a turn: the player's typed action gets translated to English before
anything else touches it, and the fully-validated English narration gets
translated to the campaign's output language as the very last step,
after every guard has already run against it. Everything in between is
completely unmodified.

See app/world/language_settings.py for where a campaign's input/output
language choice comes from.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from app.llm.client import Message
from app.llm.prompt_loader import load_prompt

logger = logging.getLogger(__name__)

_TRANSLATE_TO_ENGLISH_SYSTEM = load_prompt("translate_to_english.txt")
_TRANSLATE_FROM_ENGLISH_SYSTEM = load_prompt("translate_from_english.txt")
_TRANSLATE_BATCH_FROM_ENGLISH_SYSTEM = load_prompt("translate_batch_from_english.txt")

# The model is asked to emit this literal sentinel, alone on its first
# line, when it cannot produce a sensible English translation -- the same
# "ask the model to prefix a parseable verdict" approach already proven
# by app/agents/prose_decision.py's DECISION/REASON control-line protocol,
# rather than inferring translation failure heuristically.
_UNTRANSLATABLE_RE = re.compile(r"^\s*UNTRANSLATABLE\b", re.IGNORECASE)


@dataclass
class TranslationResult:
    english_text: str
    understood: bool
    original_text: str


async def translate_to_english(
    text: str, source_lang: str, llm, proper_nouns: list[str] | None = None,
) -> TranslationResult:
    """Translate a player's typed action from source_lang to English.

    `understood` is False (english_text=="") when the model can't produce
    a sensible translation -- empty input, gibberish, or a genuinely
    untranslatable string -- or the call itself fails for any reason.
    Callers should treat that as "show the not-understood fallback and
    stop", never as "fall through to English game logic with empty text".

    `proper_nouns`, when given, is a hint list of real character/place
    names in the campaign the translation must leave untouched -- without
    this, a name like "Ivardra" could come back respelled or
    transliterated by the translation step, silently breaking the
    engine's own name-matching/addressing logic downstream (which matches
    literal English-spelled aliases against the translated text).
    """
    text = (text or "").strip()
    if not text:
        return TranslationResult(english_text="", understood=False, original_text=text)

    system = _TRANSLATE_TO_ENGLISH_SYSTEM.format(source_lang=source_lang)
    if proper_nouns:
        system += (
            "\n\nThese are real character/place names in this story -- if any "
            "appear in the text, keep them EXACTLY as spelled here; do not "
            "translate, transliterate, or alter them: "
            + ", ".join(sorted(set(n for n in proper_nouns if n)))
        )
    messages: list[Message] = [
        {"role": "system", "content": system},
        {"role": "user", "content": text},
    ]
    try:
        raw = ""
        async for chunk in llm.stream_chat(messages):
            raw += chunk
    except Exception as exc:
        logger.warning("translate_to_english error: %s", exc)
        return TranslationResult(english_text="", understood=False, original_text=text)

    raw = raw.strip()
    if not raw or _UNTRANSLATABLE_RE.match(raw):
        return TranslationResult(english_text="", understood=False, original_text=text)
    return TranslationResult(english_text=raw, understood=True, original_text=text)


async def translate_from_english(text: str, target_lang: str, llm) -> str:
    """Translate validated English narration to target_lang for display.

    Called only after every existing hallucination guard has already run
    against `text` in English -- this function never sees anything that
    hasn't already been checked, so none of those guards need to change.
    Falls back to returning the original English text on any translation
    failure rather than showing the player nothing.
    """
    text = (text or "").strip()
    if not text:
        return text
    system = _TRANSLATE_FROM_ENGLISH_SYSTEM.format(target_lang=target_lang)
    messages: list[Message] = [
        {"role": "system", "content": system},
        {"role": "user", "content": text},
    ]
    try:
        translated = ""
        async for chunk in llm.stream_chat(messages):
            translated += chunk
    except Exception as exc:
        logger.warning("translate_from_english error: %s", exc)
        return text
    translated = translated.strip()
    return translated or text


# ── Small, fixed deterministic system strings ──────────────────────────
# A handful of canned English messages (the movement/item lockdown
# notices, the "not understood" fallback) are shown to the player outside
# any narration LLM call. Translating one of these is a much simpler,
# lower-risk task than translating freeform narration or player input --
# a short, well-formed English sentence going to target_lang, with no
# possibly-garbled source text involved -- but since they're a small,
# FIXED, known set, each one is translated at most once per (text,
# target_lang) pair per process lifetime and cached, rather than paying
# for a live call every single time the same notice fires.
_notice_cache: dict[tuple[str, str], str] = {}


async def translate_notice(text: str, target_lang: str, llm) -> str:
    """Translate a small, fixed system string (not narration) to
    target_lang, cached per (text, target_lang) for this process's
    lifetime. A no-op for an English-output campaign."""
    if target_lang.strip().lower() == "en":
        return text
    key = (text, target_lang)
    cached = _notice_cache.get(key)
    if cached is not None:
        return cached
    translated = await translate_from_english(text, target_lang, llm)
    _notice_cache[key] = translated
    return translated


#: Shown when translate_to_english can't make sense of the player's input
#: -- the equivalent phrase gets shown in the campaign's output language
#: instead, via translate_notice/get_not_understood_text below.
NOT_UNDERSTOOD_ENGLISH = "I do not understand what you just said."


async def get_not_understood_text(target_lang: str, llm) -> str:
    """The canned response for when translate_to_english can't make sense
    of the player's input, in the campaign's output language."""
    return await translate_notice(NOT_UNDERSTOOD_ENGLISH, target_lang, llm)


# ── Batch translation for list-shaped panels (Quests, Memory) ──────────
# Confirmed real: with each field translated via its own live LLM call,
# loading the Quests/Memory panels on a fresh non-English campaign took
# minutes -- one call per quest name, per description, per stage, per
# memory entry, all sequential. This collects everything into ONE prompt
# per panel-load instead.
_NUMBERED_LINE_RE = re.compile(r"^\s*(\d+)\.\s?(.*)$")


def _parse_numbered_batch(raw: str, expected_count: int) -> list[str] | None:
    """Parse a "1. foo\\n2. bar" response back into an ordered list, or
    None if it doesn't cleanly account for exactly expected_count lines --
    callers must treat None as "the batch call didn't come back in a
    trustworthy shape" and fall back to per-string translation rather than
    risk silently misassigning one item's translation to another."""
    found: dict[int, str] = {}
    for line in raw.splitlines():
        if not line.strip():
            continue
        m = _NUMBERED_LINE_RE.match(line)
        if not m:
            return None
        found[int(m.group(1))] = m.group(2).strip()
    if len(found) != expected_count:
        return None
    try:
        return [found[i] for i in range(1, expected_count + 1)]
    except KeyError:
        return None


async def translate_batch_from_english(texts: list[str], target_lang: str, llm) -> list[str]:
    """Translate a list of independent English strings to target_lang in
    as few LLM calls as possible -- one, when everything works.

    Uses the same per-(text, target_lang) cache as translate_notice, so
    only strings not already cached are sent at all, and every batch
    result is cached individually afterward (a later single translate_notice
    call for the same string is then a cache hit too). Falls back to
    per-string translation (still cached) for whichever strings the
    batched call's response couldn't be parsed back into cleanly --
    correctness beats the latency win here, so a malformed/uncooperative
    batch reply never gets silently misassigned across items.

    Order and length of the returned list always match `texts` exactly;
    an empty/blank entry passes through unchanged with no LLM call, same
    as translate_notice.
    """
    if target_lang.strip().lower() == "en":
        return list(texts)

    results: list[str | None] = [None] * len(texts)
    misses: list[tuple[int, str]] = []
    for i, text in enumerate(texts):
        text = text or ""
        if not text.strip():
            results[i] = text
            continue
        cached = _notice_cache.get((text, target_lang))
        if cached is not None:
            results[i] = cached
        else:
            misses.append((i, text))

    if misses:
        system = _TRANSLATE_BATCH_FROM_ENGLISH_SYSTEM.format(target_lang=target_lang)
        numbered = "\n".join(f"{n}. {text}" for n, (_, text) in enumerate(misses, start=1))
        messages: list[Message] = [
            {"role": "system", "content": system},
            {"role": "user", "content": numbered},
        ]
        raw = ""
        try:
            async for chunk in llm.stream_chat(messages):
                raw += chunk
        except Exception as exc:
            logger.warning("translate_batch_from_english error: %s", exc)
        parsed = _parse_numbered_batch(raw, len(misses))

        if parsed is not None:
            for (orig_i, text), translated in zip(misses, parsed):
                _notice_cache[(text, target_lang)] = translated
                results[orig_i] = translated
        else:
            logger.warning(
                "translate_batch_from_english: could not parse a %d-line "
                "batch reply, falling back to per-string translation",
                len(misses),
            )
            for orig_i, text in misses:
                translated = await translate_from_english(text, target_lang, llm)
                _notice_cache[(text, target_lang)] = translated
                results[orig_i] = translated

    return results  # type: ignore[return-value]  -- every slot is filled by now
