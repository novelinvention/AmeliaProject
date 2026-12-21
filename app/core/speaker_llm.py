"""Ask the narration model who speaks each quoted line.

Prose attribution is fragile ("…," he replies -- with the name two
sentences up). The model that just wrote the passage already knows who is
talking; one small structured call turns that into an authoritative
speaker map for multi-voice narration (see dialogue_split.split_dialogue's
`forced` argument).

Fails open: any error, timeout, or unparseable reply -> {} -> the
heuristics in dialogue_split take over.
"""
from __future__ import annotations

import json
import logging
import re

logger = logging.getLogger(__name__)

_QUOTE_RE = re.compile(r"“[^“”]{1,600}?”|\"[^\"\n]{1,600}?\"")

_PROMPT = """You label who speaks each quoted line in a passage of prose.

CAST — use these exact names:
{cast}

PASSAGE:
{passage}

For every quoted line in the passage, in order, output one object:
{{"quote": "<the quoted words WITHOUT the quotation marks>", "speaker": "<an exact cast name, or the word narrator if it is the narrator's voice, an unnamed/background voice, or the player character>"}}

Output ONLY a JSON array. No prose, no code fence."""


def _extract_json_array(raw: str):
    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw.strip("`")
        raw = raw[raw.find("["):]
    a, b = raw.find("["), raw.rfind("]")
    if a == -1 or b == -1 or b < a:
        return None
    try:
        return json.loads(raw[a:b + 1])
    except Exception:
        return None


async def llm_attribute_speakers(llm, text: str, npc_names: list[str],
                                 model: str | None = None) -> dict[str, str]:
    """Return {quoted_line_text: speaker_name_or_"narrator"}. {} on any
    failure or when there is nothing quoted."""
    if llm is None or not text or not _QUOTE_RE.search(text):
        return {}
    cast = "\n".join(f"- {n}" for n in npc_names) or "- (none)"
    prompt = _PROMPT.format(cast=cast, passage=text.strip())
    try:
        raw = await llm.chat(
            [{"role": "user", "content": prompt}],
            model=model, temperature=0.0, timeout=30,
        )
    except Exception as exc:  # pragma: no cover - network/model dependent
        logger.debug("speaker attribution call failed: %s", exc)
        return {}
    data = _extract_json_array(raw or "")
    if not isinstance(data, list):
        return {}
    out: dict[str, str] = {}
    for item in data:
        if not isinstance(item, dict):
            continue
        q = str(item.get("quote", "")).strip().strip("“”\"'")
        sp = str(item.get("speaker", "")).strip()
        if q and sp:
            out[q] = sp
    return out
