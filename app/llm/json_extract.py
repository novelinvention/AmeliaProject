"""Defensive JSON extraction from an LLM's free-text response.

Every LLM call in this app is prompt-in/text-out (see OllamaClient in
app/llm/client.py -- no `tools`/`format` parameter exists anywhere, and
this app never uses Ollama's native function-calling). The existing
in-process pattern for "ask for structured JSON anyway"
(app/agents/genre_classifier.py's _extract_json) is a single brace-slice
+ json.loads with no repair attempt, which is fine for that call's tiny
{"genre": "..."} shape but not defensive enough for Arch's much larger,
multi-action JSON contract against the small local gameplay model
(gemma4:e2b, documented elsewhere as less reliable than the remote
import-only model).

This ports the *algorithm* tools/import_adventure.py's parse_json_from_llm
already uses for exactly this reason -- strip fences, try direct parse,
regex-extract the first JSON block, repair trailing commas, then give up
-- but that function itself is CLI-only (it calls a script-only print_warn
helper and lives in a standalone tool hitting Ollama's /api/generate
directly), so it isn't reusable in-process. This is the same algorithm,
minus the CLI-only bits, for use from live app server code.
"""

from __future__ import annotations
import json
import logging
import re
from typing import Any

logger = logging.getLogger(__name__)

_FENCE_RE = re.compile(r"```(?:json)?\s*")
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")


def extract_json(raw: str, fallback: Any = None, label: str = "") -> Any:
    """Parse JSON out of an LLM response that may carry markdown fences,
    preamble/trailing prose, or minor formatting slips. Never raises --
    returns `fallback` (default None) on any failure, logged as a
    warning so a silent empty result stays visible in the logs rather
    than looking like a normal empty answer."""
    tag = f" ({label})" if label else ""
    if not raw or not raw.strip():
        logger.warning("LLM returned an empty response%s.", tag)
        return fallback

    cleaned = _FENCE_RE.sub("", raw).strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    for pattern in (r"\{[\s\S]*\}", r"\[[\s\S]*\]"):
        m = re.search(pattern, cleaned)
        if m:
            try:
                return json.loads(m.group())
            except json.JSONDecodeError:
                pass

    repaired = _TRAILING_COMMA_RE.sub(r"\1", cleaned)
    try:
        return json.loads(repaired)
    except json.JSONDecodeError:
        pass

    logger.warning(
        "Could not parse JSON from LLM response%s. Preview: %r", tag, raw[:200]
    )
    return fallback
