"""Assemble a paper module's "Adventure Overview" section -- a module's
Background/pitch, up front, before the location-by-location material.

Paper-module project Phase 2 (see UNRESOLVED_ITEMS.md): "mostly
presentation over the data that already exists, not new content" -- this
is deliberately deterministic, not another LLM call. The one genuinely new
piece of content this phase needed (the story hook) already exists by the
time this runs, generated separately by tools/import_adventure.py's
generate_story_hook and stored on campaign["story_hook"]; everything else
here is real extracted data (description, chapters, quests) already
produced by the existing import pipeline, just framed the way a module's
own Background section would be, instead of left as separate raw fields.
"""

from __future__ import annotations

import re
from typing import Any

# Same shape tools/deterministic_extract.py's own detect_chapters() accepts
# as a chapter marker (duplicated rather than imported -- app/ doesn't
# otherwise depend on tools/, the standalone CLI-import tooling, and this
# is a small enough check to keep this module self-contained).
_ROMAN_NUMERAL_RE = re.compile(r"^M{0,4}(CM|CD|D?C{0,3})(XC|XL|L?X{0,3})(IX|IV|V?I{0,3})$")


def _is_bare_roman_numeral(title: str) -> bool:
    """True for a chapter title that's ONLY a roman numeral ("I", "IV",
    "VIII") with nothing else -- a book that uses bare numerals as
    internal scene breaks rather than real, separately titled chapters.
    That data is genuinely load-bearing for gameplay (app/world/chapters.py's
    movement locking uses `campaign["chapters"]` directly), so it's never
    altered here -- only the PRESENTATION in a paper module's Adventure
    Overview changes: confirmed real, listing "1. I  2. II  3. III..." in
    a rendered module told a reading GM nothing at all, so a chapter list
    that's ENTIRELY bare numerals like this is skipped rather than shown
    as if it were meaningful (a list with even one real title alongside
    bare numerals is still shown -- see build_adventure_overview).
    """
    stripped = title.strip().upper()
    return bool(stripped) and bool(_ROMAN_NUMERAL_RE.match(stripped))


def build_adventure_overview(campaign: dict[str, Any]) -> str:
    """Render the Adventure Overview section as markdown.

    Degrades gracefully section by section -- a campaign missing chapters
    (module mode, or a story import that never got chapter-tagged) or
    quests just omits that part rather than erroring, same fail-open
    philosophy as the rest of this codebase's optional-content handling
    (e.g. app/world/chapters.py's gate functions).
    """
    parts: list[str] = ["## Adventure Overview", ""]

    description = (campaign.get("description") or "").strip()
    if description:
        parts.append(description)
        parts.append("")

    hook = (campaign.get("story_hook") or "").strip()
    if hook:
        # Same "*Read aloud:*" + blockquote convention every location's
        # own arrival text uses (see app/core/module_document.py's
        # _render_location) -- confirmed real and needed: a proofread
        # pass flagged this section as an unmarked, confusing voice shift
        # from the third-person `description` paragraph immediately
        # above it into second-person "your faces" with nothing visually
        # signaling that the hook is meant to be spoken TO the players,
        # unlike every other read-aloud passage in the rest of the
        # document.
        parts.append("*Read aloud:*")
        parts.append("\n".join(f"> {line}" for line in hook.splitlines()))
        parts.append("")

    chapters = campaign.get("chapters") or []
    if chapters and not all(_is_bare_roman_numeral(t) for t in chapters):
        parts.append(f"**The story unfolds across {len(chapters)} chapters:**")
        parts.append("")
        for i, title in enumerate(chapters, start=1):
            parts.append(f"{i}. {title}")
        parts.append("")

    quest_names = [q.get("name") for q in (campaign.get("quests") or []) if q.get("name")]
    if quest_names:
        parts.append("**Objectives:**")
        parts.append("")
        for name in quest_names:
            parts.append(f"- {name}")
        parts.append("")

    return "\n".join(parts).rstrip() + "\n"
