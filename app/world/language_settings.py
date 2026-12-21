"""Per-campaign input/output language configuration.

A campaign's language settings are chosen once at creation time (see
app/campaign_loader/loader.py's campaign_settings construction and
app/api/campaigns.py's two creation endpoints) and never changed
afterward -- there is deliberately no update endpoint for this key. That
absence, not a "locked" flag some future code path could bypass, is what
makes the setting immutable for the campaign's lifetime.

Stored under campaigns.settings["language"] (app/db/schema.py's existing
JSON blob, the same one chapters/template_name/protagonist_starting_
equipment already use -- see app/world/chapters.py::get_campaign_chapters
for the identical read pattern this mirrors):

    "language": {"input": "en", "output": "en", "debug_translation": false}
"""

from __future__ import annotations

import json
from dataclasses import dataclass


@dataclass(frozen=True)
class LanguageSettings:
    input: str = "en"
    output: str = "en"
    debug_translation: bool = False

    @property
    def translate_input(self) -> bool:
        return self.input.strip().lower() != "en"

    @property
    def translate_output(self) -> bool:
        return self.output.strip().lower() != "en"


async def get_campaign_language(db, campaign_id: int) -> LanguageSettings:
    """Read a campaign's language settings, defaulting to English input,
    English output, debug off for any campaign with no `language` key at
    all -- every campaign that existed before this feature, and any new
    one created without explicitly choosing a non-English pair. This
    default is the backward-compatibility guarantee: an all-English
    campaign behaves with zero added translation calls and zero behavior
    change."""
    async with db.execute(
        "SELECT settings FROM campaigns WHERE id = ?", (campaign_id,)
    ) as cur:
        row = await cur.fetchone()
    if not row:
        return LanguageSettings()
    try:
        settings = json.loads(row["settings"] or "{}")
    except (TypeError, ValueError):
        settings = {}
    lang = settings.get("language")
    if not isinstance(lang, dict):
        return LanguageSettings()
    return LanguageSettings(
        input=str(lang.get("input") or "en"),
        output=str(lang.get("output") or "en"),
        debug_translation=bool(lang.get("debug_translation", False)),
    )
