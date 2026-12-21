"""Persistent, campaign-wide narration rules set via Arch (app/api/arch.py's
`set_campaign_rule`/`remove_campaign_rule` tools) -- e.g. "every NPC ends
what they say with 'Oink!'". Unlike an ordinary Arch edit (one NPC's
`personality` field, a one-time soft flavor hint fed into that NPC's own
dialogue context), a campaign rule is re-injected into the narrator's
system prompt on EVERY future turn (see app/llm/prompts.py's
`narrator_system` and its call site in app/agents/narrator.py) until
explicitly removed -- the actual mechanism that makes "always"/"from now
on"/"every NPC" requests genuinely stick, rather than just nudging one
entity's flavor text once.

Persisted in campaigns.settings["campaign_rules"] (JSON), the exact
read-modify-write pattern already used for genre
(app/campaign_loader/loader.py's _resolve_campaign_genre) and chapters
(app/world/chapters.py) -- no new DB column, no CampaignRepository change.

Caps are deliberately small and NOT campaign-configurable: every rule
here gets appended to the narrator's system prompt on every single turn,
and that prompt already runs close to this app's pinned 8192-token
context window (app/config.py's OllamaConfig.num_ctx comment documents a
measured ~6.2k-token steady-state narration prompt, with going over the
window causing Ollama to silently truncate the FRONT of the prompt --
exactly where the system prompt lives). _MAX_RULES/_MAX_RULE_LENGTH are
sized to leave real headroom, not to be generous.
"""

from __future__ import annotations
import json
import logging

logger = logging.getLogger(__name__)

_MAX_RULES = 10
_MAX_RULE_LENGTH = 150


async def get_campaign_rules(db, campaign_id: int) -> list[str]:
    """Active campaign rules in the order they were added, or [] for any
    campaign that has none set (every campaign before this feature
    existed, and any campaign nobody has used Arch's rule tools on)."""
    async with db.execute(
        "SELECT settings FROM campaigns WHERE id = ?", (campaign_id,)
    ) as cur:
        row = await cur.fetchone()
    if not row:
        return []
    try:
        settings = json.loads(row["settings"] or "{}")
    except json.JSONDecodeError:
        return []
    rules = settings.get("campaign_rules")
    return rules if isinstance(rules, list) else []


async def add_campaign_rule(db, campaign_id: int, rule: str) -> list[str]:
    """Append a new rule and persist it, returning the updated list.

    A case-insensitive exact duplicate is a silent no-op (the list comes
    back unchanged, this still succeeds) rather than an error -- asking
    Arch to set a rule that's already active isn't a mistake worth
    surfacing as one. Raises ValueError if the campaign is already at
    _MAX_RULES -- deliberately an error, not a silent drop of the oldest
    rule: expiring an active rule with no visible signal is exactly the
    kind of hidden guess Arch's design elsewhere refuses to make (see
    app/api/arch.py's _resolve_ref, which never silently guesses among
    ambiguous matches either). Caught for free by _apply_one's existing
    outer try/except, surfaced to the player as a plain error string.
    """
    rule = rule.strip()
    if not rule:
        raise ValueError("No rule text given.")
    if len(rule) > _MAX_RULE_LENGTH:
        rule = rule[:_MAX_RULE_LENGTH].rstrip()

    rules = await get_campaign_rules(db, campaign_id)
    if any(r.lower() == rule.lower() for r in rules):
        return rules
    if len(rules) >= _MAX_RULES:
        raise ValueError(
            f"This campaign already has {_MAX_RULES} active rules (the max) -- "
            "remove one first."
        )

    rules = rules + [rule]
    await _write_rules(db, campaign_id, rules)
    return rules


async def remove_campaign_rule(db, campaign_id: int, rule: str) -> bool:
    """Remove one rule by exact text (case-sensitive -- callers resolve
    which exact existing rule text to pass here via app/api/arch.py's
    ordinary _resolve_ref fuzzy/substring matching, same as every other
    entity type). Returns whether anything was actually removed."""
    rules = await get_campaign_rules(db, campaign_id)
    if rule not in rules:
        return False
    rules = [r for r in rules if r != rule]
    await _write_rules(db, campaign_id, rules)
    return True


async def _write_rules(db, campaign_id: int, rules: list[str]) -> None:
    async with db.execute(
        "SELECT settings FROM campaigns WHERE id = ?", (campaign_id,)
    ) as cur:
        row = await cur.fetchone()
    try:
        settings = json.loads(row["settings"] or "{}") if row else {}
    except json.JSONDecodeError:
        settings = {}
    settings["campaign_rules"] = rules
    await db.execute(
        "UPDATE campaigns SET settings = ? WHERE id = ?",
        (json.dumps(settings), campaign_id),
    )
    await db.commit()
