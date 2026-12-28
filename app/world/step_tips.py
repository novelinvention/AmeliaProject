"""A story step's own Hint tip: `nudge` / `hint_more` on a quest stage in campaign.yaml.

A room's `nudge` is one fixed line, but a room is often used by several steps, so the line goes stale once its step is
done. A stage that has these keys replaces the room's ("" = no tip). Read from campaign.yaml at play time, so a game
already in progress gets them; fails open to the room's own tip."""

from __future__ import annotations

from pathlib import Path

import yaml


def step_tips(template_name: str | None, description: str, campaigns_path: str = "campaigns") -> dict:
    """{"nudge": str, "hint_more": str} holding only the keys the stage with this description sets. Never raises."""
    if not template_name or not description:
        return {}
    try:
        data = yaml.safe_load((Path(campaigns_path) / template_name / "campaign.yaml").read_text()) or {}
        for quest in data.get("quests") or []:
            for stage in quest.get("stages") or []:
                if isinstance(stage, dict) and str(stage.get("description") or "").strip() == description.strip():
                    return {k: str(stage[k] or "").strip() for k in ("nudge", "hint_more") if k in stage}
    except (OSError, yaml.YAMLError, AttributeError, TypeError):
        pass
    return {}
