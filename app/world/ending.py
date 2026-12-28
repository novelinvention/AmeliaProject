"""The wrap-up shown when a story is finished: `ending:` in campaign.yaml.

    ending:
      title: How the story ends        # optional
      text: |                          # the finale, told by the narrator; a blank line starts a paragraph
        ...
      note: ...                        # optional line under the title; `note: ""` shows none
      variants:                        # optional: other finales, when the story can end more than one way
        - encounter: <encounter id>    # how this scene was settled; the first variant that matches wins
          result: failure              # success / failure (the non-fight way), spared (won a fight, opponent lived)
          text: |
            ...

Read from campaign.yaml at play time, so a game already in progress gets it. Never raises."""
from __future__ import annotations

from pathlib import Path

import yaml

DEFAULT_TITLE = "How the story ends"
DEFAULT_NOTE = "Your choices may have taken you somewhere else. This is how the story ends as it was written."


def load_ending(template_name: str | None, campaigns_path: str = "campaigns",
                settled: list[dict] | None = None, spared: set[str] | None = None) -> dict:
    """{"title": str, "note": str, "paragraphs": [str, ...]}; no paragraphs when the campaign has no ending written.
    `settled` is app.world.settled_fights' record, `spared` the ids of fights won with the opponent left alive."""
    out = {"title": DEFAULT_TITLE, "note": DEFAULT_NOTE, "paragraphs": []}
    if not template_name:
        return out
    try:
        data = yaml.safe_load((Path(campaigns_path) / template_name / "campaign.yaml").read_text(encoding="utf-8")) or {}
        ending = data.get("ending") or {}
        text = ending.get("text")
        for variant in ending.get("variants") or []:
            if _matches(data, variant, settled or [], spared or set()):
                ending = {**ending, **variant}
                text = variant.get("text")
                break
        out["title"] = str(ending.get("title") or DEFAULT_TITLE).strip()[:80]
        out["note"] = str(ending.get("note", DEFAULT_NOTE) or "").strip()
        out["paragraphs"] = [" ".join(p.split()) for p in str(text or "").split("\n\n") if p.strip()]
    except (OSError, yaml.YAMLError, AttributeError, TypeError):
        pass
    return out


def _matches(data: dict, variant: dict, settled: list[dict], spared: set[str]) -> bool:
    enc_id, result = variant.get("encounter"), str(variant.get("result") or "")
    if result == "spared":
        return enc_id in spared
    said = next((r.get("outcome") for r in settled if r.get("id") == enc_id), None)
    if not said:
        return False
    for loc in data.get("locations") or []:
        for enc in (loc.get("encounters") or (loc.get("state") or {}).get("encounters") or []):
            if enc.get("id") == enc_id:
                return said == ((enc.get("alt_approach") or {}).get(result) or None)
    return False
