"""The page's colours and typeface for the campaign being played.

campaign.yaml may name a look with an optional top-level `theme`:

    theme: gothic                      # one of PRESETS

    theme:                             # or a preset with changes
      base: nautical                   # optional; the genre's own look otherwise
      colors: {accent: "#d0a050"}      # keys of COLOR_KEYS, "#rrggbb" only
      font: book                       # one of FONTS

With no `theme`, the genre decides (fantasy keeps the standard look). Every look is a dark one, because the
stylesheet assumes light text on dark. Read at play time and fails open: anything unreadable gives the genre's look.
"""

from __future__ import annotations

import os
import re
import time
from pathlib import Path

import yaml

from app.world import campaign_music

FONTS = {
    "standard": "'Segoe UI', system-ui, sans-serif",
    "book": "'Iowan Old Style', 'Palatino Linotype', Palatino, 'Book Antiqua', Georgia, serif",
    "display": "'Noto Serif Display', Georgia, serif",
    "terminal": "ui-monospace, 'Segoe UI Mono', SFMono-Regular, Consolas, monospace",
    "gothic": "'UnifrakturMaguntia', 'Old English Text MT', 'Iowan Old Style', Georgia, serif",
    "future": "'Orbitron', 'Segoe UI', system-ui, sans-serif",
    "period": "'IM Fell English', 'Iowan Old Style', Palatino, Georgia, serif",
    "storybook": "'Courgette', 'Iowan Old Style', Palatino, Georgia, serif",
    "baskerville": "'Libre Baskerville', Baskerville, 'Baskerville Old Face', Georgia, serif",
}

#: A look's typeface for headings, where it differs from the story text: blackletter is hard to read at length.
HEADING_FONTS = {"gothic": "gothic", "scifi": "future", "nautical": "period", "emerald": "storybook"}

COLOR_KEYS = ("bg-dark", "bg-panel", "bg-card", "bg-input", "border", "accent", "accent-dim",
              "text-primary", "text-muted", "text-dim")
# the stylesheet also needs these as "r, g, b" for see-through layers
_RGB_KEYS = {"accent": "accent-rgb", "bg-panel": "panel-rgb", "bg-card": "card-rgb"}


def _preset(font: str, *colors: str) -> dict:
    return {"font": font, "colors": dict(zip(COLOR_KEYS, colors)) if colors else {}}


#                   font        bg-dark    bg-panel   bg-card    bg-input   border     accent     accent-dim text       muted      dim
PRESETS = {
    "standard":  _preset("standard"),       # the stylesheet's own colours
    "gothic":    _preset("book",     "#0b0708", "#150d0f", "#1e1315", "#100a0b", "#3d2228", "#d0605c", "#7c3231", "#e6d9d2", "#94797b", "#5c4548"),
    "nautical":  _preset("period",   "#0a1018", "#101a26", "#172435", "#0c141f", "#2a3d52", "#cfa55a", "#7d6231", "#e6ddc8", "#7f8fa0", "#4b5a6b"),
    "emerald":   _preset("book",     "#07120d", "#0d1d15", "#14291e", "#0a170f", "#24503a", "#e3c34f", "#85702a", "#e2efe2", "#7d9c89", "#48644f"),
    "riverbank": _preset("book",     "#10140d", "#1a2015", "#242c1d", "#141a10", "#3c482e", "#c7b463", "#756a37", "#ebe7d2", "#929a7c", "#5a624a"),
    "cavern":    _preset("book",     "#100c14", "#1a1420", "#241c2c", "#140f19", "#40324c", "#d38f52", "#7c522d", "#e7dee8", "#90819b", "#5a4d64"),
    "scifi":     _preset("standard", "#070b12", "#0d1420", "#131d2d", "#0a101a", "#22344d", "#56c4d8", "#2c707d", "#dbe8f2", "#718399", "#43536a"),
    "modern":    _preset("standard", "#101113", "#18191c", "#212327", "#141518", "#33363d", "#d9a441", "#80602a", "#e6e6e3", "#83868d", "#505359"),
}

GENRE_PRESETS = {"fantasy": "standard", "historical": "standard", "childrens": "riverbank", "horror": "gothic", "sci-fi": "scifi", "modern": "modern"}

_HEX = re.compile(r"#[0-9a-fA-F]{6}")
_cache: dict[str, tuple[float, object]] = {}


def _declared(template_name: str, campaigns_path: str):
    path = Path(campaigns_path) / template_name / "campaign.yaml"
    try:
        mtime = path.stat().st_mtime
        hit = _cache.get(str(path))
        if hit and hit[0] == mtime:
            return hit[1]
        value = (yaml.safe_load(path.read_text()) or {}).get("theme")
    except (OSError, yaml.YAMLError, AttributeError):
        return None
    _cache[str(path)] = (mtime, value)
    return value


def campaign_theme(template_name: str | None, genre: str | None, campaigns_path: str = "campaigns") -> dict:
    """{"name": preset, "vars": {css variable without "--": value}}. Empty vars = the standard look."""
    spec = _declared(template_name, campaigns_path) if template_name else None
    return build_theme(spec, genre)


def build_theme(spec, genre: str | None) -> dict:
    """The {"name", "vars"} for a `theme:` value (a preset name, a mapping, or None for the genre's look)."""
    spec = {"base": spec} if isinstance(spec, str) else spec if isinstance(spec, dict) else {}
    name = str(spec.get("base") or "")
    if name not in PRESETS:
        name = GENRE_PRESETS.get(str(genre or "").lower(), "standard")
    preset = PRESETS[name]

    colors = dict(preset["colors"])
    own = spec.get("colors")
    if isinstance(own, dict):
        colors.update({k: v for k, v in own.items()
                       if k in COLOR_KEYS and isinstance(v, str) and _HEX.fullmatch(v)})
    font = spec.get("font") if spec.get("font") in FONTS else preset["font"]

    out = dict(colors)
    for key, rgb in _RGB_KEYS.items():
        if key in colors:
            out[rgb] = ", ".join(str(int(colors[key][i:i + 2], 16)) for i in (1, 3, 5))
    if "bg-card" in colors:
        out["bg-medium"] = colors["bg-card"]
    if font != "standard":
        out["font-story"] = FONTS[font]
    # `heading_font` sets the headings alone; `font` sets story text and, without it, the headings too
    head = next((spec[k] for k in ("heading_font", "font") if spec.get(k) in FONTS), HEADING_FONTS.get(name))
    if head and head != "standard":
        out["font-head"] = FONTS[head]
    return {"name": name, "vars": out}


class ThemeEditError(Exception):
    pass


def declared_theme(template_name: str, campaigns_path: str = "campaigns") -> dict:
    """The campaign's own `theme:` as a mapping ({} when the genre decides)."""
    spec = _declared(template_name, campaigns_path)
    return {"base": spec} if isinstance(spec, str) else spec if isinstance(spec, dict) else {}


def picker_spec(old: dict, base: str, accent: str, font: str) -> dict | None:
    """The `theme:` value for the picker's three choices ("" = leave to the look or genre); None removes the key.
    Colours written by hand in the file are kept while the look they belong to stays chosen."""
    if (base and base not in PRESETS) or (font and font not in FONTS) or (accent and not _HEX.fullmatch(accent)):
        raise ThemeEditError("That isn't one of the choices.")
    colors = {}
    if str(old.get("base") or "") == base and isinstance(old.get("colors"), dict):
        colors = {k: v for k, v in old["colors"].items() if k not in ("accent", "accent-dim")}
    if accent:
        colors["accent"] = accent.lower()
        colors["accent-dim"] = "#" + "".join(f"{int(accent[i:i + 2], 16) * 3 // 5:02x}" for i in (1, 3, 5))
    # hand-set headings stay only while the look and the typeface they were written beside are kept
    kept = old.get("heading_font") if (str(old.get("base") or ""), old.get("font") or "") == (base, font) else ""
    spec = {k: v for k, v in (("base", base), ("colors", colors), ("font", font), ("heading_font", kept)) if v}
    return None if not spec else base if list(spec) == ["base"] else spec


async def set_campaign_theme(template_name: str, base: str, accent: str, font: str,
                             campaigns_path: str = "campaigns",
                             backup_dir: str = "logs/theme_edit_backups") -> dict:
    """Write the choice as the top-level `theme:` of campaigns/<name>/campaign.yaml, leaving every other line alone."""
    path = Path(campaigns_path) / template_name / "campaign.yaml"
    async with campaign_music._edit_lock:           # the music editor writes the same file
        try:
            old_text = path.read_text()
            data = yaml.safe_load(old_text) or {}
        except (OSError, yaml.YAMLError) as e:
            raise ThemeEditError(f"Can't read campaign.yaml: {e}")
        old = data.get("theme")
        old = {"base": old} if isinstance(old, str) else old if isinstance(old, dict) else {}
        spec = picker_spec(old, base, accent, font)

        lines = old_text.rstrip("\n").split("\n")
        block = [] if spec is None else yaml.safe_dump({"theme": spec}, sort_keys=False).rstrip("\n").split("\n")
        found = campaign_music._section(lines, "theme")
        lo, hi = found if found else (len(lines), len(lines))
        new_text = "\n".join(lines[:lo] + block + lines[hi:]) + "\n"

        expected = {k: v for k, v in data.items() if k != "theme"}
        if spec is not None:
            expected["theme"] = spec
        try:
            planned = yaml.safe_load(new_text) == expected
        except yaml.YAMLError:
            planned = False
        if not planned:
            raise ThemeEditError("This campaign's theme is written in a style that must be edited by hand.")
        if new_text != old_text:
            bdir = Path(backup_dir) / template_name
            bdir.mkdir(parents=True, exist_ok=True)
            (bdir / f"{time.strftime('%Y%m%d-%H%M%S')}-campaign.yaml").write_text(old_text)
            for stale in sorted(bdir.glob("*-campaign.yaml"))[:-30]:
                stale.unlink(missing_ok=True)
            tmp = path.with_suffix(".yaml.tmp")
            tmp.write_text(new_text)
            os.replace(tmp, path)
            _cache.pop(str(path), None)
    return {"ok": True}
