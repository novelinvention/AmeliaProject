#!/usr/bin/env python3
"""Draw a campaign's title and author onto its book cover and save the result as art/cover_titled.png.

    python tools/bake_cover.py campaigns/<name>            # needs art/cover.png (draw it in the editor's art gallery)

The art models cannot spell, so cover.png has no lettering. The game puts the same title on top with HTML (see the
About window); this makes a finished copy for sharing. Title and byline come from campaign.yaml: `cover_title`
(else `name` without a trailing "(...)") and `cover_author` (else `author`, if it is short). cover.png is never
changed. Font: Noto Serif Display (SIL OFL), bundled in static/fonts/.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import yaml
from PIL import Image, ImageDraw, ImageFilter, ImageFont

REPO = Path(__file__).resolve().parent.parent
FONTS = REPO / "static" / "fonts"


def cover_text(campaign: dict) -> tuple[str, str]:
    """(title, byline) as printed on the cover."""
    title = str(campaign.get("cover_title") or re.sub(r"\s*\([^)]*\)\s*$", "", str(campaign.get("name") or ""))).strip()
    by = str(campaign.get("cover_author") or "").strip()
    if not by:
        author = str(campaign.get("author") or "").strip()
        by = author if 0 < len(author) <= 40 else ""
    return title, by


def title_lines(title: str) -> list[tuple[str, str]]:
    """Split a title into cover lines: a leading 'The/A/An' goes small above the rest; the remainder is split on words."""
    words = title.upper().split()
    lines: list[tuple[str, str]] = []
    if len(words) > 2 and words[0] in {"THE", "A", "AN"}:
        lines.append(("small", words.pop(0)))
    lines += [("big", w) for w in words] if len(words) <= 3 else [("big", " ".join(words))]
    return lines


def _tracked_width(text: str, font: ImageFont.FreeTypeFont, track: float) -> float:
    return sum(font.getlength(c) for c in text) + track * (len(text) - 1)


def _draw_tracked(draw: ImageDraw.ImageDraw, cx: float, y: float, text: str, font, track: float, fill) -> None:
    x = cx - _tracked_width(text, font, track) / 2
    for c in text:
        draw.text((x, y), c, font=font, fill=fill)
        x += font.getlength(c) + track


def bake(campaign_dir: Path) -> Path:
    campaign = yaml.safe_load((campaign_dir / "campaign.yaml").read_text("utf-8")) or {}
    src = campaign_dir / "art" / "cover.png"
    if not src.is_file():
        sys.exit(f"No cover picture at {src}. Draw it first (editor art gallery).")
    title, by = cover_text(campaign)
    art = Image.open(src).convert("RGB")
    art = art.resize((round(art.width * 1.5), round(art.height * 1.5)), Image.LANCZOS)   # crisper lettering
    W, H = art.size

    # Dark fades behind the lettering, so it reads on any picture.
    fade = Image.new("L", (W, H), 0)
    fd = ImageDraw.Draw(fade)
    for y in range(H):
        top = max(0.0, 1 - y / (H * 0.42)) ** 1.6 * 0.78
        bot = max(0.0, (y - H * 0.84) / (H * 0.16)) ** 1.4 * 0.72
        fd.line([(0, y), (W, y)], fill=round(255 * max(top, bot)))
    art = Image.composite(Image.new("RGB", (W, H), (3, 6, 12)), art, fade)

    reg = FONTS / "NotoSerifDisplay-Regular.ttf"
    ital = FONTS / "NotoSerifDisplay-Italic.ttf"
    lines = title_lines(title)
    big_words = [t for k, t in lines if k == "big"]
    # one size for every big line, so the longest fits 76% of the width
    size = 10
    for s in range(10, round(H * 0.065) + 1):     # short words must not grow until the title swallows the picture
        f = ImageFont.truetype(str(reg), s)
        if max(_tracked_width(t, f, s * 0.16) for t in big_words) > W * 0.76:
            break
        size = s
    big, small = ImageFont.truetype(str(reg), size), ImageFont.truetype(str(reg), round(size * 0.3))

    glow = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    ink = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    gd, idr = ImageDraw.Draw(glow), ImageDraw.Draw(ink)
    y = H * 0.055
    for kind, text in lines:
        f, track = (small, size * 0.3 * 0.55) if kind == "small" else (big, size * 0.16)
        for d, fill in ((gd, (70, 220, 200, 255)), (idr, (236, 244, 246, 255))):
            _draw_tracked(d, W / 2, y, text, f, track, fill)
        y += f.size * 1.32
    # a thin rule under the title
    rule_w = W * 0.30
    for d, fill in ((gd, (70, 220, 200, 255)), (idr, (150, 200, 205, 255))):
        d.line([(W / 2 - rule_w / 2, y + size * 0.1), (W / 2 + rule_w / 2, y + size * 0.1)], fill=fill, width=max(2, size // 40))
    if by:
        asize = round(size * 0.42)
        while asize > 10:
            af = ImageFont.truetype(str(ital), asize)
            if _tracked_width(by, af, asize * 0.08) <= W * 0.86:
                break
            asize -= 1
        ay = H * 0.925
        for d, fill in ((gd, (70, 220, 200, 255)), (idr, (232, 240, 242, 255))):
            _draw_tracked(d, W / 2, ay, by, af, af.size * 0.08, fill)
    glow = glow.filter(ImageFilter.GaussianBlur(size * 0.12))
    out = art.convert("RGBA")
    out = Image.alpha_composite(out, Image.eval(glow, lambda v: v))        # soft glow
    out = Image.alpha_composite(out, ink).convert("RGB")
    dst = campaign_dir / "art" / "cover_titled.png"
    out.save(dst)
    return dst


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("campaign_dir", type=Path)
    print(bake(ap.parse_args().campaign_dir))
