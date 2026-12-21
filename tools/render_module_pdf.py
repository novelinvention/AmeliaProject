"""Render a paper-module markdown document (see app/core/module_document.py)
into a finished, print-ready PDF styled to look like a real D&D module --
title page, two-column body, boxed "read aloud" text, bordered stat-block
tables, full-width dungeon maps -- rather than a plain markdown-to-PDF dump.

Pipeline: module.md -> styled HTML (written next to module.md so its
relative maps/*.svg links resolve) -> PDF via Playwright driving the
system-installed Microsoft Edge (channel="msedge" -- reuses the OS's own
Edge install, no extra ~300MB Chromium download via `playwright install`).
Playwright's Page.pdf() is used rather than shelling out to Edge's
--print-to-pdf CLI flag directly: confirmed real that
--print-to-pdf-no-header does NOT suppress the header/footer in this
Edge version (tried plain --headless, --headless=new, and an isolated
--user-data-dir -- identical byte-for-byte output every time, header/
footer still present) -- a known long-standing Chromium CLI limitation.
Page.pdf(display_header_footer=False) is a real, honored parameter since
it goes through the DevTools Protocol properly instead of the CLI flag.

Usage:
    python tools/render_module_pdf.py <campaign_dir> [--output PATH]

<campaign_dir> must contain module.md (written by --export-module). The
generated <campaign_dir>/_module_render.html is left on disk (not deleted)
so the exact HTML that was printed can be inspected/tweaked if the PDF
ever looks wrong -- regenerating is just re-running this script.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from markdown_it import MarkdownIt
from playwright.sync_api import sync_playwright

CSS = """
@page { size: Letter; margin: 0.6in 0.55in; }

:root {
    --ink: #241a12;
    --accent: #6b1f1f;
    --accent-light: #8c3b2b;
    --parchment: #f8f1e1;
    --parchment-dark: #efe3c8;
    --rule: #a9895f;
}

* { box-sizing: border-box; }

body {
    font-family: Georgia, "Palatino Linotype", "Book Antiqua", serif;
    color: var(--ink);
    background: var(--parchment);
    font-size: 10.3pt;
    line-height: 1.38;
    margin: 0;
}

/* ---------- Title page ---------- */
.titlepage {
    page-break-after: always;
    text-align: center;
    padding-top: 2.2in;
}
.titlepage .ornament { font-size: 22pt; color: var(--accent); letter-spacing: 0.5em; }
.titlepage h1 {
    font-family: "Trajan Pro", Georgia, serif;
    font-size: 40pt;
    color: var(--accent);
    margin: 0.35in 0 0.15in;
    letter-spacing: 0.03em;
    text-shadow: 1px 1px 0 rgba(0,0,0,0.08);
}
.titlepage .byline { font-style: italic; font-size: 13pt; margin: 0.1in 0; }
.titlepage .tagline { font-size: 12pt; color: var(--accent-light); margin: 0.05in 0 0.4in; }
.titlepage .rule { width: 3in; height: 3px; margin: 0.3in auto; background: var(--rule); }
.titlepage .subtitle-tag {
    display: inline-block; margin-top: 0.6in; font-size: 10.5pt;
    letter-spacing: 0.25em; text-transform: uppercase; color: var(--accent);
    border-top: 1px solid var(--rule); border-bottom: 1px solid var(--rule);
    padding: 0.08in 0.3in;
}

/* ---------- Front matter (overview, single column) ---------- */
.frontmatter { padding: 0 0.15in; }
.frontmatter h2 {
    font-size: 17pt; color: var(--accent); border-bottom: 2px solid var(--accent);
    padding-bottom: 0.05in; margin-top: 0.3in;
}
.frontmatter p { text-align: justify; }
.frontmatter strong { color: var(--accent); }
.frontmatter ol, .frontmatter ul { margin: 0.1in 0; }

/* ---------- Two-column body ---------- */
.body-columns {
    columns: 2; column-gap: 0.35in; column-rule: 1px solid var(--rule);
    padding: 0 0.05in;
}

.body-columns h2 {
    column-span: all;
    background: var(--accent);
    color: var(--parchment);
    font-size: 12.5pt;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    padding: 0.07in 0.15in;
    margin: 0.22in 0 0.12in;
    break-inside: avoid;
    break-after: avoid;
}

.body-columns h3 {
    font-size: 12.5pt;
    color: var(--accent);
    border-top: 2px solid var(--accent);
    padding-top: 0.06in;
    margin: 0.18in 0 0.07in;
    break-inside: avoid;
    break-after: avoid;
}

.body-columns p { margin: 0.06in 0; text-align: justify; orphans: 2; widows: 2; }
.body-columns strong { color: var(--accent-light); }

.body-columns blockquote {
    background: var(--parchment-dark);
    border-left: 3px solid var(--accent);
    margin: 0.1in 0;
    padding: 0.08in 0.14in;
    font-style: italic;
    break-inside: avoid;
}
.body-columns blockquote p { margin: 0; text-align: left; }

.body-columns table {
    column-span: all;
    border-collapse: collapse;
    width: 100%;
    margin: 0.08in 0 0.15in;
    font-size: 9pt;
    break-inside: avoid;
}
.body-columns th, .body-columns td {
    border: 1px solid var(--rule);
    padding: 0.03in 0.07in;
    text-align: left;
}
.body-columns th {
    background: var(--accent);
    color: var(--parchment);
    text-transform: uppercase;
    font-size: 8.3pt;
    letter-spacing: 0.03em;
}
.body-columns tr:nth-child(even) td { background: rgba(107,31,31,0.05); }

.body-columns img {
    column-span: all;
    display: block;
    max-width: 60%;
    margin: 0.1in auto 0.02in;
    border: 1px solid var(--rule);
}
.body-columns img + p,
.body-columns img ~ ol {
    column-span: all;
    font-size: 8.8pt;
    text-align: center;
    color: var(--accent-light);
}

.footer-credit {
    column-span: all;
    text-align: center;
    font-size: 8pt;
    color: var(--rule);
    margin-top: 0.35in;
    border-top: 1px solid var(--rule);
    padding-top: 0.08in;
}
"""

HTML_SHELL = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>{title}</title>
<style>{css}</style>
</head>
<body>
<div class="titlepage">
  <div class="ornament">&#10070;</div>
  <h1>{title}</h1>
  <div class="byline">{byline}</div>
  <div class="tagline">{tagline}</div>
  <div class="rule"></div>
  <div class="subtitle-tag">A Game Master's Toolkit</div>
</div>
<div class="frontmatter">
{front_html}
</div>
<div class="body-columns">
{body_html}
<div class="footer-credit">Generated from the source text by the Amelia Project's adventure importer &mdash; a scaffold for the GM to expand at the table.</div>
</div>
</body>
</html>
"""


def _split_front_and_body(md_text: str) -> tuple[str, str, str, str]:
    """Split module.md into (title, byline+tagline, front-matter markdown,
    two-column body markdown). Title page = the leading "# Title" plus any
    immediately-following italic-only lines; body starts at "## Locations"
    (the literal, fixed heading module_document.py always emits)."""
    lines = md_text.splitlines()
    title = "Adventure Module"
    meta_lines: list[str] = []
    i = 0
    if lines and lines[0].startswith("# "):
        title = lines[0][2:].strip()
        i = 1
    while i < len(lines):
        stripped = lines[i].strip()
        if stripped.startswith("*") and stripped.endswith("*") and stripped:
            meta_lines.append(stripped.strip("*").strip())
            i += 1
        elif not stripped:
            i += 1
        else:
            break
    byline = meta_lines[0] if meta_lines else ""
    tagline = meta_lines[1] if len(meta_lines) > 1 else ""

    rest = "\n".join(lines[i:])
    split_marker = "## Locations"
    if split_marker in rest:
        front_md, body_md = rest.split(split_marker, 1)
        body_md = split_marker + body_md
    else:
        front_md, body_md = rest, ""
    return title, byline, tagline, front_md.strip(), body_md.strip()


def render(campaign_dir: Path, output: Path | None) -> Path:
    md_path = campaign_dir / "module.md"
    if not md_path.exists():
        raise SystemExit(f"No module.md found in {campaign_dir} -- run the importer with --export-module first.")

    md_text = md_path.read_text(encoding="utf-8")
    title, byline, tagline, front_md, body_md = _split_front_and_body(md_text)

    md = MarkdownIt("commonmark").enable("table")
    front_html = md.render(front_md)
    body_html = md.render(body_md)

    html = HTML_SHELL.format(
        title=title, css=CSS, byline=byline, tagline=tagline,
        front_html=front_html, body_html=body_html,
    )

    html_path = campaign_dir / "_module_render.html"
    html_path.write_text(html, encoding="utf-8")

    pdf_path = (output or (campaign_dir / "module.pdf")).resolve()

    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge", headless=True)
        try:
            page = browser.new_page()
            page.goto(html_path.resolve().as_uri())
            # prefer_css_page_size=True: this file's own CSS already
            # declares @page { size: Letter; margin: ... } -- letting that
            # drive size/margin (instead of also passing format= here)
            # avoids the two fighting over what the actual page box is.
            page.pdf(path=str(pdf_path), display_header_footer=False,
                     print_background=True, prefer_css_page_size=True)
        finally:
            browser.close()

    if not pdf_path.exists():
        raise SystemExit(f"PDF render failed -- {pdf_path} was not written.")
    return pdf_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("campaign_dir", type=Path, help="Campaign directory containing module.md")
    parser.add_argument("--output", type=Path, default=None, help="Output PDF path (default: <campaign_dir>/module.pdf)")
    args = parser.parse_args()

    pdf_path = render(args.campaign_dir, args.output)
    size_kb = pdf_path.stat().st_size / 1024
    print(f"Wrote {pdf_path}  ({size_kb:.0f} KB)")


if __name__ == "__main__":
    main()
