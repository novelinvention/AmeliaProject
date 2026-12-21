#!/usr/bin/env python3
"""Point-of-view election: keep only the chapters told from one character's
point of view, before any extraction reads the book.

Many novels alternate viewpoint characters: an example book alternates
Ward and Miller chapter by chapter, with a Julie prologue and a Fred
epilogue. A game is played as ONE of them, and the importer has no way to
know which. Left alone it extracts every viewpoint's scenes into one
campaign: places the player never goes, conversations they were never in,
and another protagonist's inner life. `--pov "James Ward"` forces the
election: this module finds each chapter's viewpoint and drops every
chapter that belongs to someone else. The rest of the importer then only
ever sees the elected character's chapters. Their page markers are kept,
so citations still point at the real pages.

Deterministic, no model calls. Two ways to tell whose chapter it is:

1. **Headings.** Books like this one label each chapter with its viewpoint
   character, on the heading line or the line after it ("Chapter One" /
   "Ward"). Used when most chapters carry a label, the labels repeat, and
   the elected character's name labels at least two chapters. Place-name subtitles ("CHAPTER
   13 / THE WHITE HOUSE") don't qualify: they never name the protagonist.
2. **Narration.** Otherwise the test is weaker, so it only drops what is
   clearly someone else's: a chapter whose narration (quoted speech
   excluded) names the elected character fewer than three times. Close
   third person often calls its own viewpoint character "he" and names
   everyone else, so "who is named most" is not reliable enough to drop a
   chapter the elected character is actually in.

With no chapter headings at all, nothing is dropped and the report says so.
Text before the first chapter heading is kept (it may be the protagonist's
own opening).
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

_PAGE_RE = re.compile(r"(\[PAGE \d+\])")
_HEADING_RE = re.compile(
    r"^\s*(?:(?:chapter|CHAPTER|Chapter)\s+[\w-]+|PROLOGUE|Prologue|EPILOGUE|Epilogue|"
    r"INTERLUDE|Interlude)\b\s*(?:[:.\-–—]\s*(?P<inline>\S.*?))?\s*$"
)
_LABEL_RE = re.compile(r"^[A-Z][\w’'.-]*(?:\s+[A-Z][\w’'.-]*){0,2}$")
_QUOTE_RE = re.compile(r"“[^”]*”|\"[^\"\n]*\"")
_NAME_TOKEN_RE = re.compile(r"\b[A-Z][a-z’']{2,}\b")

# Capitalized words that are never a viewpoint character.
_NOT_NAMES = {
    "the", "and", "but", "then", "when", "what", "that", "this", "there", "they", "their",
    "she", "her", "his", "him", "you", "your", "our", "its", "not", "for", "with", "from",
    "mr", "mrs", "ms", "miss", "sir", "captain", "detective", "doctor", "dr", "chief",
    "lieutenant", "sergeant", "colonel", "general", "admiral", "president", "king", "queen",
    "lord", "lady", "god", "chapter", "prologue", "epilogue",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december",
}
_NUMBER_LABEL_RE = re.compile(
    r"^(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|[ivxlc]+|\d+)$", re.I)

MIN_PROTAGONIST_MENTIONS = 3


@dataclass
class Section:
    title: str
    label: str
    start_page: int | None
    end_page: int | None = None
    kept: bool = True
    reason: str = ""
    counts: dict[str, int] = field(default_factory=dict)
    lines: list[tuple[int | None, str, str]] = field(default_factory=list)  # (page, marker, line)


@dataclass
class PovElection:
    protagonist: str
    forms: list[str]
    method: str                     # "headings" | "narration" | "none"
    sections: list[Section]
    text: str

    @property
    def kept(self) -> list[Section]:
        return [s for s in self.sections if s.kept]

    @property
    def dropped(self) -> list[Section]:
        return [s for s in self.sections if not s.kept]

    def summary(self) -> dict:
        return {
            "protagonist": self.protagonist,
            "method": self.method,
            "kept": [f"{s.title} (p. {s.start_page})" for s in self.kept],
            "dropped": [f"{s.title} (p. {s.start_page}){' -- ' + s.label if s.label else ''}"
                        for s in self.dropped],
        }


def name_forms(protagonist: str, aliases: list[str] | tuple[str, ...] = ()) -> list[str]:
    """"James Ward" + ["Jim"] -> ["James Ward", "Ward", "James", "Jim"]."""
    forms: list[str] = []
    for name in [protagonist, *aliases]:
        name = re.sub(r"\s+", " ", str(name or "")).strip()
        if not name:
            continue
        forms.append(name)
        for word in reversed(name.split()):
            if len(word) >= 3 and word.lower() not in _NOT_NAMES:
                forms.append(word)
    return list(dict.fromkeys(forms))


def _pages(source_text: str) -> list[tuple[int | None, str, str]]:
    """(page, marker, content) for each page; text before the first marker
    comes back with page None and an empty marker."""
    parts = _PAGE_RE.split(source_text or "")
    out: list[tuple[int | None, str, str]] = []
    if parts and parts[0].strip():
        out.append((None, "", parts[0]))
    for i in range(1, len(parts), 2):
        marker = parts[i]
        page = int(re.search(r"\d+", marker).group())
        out.append((page, marker, parts[i + 1] if i + 1 < len(parts) else ""))
    return out


def _is_label(line: str) -> bool:
    line = line.strip()
    return (0 < len(line) <= 30 and bool(_LABEL_RE.match(line))
            and not _NUMBER_LABEL_RE.match(line) and not line.endswith((".", "!", "?", ",")))


def split_sections(source_text: str) -> list[Section]:
    """The book cut at its chapter headings, each with the line-level text
    and page of everything in it. The first section is the text before
    the first heading (title ""), when there is any."""
    sections: list[Section] = [Section(title="", label="", start_page=None)]
    pending_label = False
    for page, marker, content in _pages(source_text):
        for line in content.split("\n"):
            stripped = line.strip()
            m = _HEADING_RE.match(stripped) if len(stripped) <= 60 else None
            if m:
                inline = (m.group("inline") or "").strip()
                title = stripped[: m.start("inline")].strip(" :.-–—") if inline else stripped
                sections.append(Section(title=title, label=inline if _is_label(inline) else "",
                                        start_page=page))
                pending_label = not inline
            elif pending_label and stripped:
                if _is_label(stripped):
                    sections[-1].label = stripped
                pending_label = False
            sec = sections[-1]
            if sec.start_page is None:
                sec.start_page = page
            sec.end_page = page if page is not None else sec.end_page
            sec.lines.append((page, marker, line))
    if not any(line.strip() for _p, _m, line in sections[0].lines):
        sections.pop(0)
    return sections


def _label_matches(label: str, forms: list[str]) -> bool:
    low = label.lower()
    words = set(re.findall(r"[\w’'-]+", low))
    return any(f.lower() == low or f.lower() in words for f in forms)


def _narration_counts(sec: Section) -> Counter:
    """Capitalized words in the narration, possessives folded in ("Reed's"
    counts as "Reed"). Lines are joined first: a PDF's hard wraps would
    otherwise split quotes and hide names that start a printed line."""
    text = " ".join(line.strip() for _p, _m, line in sec.lines)
    narration = _QUOTE_RE.sub(" ", text)
    counts: Counter = Counter()
    for m in _NAME_TOKEN_RE.finditer(narration):
        word = re.sub(r"[’'](?:s|d|ll|re|ve|m)?$", "", m.group())
        if word.lower() not in _NOT_NAMES:
            counts[word] += 1
    return counts


def elect_pov(source_text: str, protagonist: str,
              aliases: list[str] | tuple[str, ...] = ()) -> PovElection:
    """Keep only the chapters told from `protagonist`'s point of view."""
    forms = name_forms(protagonist, aliases)
    sections = split_sections(source_text)
    chapters = [s for s in sections if s.title]
    if not chapters:
        return PovElection(protagonist, forms, "none", sections, source_text)

    labels = [s.label for s in chapters if s.label]
    own_labels = sum(1 for lab in labels if _label_matches(lab, forms))
    distinct = len({lab.lower() for lab in labels})
    # Viewpoint labels: most chapters carry one, they repeat, and the
    # elected character's name is among them at least twice. Place-name
    # subtitles fail the last test.
    use_headings = (len(labels) * 2 >= len(chapters) and own_labels >= 2
                    and distinct < len(labels))

    for sec in sections:
        if not sec.title:
            sec.kept, sec.reason = True, "before the first chapter heading"
            continue
        if use_headings:
            if sec.label:
                sec.kept = _label_matches(sec.label, forms)
                sec.reason = f"heading names {sec.label}"
            else:
                sec.kept, sec.reason = True, "no viewpoint named in the heading"
            continue
        counts = _narration_counts(sec)
        mine = sum(counts.get(f, 0) for f in forms if " " not in f)
        others = Counter({k: v for k, v in counts.items() if k not in forms})
        top_name, top = (others.most_common(1)[0] if others else ("", 0))
        sec.counts = {"elected": mine, **({top_name: top} if top_name else {})}
        sec.kept = mine >= MIN_PROTAGONIST_MENTIONS
        sec.reason = (f"narration names {protagonist.split()[-1]} {mine}x"
                      + (f", {top_name} {top}x" if top_name else ""))

    return PovElection(protagonist, forms, "headings" if use_headings else "narration",
                       sections, _render(sections))


def _render(sections: list[Section]) -> str:
    """The kept sections' text, with each page's original marker in front
    of the first kept line from that page."""
    out: list[str] = []
    last_marker = None
    for sec in sections:
        if not sec.kept:
            continue
        for _page, marker, line in sec.lines:
            if marker and marker != last_marker:
                if not line.strip():
                    continue            # a page's marker goes in front of real text only
                out.append(f"\n{marker}\n")
                last_marker = marker
            out.append(line + "\n")
    return "".join(out)


def render_report(election: PovElection) -> str:
    """A markdown record of the election, for _extracts/_pov_election.md."""
    lines = [f"# Point-of-view election: {election.protagonist}", ""]
    if election.method == "none":
        lines += ["No chapter headings found: nothing was dropped. A book without chapter",
                  "divisions can't be split by viewpoint this way.", ""]
        return "\n".join(lines)
    how = ("each chapter's heading names its viewpoint character"
           if election.method == "headings"
           else "each chapter's viewpoint is whoever its narration names most")
    lines += [f"Method: {election.method} ({how}). Name forms: {', '.join(election.forms)}.", "",
              f"Kept {len(election.kept)} section(s), dropped {len(election.dropped)}.", "",
              "| Section | Page | Viewpoint | Kept | Why |", "|---|---|---|---|---|"]
    for s in election.sections:
        lines.append(f"| {s.title or '(before the first heading)'} | {s.start_page or ''} | "
                     f"{s.label or ''} | {'yes' if s.kept else 'no'} | {s.reason} |")
    lines.append("")
    return "\n".join(lines)
