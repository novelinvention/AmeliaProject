#!/usr/bin/env python3
"""Find prospective protagonists (point-of-view characters) in a book, so a
front end can offer them in a dropdown instead of asking the user to type a
name blind. Companion to `pov_election.py` (which *applies* a chosen POV);
this module only *proposes* candidates. Deterministic, no model calls.

Two signals, same as pov_election.py's own heading/narration split:

1. **Heading labels.** Books that label each chapter with its viewpoint
   character ("Chapter One" / "Ward") repeat a small set of labels many
   times. Every label that repeats at least twice is a candidate, ranked by
   how many chapters it labels.
2. **Narration dominance.** Otherwise, for each chapter, the proper noun
   named most often in its narration (quoted speech excluded) is usually
   either the viewpoint character themselves (many books keep naming their
   own POV character, "Reed said...") or a person that chapter centers on.
   A name that leads at least 2 chapters this way is a candidate, ranked by
   how many chapters it leads. A single-viewpoint book surfaces one strong
   candidate leading nearly every chapter; an alternating book surfaces one
   per viewpoint.

Neither signal is proof -- this is a shortlist for a human (or the existing
--protagonist / --pov flags) to pick from, not an automatic decision. Always
returns candidates ranked highest-confidence first; an empty list means no
chapter structure was found to work from.
"""
from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pov_election  # noqa: E402


@dataclass
class Candidate:
    name: str
    method: str  # "heading" or "narration"
    chapter_count: int
    total_chapters: int
    sample_titles: list[str] = field(default_factory=list)


# Geography/direction words common in place-name chapter subtitles ("SOUTH OF
# STANLEY", "NEAR SENECA ROCKS", "WEST OF MANASSAS") -- a label containing one
# of these, as its own word, is a place, never a person's name.
# Extra stopwords beyond pov_election's own _NOT_NAMES: common words that get
# capitalized only because they start a sentence, not because they're a name.
# pov_election.py doesn't need this list (it only ever counts mentions of ONE
# already-known candidate), but ranking many unknown capitalized tokens here
# surfaces it as noise.
_SENTENCE_STARTERS = {
    "he", "after", "before", "instead", "maybe", "meanwhile", "then", "now",
    "later", "still", "yet", "also", "however", "suddenly", "finally",
    "perhaps", "one", "two", "three", "four", "five", "six", "seven",
    "eight", "nine", "ten", "american", "russian", "arab", "arabs",
    "pakistani", "red", "cross", "plan", "if", "so", "as", "once",
}


def _narration_name_counts(sec: pov_election.Section) -> Counter:
    counts = pov_election._narration_counts(sec)
    return Counter({k: v for k, v in counts.items() if k.lower() not in _SENTENCE_STARTERS})


_GEO_WORDS = {
    "north", "south", "east", "west", "near", "of", "the", "outside", "over",
    "under", "upon", "on", "in", "at", "station", "city", "county", "island",
    "mountains", "mountain", "valley", "river", "lake", "coast", "border",
}


def _looks_like_a_person(label: str) -> bool:
    """A heading label is only a viewpoint-character candidate if it reads as
    a name, not a place. Real POV labels seen in the wild (an example book'
    "Ward" / "Miller") are short and mixed-case; place subtitles (Total
    Power's "SOUTHWESTERN VIRGINIA", "SOUTH OF STANLEY") are set in the
    PDF's own all-caps typesetting and/or contain a geography word."""
    words = label.split()
    if not (1 <= len(words) <= 2):
        return False
    if label.isupper():
        return False
    if any(w.lower() in _GEO_WORDS for w in words):
        return False
    return True


_BARE_NUMBER_RE = re.compile(r"^\s*([IVXLC]+|\d+)\s*$")


def _split_bare_numbered_chapters(source_text: str) -> list[pov_election.Section]:
    """Fallback for books numbered with a bare roman numeral or digit on its
    own line ("II", "III", ...) and no "Chapter"/"Prologue" word at all --
    pov_election.split_sections's heading regex requires that word, so a book
    like this one gives it zero chapters. Only chapter breaks, no labels: this
    style never names its viewpoint character in the heading, so candidate
    detection here falls straight through to the narration signal."""
    sections: list[pov_election.Section] = [pov_election.Section(title="", label="", start_page=None)]
    for page, marker, content in pov_election._pages(source_text):
        for line in content.split("\n"):
            stripped = line.strip()
            if len(stripped) <= 5 and _BARE_NUMBER_RE.match(stripped):
                sections.append(pov_election.Section(title=stripped, label="", start_page=page))
            sec = sections[-1]
            if sec.start_page is None:
                sec.start_page = page
            sec.end_page = page if page is not None else sec.end_page
            sec.lines.append((page, marker, line))
    if not any(line.strip() for _p, _m, line in sections[0].lines):
        sections.pop(0)
    # Real chapter breaks only, not a stray number line found once or twice
    # (a page number, a list item): require at least 3 to trust this split.
    return sections if len([s for s in sections if s.title]) >= 3 else []


def _get_chapters(source_text: str) -> list[pov_election.Section]:
    """The book's chapters, however it numbers them: named/numbered headings
    first ("Chapter One", "CHAPTER 9"), then bare roman numerals/digits with
    no chapter word at all ("II", "III", ...)."""
    sections = pov_election.split_sections(source_text)
    if any(s.title for s in sections):
        return sections
    return _split_bare_numbered_chapters(source_text)


def find_candidates(source_text: str, *, min_chapters: int = 2) -> list[Candidate]:
    """Rank prospective protagonists by how many chapters point to them."""
    chapters = [s for s in _get_chapters(source_text) if s.title]
    if not chapters:
        return []

    person_labels = [s.label for s in chapters if s.label and _looks_like_a_person(s.label)]
    distinct_labels = len({lab.lower() for lab in person_labels})
    use_headings = (len(person_labels) * 2 >= len(chapters) and 0 < distinct_labels < len(person_labels))

    if use_headings:
        counts: Counter = Counter()
        titles_by_label: dict[str, list[str]] = {}
        canon: dict[str, str] = {}  # lowercase -> first-seen casing
        for sec in chapters:
            if not sec.label or not _looks_like_a_person(sec.label):
                continue
            key = sec.label.lower()
            canon.setdefault(key, sec.label)
            counts[key] += 1
            titles_by_label.setdefault(key, []).append(sec.title)
        out = [
            Candidate(canon[key], "heading", n, len(chapters), titles_by_label[key][:3])
            for key, n in counts.items() if n >= min_chapters
        ]
        out.sort(key=lambda c: (-c.chapter_count, c.name.lower()))
        return out

    # A recurring third-person protagonist is often NOT the single most-named
    # person in every one of their own chapters (a scene can be about someone
    # else's dialogue while they're still the one living through it) -- so
    # "top name per chapter" undercounts them. Instead: in how many DISTINCT
    # chapters does a name appear at all substantively (>= MIN_PROTAGONIST_
    # MENTIONS), regardless of whether it's the top name there.
    present_in: Counter = Counter()
    total_mentions: Counter = Counter()
    titles_by_name: dict[str, list[str]] = {}
    for sec in chapters:
        for name, n in _narration_name_counts(sec).items():
            if n < pov_election.MIN_PROTAGONIST_MENTIONS:
                continue
            present_in[name] += 1
            total_mentions[name] += n
            titles_by_name.setdefault(name, []).append(sec.title)
    out = [
        Candidate(name, "narration", n, len(chapters), titles_by_name[name][:3])
        for name, n in present_in.items() if n >= min_chapters
    ]
    out.sort(key=lambda c: (-c.chapter_count, -total_mentions[c.name], c.name.lower()))
    return out


def render_report(candidates: list[Candidate], total_chapters: int) -> str:
    if not candidates:
        return (f"No prospective protagonists found across {total_chapters} chapter(s) "
                "-- no repeated heading label and no name leading 2+ chapters' narration. "
                "Leave --pov unset, or set --protagonist by hand.")
    method = candidates[0].method
    lines = [f"Point-of-view candidates ({method} evidence, {total_chapters} chapter(s) total):", ""]
    for c in candidates:
        lines.append(f"  {c.name} -- leads {c.chapter_count}/{c.total_chapters} chapter(s) "
                     f"(e.g. {', '.join(c.sample_titles)})")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", help="PDF/text file or URL (same sources import_adventure.py accepts)")
    ap.add_argument("--start-page", type=int, default=None)
    ap.add_argument("--end-page", type=int, default=None)
    ap.add_argument("--json", action="store_true", help="Emit JSON instead of a text report")
    args = ap.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import contextlib
    import import_adventure  # local import: heavy module, only needed for the CLI path

    # extract_pdf_text prints per-page progress to stdout, meant for the real
    # importer's CLI banner -- here it would corrupt --json output, so it's
    # sent to stderr instead of stdout for the length of the extraction.
    with contextlib.redirect_stdout(sys.stderr):
        text, _count, _display = import_adventure.load_source(args.source)
        if args.start_page is not None or args.end_page is not None:
            text, _n = import_adventure._slice_by_page(text, args.start_page, args.end_page)

    total_chapters = len([s for s in _get_chapters(text) if s.title])
    candidates = find_candidates(text)

    if args.json:
        import json
        print(json.dumps({
            "total_chapters": total_chapters,
            "method": candidates[0].method if candidates else None,
            "candidates": [
                {"name": c.name, "chapter_count": c.chapter_count,
                 "total_chapters": c.total_chapters, "sample_titles": c.sample_titles}
                for c in candidates
            ],
        }, indent=2))
    else:
        print(render_report(candidates, total_chapters))


if __name__ == "__main__":
    main()
