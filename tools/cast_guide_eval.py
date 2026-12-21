#!/usr/bin/env python3
"""Evaluate a Cast Guide run (`tools/cast_guide.py`) and write committable results.

Used by RUNBOOK_CAST_GUIDE_VALIDATION.md so every validation run produces
the same, comparable files. Makes no model calls and never modifies the
campaign it reads.

    python tools/cast_guide_eval.py summary   CAMPAIGN_DIR --out DIR
    python tools/cast_guide_eval.py preview   CAMPAIGN_DIR --out FILE [--location ID] [--chapter TITLE] [--all]
    python tools/cast_guide_eval.py worksheet CAMPAIGN_DIR --out FILE [--limit N] [--all-entries]
    python tools/cast_guide_eval.py tally     WORKSHEET    --out FILE
    python tools/cast_guide_eval.py replay    CAMPAIGN --source BOOK --answers JSONL --out DIR

summary    Metrics for CAMPAIGN_DIR/campaign.yaml and, when a backfill left
           one, campaign.yaml.bak (before vs after), plus cast_fields.yaml:
           every NPC's relationships, history and voice.
preview    What the narrator's NPC context would say at each chapter's
           opening scene (or one --location/--chapter), using the engine's
           own relationship-line code. Flags every NPC present with the
           protagonist who has no line saying how they relate to them --
           the "strangers" failure from the Phase 1 playtest.
worksheet  A grading table of relationship entries (new or changed since
           the .bak by default, protagonist ties first) and of backgrounds
           and voices, with blank grade columns for a reviewer to fill in
           after checking the cited pages.
tally      Counts the grades in a filled-in worksheet.
replay     Re-runs the Cast Guide's checks on a previous run's saved model
           answers (_extracts/_cast_guide_answers.jsonl) -- no model. For
           measuring a fix to the checks on real answers.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

import yaml

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO))
sys.path.insert(0, str(_REPO / "tools"))

from app.agents.npc_agent import _relationship_lines  # noqa: E402  (the engine's own rules)
from app.world.chapters import npc_chapter_gate_passes  # noqa: E402

REL_GRADES = ("ok", "partly", "wrong", "unsupported")
ADDR_GRADES = ("ok", "wrong", "n/a")
BEFORE_GRADES = ("ok", "wrong")
CHAP_GRADES = ("ok", "wrong", "n/a")
HISTORY_GRADES = ("ok", "partly", "wrong", "spoiler")
VOICE_GRADES = ("ok", "partly", "wrong", "n/a")


def _load(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _cast(campaign: dict) -> list[dict]:
    return [n for n in campaign.get("npcs") or [] if n.get("name") and not n.get("is_protagonist_alias")]


# ---------------------------------------------------------------------------
# Scene moments and the narrator-context preview
# ---------------------------------------------------------------------------

def _npc_location_at(npc: dict, chapters: list[str], idx: int) -> str:
    """Where the engine would have this NPC at chapter `idx`: their
    `location`, moved forward through `location_by_chapter` as chapters
    are reached (app/world/chapters.py's sync). An approximation for
    review -- beat gating (present_from_order) is not modelled."""
    loc = npc.get("location") or ""
    by_chapter = npc.get("location_by_chapter") or {}
    for title in chapters[: idx + 1]:
        if by_chapter.get(title):
            loc = by_chapter[title]
    return loc


def _present_at(campaign: dict, location: str, chapter_idx: int) -> list[dict]:
    chapters = [str(c) for c in campaign.get("chapters") or []]
    protagonist = (campaign.get("protagonist_name") or "").strip()
    out = []
    for npc in _cast(campaign):
        if npc["name"] == protagonist:
            continue  # the player IS the protagonist
        if not npc_chapter_gate_passes(npc.get("present_from_chapter"), chapters, chapter_idx):
            continue
        here = _npc_location_at(npc, chapters, chapter_idx) == location
        if here or location in (npc.get("scene_locations") or []):
            out.append(npc)
    return out


def scene_moments(campaign: dict, location: str | None = None, chapter: str | None = None,
                  every: bool = False) -> list[tuple[int, str]]:
    """(chapter index, location id) pairs to preview. Default: each
    chapter's opening scene (chapter_starting_locations, the campaign's
    starting_location for the first chapter); a campaign without chapters
    previews every location once."""
    chapters = [str(c) for c in campaign.get("chapters") or []]
    loc_ids = [l.get("id") for l in campaign.get("locations") or [] if l.get("id")]
    if location or chapter:
        if chapter not in chapters and location:
            # Default to the chapter this location opens in (its own tag).
            chapter = next((l.get("chapter") for l in campaign.get("locations") or []
                            if l.get("id") == location), None)
        idx = chapters.index(chapter) if chapter in chapters else 0
        if location:
            return [(idx, location)]
        return [(idx, lid) for lid in loc_ids]
    if not chapters:
        return [(0, lid) for lid in loc_ids]
    if every:
        return [(i, lid) for i in range(len(chapters)) for lid in loc_ids]
    starts = campaign.get("chapter_starting_locations") or {}
    moments = []
    for i, title in enumerate(chapters):
        lid = starts.get(title) or (campaign.get("starting_location") if i == 0 else None)
        if lid:
            moments.append((i, lid))
    return moments


def preview_moment(campaign: dict, chapter_idx: int, location: str) -> tuple[list[str], int]:
    """(markdown lines, strangers) for one scene."""
    chapters = [str(c) for c in campaign.get("chapters") or []]
    protagonist = (campaign.get("protagonist_name") or "").strip()
    loc_name = next((l.get("name") for l in campaign.get("locations") or [] if l.get("id") == location), location)
    present = _present_at(campaign, location, chapter_idx)
    title = chapters[chapter_idx] if chapters else "(no chapters)"
    lines = [f"### {title} — {loc_name} (`{location}`)", ""]
    if not present:
        lines += ["_Nobody else here._", ""]
        return lines, 0
    names_here = {n["name"] for n in present}
    strangers = 0
    for npc in present:
        rel = _relationship_lines(npc, names_here, {protagonist} if protagonist else set(),
                                  set(), chapters, chapter_idx)
        lines.append(f"- **{npc['name']}**")
        if npc.get("voice"):
            lines.append(f"  - Voice: {npc['voice']}")
        background = " ".join(str(npc.get(k) or "").strip() for k in ("history", "dm_notes")).strip()
        if background:
            lines.append(f"  - Background: {background[:240]}{'…' if len(background) > 240 else ''}")
        for line in rel:
            lines.append(f"  - {line.strip()}")
        if protagonist and not any(l.strip().startswith(f"Relationship to {protagonist}:") for l in rel):
            strangers += 1
            lines.append(f"  - ⚠ Nothing tells the narrator how {npc['name']} relates to {protagonist}.")
    lines.append("")
    return lines, strangers


def build_preview(campaign: dict, moments: list[tuple[int, str]]) -> tuple[str, int, int]:
    out = [f"# Narrator context preview — {campaign.get('name', '?')}", "",
           "What `app/agents/npc_agent.py` would give the narrator about each NPC present, "
           f"with the player as the protagonist ({campaign.get('protagonist_name') or 'none'}). "
           "Beat gating (present_from_order) is not modelled.", ""]
    strangers = 0
    npc_scenes = 0
    for idx, lid in moments:
        lines, s = preview_moment(campaign, idx, lid)
        out += lines
        strangers += s
        npc_scenes += len(_present_at(campaign, lid, idx))
    out.insert(4, f"**Stranger risk: {strangers} of {npc_scenes} NPC appearances** have no line "
                  "saying how the NPC relates to the protagonist.\n")
    return "\n".join(out), strangers, npc_scenes


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def metrics(campaign: dict) -> dict[str, Any]:
    import import_adventure  # heavy; only needed for the relationship checker
    protagonist = (campaign.get("protagonist_name") or "").strip()
    cast = _cast(campaign)
    npcs = [n for n in cast if n["name"] != protagonist]
    rels = [(n, r) for n in cast for r in (n.get("known_relationships") or []) if isinstance(r, dict)]
    to_prot = [r for n, r in rels if protagonist and r.get("npc") == protagonist]
    _text, strangers, appearances = build_preview(campaign, scene_moments(campaign))
    return {
        "npcs": len(npcs),
        "npcs_with_any_relationship": sum(1 for n in npcs if n.get("known_relationships")),
        "relationships_total": len(rels),
        "npcs_linked_to_protagonist": len({id(n) for n, r in rels if protagonist and r.get("npc") == protagonist}),
        "known_before_story_true": sum(1 for r in to_prot if r.get("known_before_story") is True),
        "known_before_story_false": sum(1 for r in to_prot if r.get("known_before_story") is False),
        "known_before_story_unset": sum(1 for r in to_prot if r.get("known_before_story") is None),
        "with_address_as": sum(1 for _n, r in rels if r.get("address_as")),
        "with_since_chapter": sum(1 for _n, r in rels if r.get("since_chapter")),
        "with_later": sum(1 for _n, r in rels if r.get("later")),
        "histories": sum(1 for n in npcs if str(n.get("history") or "").strip()),
        "voices": sum(1 for n in npcs if str(n.get("voice") or "").strip()),
        "relationship_check_problems": len(import_adventure.check_known_relationships(campaign)),
        "stranger_risk": strangers,
        "npc_appearances_previewed": appearances,
    }


def cast_fields(campaign: dict) -> list[dict]:
    out = []
    for n in _cast(campaign):
        entry = {"name": n["name"]}
        for key in ("role", "location", "present_from_chapter", "history", "voice", "known_relationships"):
            if n.get(key) not in (None, "", [], {}):
                entry[key] = n[key]
        out.append(entry)
    return out


def cmd_summary(args: argparse.Namespace) -> int:
    cdir = Path(args.campaign_dir)
    after = _load(cdir / "campaign.yaml")
    result: dict[str, Any] = {"campaign": after.get("name", ""), "after": metrics(after)}
    bak = cdir / "campaign.yaml.bak"
    if bak.exists():
        result["before"] = metrics(_load(bak))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    with open(out / "cast_fields.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cast_fields(after), f, allow_unicode=True, sort_keys=False, width=100)
    print(f"{'metric':32} {'before':>8} {'after':>8}")
    for key, value in result["after"].items():
        before = result.get("before", {}).get(key, "")
        print(f"{key:32} {before!s:>8} {value!s:>8}")
    print(f"\nwrote {out / 'metrics.json'} and {out / 'cast_fields.yaml'}")
    return 0


def cmd_preview(args: argparse.Namespace) -> int:
    campaign = _load(Path(args.campaign_dir) / "campaign.yaml")
    moments = scene_moments(campaign, args.location, args.chapter, args.all)
    text, strangers, appearances = build_preview(campaign, moments)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(text, encoding="utf-8")
    print(f"stranger risk {strangers}/{appearances}; wrote {args.out}")
    return 0


# ---------------------------------------------------------------------------
# Worksheet and tally
# ---------------------------------------------------------------------------

def _cell(value: Any) -> str:
    text = "" if value is None else str(value)
    return re.sub(r"\s+", " ", text).replace("|", "\\|").strip()


def _rel_key(owner: str, rel: dict) -> str:
    return json.dumps([owner, rel.get("npc"), rel.get("description"), rel.get("address_as"),
                       rel.get("known_before_story"), rel.get("since_chapter"), rel.get("later")],
                      sort_keys=True, default=str)


def worksheet_rows(campaign: dict, before: dict | None, all_entries: bool, limit: int) -> list[tuple[str, dict]]:
    protagonist = (campaign.get("protagonist_name") or "").strip()
    old = set()
    if before and not all_entries:
        for n in _cast(before):
            for r in n.get("known_relationships") or []:
                if isinstance(r, dict):
                    old.add(_rel_key(n["name"], r))
    rows = []
    for n in _cast(campaign):
        for r in n.get("known_relationships") or []:
            if isinstance(r, dict) and _rel_key(n["name"], r) not in old:
                rows.append((n["name"], r))
    # An NPC's view of the protagonist first (what the narrator uses when
    # the player walks in), then the protagonist's view of them, then the rest.
    rows.sort(key=lambda row: 0 if row[1].get("npc") == protagonist else 1 if row[0] == protagonist else 2)
    return rows[:limit]


def build_worksheet(campaign: dict, before: dict | None, all_entries: bool = False, limit: int = 60) -> str:
    out = [f"# Cast Guide grading worksheet — {campaign.get('name', '?')}", "",
           "Check each row against the cited pages of the book, then fill in the grade columns.",
           "",
           f"- **rel** (is the relationship right?): {' / '.join(REL_GRADES)}",
           f"- **addr** (is `address_as` what this person calls the other?): {' / '.join(ADDR_GRADES)}",
           f"- **before** (is `known_before_story` right?): {' / '.join(BEFORE_GRADES)}",
           f"- **chap** (is `since_chapter` / each `later` gate the right chapter?): {' / '.join(CHAP_GRADES)}",
           "",
           "## Relationships", "",
           "| # | Owner → Other | standing | address_as | known_before | since_chapter | description (+ later) | source | rel | addr | before | chap | note |",
           "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for i, (owner, r) in enumerate(worksheet_rows(campaign, before, all_entries, limit), 1):
        desc = r.get("description", "")
        for change in r.get("later") or []:
            if isinstance(change, dict):
                desc += f" [later @ {change.get('since_chapter')}: {change.get('description')}]"
        out.append("| " + " | ".join(_cell(v) for v in (
            i, f"{owner} → {r.get('npc')}", r.get("standing"), r.get("address_as"),
            r.get("known_before_story"), r.get("since_chapter"), desc, r.get("source"),
            "", "", "", "", "")) + " |")
    out += ["", "## Backgrounds and voices", "",
            f"- **history**: {' / '.join(HISTORY_GRADES)} (spoiler = states something that happens later)",
            f"- **voice**: {' / '.join(VOICE_GRADES)}", "",
            "| # | NPC | history | voice | history grade | voice grade | note |",
            "|---|---|---|---|---|---|---|"]
    before_by_name = {n["name"]: n for n in _cast(before)} if before else {}
    i = 0
    for n in _cast(campaign):
        prev = before_by_name.get(n["name"], {})
        new_hist = n.get("history") and n.get("history") != prev.get("history")
        new_voice = n.get("voice") and n.get("voice") != prev.get("voice")
        if not (new_hist or new_voice or (all_entries and (n.get("history") or n.get("voice")))):
            continue
        i += 1
        out.append("| " + " | ".join(_cell(v) for v in (
            i, n["name"], n.get("history"), n.get("voice"), "", "", "")) + " |")
    out.append("")
    return "\n".join(out)


def cmd_worksheet(args: argparse.Namespace) -> int:
    cdir = Path(args.campaign_dir)
    campaign = _load(cdir / "campaign.yaml")
    bak = cdir / "campaign.yaml.bak"
    before = _load(bak) if bak.exists() else None
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(build_worksheet(campaign, before, args.all_entries, args.limit), encoding="utf-8")
    print(f"wrote {args.out}")
    return 0


def _rows(text: str, header_marker: str) -> tuple[list[str], list[list[str]]]:
    lines = text.splitlines()
    for i, line in enumerate(lines):
        if line.startswith("|") and header_marker in line:
            header = [c.strip() for c in re.split(r"(?<!\\)\|", line)[1:-1]]
            rows = []
            for row in lines[i + 2:]:
                if not row.startswith("|"):
                    break
                rows.append([c.strip() for c in re.split(r"(?<!\\)\|", row)[1:-1]])
            return header, rows
    return [], []


def tally(text: str) -> dict[str, dict[str, int]]:
    result: dict[str, dict[str, int]] = {}
    for marker, columns in (("Owner → Other", ("rel", "addr", "before", "chap")),
                            ("history grade", ("history grade", "voice grade"))):
        header, rows = _rows(text, marker)
        for col in columns:
            if col not in header:
                continue
            j = header.index(col)
            counts: dict[str, int] = {}
            for row in rows:
                value = (row[j] if j < len(row) else "").lower() or "(blank)"
                counts[value] = counts.get(value, 0) + 1
            result[col] = counts
    return result


def cmd_tally(args: argparse.Namespace) -> int:
    counts = tally(Path(args.worksheet).read_text(encoding="utf-8"))
    lines = ["# Grade tally", "", f"From `{Path(args.worksheet).name}`.", ""]
    for col, c in counts.items():
        total = sum(c.values())
        parts = ", ".join(f"{k}: {v}" for k, v in sorted(c.items(), key=lambda kv: -kv[1]))
        lines.append(f"- **{col}** ({total}): {parts}")
    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    Path(args.out).with_suffix(".json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
    print("\n".join(lines))
    return 0


def _load_book(source: str, start: int | None, end: int | None) -> str:
    path = Path(source)
    if path.suffix.lower() in (".txt", ".md"):
        text = path.read_text(encoding="utf-8")
    else:
        import import_adventure  # lazy: PDF extraction lives there; nothing else is run
        text, _count, _name = import_adventure.load_source(str(path))
    if start is not None and end is not None:
        import import_adventure
        text, _kept = import_adventure._slice_by_page(text, start, end)
    return text


def cmd_replay(args: argparse.Namespace) -> int:
    """Re-run the Cast Guide on a campaign with a previous run's saved
    model answers instead of the model: every check in code runs again,
    exactly as it would now, so a fix can be measured on real answers
    without the GPU box. Writes OUT/campaign.yaml (after),
    OUT/campaign.yaml.bak (before) and OUT/cast_guide_report.md -- the
    layout `summary`, `preview` and `worksheet` read."""
    import shutil

    import cast_guide

    src = Path(args.campaign)
    src_yaml = src / "campaign.yaml" if src.is_dir() else src
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    campaign = _load(src_yaml)
    shutil.copy2(src_yaml, out / "campaign.yaml.bak")
    text = _load_book(args.source, args.start_page, args.end_page)
    ranges = json.loads(Path(args.chapter_ranges).read_text(encoding="utf-8")) if args.chapter_ranges else []
    answers = cast_guide.load_answers(args.answers)
    report = cast_guide.run_cast_guide(
        campaign, text, llm_calls=None, saved_answers=answers, chapter_ranges=ranges,
        chapter_renames=campaign.pop("_chapter_renames", None) or {},
        max_protagonist_pairs=args.max_protagonist_pairs, max_pairs=args.max_pairs,
        max_dossiers=args.max_dossiers, evidence_chars=args.evidence_chars,
        **({"passage_chars": args.passage_chars} if args.passage_chars else {}),
    )
    with open(out / "campaign.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(campaign, f, sort_keys=False, allow_unicode=True, width=100)
    (out / "cast_guide_report.md").write_text(cast_guide.render_report(report, campaign), encoding="utf-8")
    missing = sum(1 for d in report.drops if "no saved answer" in d.reason or "different evidence" in d.reason)
    print(f"{report.relationships_written} relationships, {report.histories_written} backgrounds, "
          f"{report.voices_written} voices from {len(answers)} saved answers"
          + (f"; {missing} call(s) had no usable saved answer" if missing else ""))
    print(report.chapter_mapping)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("summary")
    p.add_argument("campaign_dir")
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_summary)
    p = sub.add_parser("preview")
    p.add_argument("campaign_dir")
    p.add_argument("--out", required=True)
    p.add_argument("--location")
    p.add_argument("--chapter")
    p.add_argument("--all", action="store_true", help="every location at every chapter (large)")
    p.set_defaults(func=cmd_preview)
    p = sub.add_parser("worksheet")
    p.add_argument("campaign_dir")
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int, default=60)
    p.add_argument("--all-entries", action="store_true",
                   help="include entries that were already there before the backfill")
    p.set_defaults(func=cmd_worksheet)
    p = sub.add_parser("tally")
    p.add_argument("worksheet")
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_tally)
    p = sub.add_parser("replay")
    p.add_argument("campaign", help="the campaign directory or campaign.yaml the answers were made for")
    p.add_argument("--source", required=True, help="the book: PDF, or page-marked .txt")
    p.add_argument("--start-page", type=int)
    p.add_argument("--end-page", type=int)
    p.add_argument("--answers", required=True, help="a run's _cast_guide_answers.jsonl")
    p.add_argument("--chapter-ranges", help="the run's _chapter_ranges.json, if it had one")
    p.add_argument("--out", required=True)
    p.add_argument("--max-protagonist-pairs", type=int, default=30)
    p.add_argument("--max-pairs", type=int, default=40)
    p.add_argument("--max-dossiers", type=int, default=30)
    p.add_argument("--evidence-chars", type=int, default=5000)
    p.add_argument("--passage-chars", type=int, help="only if the run changed it (tests do)")
    p.set_defaults(func=cmd_replay)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
