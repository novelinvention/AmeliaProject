# Claude-driven adventure import

`tools/import_adventure.py` normally sends every extraction pass to a local
model. That model is the source of most of the recurring import bugs this
project has fixed (see `PHASES.md`, Phases 50-63): invented NPC names,
fabricated quotes, wrong narrative-death calls, NPCs left unreachable,
self-contradicting quest text.

The **claude-import skill** is the high-fidelity alternative: Claude Code
reads the book and writes the whole `campaigns/<name>/campaign.yaml` by
hand:

- every location, with its prose;
- every NPC, with their relationships, history and voice;
- every quest stage, encounter and verbatim quote.

It makes no model calls and never runs the importer, apart from a few
read-only checks. A campaign made this way is the quality bar the automated importer is measured against.

The full procedure lives in
[`.claude/skills/claude-import/SKILL.md`](.claude/skills/claude-import/SKILL.md).

**New here?** Follow the [illustrated, start-to-finish guide](docs/import_guide/README.md).

## How to use it

In a Claude Code session in this repo, ask for it, e.g.:

> Import `to_import/some_book.pdf` yourself with the claude-import skill,
> into `campaigns/some_book`.

Claude will:

1. **Confirm the details:** the source, the campaign folder, and the mode
   (`story` for fiction, `module` for a TTRPG adventure).
2. **Set up a working folder** at `campaigns/<name>/_claude_import/`
   (gitignored, never shipped). It holds the page-marked book, a ledger of
   every character, place and chapter, and `progress.md`. A novel takes
   more than one session: a later session reads `progress.md` and carries
   on.
3. **Work in passes:**
   - a ledger pass over the whole book;
   - chapter-by-chapter augaromong;
   - whole-book passes for relationships, who moves where, chapter
     transitions and the quest spine.
4. **Check the result with two read-only tools:**
   - `tools/import_adventure.py --check-campaign` for cross-references and
     chapter coverage.
   - `tools/claude_import_checks.py`: every quote word for word on its
     cited page; "stranger risk", meaning NPCs sharing a scene with the
     protagonist with nothing saying how they relate; missing voices and
     histories; chapter jumps with no transition note; and names the book
     repeats that never made the cast.
5. **Finish only when the skill's "Definition of done" checklist holds,**
   and offer (not run) a playtest against an isolated copy.

To resume an interrupted import, ask again for the same campaign folder.

## What it does not do

- It never calls a model: not the local one, not an API.
- It never targets an existing campaign unless you name it.
- It doesn't invent. Anything the book doesn't show stays out, with one
  narrow exception: story-mode hp/ac/cr, which fiction never states.
  Relationship history from earlier books in a series comes only from a
  cited, reputable reference, never from memory.
