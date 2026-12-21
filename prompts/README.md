# Prompts

Every prompt this application sends to an LLM lives in this folder as a
plain `.txt` file, not as a Python string inside `app/` or `tools/`. The
goal: a person who isn't a programmer can open any file here, read what
it's for, and safely edit the wording without touching code.

These files are read by `app/llm/prompt_loader.py` (the running app
server) and `tools/prompt_loader.py` (a deliberate near-duplicate, used
by the standalone CLI tools that don't import from `app/`). If you're
looking for the parsing logic, that's where it lives; this file just
documents the format for humans editing prompts.

## File format

### Comments (never sent to the LLM)

A line is a **comment** if it starts with exactly one `#` followed by
whitespace or nothing. Comments are stripped out before the text is sent
anywhere -- the model never sees them. Use them to explain what a prompt
does, who calls it, what it expects, or to leave notes for the next
person who edits it.

```
# This line is a comment -- the LLM will never see it.
You are an expert Dungeon Master...
```

**`##`, `###`, etc. are NOT comments** -- only exactly one `#` counts.
Several prompts in this folder (the importer's chunk-extraction prompts)
show the model a literal `## LOCATION: Full Display Name` style markdown
heading as part of the output format it must reproduce; those lines must
survive untouched. If your own real prompt content genuinely needs to
start a line with a single `#` (rare), rephrase it or add something
before the `#` -- there's no escape sequence for that case.

Don't start an actual line of prompt text with `#` -- the parser has no
way to tell that apart from a comment. If you need a literal `#` at the
start of a line for some reason, put something else first (indent it, or
rephrase).

### Placeholders

Prompts that need live data (a campaign name, a player's action, etc.)
use `{placeholder}` tokens, filled in by the calling Python code with
`.format(...)` -- exactly like an ordinary Python f-string, just applied
after the file is loaded instead of inline in source. Each file's header
comment lists which placeholders it expects.

If a prompt needs a **literal** curly brace (e.g. showing the model a
JSON example), write it doubled -- `{{` and `}}` -- the same escaping
Python's `.format()` always requires.

### Sections (for one file with several related prompt pieces)

Some prompts are built out of many small fragments rather than one block
of text (see `narrator_user_turn_sections.txt` for the biggest example --
the narrator's per-turn prompt is assembled from a couple dozen optional
pieces depending on what's happening that turn). Instead of a folder of
tiny one-line files, these live together in one file with named sections:

```
# SECTION: exits_block
═══ ACTUAL EXITS FROM HERE ═══
The only places the character can actually travel to from here...
```

A `# SECTION: name` comment starts a new named block; everything after it
belongs to that section until the next `# SECTION:` marker or the end of
the file. Code fetches one with `load_prompt(path, section="name")`.

Anything before the *first* `# SECTION:` marker in a file that uses them
(typically just the file's header comment block) is discarded the same
way ordinary comments are -- there's no meaningful content to fetch from
it, since section markers exist precisely to split a file into named
pieces.

A file with no `# SECTION:` markers at all is just one prompt, fetched
with `load_prompt(path)` and no `section` argument.

## Layout

- `narrator_system.txt` -- the DM narrator's main system prompt
- `narrator_tone_addenda.txt` -- one section per campaign tone (serious,
  light, tactical, chaotic, horror), appended to the system prompt above
- `narrator_user_turn_sections.txt` -- the ~20 fragments
  `app/llm/prompts.py:narrator_user_turn()` assembles into each turn's
  actual user-message prompt, picking whichever apply that turn
- `rules_system.txt` -- the dice/rules-resolution classifier's system prompt
- `combat_narrator_system.txt` -- combat-turn narration's system prompt
- `quest_summariser_system.txt` -- end-of-session journal summary prompt
- `genre_classifier.txt` -- classifies a campaign's loot genre once at import
- `location_improvise.txt` -- invents a small area when a player moves
  somewhere the adventure map doesn't define
- `importer/` -- prompts used only by `tools/import_adventure.py`
  (overview passes, chapter detection, chunk extraction, etc.) -- never
  reached by the running app server, only the one-off import CLI
- `playtest_player_system.txt` -- the autonomous LLM "player" brain used
  by `tools/playtest.py`
- `companion_system.txt` -- the standalone party-companion bot used by
  `tools/companion.py`

## Adding a new prompt

1. Add a `.txt` file here (or a new `# SECTION:` block in an existing
   multi-section file if it's a small fragment of a bigger assembled
   prompt). Start it with a `#`-comment header explaining its purpose,
   who calls it, and what placeholders it expects.
2. In the calling Python code, replace the old string literal with
   `load_prompt("your_file.txt")` (import it from
   `app.llm.prompt_loader`), then `.format(...)` it exactly as before.
3. If you're testing changes, remember file contents are cached in
   memory for the life of the process (`app/llm/prompt_loader.py`'s
   `_load_file`) -- restart the server to pick up an edit.
