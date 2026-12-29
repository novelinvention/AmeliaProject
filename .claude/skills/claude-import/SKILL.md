---
name: claude-import
description: Have Claude directly author a complete campaign.yaml from a source book or module by hand -- every location, NPC, relationship, quest, encounter, quote, and every field a script would otherwise generate (prose, alt_approach/outcomes, starting equipment, story progression). Zero Ollama calls. tools/import_adventure.py is read-only reference material, never run -- apart from its read-only --check-campaign flag and the separate read-only check scripts this skill names.
---

# Claude-driven adventure import

## Why this exists

`tools/import_adventure.py`'s normal path sends every extraction/enrichment
pass to the local Ollama model (`ollama_generate()`). That model is the
source of most of the recurring bug classes this project has fixed across
many phases (see `PHASES.md`, Phases 50-63): invented NPC names, fabricated
quotes, wrong narrative-death calls, unreachable NPCs from a blank location,
quest/lore text that contradicts itself, and (confirmed real, this session)
an encounter's failure text inventing forced violence a book never depicts.

Claude doing this reasoning directly -- reading the actual source material
and augaromong the actual campaign.yaml by hand -- produces meaningfully
better, more trustworthy content. This skill is a **hard, absolute
boundary**: it never calls Ollama and never executes any part of
`tools/import_adventure.py`, for anything, at any point. Not the CLI, not a
throwaway script importing its functions as a library, not even a read-only
call to something deterministic. That file exists here purely as reference
documentation -- read it to understand the campaign schema and the rules
the game engine expects, never run it. The only exceptions are the
read-only checks named under Boundaries: they make no model calls and
change nothing.

The direct consequence of that boundary: everything a script would
otherwise compute automatically -- quest stage ordering against the map,
NPC/location beat-gating, chapter tags, location prose, an encounter's
non-combat resolution branch, starting equipment, cross-reference
validation -- Claude now does by hand, the same way it already hand-authors
NPCs and locations. That's real, unavoidable extra augaromong work per
campaign. **When something can't be grounded in the source material, leave
it sparse or absent rather than invent it** -- a campaign with a few empty
`secrets:` fields is honest; one full of plausible-sounding invented detail
is exactly the failure mode this skill exists to avoid. Completeness is
traded for trustworthiness on purpose.

## The fidelity bar (a gold-standard campaign)

Some campaigns produced by this skill are held up as the reference the
automated importer is measured against. For those, "grounded but sparse"
is the floor, not the goal -- the goal is that a reader who knows the
source says *"this is exactly right."* That means:

- **Mine the prose for character.** The source rarely labels a personality
  ("cynical," "arrogant") -- it *shows* it, in how someone speaks, what
  they drink, where they look, what they refuse to say. Read those signals
  and write them into `personality` / `goals` / `secrets` / `dm_notes`.
  Every distinct speech rhythm, tic, prejudice, and evasion a character
  displays on the page belongs somewhere in their entry. This is still
  grounding -- it's in the text -- just read more closely.
- **Quote generously and verbatim.** A `notable_quotes` entry is the
  character's own voice reaching the player unaltered. Take the source's
  exact words (never a paraphrase), cite the page, and attach it to the
  right speaker at the right location. A gold-standard campaign has many
  per major character, not a token one or two. **Never a short one:** a
  `notable_quotes` text must be MORE than 6 words (the importer's own
  `_MIN_QUOTE_WORDS` rule). A bare interjection ("Good luck.", "Dibs!",
  "Hair grows back!") is verbatim but not notable -- skip it, or take the
  fuller line around it. `tools/claude_import_checks.py` flags any quote
  at or under that length as "too short".
- **Characters who know each other must read that way.** Every
  recurring NPC carries how they relate to the protagonist and to the
  others they share scenes with -- who knew whom before the story, what
  they call each other, how it changes -- plus their history and their
  speaking voice. See "The cast guide" under step 5. A gold campaign
  whose characters act like strangers failed its first real playtest.
- **Every scene the source actually stages becomes a real, reachable
  place with its own full prose block** (arrival/return/look/listen/
  examine/search/ambient), written from what the text describes about that
  specific room -- its light, smell, furniture, sounds -- not generic
  fantasy filler. Prose is replayed on every visit, so it describes the
  place at rest: no people, nothing to pick up, nothing happening (step 5,
  "Reusable prose").
- **The `situation` / `book_excerpt` on an encounter is a chance to put
  the source's own framing in front of the player at the exact right
  moment.** Use it wherever the text has a passage that fits.
- **Still never invent.** Detail that isn't on the page (a trap, a hidden
  letter, a stat you're guessing at beyond the hp/ac/cr story-mode
  exception, a location the narrative only alludes to) stays out. The bar
  is "richer reading of the same text," never "more than the text."
- **Zero pretrained/franchise knowledge.** For a recognizable work, this
  matters *more*, not less -- author only what these specific pages depict.
  If the wider franchise, a game, or an adaptation names something the
  chapter doesn't, it does not exist for this campaign.

## Before starting

This project's campaign schema changes often (new fields, new mechanics
have landed mid-session before). Never assume a field list or a rule from
memory or from this file's own text below -- always re-read the live
reference material in step 2 first. This file describes the *procedure and
the principles*, not the current schema.

**Resuming?** If `campaigns/<name>/_claude_import/progress.md` exists, an
earlier session started this import. Read it and `ledger.md` next to it
first, and carry on from where it says; don't start over.

## Procedure

1. **Confirm scope with the user** (skip anything they've already told
   you): which source text (path under `to_import/`, or elsewhere), the
   target campaign folder name under `campaigns/`, and the mode -- `module`
   for a structured TTRPG adventure, `story` for plain fiction. If
   genuinely unclear from the text itself, read a sample and use your own
   judgment, rather than asking a question the user already answered
   elsewhere.

2. **Read reference material fresh, every time, before writing anything:**
   - **Existing, currently-playable campaigns** as your structural schema
     reference -- the exact top-level keys, and the exact shape of every
     entry. This repository ships one, `campaigns/electron_emissary/campaign.yaml`, a complete original story that uses
     the fields a full campaign needs: NPCs who move (`location_by_chapter`), `chapter_transitions`,
     `chapter_starting_locations`, `character_classes`, `protagonist_class`, `genre`, `powers`, `appearance`,
     `combat_profile`, a `bestiary:` block and barriers. Campaigns you have already made are further references. The
     cast-guide fields (`known_relationships` with `address_as`/`since_chapter`/`later`, `history`, `voice`) are shown in
     that file and described in step 5 below. Keep a reference open and
     copy its structure precisely; this file's own text never repeats the
     full field list, on purpose, so it can't go stale.
   - `prompts/importer/chunk_extract.txt` (module mode) or
     `prompts/importer/story_chunk_extract.txt` (story mode) -- not for
     their markdown block *format* (you're writing YAML directly, not
     `## LOCATION:` blocks), but for the FIELD DEFINITIONS and JUDGMENT
     RULES: what counts as a real ENCOUNTER vs. not, the GROUNDING rule,
     the Companion/Henchman naming rule for hostile combatants, and
     everything else these files teach about *what to extract and what
     never to invent*. Those rules apply exactly as written regardless of
     what format the output ends up in.
   - `prompts/importer/quote_only_extract.txt` if the campaign should carry
     notable quotes (story mode only) -- same reasoning as above.
   - Story mode also supports an optional book-info block (real-world
     author/foreword for the player-facing title/info page, top-level
     `author`/`foreword` keys) -- only the excerpt covering the book's own
     title page/front matter can ever justify this, and most books have no
     foreword at all. Never fabricate one that isn't genuinely there.
   - Follow the GROUNDING rule exactly as written in those prompt files:
     extract only what the source text actually depicts; never draw on
     outside or pretrained knowledge of the work, its franchise, or any
     adaptation, even for a recognizable title/character. This one rule is
     what an automated model breaks most often -- it is the main reason
     this skill exists, and it applies to every field you author, not just
     the ones those prompt files happen to describe.

3. **Set up a working folder you can resume from.** A novel runs to
   150K+ tokens -- more than you can hold while also augaromong -- and a long
   import will outlast a context compaction, or a session. Keep everything
   under `campaigns/<name>/_claude_import/` (gitignored, never shipped):
   - `fulltext.txt` -- the page-marked source (below).
   - `ledger.md` -- every character (canonical name, every alias or
     descriptor the book uses for them, first page, where they're staged),
     every place (id, name, first page, chapter), every chapter (title, first
     page), and every story beat. Reuse the EXACT names and ids it records:
     there is no dedup pass to clean up drift afterward.
   - `progress.md` -- what's done, what's next, open questions. Update it at
     the end of every pass and before you stop for any reason.

   `venv/bin/python tools/book_to_text.py to_import/<book>.pdf <name>`
   does the extraction below in one step (on Windows,
   `venv\Scripts\python.exe`).

   Extract the book once, with a marker before every page -- the citations
   and `tools/claude_import_checks.py` (step 6) depend on it. Any
   general-purpose PDF library works and none of them cross the boundary
   above (they are not `tools/import_adventure.py`). What is installed here,
   in order of preference:
   - `pymupdf` (imported as `pymupdf` or the deprecated `fitz`):
     ```
     venv/bin/python - <<'PY'
     import pymupdf
     d = pymupdf.open("to_import/<book>.pdf")
     out = []
     for i in range(START-1, END):           # 0-indexed; START/END are book page numbers
         out.append(f"\n\n========== [PAGE {i+1}] ==========\n\n{d[i].get_text()}")
     open("campaigns/<name>/_claude_import/fulltext.txt", "w").write("".join(out))
     PY
     ```
   - `pdftotext` (`/usr/bin/pdftotext -f START -l END book.pdf out.txt`) or
     `pdfplumber` are equivalent fallbacks -- as long as every page gets its
     `========== [PAGE N] ==========` marker.

   For quote citations, look at the nearest preceding `[PAGE N]` marker --
   the page the quote STARTS on -- and cite that ("p. N"). It's a normal
   part of reading the text closely, not a helper function.

4. **Work in passes, not one read.** A short story (up to ~40K tokens) can
   be read whole. Anything longer goes chapter by chapter:
   a. **Ledger pass.** Skim the whole book -- chapter openings, every scene
      change, every new name -- and build `ledger.md`. Decide ids now.
   b. **Chapter passes.** For each chapter: read it in full, then author
      its locations (with prose), new NPCs, quotes, encounters, quest
      stages and chapter tags, growing `campaign.yaml` with Edit. Update
      the ledger and `progress.md` before the next chapter.
   c. **Whole-book passes.** Once every chapter is in: the cast guide
      (relationships, `history`, `voice`, `later` changes), NPC movement
      (`location_by_chapter`, `scene_locations`), `chapter_transitions`,
      the quest spine and its ordering (step 7), `present_from_*`. These
      need the whole story in view: work from the ledger and re-read the
      specific pages, not the whole book again.
   d. **Validation** (step 6), then the definition of done at the end of
      this file.

5. **Directly author `campaigns/<name>/campaign.yaml`**, building it
   section by section as you work through the source (use the Edit tool to
   grow the file incrementally rather than trying to hold the whole thing
   in your head at once for a long book). This single step now covers
   everything that used to be split across extraction and several separate
   enrichment passes:

   - **Top-level `name:`** -- the campaign picker shows this string, NOT the
     folder name, so two imports of the same module with the bare book
     title both come up as identical rows the user cannot tell apart
     (confirmed real). Give a hand-authored import a distinct `name:` that
     marks it out: append `(Gold Standard)` for a gold campaign (matches the
     existing convention), or otherwise a short qualifier naming what makes
     this import different (`(hand import)`, the model used for an
     automated one). The folder name still needs to be distinct too, but
     that is not what the user sees in the list.

   - **Locations**: id, name, description, connections, and `state`
     (encounters, and the reusable prose block --
     arrival/look/listen/examine/search/ambient -- written directly from
     what the source actually describes about that place, not invented
     flourish). A location's connections should form a real, walkable
     chain matching the order places are reached in the book -- see item d
     below for how quest-stage order needs to agree with this chain.

     **Reusable prose.** A location's prose block is replayed on every
     visit, by every player, at any point in the story. It is not a
     snapshot of the scene the book stages there. So:
       - **No people.** Never name, describe or imply anyone being present;
         who is here changes, and is supplied at play time. Describe what
         people leave behind: the log dragged into the clearing, not the boy
         sitting on it. A kitchen written with Dana cooking in it shows
         her cooking long after she's gone.
       - **Nothing to pick up.** No specific item, weapon, coin or key "is
         here" -- loot is tracked separately. Fixed scenery is fine.
       - **Nothing happening.** No attack starting, no door opening, no
         footsteps approaching. The place at rest.
       - **No player state, no outcomes.** Never the character's feelings,
         health or history, and never "you find" or "you realize".
       - **Second person, present tense.**
     Take the light, sound, smell, furniture and materials from the book's
     own description of that room. `prompts/importer/location_prose.txt`
     holds the full rules the importer follows; read it fresh.

     **CHAPTER tagging is REQUIRED whenever the book has real chapter
     divisions** -- not just "worth using." A location's `chapter:` field
     is load-bearing for a hard movement lock (`app/world/chapters.py`'s
     `location_chapter_lock`, enforced in `app/api/world.py`'s move
     endpoint): the player is physically refused entry to a location
     tagged with a chapter beyond the story's current progress. A location
     with NO `chapter` tag is simply never protected by the lock -- gaps in
     tagging are silent, not loud, so an incomplete pass looks fine in play
     right up until someone notices they could walk straight to the
     climax on turn one. Confirmed real: an earlier import tagged only 3 of
     14 locations this way. Tag every location, not just a representative
     few, and set `present_from_chapter` on every NPC whose own text places
     their first appearance later than the story's start (see item h below
     for how chapters actually advance).

   - **NPCs**: full profile (race/class/personality/goals/secrets/history/
     stats -- module mode: extract only what's stated, never invent;
     story mode inverts that specifically for hp/ac/cr, same as before),
     `location` (must be a real location id -- see item f below),
     `present_from_order`/`present_from_chapter` (see items k/h below),
     `notable_quotes` attached directly to the NPC they belong to.

     **`appearance` -- progressive name disclosure (MODULE MODE).** A party
     of strangers doesn't know an NPC's name on sight, so give every NPC a
     short third-person `appearance` descriptor ("an old tinker", "a hooded
     brigand", "a lean man in dark robes"). The engine
     (app/world/npc_identity.py) shows that instead of `name` -- in the
     who's-here panel, the "Also here:" line, and the narrator's prompt --
     until the party learns the name: they type it, they have a
     conversation with the NPC (who introduces themselves), or the NPC is
     `known_from_start: true` (a public figure, or someone in the
     protagonist's own backstory). Make the descriptor DISTINCTIVE enough to
     address by -- "an old tinker" (a player can type "ask the tinker"),
     not "a man"; give two similar NPCs different descriptors ("the
     talkative one" / "the quiet one"). This is a NO-OP in story mode (the
     protagonist knows their world) and for any NPC with an empty
     `appearance`, so it costs nothing to leave off a story-mode import.

     Because of the above, **also don't spend the name in a location's
     `description`/`prose` or an encounter's `situation`** -- write those
     with the same descriptor. The `name` field and every GM-only field
     (`dm_notes`, `secrets`, `behavior`, `canon_note`) always use the real
     name. Put an NPC introducing themselves ("Selarmon, they call me") in
     their dialogue lines / `notable_quotes`, not the room prose.

     Narration TTS now reads each speaking NPC's own voice from their
     profile: gender is inferred from the `personality` text (pronouns,
     "the old man", titles like Lord/King/Lady) and from name titles, and
     a coarse tone (gruff / bright / regal) from personality adjectives.
     So write `personality` with the character's gender legible in it and
     with the tone words the source actually supports -- not to game the
     TTS, but because that detail should be there anyway and it makes the
     spoken read land right.

     **Characters who move.** `location` is only where an NPC starts. When
     the book moves them, say so, or they stay pinned to their first scene
     -- the person-in-the-wrong-scene problem (`STORY_FIDELITY_GUARDS.md`):
       - `location_by_chapter: {chapter title: location id}` -- where they
         are from each chapter on. When the story reaches a chapter, the
         engine moves them to the entry for the latest chapter reached
         (`app/world/chapters.py`'s `sync_npc_locations_for_chapter`). A novel-sized
         gold campaign uses it for several NPCs (an official who works from
         one building, then another, then a shelter).
       - `scene_locations: [location ids]` -- every room the book gives them
         a scene in. Whenever the player enters one of those rooms, the
         engine pulls the NPC there, whatever the chapter
         (`app/world/world_engine.py`'s `place_scene_npcs_for_location`; the
         room's own chapter lock decides when the player can be there). Right
         for a hub character met in several places. For someone whose
         whereabouts depend on the chapter, use `location_by_chapter`.
       - `travels_with_player: true` -- a companion who stays physically
         with the protagonist as the story moves (`relocate_traveling_npcs`).
     Every id must be a real location. The checks in step 6 look at who is
     where at each chapter's opening scene.

     **The cast guide: `known_relationships`, `history`, `voice` --
     REQUIRED, not optional.** Phase 1's playtest of an imported novel failed
     on fun, not bugs: a reader of the series found that the characters
     "were essentially strangers." That gold campaign carried 3
     relationships across 34 NPCs -- the lead's live-in partner had none --
     and nothing else in the file told the narrator who knows whom. A gold
     campaign now authors, for every NPC the source gives more than a
     walk-on:
       - `known_relationships` to **the protagonist** (whenever the two
         share a scene) and to **every other NPC they share scenes with or
         talk about**. Each entry: `npc` (exact name), `description` (how
         THIS NPC sees and treats the other, one or two plain sentences,
         naming the concrete tie -- "his wife", "the man who recruited
         him"), `source` (page cite, or URL -- see below), and wherever the
         text supports them:
           - `standing`: one of family / partner / friend / mentor /
             protege / ally / colleague / superior / subordinate / rival /
             enemy / acquaintance / stranger.
           - `address_as`: what this NPC CALLS the other, copied from a line
             of dialogue ("Sam", "Your Grace", "kid", "captain").
             The single strongest familiarity signal a narrator can use.
           - `known_before_story: true|false`: did they already know each
             other when the story opens? Get this right -- a stranger who
             greets the protagonist like an old friend is as wrong as the
             reverse. A self-introduction on the page ("I am Corvin,
             castellan of Harrow") means false.
           - `since_chapter`: for a relationship that FORMS during the story
             (known_before_story false), the chapter they first meet in --
             a declared `chapters:` title.
           - `later: [{since_chapter, description, source}]`: how it
             changes later (trust breaks, an enemy becomes an ally), each
             gated to the chapter where it happens. Never put a later
             development in the base `description` -- that's a spoiler at
             their first meeting.
         Relationships are directional: author both NPCs' entries, each
         from its own side (a director's view of her agent and the agent's view of her differ).
       - `history`: who this NPC is when the story opens -- position, past,
         ties -- in 2-4 sentences, as the text states it. Never what
         happens to them later.
       - `voice`: how they talk, judged from their own lines: word choice,
         sentence length, tone, habits, what they call people. A small
         narration model voices "clipped, drops articles, calls everyone
         'kid'" far better than "gruff".
     This is the same standard the automated importer's Cast Guide stage
     now holds itself to (`tools/cast_guide.py`) -- read `tools/cast_guide.py` and
     `prompts/importer/cast_relationship.txt` fresh (reference only, never
     run) for its exact current field rules. `--check-campaign` validates
     every entry's `npc`, `source` and chapter gates. (Distinct from
     `relationships`, an unrelated runtime field tracking the PARTY's own
     disposition toward one NPC -- never touch that one.)

     **When the book itself states the relationship** (most of the time,
     for a standalone work or an early book in a series): cite the page,
     same discipline as `notable_quotes`. Never invent a relationship the
     text doesn't support just because two characters share a scene.

     **When this book is a late entry in a long series** (confirmed real
     motivation: a playtester who'd read an entire 19-book series reported
     that NPCs "seemed to have no historic knowledge of... each other" --
     history that genuinely can't come from the one book being imported
     when it spans 18 earlier entries). This is the ONE place in this whole
     skill where reaching outside the book itself is appropriate -- but the
     same non-negotiable discipline as everywhere else in this skill still
     applies, adapted to an external source instead of the book:
       - Use your own web search to find a reputable reference (a
         well-established wiki for the series, a publisher/author page,
         Wikipedia) for a character whose relationships this specific book
         doesn't spell out. Read what it actually says -- don't rely on
         your own pretrained memory of the series, for the same reason the
         rest of this skill refuses pretrained franchise knowledge: it's
         unverifiable and this project has been burned by it before.
       - Only record what the source directly states. If it's vague, keep
         your `description` just as vague -- do not sharpen it into
         specifics the source doesn't give you.
       - `source` is the URL you drew it from, always. An unsourced
         relationship claim is worse than none.
       - Stay spoiler-safe: only include what's already true as of THIS
         book's place in the series -- not a development from a later
         entry the source page also happens to describe.
       - When in doubt, or when nothing reputable turns up about the
         PRE-SERIES history, leave that part out rather than guess -- the
         relationship this book itself shows still gets its entry, with a
         page cite.
     (`tools/import_adventure.py --research-relationships` does an
     automated, best-effort version of this same idea for the deterministic
     import path -- Wikipedia only, review-gated before it ever reaches
     campaign.yaml. Never invoke that tool from within this skill -- the
     hard boundary at the top of this file still applies -- but doing the
     same research yourself, directly, with your own judgment on source
     quality, is exactly the kind of task this skill exists for.)

   - **Encounters** (a list under the location's own `encounters:` key --
     check the schema-reference campaign for the exact nesting; it has
     moved before): `id`, `trigger` (`on_enter`), `once: true`,
     `creatures`/`npc_participant`, `behavior`, `canon_note`. Where the
     source genuinely supports a non-combat resolution, author
     `alt_approach` (`name`/`skill`/`ability`/`dc`/`success`/`failure`) and
     `outcomes` (`decisive_win`/`merciful_or_partial_win`/`loss_or_flight`)
     directly -- see item m below for the confirmed-real failure mode to
     avoid (inventing forced combat the book doesn't support) and
     `failure_forces_combat: false` -- **written INSIDE the `alt_approach`
   block** (beside `dc`), because that is where
   `app/api/combat.py`'s `attempt_alt_approach` reads it; at the
   encounter's own level it is silently ignored and a failed roll still
   starts the fight (found in a playtest).

     **Custom creatures (module mode especially).** An anonymous
     `creatures:` ref resolves against `data/bestiary.yaml` (SRD, ~37
     entries) and, failing that, a generic bandit. A `npc_participant`
     boss otherwise fights with only a CR-scaled generic swing. To make
     the campaign self-contained and give a signature villain real teeth
     (see `BESTIARY_COUPLING.md`):
     - Add a top-level `bestiary:` block for any monster the SRD file
       doesn't cover -- same shape as a `data/bestiary.yaml` entry
       (`name`, `size`, `type`, `ac`, `hp`, `hit_dice`, `speed`,
       `abilities`, `cr`, `attacks: [{name, attack_bonus, damage_dice,
       damage_type}]`, `traits`; optional `damage_resistances`,
       `legendary_actions`, `lair_actions`). Key it by a slug; a boss
       entry keyed to the NPC's own name is picked up automatically.
     - Or attach `combat_profile:` (same `attacks`/`traits`/... fields)
       directly to the boss NPC. The NPC's own profile wins over a
       bestiary match. The live engine uses `attacks[0]` and narrates
       `traits`; multiattack / resistance / legendary-action *math* is
       not modelled yet, but those fields still belong in the file.
     Only author stats the source actually supports (the hp/ac/cr
     story-mode exception extends to these) -- an SRD chassis (vampire,
     adult dragon) plus exactly the powers the text depicts, never a
     franchise stat block from memory.

     **`encounters:` is only for scenes the source stages as an
     *encounter* -- a fight, or a charged confrontation the player steps
     into and must resolve.** A quiet conversation (a briefing, an
     audience, an interview) is NOT an encounter: model it as the
     NPC simply being present at that location with a `talked_to` quest
     stage. Two consequences the engine now enforces:
     - The "who's here" panel paints an encounter's `npc_participant`
       HOSTILE when the encounter reads as combat -- it has `creatures`,
       or violence/threat words in `behavior`/`canon_note`/`situation`/
       `alt_approach.failure`. So a genuinely social `npc_participant`
       encounter with a stray combat word in its prose will wrongly flag
       that NPC as an enemy. Keep social framing free of combat verbs;
       keep hostile framing explicit.
     - **One enemy, one lair.** A named `npc_participant` may anchor a
       combat encounter in exactly ONE location. The importer's
       consolidation pass treats the same fighting NPC in two rooms as a
       fragmentation error and merges them; author it that way from the
       start. A boss's earlier non-fight appearances (narrated backstory,
       a glimpse) are lore or an NPC presence, never a second encounter
       with their name on it.

     Also author `situation` (present-tense, player-safe scene framing --
     the moment right as this encounter is about to begin, shown to the
     player before they choose to engage; distinct from `canon_note`,
     which is GM-only and never shown to the player). Where the source
     text has a real, quotable passage covering this exact moment, also
     author `book_excerpt` (`text`/`citation`) the same way you already
     handle `notable_quotes` -- verbatim wording only, cited via the
     nearest preceding `[PAGE N]` marker (see step 3 above); never write
     one from memory or paraphrase. Leave `situation`/`book_excerpt`
     absent when nothing genuinely fits -- omitting is always safe.

   - **Quests**: name, description, stages (`description`, `advance_when`,
     `order`, `chapter`, `dm_notes`), `rewards`. See items a-l below for
     everything about getting `advance_when`/`order`/`chapter` right --
     this is the single most failure-prone part of the whole file, and
     it's now entirely on you to get right without a scaffolding pass
     checking your work afterward.

     **Every module splits its room text into read-aloud (boxed) text and
     DM-only text; the campaign.yaml split mirrors that exactly.**
     Player-facing = a location `description` and its reusable prose block,
     an encounter `situation` / `book_excerpt`, a quest `description` and
     each stage `description` (shown verbatim as "(Your objective: ...)").
     DM-only = `dm_notes`, `secrets`, `canon_note`, encounter `behavior`.
     A secret the party is meant to discover -- what a hidden item is or
     where it is, a password, which lever, what a locked diary says --
     lives in the DM-only fields and in the prose of the thing that
     reveals it (the `search` branch, the NPC's line, the document's
     text), never in an always-visible field. It is fine for an objective
     to say a hidden thing EXISTS and must be searched for ("a key is
     hidden somewhere on this level -- search for it"); it must not say
     WHAT or WHERE ("...in a towel under the marble bench"). The on-demand
     Hint feature is allowed to draw on `dm_notes`; the standing objective
     is not. `check_campaign_yaml` / `--check-campaign` flags the
     what/where give-aways (`check_player_facing_spoilers`).

   - **`protagonist_starting_equipment`** (story mode, protagonist
     campaigns only): a signature item or two grounded in what the source
     text actually describes the protagonist carrying/using. Leave
     `properties: {}` on each -- real combat stats are backfilled
     automatically at character-creation time from the item's own NAME
     (`app/core/items.py`'s `WEAPON_CATALOG`/`ARMOR_CATALOG`, via
     `infer_item_properties`), so there's nothing to hand-author there. The
     one thing worth getting right: does the name contain a recognizable
     base weapon/armor type ("sword", "dagger", "bow", "leather armor",
     ...)? A purely evocative or compound name with no recognizable type
     inside it still resolves safely to a generic fallback -- never
     breaks anything, just without flavorful stats.

   - **`genre`** (top level) -- REQUIRED whenever the work is not fantasy.
     One of exactly `fantasy` | `historical` | `childrens` | `sci-fi` | `horror` | `modern`. `historical` is a real-world past and `childrens` a children's book: neither has magic, both use old-world money. This picks
     the loot / currency / class-name flavor set
     (`app/core/genre_catalog.py`, `app/core/loot.py`) and nothing about
     combat math. The engine defaults to `fantasy` and, if this key is
     absent, falls back to a one-shot LLM classification at load time that
     can silently mis-fire (a failed call caches `fantasy` permanently) --
     so a spy thriller, a near-future SF story, or a haunted-house piece
     that omits this ends up offering the player Fighter/Wizard. Always
     set it explicitly. A story with no supernatural or futuristic element
     is `modern`.

   - **`character_classes`** (top level, story mode) -- a list of
     `{archetype, name, description}` giving this story's own display
     names for the engine's mechanical class archetypes. `archetype` MUST
     be one the engine knows (see the schema-reference campaign and
     `app/core/genre_catalog.py` -- e.g. for `modern`: Operative, Enforcer,
     Tech Expert, Specialist, Saboteur); `name`/`description` are the
     book-flavored labels the character-creation form shows. Author five
     or so, grounded in the kinds of people the source actually depicts
     (a case officer, a contractor, an analyst). Without this block the
     form falls back to the bare genre archetype names.

   - **`chapters`** (top level, story mode): a flat ordered list of
     chapter-title strings when the source has real internal divisions
     (numbered sections, titled parts). Each location and each quest stage
     then carries a `chapter:` string that must match one of these exactly.
     Optionally `chapter_starting_locations:` -- a `{chapter-title:
     location_id}` map that teleports the character to a chapter's opening
     scene when its marker is reached (use it wherever a section break is a
     real scene jump). See the schema-reference campaign and item h.

     `chapter_transitions: {chapter title: note}` -- a short recap shown on
     the chapter-transition screen when the story jumps INTO that chapter
     past chapters the player doesn't play (a POV chapter without the
     protagonist, a time skip). Without one the player sees only "Chapter
     N, "Title", passes without you." Write each from the skipped pages
     themselves: what happened, in a few plain sentences, nothing beyond
     that point in the book. A full novel can have dozens. The checks in step 6
     list every jump that has none.

   - **The protagonist, and the player who becomes them** (story mode). A
     story-mode campaign is played two ways, and both must work:
       1. **The player plays the protagonist.** Character creation offers
          it (`protagonist_source_name`). The protagonist's NPC record is
          absorbed into the player's character, and the character sheet is
          pre-filled from it: `personality`'s traits/ideals/bonds/flaws,
          plus `history`, `goals` and `secrets` (`app/api/campaigns.py`'s
          `get_protagonist_suggestion`). So write the protagonist's
          `personality` as the four-part mapping, not a single string -- a
          string fills only "traits" (`app/core/text.py`'s
          `coerce_personality`). `bonds` is where their people go, as the
          book states them ("Dana Reyes, his partner, and Dana's
          daughter Anna; Ruth Okafor, who recruited him"). Narration TTS
          picks a voice's gender from the pronouns in this text, so keep the
          protagonist's own pronouns the ones that appear ("his partner",
          not "her daughter"). Write all of it as they stand at the start of
          the story. In this mode, what makes the world feel familiar is
          every OTHER NPC's relationship entry naming the protagonist, with
          `address_as`: the narrator reads those. The protagonist's own
          entries leave with their NPC record.
       2. **The player is a newcomer**, and the protagonist stays an NPC in
          the world. Then the protagonist's own `known_relationships` (how
          they see everyone else) are what the narrator shows when they share
          a scene, and `story_hook` is how the newcomers come in.
     **`story_hook`**: a short, grounded reason new player characters enter
     this specific story, consistent with its actual opening -- for mode 2.
     It is also the read-aloud opening of the paper-module export.

   - **`discovered: false` + a matching `reveal_quest`/`reveal_lore`
     reaction**, for any quest/lore entry the story genuinely gates behind
     actually finding it out in-fiction, rather than the protagonist
     already knowing it from page one. Leave the default (`discovered:
     true`, fully visible) for everything else -- don't invent a discovery
     gate that isn't really there just to use the mechanic.

6. **Validate what you've written.** Finish with a real, automated check,
   not just a manual read-through:
   `venv/bin/python tools/import_adventure.py --check-campaign
   campaigns/<name>` -- one of the named exceptions to the "never execute
   import_adventure.py" boundary listed under Boundaries. It's safe for the same reason: `--check-campaign`
   only loads the already-written `campaign.yaml` and calls
   `check_campaign_yaml`, a read-only cross-reference checker with zero
   Ollama calls and zero mutation -- it was written specifically for this
   skill's own use case (see its docstring: hand-augaromong had no reusable
   way to check the result without also triggering `validate_and_fix`'s
   mutating auto-repair, which assumes it owns the campaign dict). Not a
   substitute for the manual read below -- it only catches cross-reference
   and chapter-coverage problems, nothing about grounding or prose
   quality -- but it costs nothing and has caught real problems live
   (2026-09-22: found a chapter-lock coverage gap in each of two existing
   gold campaigns this way). A finding isn't automatically a bug to fix,
   though -- check whether the flagged chapter/location is a deliberate
   design (e.g. an epilogue chapter reusing an already-unlocked location
   via `chapter_starting_locations`, or a chapter-dense book where several
   consecutive chapters share one scene) before changing anything; forcing
   a location's `chapter:` tag to satisfy the checker can break an
   earlier, correct unlock.

   Then run the hand-import checks against the book:

   ```
   venv/bin/python tools/claude_import_checks.py campaigns/<name> \
       --out campaigns/<name>/_claude_import/checks.md
   ```

   `--source` defaults to `campaigns/<name>/_claude_import/fulltext.txt`; a
   PDF works too, with `--start-page`/`--end-page`. It's a separate,
   read-only script that never imports `import_adventure.py` (a named
   exception under Boundaries). It reports:
     - every `notable_quotes` text and `book_excerpt` that isn't word for
       word on its cited page. "joined" means stitched across a speech tag
       or an ellipsis, every word the book's own: acceptable. "wrong page",
       "not verbatim" and "not found" are errors -- fix the text or the
       page. Run on an earlier gold campaign, it found a quote cited one page early:
       small, real, and invisible to a read-through.
     - **stranger risk**: every NPC in a chapter's opening scene with the
       protagonist and no relationship entry the narrator would show. The
       target is 0. Even "they have never met" is information; without it
       the narrator guesses.
     - NPCs with no `history`, and NPCs who speak on the page without a
       `voice`.
     - chapter jumps with no `chapter_transitions` note.
     - names the book repeats that aren't in the cast: a missing character,
       or a place or organization to ignore.
   Exit status 1 means something needs attention.

   If the book already has a campaign (an earlier gold, or an automated
   import), `venv/bin/python tools/compare_campaigns.py <reference>.yaml
   <candidate>.yaml` shows the structural differences: scenes, cast
   placement, fights, the quest spine. The first file is the reference the
   second is scored against: an earlier gold goes first; against an
   automated import, yours does. Optional; also a named exception.

   Beyond those automated passes, manually validate everything else --
   there is no automated pass checking most of this, so this step is not
   optional. Read `tools/import_adventure.py`'s `validate_and_fix` fresh
   (reference only, never run) for the exact current list of checks; as of
   this writing it covers, in order:
   - Every location connection target is a real location id.
   - Reciprocal connections exist both ways where geometrically sensible
     (north ↔ south, up ↔ down, etc.) -- get this right yourself as you
     write each location's `connections`, rather than writing one-way
     links and hoping something fixes it later.
   - `starting_location` resolves to a real location id.
   - Every NPC's `location` is a real location id -- an NPC with a blank
     or invalid location can never appear in `npcs_here` and becomes
     permanently unreachable. If an NPC is only ever mentioned in
     exposition and never physically staged anywhere in the text, leave
     them out of `npcs` entirely rather than placing them somewhere
     arbitrary -- a narrative-only character dumped into the starting
     room to avoid leaving them unplaced is worse than not including them
     (confirmed real: this exact mistake put two characters who are only
     ever discussed, never present, into the very first room of the
     game).
   - Every quest stage's `chapter` (if set) matches a real declared
     chapter title.
   - Every encounter's `npc_participant` matches a real NPC's name
     exactly.
   - Every anonymous-creature encounter (`creatures:`, no
     `npc_participant`) names a real, resolvable threat -- not an invented
     stock name.
   - `protagonist_name` (if set) matches an NPC in the file exactly.
   - No location has a blank `description`.
   - No quest stage is pre-marked `completed: true`.
   - Every recurring NPC has `known_relationships` (at least to the
     protagonist, whenever they share a scene), a `history` and, when they
     speak on the page, a `voice` -- and each relationship's `npc` names a
     real NPC, its `since_chapter`/`later` gates name real chapters.

7. **STORY MODE ONLY -- author the story progression fields by hand.**
   Read `tools/import_adventure.py`'s `scaffold_story_progression` fresh
   (reference only, never run) for the exact current algorithm; the
   principles it encodes, which you now need to apply yourself while
   writing each stage/NPC/location, are:

   Everything below was learned by playing two imported campaigns and
   watching them stall. Each item is a real failure, not a style
   preference.

   a. **Author `advance_when` for every stage.** A stage with no trigger
      can never complete, so the hint repeats that objective forever and
      the story-point badge freezes. Shape: `{location: <id>}` /
      `{talked_to: <NPC>, topic: <keyword>}` / `{has_item: <name>}` /
      `{chapter: <title>}` / `{location: <id>, encounter: <encounter id>}`.

      `topic` is matched as a SUBSTRING of what the player types, so use
      the bare distinctive keyword (`glasses`, not `my glasses`) -- the
      follow-up links the UI generates say "your glasses", and an exact
      key would never match.

      If a stage's text genuinely names nothing real to trigger on (no
      resolvable location, NPC, item, or chapter) -- don't invent one. A
      wrong trigger is worse than a missing one: it can advance the story
      past a beat the player never played, or gate it on something
      unreachable. Either find real grounding in the text, or drop the
      stage.

   b. **Triggers must be DISTINCT within a quest.** Two consecutive
      stages with the same trigger let a player standing still burn both,
      one per turn, without doing anything.

   c. **`order` must ASCEND with stage index inside each quest.** The
      game only ever offers a quest's stages from its own current stage
      onward, so a stage ordered before its predecessor is unreachable
      forever. Across quests, interleave freely -- that is what makes the
      story read as one sequence rather than N checklists.

   d. **Order every stage against the MAP, not just the narrative.**
      Determine each stage's anchor location (where its `advance_when`
      resolves -- directly for a `location`/`{location, encounter}`
      trigger, or via that NPC's own `location` for a `talked_to`
      trigger), then assign `order` so it ascends in step with that
      location's position in the walkable chain you built in step 5. A
      quest whose stages got authored out of narrative order must still
      end up map-ordered, or a player can walk straight past an early
      beat's location toward a later one with nothing stopping them (soft
      nudge only -- progress itself can't be corrupted by wandering, since
      the game only ever checks the single earliest incomplete beat
      globally, but a coherent order still matters for the story reading
      right and for items k/l below to gate correctly). Where two NPCs
      could both answer a beat, prefer the nearer one on the chain.

      Also order locations WITHIN a single chapter's own span in the
      chain to match: the one an early beat needs should sort before one
      only a later beat (or none) needs -- confirmed live: several
      locations sharing one chapter tag unlock simultaneously, and with
      no ordering enforced among them a player can walk straight past the
      location an early quest needs into one describing a much later
      event.

   e. **Check each stage's TEXT against where its trigger sends the
      player.** "Survive the night raid on the shelters" while directing
      to the Platform reads as the game being broken. If they cannot
      agree, the stage text is usually the thing to trust -- fix the
      trigger, not the words.

   f. **Every `talked_to` NPC must have a real, non-blank `location`.**
      Covered by step 6's validation, called out again here because it's
      specifically what makes a `talked_to` trigger satisfiable at all.

   g. **Place NPCs where their own recorded text says they are.** One
      import put an officer whose text says he arrives by boat from the
      sea in the most remote inland location on the map, off every route.

   h. **Chapters advance on BEATS, not locations, and HARD-LOCK
      movement.** Tagging locations for advancement alone cannot work for
      a book that returns to the same place in most of its chapters. Only
      a quest stage's own `chapter:` field moves the marker -- arriving
      somewhere never does, on purpose: a location tagged with a chapter
      is physically locked (`app/world/chapters.py`'s
      `location_chapter_lock`) until that chapter's marker is reached, so
      letting arrival itself unlock it would be circular. Chapter tags
      must ascend monotonically with `order` -- the marker is a
      high-water mark. This is exactly why complete per-location chapter
      tagging (step 5) is load-bearing, not cosmetic: an untagged
      location is simply never protected by the lock.

      Chapter transitions can also relocate the player: if you author
      `chapter_starting_locations` (a mapping of chapter title → the
      location the game moves the character to the moment that chapter's
      marker is reached, since a book's chapter break is often a genuine
      scene jump), pick the location that's actually where that chapter
      opens in the book, not just the earliest-chain-position location
      that happens to carry the tag.

   i. **`discovered: false` does not hide a quest from the story spine.**
      It controls the Quests panel only. The hint and the progression
      engine both read every quest regardless, and they must, or they
      gate on different beats and the story becomes unwinnable.

   j. **NPC presence is beat-gated -- author `present_from_order` for
      any NPC whose story relevance starts later than the campaign's
      opening.** A strict per-location lock keyed to beat order was
      tested against real campaign data and found to deadlock outright: a
      location an EARLIER beat needs can sit physically AFTER one only a
      LATER beat needs on a linear map, so locking the later one can
      permanently stall the earlier one forever. Gating NPC presence
      instead sidesteps this, since it never touches the map's own
      topology. Set `present_from_order` to the EARLIEST `order` value
      among EITHER a `talked_to` stage that names this NPC OR a
      `{location, encounter}` stage whose encounter's own
      `npc_participant` names them, whichever is earliest -- the
      encounter half matters just as much as the dialogue half, because
      nobody "talks to" a monster: confirmed real, a monster boss whose
      only story relevance was an on_enter encounter's `npc_participant`
      (never a `talked_to` target) sat calmly in the room's NPC list from
      the very start of a campaign, indistinguishable from an ordinary
      present NPC, even though its own encounter hadn't triggered yet.
      Leave it unset for an NPC who is genuinely present from the
      beginning. If an NPC legitimately IS present the whole time but
      only picks up a `talked_to` trigger late (an unrelated later
      errand), don't set `present_from_order` for them at all -- the
      field means "not physically here yet," not "hasn't been talked to
      yet."

      Since you're setting this by hand at augaromong time, there's no
      separate staleness risk the way a scaffolding pass has (nothing
      computed it earlier that could go stale) -- but if you go back and
      reorder stages or add a new encounter after already having set
      `present_from_order` values, re-check that they still reflect each
      NPC's actual earliest trigger.

   k. **A LOCATION's own text is beat-gated too, for stages the NPC gate
      (item j) can't cover.** A stage anchored on a bare `{location: ...}`
      trigger has no NPC for item j's gate to hide, so reaching that
      location early would otherwise still expose its real
      description/dm_notes/prose ahead of the beat that references it.
      Set `present_from_order` on a location to the EARLIEST `order`
      among the bare-location stages anchored there -- deliberately don't
      set it for a location only ever reached via a `talked_to` stage,
      since that NPC being hidden already covers it, and tagging the
      location too would risk masking a hub's plain, non-spoiler
      description for a place the player legitimately passes through
      earlier.

   l. **Review every quest for fragmentation before finalizing order.**
      A book covered chunk-by-chunk tends to produce several
      near-duplicate quests for one story beat if you're not actively
      watching for it as you go -- one prior import produced 21 quests /
      43 stages where the story has about 7 / 21, with seven separate
      variations on "investigate and deal with the monster." Consolidate
      as you write rather than after the fact: when a new passage clearly
      continues a quest you already started, add a stage to the existing
      quest instead of creating a new one. Take stage text VERBATIM from
      the source's own words where possible, not a rewritten summary.
      Check whether a quest name you're about to rename/merge is
      referenced elsewhere (an item's `completes_quests`, a
      `reveal_quest` reaction) and keep those names in sync.

   m. **Ground every encounter's `alt_approach.failure` text in what the
      source actually depicts, and use `failure_forces_combat: false`
      when it shouldn't force violence the book doesn't support.**
      Confirmed real: a diplomacy failure's text had an NPC "order the
      guards to seize the party, initiating combat" -- directly
      contradicting that very same encounter's own `canon_note`, which only
      said the scene "could escalate... if the party pushes the issue,"
      never that the NPC initiates violence unprompted on a failed
      persuasion roll.
      Before writing `failure`, ask: does the book actually support this
      specific NPC turning violent here, or is a hostile-but-non-violent
      response (stonewalling, denied access, a worse political position,
      guards escorting the party out without a fight) the more honest
      read? When it's the latter, write `failure` as that real
      non-violent consequence and set `failure_forces_combat: false` inside the `alt_approach` block
      alongside it -- a real field `app/api/combat.py`'s
      `attempt_alt_approach` honors at runtime (defaults to
      true/forces-combat when the field is absent, so this is purely
      additive -- every encounter you don't set it on behaves exactly as
      it always has).

8. **Offer, don't unilaterally run, an end-to-end playtest** against a
   fresh isolated copy of the new campaign before the user takes it into
   real play -- same methodology as `PHASES.md` Phase 50 onward (dialogue
   vs. book fidelity if a source book exists, search, pickup/drop, combat,
   quest-puzzle resolution), always against an isolated test campaign,
   never an existing live one.

   For a STORY-mode campaign the fastest real check is `python
   tools/playtest_hints.py --campaign-id <id>` -- one of the named
   exceptions under Boundaries, since `playtest_hints.py` is a separate script that plays an
   already-loaded campaign through the running app's own API, not a call
   into the import tool. It plays the campaign by following its own hints
   and halts on the first beat it cannot satisfy. Every "I cannot
   progress" report so far has had a different cause -- an undiscovered
   quest, a speech phrasing that was not recognised, a conversation
   partner that was never recorded -- and each was invisible until someone
   hit it in play.

## Lessons from real playtests (apply to every setting)

These were found by real play of a hand-authored campaign. They hold for a
ship, a castle, a town or a dungeon alike; fix them at augaromong time.

1. **No "unseen observer" scenes.** Never make rooms or exits for scenes the
   protagonist is not in. Put anything the story needs from those scenes in
   `chapter_transitions` (grounded in the book), as a scene-change note.
2. **A fixed, mostly linear map.** Rooms are connected as the places really
   are, walkable freely, with few exits each (about 6 or fewer; a hub with a
   dozen exits is confusing). Show only what is visible from where the player
   stands. Never invent a room just to hold people.
3. **Placement rules, any locale.**
   - Each NPC is in exactly one location at any moment, never two in the
     same scene.
   - Every NPC who is part of a scene has a real location id; nobody is
     "somewhere nearby" or unplaced. People off-stage get a place too (a
     holding room, their quarters, their post).
   - NPCs move only where the book moves them (`location_by_chapter`,
     `scene_locations`); nobody lingers in a scene they have left.
   - Only a person who can stand in a room is an NPC. A ship, a vehicle, a
     building, an AI that is only a voice (a ship's computer that is
     the ship itself) is not: put it in the room's prose, a `glossary` / lore
     entry and the protagonist's own entry, and give its lines to the
     scene's `book_dialogue` / `staging`. The checker's "Placement and map"
     section flags a cast entry that reads this way.
4. **`book_dialogue` on every talk stage.** The book's own lines for that
   exchange, word for word, with the speaker named, and a `Note:` where the
   book gives the exchange to others. Verify each quote against the source
   text; do not paraphrase or invent speech.
5. **Protagonist class.** Add a `character_classes` entry that fits the
   story's role (e.g. Captain) and make it the default for the protagonist.
6. **Music.** For a campaign with a `music/` folder, add a `music:` block:
   `default`, `combat`, per-room `locations`, and a `credit` line. Pick
   tracks that fit the genre, with a license that allows redistribution
   (record it in `music/SOURCES.md`).
7. **About box and cover.** Set `author` and `author_url` (shown as a link),
   and ship a cover image if the author allows it.
8. **Pronunciation.** If the book uses words a text-to-speech voice mangles
   (invented terms, "mech"), add a top-level `pronunciations:` map to the
   campaign (a respelling, or `{piper: IPA, kokoro: respelling}`). It is per
   campaign; the engine has no global list any more.
9. **No spoilers, no mechanics talk.** Objectives never reveal their own
   solutions; nothing the player reads may expose game instructions.

`tools/claude_import_checks.py` now reports items 2, 3, 4, 6 and 7 under
"Placement and map" and "Packaging", and the rules below under "Player
orientation". The automated importer applies items 1 and 3 itself (its
"Observer Scenes" and "Player Orientation" stages, `tools/story_shape.py`
being the shared reading of which rooms are observer scenes).

## Player orientation (found by watching real players, mostly children)

Early hand imports needed about 40 post-import fixes, and one a full rewrite; nearly all
were one of these. Author them in from the start. The player is a school-aged
child who has not read the book, and confusion is always the campaign's fault.

1. **Every objective names where to go.** Each stage `description` names the one
   place, person or item the step is about, by the exact name the player sees.
   "Find a shop that sells candy" fails (which shop?); "Buy candy at the Corner
   Bodega" works. Never "the observatory" when three exist, never "down the
   hall" when the room has no hall. A destination reached through several rooms
   is named, and the Hint gives the route.
2. **Room names are unique and specific.** Never two rooms with the same name
   ("Common Room" twice), and never a name that is only a kind of room
   ("Hall", "Kitchen"). Two places that share a last word ("Temple Observatory",
   "Sun Observatory") must be told apart in every objective by
   their full name.
3. **Everything an objective asks for exists.** A `has_item` step names an item
   that something supplies: a `spawn_item` reaction, an NPC hand-over, loot, or
   starting gear. If the objective says "take the hot chocolate", the room or
   NPC has it. Say who has it and where.
4. **The NPC an objective names is where the objective says.** "Where's my
   partner?" must find the partner in that room at that chapter.
5. **A `nudge` (and `hint_more`) on every puzzle, barrier, trap or fight room.**
   `nudge` is one or two plain sentences telling a child what to try here
   ("Grab the vine and tug it to check it holds, then swing across"); `hint_more`
   is the plain answer, shown from the third Hint at the same objective. They are
   location-level fields, written in the room's own entry.
6. **A `glossary` for words the book coins** (titles, places that read as people,
   invented terms: "Son of the River", "the High Pass"): a list of `{terms: [every way
   the story says it, lowercase], means: "a plain, kid-friendly sentence or two"}`.
   The narrator hands the matching entries to a player who asks.
7. **Fire that already happened is not a fire that is burning.** Describe the
   state the player will find on arrival, not the state at the moment the book
   narrates; and a hazard that "may" happen is not one that is happening.
8. **Scene-specific lines stay out of an NPC's `voice`.** Anything that belongs to
   one scene goes in that stage's `staging` / `book_dialogue`, or the narrator
   plays a later scene early.

## Stage variety and scene control (from a full rewrite)

A story that is only "talk to X, then talk to Y" is dull to play and a book is not
shaped that way. Where the book supports it:

- **Evidence steps.** An item the player finds, reads or is handed: a stage with
  `advance_when: {has_item: <name>}` and a `spawn_item` reaction that puts it in
  the right room at the right time (`{type: spawn_item, location, name,
  description}`, fired when the story reaches a chapter, as in a gold campaign's
  `reactions:`). The report or letter's own text is the item description. The
  engine marks a spawned item as story evidence itself, so the narrator cannot
  invent a second copy or move it.
- **A case file.** For a mystery, each clue is a `discovered: false` lore entry
  opened by a `reveal_lore` reaction on the step that finds it.
- **A countdown.** Where the book gives a deadline, a `schedule_event` reaction
  (`in_minutes`) at the step that starts it.
- **`min_exchanges: N` inside `advance_when`** for a conversation that should not
  end on the first line (a confrontation, an interview).
- **`staging:` on a stage.** Two or three sentences: what the scene feels like,
  who is in it and what each wants, and **the exact moment it ends** ("This scene
  ends the moment Paul reports Boone locked in the lead. Do not have Paul set the
  course; that happens in a later scene."). Grounded in the page, like all else.
- **Quests appear in order.** Only the first quest is discovered at the start;
  later ones open as the one before finishes, so the Quests panel never spoils.
- **`narrator_tools_off:`** (a list such as `[reveal_clue, npc_attitude]`) turns
  off narrator tools that would hand out or reshuffle things the campaign
  controls itself.
- The automated importer now drafts most of these (its "Story Polish" stage), checked against the book; a hand
  import should reach the same bar by its own reading.
- **Art and voice packaging** when the campaign ships art: `art_style`,
  `art_portrait_style`, `art_negative`, and per NPC `physical_description` and
  `attire_by_context` (see `tools/cast_guide.py`), drawn only from what the book says.

## Pictures and music

Once the campaign passes its checks, finish it with one command (it makes no
model calls to the narrator and never runs an import):

```
venv/bin/python tools/finish_campaign.py <name>
```

It re-runs the checks, draws the pictures (when `tools/setup_art.py` has been
run) and downloads credited music. Downloading and drawing take time and disk
space, so tell the user before the first run. Look at every picture yourself
and redraw any that do not match the book (`tools/scene_art.py ... --force
--npcs "Name"` or `--locations <id>`).

## Definition of done

Don't call a campaign finished -- and never call it gold -- until every
line holds, or you've told the user which one doesn't and why:

- [ ] `--check-campaign` is clean, or every finding is a deliberate design
      you can name.
- [ ] `claude_import_checks.py`:
      - every quote and book excerpt is verbatim or joined, on its cited
        page;
      - stranger risk is 0;
      - every NPC who speaks has a `voice`, and every recurring NPC has a
        `history`;
      - every chapter jump has a transition note, or you've decided the
        bare "passes without you" is right;
      - every repeated name it lists is a place or organization, a
        narrative-only mention, or now in the cast.
- [ ] Every location has a `chapter` tag (when the book has chapters) and a
      full prose block with no people, loot or events in it.
- [ ] Every NPC the book moves has `location_by_chapter` or
      `scene_locations`; nobody is pinned to a scene they've left.
- [ ] The checker's "Placement and map" and "Packaging" sections are clean,
      and the lessons above all hold (no observer scenes, one place per NPC
      per scene, `book_dialogue` on every talk stage).
- [ ] The checker's "Player orientation" section is clean: unique, specific room
      names; every objective names its place, person or item and none is
      ambiguous; every item asked for is supplied; every puzzle, barrier or fight
      room has a `nudge`. Any `Advice:` line there (no evidence steps, no
      `staging`, no `glossary`) is answered or consciously declined.
- [ ] Every recurring NPC has a `known_relationships` entry for the
      protagonist, with `known_before_story` right and `address_as` wherever
      the book shows it. Relationships that form or change mid-book are
      gated with `since_chapter` / `later`.
- [ ] The protagonist's `personality` is the four-part mapping, with
      `bonds` naming their people.
- [ ] Every quest stage has an `advance_when`, and `order` ascends within
      each quest and against the map (step 7).
- [ ] `genre` is set if the work isn't fantasy, and `name:` is distinct
      (`(Gold Standard)` for a gold campaign).
- [ ] `_claude_import/progress.md` says the import is complete, and you've
      offered the user a playtest (step 8).

## Boundaries

- **Zero Ollama calls, zero API calls, ever, for any part of this
  skill's own workflow.** Not the local model, not the Anthropic API --
  that combination was a considered and rejected alternative.
- **Never execute `tools/import_adventure.py`, in whole or in part** --
  except the named exceptions below. No other CLI invocation
  (`--from-extracts` or otherwise), no importing its functions into a
  script as a library, no matter how deterministic or read-only that
  function is. Everything else in it is reference documentation ONLY,
  read with the Read/Grep tools, never run.
  1. `tools/playtest_hints.py` in step 8 -- a genuinely separate script
     that plays an already-loaded campaign through the running app's own
     API, not a call into the import tool.
  2. `tools/import_adventure.py --check-campaign <dir>` in step 6 -- the
     ONE flag on the import tool itself that's safe to run: it does
     nothing but load the campaign.yaml already on disk and report
     cross-reference problems, with zero Ollama calls and zero mutation.
     It also writes `checks.md` (the hand-import checks and the Definition
     of done) beside the campaign -- a report, never a change to the
     campaign. No other flag or code path in this file is covered by this
     exception.
  3. `tools/claude_import_checks.py` in step 6 -- a separate script that
     reads the campaign and the book and reports. Zero model calls, zero
     mutation, and it never imports `import_adventure.py`; a test
     (`tests/test_claude_import_checks.py`) enforces that.
  4. `tools/compare_campaigns.py` in step 6 (optional) -- scores one
     campaign.yaml against another. It borrows two pure name-similarity
     helpers from `import_adventure.py` and runs nothing else: no model
     calls, no mutation.
- Never target the user's live/actively-played campaign (e.g. their
  current playthrough) or any other existing campaign as the import
  destination unless the user explicitly names it. Don't pin this to a
  specific campaign id -- campaign ids in this app are not stable across a
  session (a campaign gets deleted and recreated routinely during
  testing/fixing work, confirmed to have happened many times over in a
  single session), so a hardcoded id here would already be wrong by the
  time you read it. If genuinely unsure which campaign is the user's live
  one, ask rather than guess from an id.
- Don't hand-invent game stats/structure for `module` mode -- extract only
  what's stated, never invent; story mode inverts that specifically for
  hp/ac/cr, same as an ordinary automated import would, but that's a
  narrow, deliberate exception, not license to invent prose/mechanics
  elsewhere. When in doubt anywhere in this file, leaving something
  sparse or absent is always the safer choice over inventing it.
