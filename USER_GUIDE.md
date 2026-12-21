# Amelia Project — User Guide

## Table of Contents

1. [Getting Started](#1-getting-started)
2. [The Interface](#2-the-interface)
3. [Starting Your First Session](#3-starting-your-first-session)
4. [Playing the Game](#4-playing-the-game)
5. [Combat](#5-combat)
6. [Character Systems](#6-character-systems)
7. [Memory and World Navigation](#7-memory-and-world-navigation)
8. [Building Campaigns from Web Content](#8-building-campaigns-from-web-content)
9. [Making a campaign from a book](#9-making-a-campaign-from-a-book)

---

## 1. Getting Started

### Prerequisites

| Requirement | Notes |
|---|---|
| Python 3.11+ | [python.org](https://python.org) |
| Ollama | [ollama.ai](https://ollama.ai) — runs the local AI |
| A modern browser | Chrome, Edge, or Firefox |

### Install Ollama and pull the required models

After installing Ollama, open a terminal and run:

```bash
ollama pull gemma4:e2b         # The narrative model (primary DM brain)
ollama pull nomic-embed-text   # Semantic memory embeddings
```

Both are required. The app will start without them, but narrative actions and memory search will fail until they are available.

### Install Python dependencies

```bash
pip install -r requirements.txt
```

### Configure (optional)

Open `config.yaml` to adjust settings:

```yaml
app:
  host: "127.0.0.1"   # Change to 0.0.0.0 to expose on your network
  port: 8000
  debug: false

ollama:
  base_url: "http://localhost:11434"
  model: "gemma4:e2b"           # Swap to another Ollama model if preferred
  embed_model: "nomic-embed-text"
  timeout: 180                  # Seconds to wait for LLM response
  temperature: 0.8              # Higher = more creative DM narration

campaigns_path: "campaigns"    # Folder the template loader scans
```

### Start the server

```bash
python main.py
```

Open your browser to **http://localhost:8000**. The server logs to `logs/dnd.log` and the console.

The small coloured dot in the top-right corner of the interface shows Ollama connectivity:

- **Green** — Ollama is reachable and the model is ready.
- **Red** — Ollama is not running or the model is not available. Start Ollama and the dot will refresh automatically every 30 seconds.

---

## 2. The Interface

The screen is divided into three columns with a top bar.

```
┌─────────────────────────────────────────────────────────────────┐
│  🐉 Amelia Project  [Campaign Name · Session N]  [Campaigns]     │  ← Top bar
├──────────────┬──────────────────────────────────┬───────────────┤
│              │                                  │  Quests       │
│  Character   │       Chat Log                   │  Spells       │
│  Sheet       │   (DM narration appears here)    │  Items        │
│              │                                  │  NPCs         │
│  Health      ├──────────────────────────────────┤  Memory       │
│  Combat      │  [d4][d6][d8][d10][d12][d20][d100] [Custom]     │
│  Stats       │  ┌──────────────────────────────┐ [Send]        │
│  Conditions  │  │ Describe your action…        │               │
│  Exits       │  └──────────────────────────────┘               │
└──────────────┴──────────────────────────────────┴───────────────┘
```

### Left sidebar — Character Sheet

| Section | What it shows |
|---|---|
| **Character** | Name, Race/Class/Level, XP earned |
| **Health** | Animated HP bar with current/max. Bar turns gold below 50%, red below 25% |
| **Combat** | AC, Speed (ft), Proficiency bonus, current Location |
| **Ability Scores** | STR/DEX/CON/INT/WIS/CHA scores with modifier |
| **Conditions** | Active conditions (Poisoned, Stunned, etc.) shown as red badges |
| **Exits** | Clickable direction buttons for the current location |

### Center — Chat and Input

The chat log shows three message types:
- **Dungeon Master** (gold left border) — the AI's narrative response
- **You** (right-aligned) — your action as typed
- **System** (centered, italic) — game events like rolls, level-ups, errors

The **dice row** provides one-click rolls for standard dice. The custom field accepts any notation: `2d6+3`, `1d20`, `4d6`.

The **action input** is a resizable text area. Press **Enter** to send, **Shift+Enter** for a new line.

### Right sidebar — Tabs

| Tab | Contents |
|---|---|
| **Quests** | Active quests with stage checkboxes |
| **Spells** | XP progress, spell slot pips, known spells and cantrips |
| **Items** | Inventory with Equip/Use buttons |
| **NPCs** | All NPCs in the campaign with HP and alignment |
| **Memory** | The DM's semantic memory — events, decisions, lore, NPC notes |

---

## 3. Starting Your First Session

### Step 1 — Open the Campaigns modal

Click **Campaigns** in the top bar. You will see:
- A grid of any campaigns already created.
- A **Load Campaign Template** section showing templates from the `campaigns/` folder.
- A **Create New Campaign** form at the bottom.

### Step 2 — Load a template or create a campaign

**Using the built-in template:**
Click **The Sunken Tomb of Valoria** under Load Campaign Template. The template loads all locations, NPCs, and quests into the database instantly and opens the character selection screen.

**Creating a blank campaign:**
Fill in the form fields:

| Field | Description |
|---|---|
| Campaign Name | The title shown in the top bar |
| Setting | World setting (Forgotten Realms, Eberron, Homebrew, etc.) |
| Description | Shown in the campaign card |
| DM Tone | Controls the AI's narration style (see below) |

**DM Tone options:**

| Tone | Style |
|---|---|
| Serious / Dark Fantasy | Immersive, dramatic, detailed descriptions |
| Light / Humorous | Playful with comic asides |
| Tactical / Minimal | Combat-focused, concise narration |
| Chaotic / Unpredictable | Random events, wild twists |
| Horror / Gothic | Atmospheric dread, slow-burn tension |

### Step 3 — Select or create a character

After choosing a campaign you will see the character selection screen.

**Selecting an existing character** — click any character card.

**Creating a new character:**
1. Click **New Character**.
2. Fill in Name, Race, Class, Background, and Alignment.
3. Set ability scores using one of three methods:
   - **Manual** — type directly into the STR/DEX/CON/INT/WIS/CHA fields.
   - **Roll 4d6 Drop Lowest** — click the button; the server rolls and fills the fields.
   - **Standard Array** — fills in 15/14/13/12/10/8 in order.
4. Click **Create Character**.

> **Tip:** Class matters. Wizards, Clerics, Druids, Bards, Sorcerers, Warlocks, Paladins, and Rangers have spell slots tracked in the Spells tab. Fighters, Rogues, Barbarians, and Monks do not.

### Step 4 — Play begins

A session is created automatically. The top bar updates to show the campaign name and session number. Your character sheet populates, and the action input is ready.

---

## 4. Playing the Game

### Writing actions

Type naturally. The DM interprets free-form English:

```
I look around the tavern and try to catch the innkeeper's eye.

I search the body of the fallen guard for keys or anything useful.

I ask Marta if she has seen any strangers passing through recently.

I try to pick the lock on the iron door.

I cast Detect Magic and scan the sarcophagus.

I equip my longsword and shield.
```

You do not need to follow a rigid syntax. The AI determines whether your action requires a dice roll, resolves combat, updates world state, or is purely narrative.

### Common action patterns

| Intent | Example phrasing |
|---|---|
| **Explore** | "I search the room", "I examine the chest", "I look for traps" |
| **Move** | "I go north", "I head to the tavern", "I walk toward the ruins" — or click an Exit button |
| **Talk** | "I speak to Edric", "I ask the guard about the missing villagers" |
| **Interact** | "I open the door", "I pull the lever", "I light a torch" |
| **Attack** | Use the Combat system (see Section 5), or describe: "I draw my sword and attack the skeleton" |
| **Cast spell** | "I cast Fireball at the group of goblins", "I use Healing Word on myself" |
| **Use item** | "I drink the healing potion", "I equip the chainmail" — or click a button in the Items tab |
| **Rest** | Click **Short Rest** or **Long Rest** in the Spells tab |

### The dice roller

Click any die button to roll it immediately. The result appears in the chat log with a critical/fumble colour if the d20 hits 20 or 1.

For the custom field, enter any standard notation and press **Enter** or click **Roll**:

```
2d6+3      Roll 2d6 and add 3
4d6        Roll 4 six-sided dice
1d100      Percentile roll
3d8-2      Roll 3d8 minus 2
```

### Reading the response

The DM's response streams word-by-word in real time (you will see a blinking cursor while it is generating). After the response finishes, your character sheet refreshes automatically to reflect any HP changes, new conditions, or location changes.

### Navigating the world

The **Exits** panel in the lower-left shows clickable direction buttons for your current location. Clicking one sends a movement action automatically. You can also type movement commands in the chat.

### Quest tracking

The **Quests** tab shows all active quests and their stages. Check a stage checkbox to mark it complete. Unchecking re-opens it. Quest stage advancement is tracked per-campaign.

---

## 5. Combat

### Starting a combat encounter

1. Click **⚔ Start Combat** in the top bar. (It appears once a character is loaded.)
2. The combat modal lists all living NPCs in the campaign. Check the ones you want to fight.
3. Click **Begin Encounter**.

Initiative is rolled automatically for all combatants. The combat tracker appears above the input area.

### Reading the combat tracker

Each combatant appears as a chip showing:
- **Initiative roll** (small text, top)
- **Name** (player name in white, enemy in red)
- **HP / Max HP** (turns gold below 50%, red below 25%)

The chip with a gold border and glow is the current turn.

### Taking your turn

When it is your turn, the **YOUR TURN** panel appears with four action buttons:

| Button | Effect |
|---|---|
| **Attack** | Roll to hit against the selected target, then damage |
| **Dodge** | Impose disadvantage on attacks against you until next turn |
| **Dash** | Double movement speed this turn |
| **Disengage** | Move without provoking opportunity attacks |

**Selecting a target:** Choose from the dropdown before attacking. It only shows living enemy NPCs.

**Weapon dice override:** The `1d8 (weapon)` field lets you specify damage dice manually (e.g., `2d6` for a greatsword, `1d4` for a dagger). Leave blank to use the default for your equipped weapon.

After your action resolves, the DM narrates the result and enemy turns execute automatically in initiative order.

### Ending combat

Combat ends automatically when all enemies are defeated or the party falls. You can also click **✕ End Combat** in the top bar to end it manually (useful for narrative resolutions or fleeing).

**XP and levelling up:** When enemies are defeated, XP is awarded. If you hit a level threshold, a **Level Up!** modal appears. Click **Level Up Now** to apply it immediately, or **Later** to dismiss and level up from the Spells tab button when ready. HP increases and spell slots recalculate automatically.

---

## 6. Character Systems

### Spell slots (casters only)

Open the **Spells** tab. The top section shows your XP and progress to next level. Below that are spell slot pips — one circle per slot at each spell level. Filled circles are available; empty circles are spent.

Slots are consumed automatically when the AI detects you casting a spell during gameplay. You can also track them manually.

### Resting

Two rest buttons appear at the top of the Spells tab:

| Rest | Effect |
|---|---|
| **Short Rest** | Restores Warlock spell slots; partial HP recovery for some classes |
| **Long Rest** | Restores all spell slots and full HP |

The rules follow D&D 5e conventions: full casters restore all slots on long rest, Warlocks restore all slots on short rest.

### Inventory and items

Open the **Items** tab to see your inventory. Each item shows its name, quantity, and an action button:

| Item type | Button behaviour |
|---|---|
| **Weapon / Armor** | **Equip** to wear it. Equipped items show a green checkmark. Click again to unequip. |
| **Potion / Consumable** | **Use** to apply the effect. Healing potions restore HP using the appropriate dice. |

Equipping armor recalculates your AC automatically based on armor type and DEX modifier:
- Light armor: base AC + full DEX modifier
- Medium armor: base AC + DEX modifier (max +2)
- Heavy armor: base AC, no DEX contribution
- Shield: adds a flat bonus on top of worn armor

Currency (pp/gp/sp/cp) is shown at the bottom of the inventory list. The DM awards gold and items as part of encounter resolution.

### Level up

When level-up conditions are met, a modal appears. Clicking **Level Up Now** posts to the server, which:
1. Calculates the new level and HP gain (using your class hit die + CON modifier).
2. Recalculates your proficiency bonus.
3. Updates spell slot maximums for caster classes.
4. Returns the updated character sheet.

---

## 7. Memory and World Navigation

### The Memory tab

The Memory tab shows the DM's semantic memory — a searchable log that the AI consults before each response to give it context about the ongoing story.

Memory entries are created automatically during play. Types:
- **event** — things that happened (a battle, a discovery, an NPC death)
- **decision** — choices the party made
- **lore** — world facts loaded from the campaign template or revealed during play
- **npc** — notes on NPC interactions and relationship changes

Use the **All types** filter dropdown to narrow the list.

### Session summarizer

The **Summarize Session** button in the Memory tab sends the current session's event log to the AI and generates a narrative recap. The summary is stored as a memory entry and used in future sessions to maintain continuity across multiple play sessions.

### World navigation

Location connections in the Exits panel are bidirectional — if a room has a south exit to the dungeon, the dungeon has a north exit back. Movement updates the Location field in your character sheet and tells the DM your new position, so it can describe the new room and its contents.

---

## 8. Building Campaigns from Web Content

The campaign template system lets you load a fully populated world — complete with locations, NPCs, quests, and lore — from a single YAML file. This section explains how to take content from D&D wikis, published module descriptions, or homebrew sites and convert it into a working template.

### Folder structure

Each template lives in its own subfolder under `campaigns/`:

```
campaigns/
└── my-campaign/
    └── campaign.yaml
```

The folder name (`my-campaign`) is the template's internal ID shown in the Load Template button. The display name comes from the `name` field inside the file.

After adding a new folder, the template appears automatically the next time you open the Campaigns modal — no restart needed.

### Full YAML schema

```yaml
# ── Campaign metadata ─────────────────────────────────────────────
name: "The Temple of Elemental Evil"        # Required. Shown in the UI.
description: >                              # Optional. Shown on the campaign card.
  A classic adventure in the World of Greyhawk. The forces of elemental
  chaos stir beneath Hommlet as the party investigates dark rumours.
setting: "Greyhawk"                         # Any string — shown on the campaign card.
tone: "serious"                             # serious | light | tactical | chaotic | horror

# ── World lore ────────────────────────────────────────────────────
# Lore entries are stored in the AI's semantic memory (ChromaDB).
# The DM retrieves the most relevant entries before each response.
# Use these for world facts, history, faction info, and setting details.
world_lore:
  - key: "village_of_hommlet"              # Short unique slug (no spaces)
    value: >
      Hommlet is a village of about 200 souls on the edge of the Gnarley
      Forest. Governed by a council of elders, it is outwardly peaceful
      but riddled with spies from the Temple. The Welcome Wench inn is
      the social hub and a good source of rumours.

  - key: "the_temple"
    value: >
      The Temple of Elemental Evil lies two days south of Hommlet. It was
      defeated 20 years ago but the evil within was never fully purged.
      Four elemental nodes — Earth, Air, Fire, Water — power the inner
      sanctum. The Zuggtmoy demon queen is still imprisoned in the lowest
      level.

# ── Locations ─────────────────────────────────────────────────────
# Each location is a node in the world graph. Players navigate between
# them via direction buttons or typed movement commands.
locations:
  - id: "hommlet_inn"                       # Required. Must be unique within the campaign.
    name: "The Welcome Wench Inn"           # Display name shown in the UI.
    type: "room"                            # room | city | wilderness | dungeon
    description: >
      A well-kept two-storey inn with a roaring fire and the smell of
      mutton stew. The innkeeper Ostler Gundigoot greets travellers with
      a practised smile. A noticeboard lists bounties and local notices.
    connections:
      east: "hommlet_square"               # Each key is a direction; value is another location id.
      north: "hommlet_mill"

  - id: "hommlet_square"
    name: "Hommlet Village Square"
    type: "city"
    description: >
      A muddy square ringed by a smithy, a trader's post, and a small
      shrine to St. Cuthbert. Villagers give travellers wary looks.
    connections:
      west: "hommlet_inn"                  # Must mirror hommlet_inn's east connection.
      south: "south_road"

  - id: "south_road"
    name: "South Road"
    type: "wilderness"
    description: >
      A rutted track through scrubby fields. Crows watch from fence posts.
      Two days' walk south leads to the Temple ruins.
    connections:
      north: "hommlet_square"

# ── NPCs ─────────────────────────────────────────────────────────
# NPCs appear in the NPCs tab and can be selected as combat opponents.
# The AI uses personality, goals, and secrets when roleplaying them.
npcs:
  - name: "Ostler Gundigoot"
    race: "Human"
    npc_class: ""                           # Optional — Fighter, Wizard, etc.
    faction: "Hommlet Locals"
    alignment: "True Neutral"
    personality:
      traits: "Jovial surface manner hiding deep suspicion of outsiders."
      ideals: "Profit and a quiet life."
      bonds: "Has run this inn for 30 years. His regulars are family."
      flaws: "Sells information to both sides for the right price."
    goals:
      - "Keep the inn profitable"
      - "Stay out of trouble with the Temple's agents"
    secrets:
      - "He knows a Temple agent is among his regulars but will not say who"
    history: >
      Third-generation innkeeper. Survived the Temple's last rise by
      keeping his head down and his prices fair.
    hp: 12
    max_hp: 12
    armor_class: 10
    challenge_rating: "0"                  # String: "0", "1/4", "1/2", "1", "5", etc.
    location: "hommlet_inn"               # Optional — starting location id.

  - name: "Lareth the Beautiful"
    race: "Human"
    npc_class: "Cleric"
    faction: "Temple of Elemental Evil"
    alignment: "Chaotic Evil"
    personality:
      traits: "Disarmingly charming until crossed. Then merciless."
      ideals: "Power and the glory of Lolth."
      bonds: "Devoted to the demon queen Lolth who granted him his gifts."
      flaws: "His vanity makes him underestimate opponents who don't fear him."
    goals:
      - "Rebuild the Temple's network in Hommlet"
      - "Eliminate the party if they interfere"
    secrets:
      - "He is the Temple's spy inside Hommlet"
      - "A secret tunnel connects his quarters to the Temple"
    history: >
      A fallen cleric of Lolth who maintains a facade as a travelling
      merchant. Incredibly dangerous in combat.
    hp: 30
    max_hp: 30
    armor_class: 14
    str_score: 14
    dex_score: 12
    con_score: 13
    int_score: 12
    wis_score: 17
    cha_score: 16
    challenge_rating: "4"

# ── Quests ───────────────────────────────────────────────────────
# Each quest appears in the Quests tab. Stages are shown as checkboxes.
quests:
  - name: "Rumours from the Road"
    description: >
      Travellers speak of strange lights near the old Temple site and
      disappearing merchants on the south road. Investigate the source.
    stages:
      - description: "Gather rumours from the Welcome Wench and the village"
        completed: false
      - description: "Locate the source of the merchant disappearances"
        completed: false
      - description: "Find and deal with Lareth the Beautiful"
        completed: false
    rewards:
      gp: 100
      xp: 400
      items: ["Lareth's spellbook", "Temple intelligence documents"]
```

### Connection rules

Location connections must be **bidirectional and consistent**. If location A has `east: B`, then location B must have `west: A`. Missing the reverse connection creates a one-way door — players can enter but not leave.

> **Tip:** Sketch your map on paper first. Draw each room and label the exits. Then transcribe the connections pair by pair, always doing both sides at once.

### Converting web content step by step

**1. Find your source material**

Good sources include:
- D&D wiki sites (e.g., forgotten-realms.fandom.com, greyhawkonline.com)
- Homebrew PDF descriptions — copy room-by-room text
- Published module summaries on DMs Guild or DriveThruRPG
- AI-generated descriptions you wrote in a chat session
- Any plain text adventure outline

**2. Extract the location graph**

List every distinct area in your source. For each one, note:
- What it looks like (2–4 sentences for the AI to draw on)
- What direction leads where

Convert vague spatial descriptions ("the dungeon has three rooms") into explicit connection maps.

**3. Extract NPCs**

For each named character:
- Copy any stat block if available (HP, AC, CR)
- Note their personality in a sentence or two
- Identify their goal and at least one secret (the AI uses secrets to drive roleplaying)
- If no stat block exists, estimate: commoner = HP 4, AC 10, CR 0; guard = HP 11, AC 16, CR 1/8; veteran = HP 58, AC 17, CR 3

Standard CR-to-HP rough guide:

| CR | Approx HP | Approx AC |
|---|---|---|
| 0 | 4–10 | 10 |
| 1/4 | 10–18 | 12 |
| 1/2 | 18–36 | 13 |
| 1 | 36–60 | 13 |
| 2 | 52–85 | 14 |
| 5 | 130–170 | 15 |
| 10 | 200–270 | 17 |

**4. Extract lore**

World lore entries are retrieved by semantic search — the AI pulls the most relevant ones before each response. Use them for:
- Regional history that players might ask about
- Faction descriptions and their goals
- Local legends, myths, or rumours
- Rules of the world (magic limitations, divine law, etc.)

Keep each entry focused on a single topic. Several short entries (one per topic) work better than one large wall of text.

**5. Write quests**

Break the main story into 3–5 stages with concrete, observable objectives. The player checks them off as they progress. The AI does not track quest completion automatically — the checkboxes in the UI are manual.

**6. Load and test**

1. Save your file as `campaigns/<folder-name>/campaign.yaml`.
2. Open the app and click **Campaigns**.
3. Click your template name under **Load Campaign Template**.
4. Select or create a character and start playing.
5. Open the **NPCs** and **Memory** tabs to verify your data loaded correctly.

### Troubleshooting templates

| Symptom | Cause | Fix |
|---|---|---|
| Template not in list | File not named `campaign.yaml` or not inside a subfolder | Check path: `campaigns/my-campaign/campaign.yaml` |
| "Failed to load template" error | YAML syntax error | Validate with `python -c "import yaml; yaml.safe_load(open('campaigns/my-campaign/campaign.yaml'))"` |
| Exits not showing | Connection not bidirectional | Add the reverse direction to the target location |
| NPC not in list | Missing required `name` field | Add `name:` to the NPC block |
| Lore not retrieved by AI | Entry too long or too broad | Split into shorter, more focused entries |

### YAML formatting tips

- Use `>` (folded scalar) for multi-sentence text — it collapses line breaks into spaces.
- Use `|` (literal scalar) to preserve line breaks (useful for poetry or formatted text).
- Indent consistently with 2 spaces — tabs cause parse errors.
- String values that start with a number must be quoted: `challenge_rating: "1/4"`.
- Lists use `- ` (dash space) prefix for each item.

---

*For technical details on the API, agents, and spell/item engine see the source code and inline docstrings.*

---

## 9. Making a campaign from a book

The importer turns a story or an adventure module into a campaign. Open it from the **Import a new adventure** link in the
Campaigns window (the page is `/importer`), or run `tools/import_adventure.py` from a terminal.

> **Import only works you have the right to use. A campaign made from a book is for your own use: don't share it, and
> don't put it in a shared or public repository.**

A source can be a PDF, a text file (`.txt`), an HTML file or a web address. You do not need a PDF.

### Where to find free stories

These sites are free and legal to download from. Check each work's own terms.

| Site | What it offers |
|---|---|
| [Project Gutenberg](https://www.gutenberg.org) | Public-domain stories as plain text or HTML. No PDFs, and none are needed. |
| [Standard Ebooks](https://standardebooks.org) | Carefully edited public-domain classics, as EPUB (convert to text or HTML before importing). |
| [Internet Archive](https://archive.org) | Has PDFs. Take public-domain items only; it also lists copyrighted books for lending, and scan quality varies. |
| [Baen Free Library](https://www.baen.com/allbooks/category/index/id/2012) | Free modern science fiction and fantasy novels. Still copyrighted: for your own use only. |

A text file or web page is usually better than a scanned PDF: some PDFs have a scrambled or missing text layer and need
OCR before the importer can read them.
