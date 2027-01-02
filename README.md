# Amelia Project
<img width="1600" alt="Playing Lasso: character portraits, the story, the character sheet, the area map and quests" src="docs/screenshot.jpg" />

**A game engine for interactive, LOCAL AI-narrated stories.** It is not a game itself: it runs *campaigns*, which are the
stories you play.  **It allows you to import PDF stories and play them.** A campaign gives you a world, characters and a plot.
The engine handles the rules, remembers what happened, and has an AI narrate the scenes. You type what your character does, 
in your own words, and the story responds.

**IMPORTANT NOTE ->** [To educators and teachers](#to-educators-and-teachers) · [To authors](#to-authors)

**New in 0.0.12: play together (new functionality, still in testing).** Others on your local network can join your game,
each on their own computer. In a story the first player is the main character and the others make characters of their own.
Players in the same room see the same conversation and can fight side by side. Expect rough edges, and please
[report](https://github.com/novelinvention/AmeliaProject/issues) what you find.

<img width="1600" alt="Two players in Lasso: the captain's screen on the left and a second player's screen on the right, each seeing what the other does" src="docs/multiplayer.jpg" />

To turn it on, set `host: "0.0.0.0"` under `app:` in `config.yaml`, change `campaigns_pin`, and restart the game (allow it
if your firewall asks). The others open `http://<your computer's address>:8000` in a browser, and are moved to the `https` address on port 8443 (allow that too).
Their browser warns once about the game's own certificate: choose **Advanced**, then continue. There is no login, so do this
only on a network you trust. More in [Playing together](USER_GUIDE.md#playing-together).

**New in 0.0.6: [Import your own book, the illustrated step-by-step guide](docs/import_guide/README.md).** It uses
Claude Code to take a PDF you are allowed to use to a playable story, with pictures and music.

Everything runs on your own computer. Nothing leaves your computer except the update check, and web searches if you turn them on (off to begin with). The update check asks GitHub for the latest version number and sends nothing about you or your story. Web searches are switched on in the Campaigns menu; even then, before each one you are shown what would be looked up, and it goes to DuckDuckGo only if you say yes. It works offline after setup. To turn the check off, set `check_for_updates: false` under `app:` in `config.yaml`.

> **Technology preview, version in the [`VERSION`](VERSION) file.** This software is **not fully functional** and **there will be bugs**. It is built
> by one person, so it will take time to become a finished product, and it may change significantly in both form and
> function. Please read [the note to authors](#to-authors) below.

## Campaigns available for testing: 8

| Campaign | Story |
|---|---|
| <div align="center"><img src="docs/covers/lasso_gold.jpg" alt="Cover of Lasso" width="160"><br><strong>Lasso</strong></div> | Science fiction, and **the first book ever tested with the engine**. Captain Greg Daniels is a few contracts from selling his charter and going home to his family, and his mining ship DSM Boone has just reached an asteroid it has to capture. From *Lasso*, Deep Space Mining Book One, by **Mike Coville**, used with the author's permission: [mikecoville.com](https://mikecoville.com/)<br><br>▶ **[Watch a sample](https://youtu.be/KuXsWgFQUnw)** (about 9 minutes)<br>▶ **[Watch it played in Spanish](https://youtu.be/EwRTT7Q3Z-Q)** (about 2 minutes) |
| <div align="center"><img src="docs/covers/electron_emissary.jpg" alt="Cover of The Electron Emissary" width="160"><br><strong>The Electron Emissary</strong></div> | Original science fiction: a suit engineer on the Moon, a meteor shower, and something old under the high plateau<br><br>▶ **[Watch the demo video](https://youtu.be/QUAEw2UO2oM)** (about 7 minutes) |
| <div align="center"><img src="docs/covers/road_of_yellow_brick.jpg" alt="Cover of The Road of Yellow Brick" width="160"><br><strong>The Road of Yellow Brick</strong></div> | Children's fantasy, from L. Frank Baum's *The Wonderful Wizard of Oz* (1900)<br><br>▶ **[Watch a sample](https://youtu.be/vq-gBiEtw24)** (about 2 minutes) |
| <div align="center"><img src="docs/covers/wind_in_the_willows.jpg" alt="Cover of The Wind in the Willows" width="160"><br><strong>The Wind in the Willows</strong></div> | Children's story, from Kenneth Grahame's book (1908)<br><br>▶ **[Watch a sample](https://youtu.be/ZYQZ0VVw7MA)** (about 2 minutes) |
| <div align="center"><img src="docs/covers/the_goblins_under_the_mountain.jpg" alt="Cover of The Princess and the Goblin" width="160"><br><strong>The Princess and the Goblin</strong></div> | Children's fantasy, from George MacDonald's *The Princess and the Goblin* (1872)<br><br>▶ **[Watch a sample](https://youtu.be/v_h5AZOiO4A)** (about 2 minutes) |
| <div align="center"><img src="docs/covers/castle_dracula.jpg" alt="Cover of Castle Dracula" width="160"><br><strong>Castle Dracula</strong></div> | Horror, from the first four chapters of Bram Stoker's *Dracula* (1897)<br><br>▶ **[Watch a sample](https://youtu.be/bQsCydLJYLw)** (about 2 minutes) |
| <div align="center"><img src="docs/covers/blackbeard.jpg" alt="Cover of The Hunt for Black-beard" width="160"><br><strong>The Hunt for Black-beard</strong></div> | Historical adventure, from Captain Charles Johnson's *A General History of the Pyrates* (1724)<br><br>▶ **[Watch a sample](https://youtu.be/gpgLxuGn9xw)** (about 2 minutes) |
| <div align="center"><img src="docs/covers/speckled_band.jpg" alt="Cover of The Speckled Band" width="160"><br><strong>The Speckled Band</strong></div> | Detective mystery with a murder and some frightening moments, from Arthur Conan Doyle's *The Adventure of the Speckled Band* (1892) |

*Lasso* is copyright 2020 by Mike Coville and is included with the author's permission. The other six books are in the public domain in the United States. The engine, the campaign builder and the book importer are
all here. What changed in each version is in [CHANGELOG.md](CHANGELOG.md).

> **Please help test these.** The campaigns have **not been independently screened**. You may meet story steps that are
> unclear or stuck, odd narration, wrong voices or pictures. Please tell me and I will address it immediately: open an
> [issue](https://github.com/novelinvention/AmeliaProject/issues), or email
> [novelinvention@gmail.com](mailto:novelinvention@gmail.com). Say which campaign, what you typed and what happened;
> the `logs/dnd.log` file helps.

## What you need

| | |
|---|---|
| **System** | Windows 10/11 (64-bit) or Linux (Debian/Ubuntu, Fedora, Arch and friends). macOS should work with `setup.sh` too, but is untested. |
| **Memory and disk** | 16 GB RAM recommended (8 GB minimum). About 15 GB free disk. |
| **Graphics card** | An NVIDIA card helps a lot. CPU-only works, but replies are slower. |
| **Internet** | For the one-time setup only. |
| **Software** | Python 3.11, 3.12 or 3.13, and [Ollama](https://ollama.com/download) (runs the narrator AI). Setup tells you what is missing. |

## Install and play

**Windows**

1. Install [Python 3.12](https://www.python.org/downloads/windows/) (tick **Add python.exe to PATH**) and [Ollama](https://ollama.com/download).
2. Download this repository (green **Code** button, then **Download ZIP**) and unzip it somewhere simple such as `C:\AmeliaProject`.
3. Double-click **`Setup.bat`**. It installs the libraries, the story-memory model (about 520 MB), the narration voices (about 650 MB) and the narrator model (about 7 GB).
4. Double-click **`Play_AmeliaProject.bat`**. Your browser opens the game at <http://127.0.0.1:8000>. Keep the black window open while you play.

**Linux**

```bash
git clone https://github.com/novelinvention/AmeliaProject.git
cd AmeliaProject
./setup.sh        # libraries, memory model, voices, Ollama (asks first) and the narrator model
./play.sh         # starts the game and opens your browser at http://127.0.0.1:8000
```

In the game, choose a campaign in the campaign list (the PIN, if asked, is `0000`), create your character
(or play as the story's own hero) and play.

**Starting over:** in the game, open **Campaigns** and press **⟲** beside an adventure to restart it (your characters are
kept), or **✕** to delete that saved game. To erase every saved game at once, run `./reset_game.sh` / `Reset_Game.bat`.

Setup options:
`./setup.sh --importer` / `Setup.bat importer` add the libraries for the book importer. `./setup.sh --art` / `Setup.bat art` also set up picture generation (NVIDIA card). `./setup.sh --no-voices` skips the voices.
To play in another language, pick it under **Language** in the **Campaigns** window. A language appears there once its
voices are downloaded, which takes one command: see [how to add other languages](docs/LANGUAGES.md).

## Tips

- The first reply after starting is slow while the model loads; later ones are faster.
- If something is not working, open **Campaigns** and press **🔧 Check installation**. It finds what did not install or load.
- If the page says it cannot reach the narrator, make sure Ollama is running. If the narrator model is missing, the page
  offers to download it (**Pull Now**).
- **The easiest way to change the narrator model is in the game:** open the **☰** menu, choose **Model:** followed by the current model's name (PIN `0000`
  unless you changed it), pick a model and press **Switch**. No restart is needed. It lists the models you have already
  downloaded (`ollama pull <name>` adds one), changes it for every player, and lasts until the game is restarted. To make
  a model the default, edit `ollama.model` in `config.yaml`.
- The slider **"How far may the story leave the book?"** on the new-game screen sets how closely the narrator sticks to the
  campaign, from *Match the book* to *Wild*. It also decides how much you roll: only for physical risk at *Match the book*,
  for searching and dealing with people too at *Faithful*, and for anything with a check above that.
- When you play a story's own character, the narrator's voice matches them (Alba or Northern English Male). Pick another
  under **☰**, then **Voice**, and it is remembered for that character.
- Logs for bug reports are in the `logs` folder (`dnd.log`).

## What is in here

| Folder | What it is |
|---|---|
| `app/`, `static/`, `templates/`, `main.py` | The engine and its web page: rules, world state, narration, combat, quests, chapters, speech |
| `campaigns/` | Campaigns. Ships with the eight campaigns listed above. Add your own here. |
| `tools/` | The book importer (`import_adventure.py`), the campaign builder (`build_campaign.py`), story checks, playtest harnesses, scene-art tools |
| `prompts/` | The prompts the narrator and the importer use |
| `.claude/skills/` | The Claude skill used to hand-author a campaign from a book (`CLAUDE_IMPORT.md`) |
| `USER_GUIDE.md` | How to play and how the screens work |

Make your own campaign: in the game, **Campaigns, then "Create your own campaign"** opens a story workshop. Import one from a book you own with Claude Code: follow the [illustrated guide](docs/import_guide/README.md). For the built-in importer, open **Campaigns** and choose
**Import a new adventure →** (run `Setup.bat importer` / `./setup.sh --importer` first; see `USER_GUIDE.md`).

## To educators and teachers

This could be a useful tool for **reading comprehension** and **language study**. Students don't only read a story:
they take part in it, and have to understand what is happening to decide what to do next, in their own words.

**Reading comprehension**

- Set "How far may the story leave the book?" to *Match the book* to keep the narrator close to the source.
- Have students read the original first, then play it and discuss what matched and what differed.
- Tick **Friendly check-ins** on the new-game screen. Made for younger players, it has the narrator encourage students who sound frustrated or unsure.

**Language study**

You can choose the language you type in and the language the narrator replies in, separately: English, Spanish, French,
German, Italian, Portuguese, Japanese, Chinese (Simplified), Korean or Russian. For example:

- **Reading practice:** type in English and read the replies in the language you are learning.
- **Writing practice:** type in the language you are learning and read the replies in English.
- **Immersion:** use the new language for both.

**Available to download now:** Spanish, French, German, Italian, Portuguese, Japanese, Chinese (Simplified), Korean and
Russian. Setup installs English only, and the others appear in the game's menus once you have downloaded them:
**[how to add other languages](docs/LANGUAGES.md)**.

▶ **[Watch Lasso played in Spanish](https://youtu.be/EwRTT7Q3Z-Q)** (about 2 minutes)

Tick the box to verify the English, and each turn gets a link showing what the game understood and what the narrator
said before translation. Choose the languages before you start, as they can't be changed afterwards. Menus and buttons
stay in English, and translated replies take longer.

**How many character voices each language has**

A story can have any number of characters. The table shows how many can sound different: one voice narrates, and once
the others are used up, characters share them.

| Language | Voices (female, male) | Character voices besides the narrator |
|---|---|---|
| English (installed by setup) | 10 (5, 5) | 9 |
| Spanish | 5 (3, 2) | 4 |
| German | 4 (2, 2) | 3 |
| Russian | 4 (2, 2) | 3 |
| French | 3 (1, 2) | 2 |
| Italian | 3 (2, 1) | 2 |
| Portuguese | 3 (all male) | 2 |
| Japanese | 2 (1, 1) | 1 |
| Chinese (Simplified) | 1 (female) | none: everyone sounds like the narrator |
| Korean | 1 (female) | none: everyone sounds like the narrator |

**It doesn't have to be a story**

The source can be a historical account or many other kinds of document, as long as it has people, places and actions in
readable text. The importer builds a narrative around them. *The Hunt for Black-beard*, for example, was adapted from a
1724 history, with some invented scenes.

**Before using it in class**

An AI narrates and translates, so it can get facts or wording wrong, or add things that aren't in the source. Play
through a campaign yourself first, and don't treat it as an authority. Importing your own documents still takes some
work, and importing with Claude Code sends the document's text to Anthropic. Only use material you have the right to
use.

## To authors

I made this NOT to replace you. I made this to HELP you. This is an accessory to your great works. It is a tool for
imagination. It allows you to do a "what if..." to your stories. I encourage you to try it first before you decide to release
your stories with this. Yes, you can release your stories with campaigns made to work with this engine.

The completed software will have an importer. Right now the stand-alone importer does not work well. I have a Claude skill
that I use to import stories (for testing), and that is not fantastic either. It takes work to iterate through game play and
have an AI tweak the play and republish. As AI gets better, this may improve significantly in short order. For now, effort is
involved. But again, this is not made to compete with you.

Feel free to contact me at [novelinvention@gmail.com](mailto:novelinvention@gmail.com) if you are interested in or need help
with this engine.

Special thanks to Mike Coville and his story Lasso as it was my first independent story imported and tested in the system.
He was a great inspiration in the making of this engine.  Please see his collective works at [mikecoville.com](https://mikecoville.com/)

## Creator and attribution

Created by **Michael Niles**. You may use, change and share this project, including commercially, as long as any use,
in whole or in part, credits "Michael Niles, Amelia Project". See [LICENSE](LICENSE) (MIT terms plus that credit
condition) and [ATTRIBUTION.md](ATTRIBUTION.md). Third-party material keeps its own licences: see [NOTICE.md](NOTICE.md).

Books and campaigns: campaigns made from books still in copyright are for your own private use and can't be shared without the
author's permission. The book adaptations this repository ships are of public-domain works, and *Lasso*, which is included
with Mike Coville's permission.
