# Import a book with Claude Code, start to finish

This turns a PDF you are allowed to use into a playable story with pictures and music. The pictures of the terminal
below are **illustrations**: what you see will differ in wording and detail. The game screens are real.

![The six steps](01_overview.png)

## What you need

| | |
|---|---|
| The game | This repository, Python 3.11 to 3.13, and Ollama (setup helps with both) |
| Claude Code | A Claude Pro, Max, Ultra, Team, Enterprise or Console account. The free claude.ai plan does not include it |
| Pictures (optional) | An NVIDIA graphics card (tested on 16 GB) and about 15 GB of free disk space |
| Your book | A PDF with real text in it (not photographs of pages) that you have the right to use |

Claude reads your book to do the import, so the book's text is sent to Anthropic. Playing afterwards runs on your computer.

## 1. Set up (once)

**Linux**

```bash
git clone https://github.com/novelinvention/AmeliaProject.git
```

```bash
cd AmeliaProject
```

```bash
./setup.sh --art
```

**Windows:** download the repository, open its folder and run:

```bat
Setup.bat art
```

No NVIDIA card? Use `./setup.sh --importer` or `Setup.bat importer`. You get everything except new pictures.

![Setup finishing](02_setup.png)

Then install Claude Code. On Linux or macOS:

```bash
curl -fsSL https://claude.ai/install.sh | bash
```

On Windows, in PowerShell:

```powershell
irm https://claude.ai/install.ps1 | iex
```

The current instructions are at <https://code.claude.com/docs/en/setup>.

## 2. Add your book and start Claude Code

Make a folder called `to_import` inside the project, copy your PDF into it, and run `claude` **from the project
folder**. The first time, it opens your browser to sign in.

![Starting Claude Code](03_start.png)

## 3. Ask for the import

Type this, with your own file and folder names:

```text
/claude-import Import to_import/lighthouse.pdf into campaigns/lighthouse. It is a novel (story mode).
I have the right to use it. When the checks pass, finish it with pictures and music.
```

Say **module mode** instead for a tabletop role-playing adventure.

![Asking Claude to import](04_ask.png)

## 4. Let Claude work

Claude asks before it runs a command or changes a file, unless you have allowed it. Read what it is asking, then
choose.

![A permission question](05_permission.png)

It turns the PDF into page-numbered text, lists the characters and places, writes the story chapter by chapter and
checks every quote against the book. A novel can take more than one session and uses a good share of your plan's
usage limit. Progress is saved, so to carry on later, start `claude` again and say
*"Carry on with the import of campaigns/lighthouse"*.

![Claude working through the book](06_working.png)

## 5. Finish: pictures and music

Claude runs this for you if you asked in step 3. You can also run it yourself at any time:

```bash
venv/bin/python tools/finish_campaign.py lighthouse
```

On Windows:

```bat
venv\Scripts\python.exe tools\finish_campaign.py lighthouse
```

![The summary](07_finish.png)

- **NEEDS ATTENTION** does not mean the import failed. Ask Claude: *"Look at what finish_campaign reported for
  campaigns/lighthouse and fix what needs fixing."*
- The first picture run downloads the image models (about 7 GB). After that, each picture took a minute or two on
  a 16 GB card.
- If the game is using the graphics card and pictures fail for lack of memory, close the game and Ollama and run it
  again. Pictures already drawn are kept. On a smaller card try `--turbo` (faster, rougher).
- Music is Kevin MacLeod's, licensed CC BY 4.0. The credit is added to the story for you; keep it.
- `--no-art` or `--no-music` leaves a step out.

**Look at every picture** in `campaigns/lighthouse/art/`. To redraw one, tell Claude what is wrong with it, for
example *"Redraw the keeper: the book says he has a white beard."*

## 6. Play it

Start the game (`./play.sh` or `Play_AmeliaProject.bat`), open **Campaigns** (the PIN, if asked, is `0000`), and
choose your story under **Load Campaign Template**. The screenshot shows the stories that come with the game; yours
appears beside them.

![Choosing a story](08_campaigns.png)

![Playing a story with pictures](09_playing.jpg)

Play it through before you hand it to anyone. When something is wrong, tell Claude what you typed, what the game
said and what should have happened. Then start a new game, because a game already in progress keeps the old story.

## If something goes wrong

| What you see | What to do |
|---|---|
| "Almost no text came out" | The PDF is pictures of pages. Run it through OCR first |
| "Pictures: run `python tools/setup_art.py` once" | Picture generation is not set up: run `venv/bin/python tools/setup_art.py` |
| Claude does not know `/claude-import` | Start `claude` from the project folder, where `.claude/skills` is |
| The game shows no pictures | Start a new game from the template after the pictures are drawn |

Only share a story made from a book if you have the right to.
