# Amelia Project: User Guide

Amelia Project is a game engine for AI-narrated stories. It is not a game itself. It runs **campaigns**, which are the
stories you play. You type what your character does, in your own words, and the story answers.

Everything runs on your own computer. Nothing leaves your computer except the update check, and web searches if you turn on **Allow web searches** in the Campaigns menu (off to begin with; even then you are shown what would be looked up before each one). The update check asks GitHub for the latest version number and sends nothing about you or your story. To turn the check off, set `check_for_updates: false` under `app:` in `config.yaml`.

> **Technology preview.** This is not finished software. The narrator is a small AI model, so it can invent details,
> forget things or answer oddly. If a reply makes no sense, say it again in other words.

## Contents

1. [Install and start](#1-install-and-start)
2. [Your first game](#2-your-first-game)
3. [The screen](#3-the-screen)
4. [Playing](#4-playing)
5. [Moving around](#5-moving-around)
6. [People](#6-people)
7. [Combat](#7-combat)
8. [Your character](#8-your-character)
9. [Memory and the story so far](#9-memory-and-the-story-so-far)
10. [Sound, voice and pictures](#10-sound-voice-and-pictures)
11. [Changing the story while you play (Arch)](#11-changing-the-story-while-you-play-arch)
12. [Making or importing a campaign](#12-making-or-importing-a-campaign)
13. [Settings](#13-settings)
14. [When something goes wrong](#14-when-something-goes-wrong)

---

## 1. Install and start

**You need:** Windows 10/11 or Linux, Python 3.11 to 3.13, and [Ollama](https://ollama.com/download). 16 GB of RAM is
recommended and about 15 GB of free disk. A graphics card from NVIDIA makes replies much faster, but it is not required.

**Windows**

1. Install Python (tick **Add python.exe to PATH**) and Ollama.
2. Unzip the project somewhere simple, such as `C:\AmeliaProject`.
3. Double-click **`Setup.bat`**. It downloads the libraries, the memory model, the voices and the narrator model.
   This takes a while and needs internet. You only do it once.
4. Double-click **`Play_AmeliaProject.bat`**. Your browser opens the game. Keep the black window open while you play.

**Linux**

```bash
./setup.sh      # once
./play.sh       # every time; opens your browser
```

The game is at <http://127.0.0.1:8000>. Close the window, or press Ctrl+C in the terminal, to quit.

Other commands: `Reset_Game.bat` or `./reset_game.sh` erases all saved games. `./setup.sh --importer` adds what the book
importer needs. `./setup.sh --no-voices` skips the voices.

---

## 2. Your first game

1. When the page opens, read the welcome note and press **Got it**.
2. Press **Campaigns**. If it asks for a PIN, the default is `0000`.
3. Choose your options (see below). They apply to the campaign you load next.
4. Click a campaign in the **Load Campaign Template** list. This project comes with **The Electron Emissary**.
5. Pick your character, or press **New Character** and fill in the form.
6. The story begins. Type what you do.

### Options on the campaign screen

| Option | What it does |
|---|---|
| **How far may the story leave the book?** | A slider from *Match the book* to *Wild*. Left: the narrator sticks to the story. Right: it improvises more. |
| **You type in / Narrator responds in** | Play in another language. English, Spanish, French, German, Italian, Portuguese, Japanese, Chinese, Korean and Russian. A language is listed once its voices are installed ([how](docs/LANGUAGES.md)). You cannot change this after the game starts. |
| **Narrator style: friendly check-ins** | The narrator asks how you are feeling, and cheers you on. Made for younger players. Fixed once the game starts. |
| **Start in a trading post** | Begin in a shop where you can buy supplies. Turn it off to begin in the story's first scene. |
| **Eliminate vehicle scenes / Prune sparse locations** | Make the map shorter by skipping rooms where nothing happens. |

The same screen lets you restart or delete a campaign, create your own, or import one from a book.

### Making a character

Give your character a name, a race, a class and (if you like) a background. Then set the six ability scores. You can
**roll 4d6 and drop the lowest** or use the **standard array**. Some campaigns have their own classes. The Electron
Emissary uses **EVA Engineer**.

---

## 3. The screen

```
┌ Top bar: Objective · About · Campaigns · Arch · Start Combat · model · Music · Voice ┐
├───────────────┬─────────────────────────────────────────────┬───────────────────────┤
│ Character     │  Story                                      │ Quests                │
│ sheet         │                                             │ Suit / Spells         │
│               ├─────────────────────────────────────────────┤ Items                 │
│ Exits         │  Dice · Describe your action…   [Send]      │ NPCs                  │
│ Area map      │  Look Around · Hint · Rest                  │ Memory                │
└───────────────┴─────────────────────────────────────────────┴───────────────────────┘
```

### Top bar

| Button | What it does |
|---|---|
| **Objective** | Shows what you are trying to do and why. You can ask it a question. |
| **About** | Information about the book the campaign comes from. |
| **Campaigns** | Switch, create, restart or delete a campaign. Needs the PIN. |
| **Arch** | Reshape the running story. See [section 11](#11-changing-the-story-while-you-play-arch). Needs the PIN. |
| **Start Combat / End Combat** | Begin or end a fight by hand. |
| **Model** | Change the narrator model for everyone. Needs the PIN. |
| **Music, Voice** | Background music and read-aloud. See [section 10](#10-sound-voice-and-pictures). |

The small dot beside the model name is green when the narrator is ready and red when it cannot be reached.

### Left side: your character

Your name, hit points, armour class, speed, ability scores, any conditions (such as Poisoned), the **Exits** from the
room you are in and the **Area Map**.

### Right side: tabs

| Tab | What it holds |
|---|---|
| **Quests** | What you are working on, with each step ticked off as you do it. |
| **Suit** (or **Spells**) | In a campaign with a suit, its power, systems and abilities. In a magic campaign, your spell slots and spells. |
| **Items** | What you carry. Equip or use things here. |
| **NPCs** | Every person in the story. See [section 6](#6-people). |
| **Memory** | What the narrator remembers. See [section 9](#9-memory-and-the-story-so-far). |

---

## 4. Playing

### Say what you do

Type in the box and press **Enter** (**Shift+Enter** for a new line). Write it the way you would tell a friend:

- `I look at the control panel.`
- `Ask MICA what the readout means.`
- `I pick up the cutter and put it in my bag.`
- `"Who are you?" I say to the stranger.`

Words in quotes, or a request that names a person, are treated as talking to them.

### Three helpers under the box

- **Look Around** describes the room and who is in it. You can also type `/look`.
- **Hint** asks the narrator what you could try next.
- **Rest** takes a long rest and restores your hit points. Only when no fight is on.

### Ask for help

Type `help` for tips and commands. If you seem stuck or upset, the narrator will notice and try to help. It never
makes you feel bad for being confused.

### Dice

The dice row rolls any die with one click. The box next to it takes dice notation such as `2d6+3`. The game rolls
for your attacks and checks by itself, and shows you the result.

### Scenes and chapters

When a scene is finished, a **Continue to the next scene →** button appears. Some stories are divided into chapters, and
a short screen tells you when a new one starts.

### Objective and quests

The **Objective** button explains your goal. In the box under it you can ask things like "Why do I need to go there?" and
you get an answer based only on what the story has already told you. The **Quests** tab lists each step. Ticking happens
by itself as you play.

---

## 5. Moving around

**Press the Exits buttons.** Each room lists its exits in the left panel, and the Area Map shows where they lead.

**Typing "go east" does not move you.** If you type a move, the game lights up the right Exits button and tells you to
press it. It stays lit until you do. For a place that is not next door, it gives you the whole route in compass words
("north to the Gallery, then east to the Tunnel") and lights the first button.

This keeps the story and the map from drifting apart, so the narrator never describes you somewhere you are not.

### Playing together

*New in 0.0.12 and still in testing.*

Other computers on your local network can join the same game (up to 4 players; `max_players` in `config.yaml` allows
up to 6).

- In a story, the first player plays the main character and nobody else can. Later players make characters of their
  own, with names that are not used in the book.
- In a story, the others may walk about on their own, anywhere the main character could. When the story moves to its
  next scene, everyone starts it where the main character is. While the main character's player is away, the story
  waits. Only the main character's actions move the story on.
- Wandering off alone is not safe: a lone player can be attacked, and the others cannot help from another room. The
  narrator decides what a foe does about a lone player, from the scene and what the player does: attack, show itself, or stay
  unseen, sometimes with a Perception roll to spot it.
- If another player picks up something the story needs, it passes to the main character when they are in the same
  room, or when the main character searches for it.
- Players in the same room hear the same conversation. What one player does to someone stays done for everyone.
- Ask "What did Beck say about the report?" and the game quotes what you heard. Ask someone who was not there when
  it was said, and they tell you so.
- In a module there is no main character and there are no scenes: everyone goes where they like.
- Players who join after the first start with a basic weapon and armor.
- In a fight, leaving (Disengage, or running away) takes only you out; the others fight on. **Help** gives an ally the
  advantage on their next attack, **Dodge** makes you harder to hit until your next turn, and you can drink a potion
  or give one to an ally with **Use Item**.
- Actions are answered one at a time. If someone else's is being answered, yours waits its turn.
- A player who is in, or walks into, the room where others are fighting can join with the **Join the fight** button.
- Players cannot attack each other.
- In a fight, each player acts on their own turn. A player who leaves has their turns passed over.

---

## 6. People

Open the **NPCs** tab to see everyone in the story. People in your room are listed first and marked **Here**.

- The **coloured circle** by each name shows how they feel about you. Green is friendly, yellow is neutral, red is
  hostile, and an empty circle means they have no opinion of you yet. **Click the circle** to see what changed their mood.
  Other players have no circle: what they think of you is up to them.
- **Click a person** to open their card. It shows their picture and what you know about them. The **Ask a question** box
  answers from what is known. It never tells you their secrets.

People remember what you say and do. Help someone and they warm to you. Ignore their question, or attack them,
and they remember that too.

A character can be in a room and not speak. Name them, or say what you ask them, and they answer.

---

## 7. Combat

A fight starts when the story calls for it or when you press **Start Combat**. Everyone rolls for turn order.

On your turn, choose:

| Button | Effect |
|---|---|
| **Attack** | Roll to hit the target you picked, then roll damage. |
| **Dodge** | Attacks against you are harder until your next turn. |
| **Dash** | Move farther this turn. |
| **Disengage** | Leave the fight cleanly. No parting blows, but no experience points, and the danger is still there if you return. |
| **Use Item** | Use something you carry. |
| **Systems** | In a suit campaign, use one of the suit's systems on the target. |

Pick the target from the list first. The game then runs the enemies' turns by itself and narrates the result.

Many fights can be avoided. An encounter may offer **another way**: talk, sneak, stand still, or use something clever.
Try it by typing what you do. Failing is not always fatal, and some enemies stand down if you do the right thing.

A fight ends when every enemy is down or when you leave. You earn experience for winning. If your character falls, the
game offers a choice of how to continue.

---

## 8. Your character

### Resting

- **Short Rest** and **Long Rest** buttons are in the Spells/Suit tab. A long rest restores hit points and spell slots.
- Resting takes game time, and the story keeps moving.

### Items

Press an item in the **Items** tab to equip or use it. Where a shop is available, a shop window opens so you can buy and
sell.

### Levelling up

When you earn enough experience, a **Level Up** window appears. Press **Level Up Now** to apply it, or **Later**.

### Spells and suits

Casters see their spell slots as circles, one per slot, with their known spells below. In a suit campaign the tab
is called **Suit**. It shows the suit's power, heat, life-support systems and the abilities you can use. Systems
that fail cause a problem you can fix. They do not hurt you directly.

---

## 9. Memory and the story so far

The narrator keeps a memory of the game so it can stay consistent.

- The **Memory** tab shows what it holds: events, decisions, lore and notes about people.
- **Summarize Session** writes a short summary of what has happened so far.
- The narrator also reads this memory before each reply. That is how a person you met an hour ago still knows you.

Because the narrator is a small model, it can still slip. If it contradicts something, say so in the chat and carry on.

---

## 10. Sound, voice and pictures

- **Music** turns on background music. Some campaigns choose a track for each room. With the PIN you can pick the
  track for each room yourself (**Choose room music…**).
- **Voice** reads the narration aloud and lets you choose the voice. Different characters speak with different voices.
  This works offline.
- **Speak** your action: click 🎤 beside the action line, talk, then click it again. The words appear on the line; fix
  anything it misheard and press Enter. It works offline. Background music pauses while you speak. While you record, a bar shows how loud you are; if it does
  not move, press ▾ beside 🎤 and choose another microphone. To speak without clicking, choose your microphone there
  by name and then tick **Hands-free**: the game records when you start talking and stops at a pause. It does not listen
  while the narrator is speaking. Click 🎤 to switch it off. If it keeps recording after you stop, drag the slider under the level bar to the right until the bar stays faded when you are quiet and lights up when you talk. It can pick up other people and loud music, so check the
  words before you press Enter. Other computers on your network are moved to the game's
  secure `https` address automatically, because browsers only allow the microphone there. The browser warns once about
  the game's own certificate: choose **Advanced**, then continue. The host's firewall must allow port 8443 as well as
  8000.
- **Pictures.** Campaigns can include a cover, a picture for each room and a portrait for each person. Hover over the
  scene to see it. A campaign without pictures simply shows none.

---

## 11. Changing the story while you play (Arch)

**Arch** is a built-in architect. Press **Arch**, enter the PIN, and tell it in plain words what to change, for example
*"add a blacksmith named Torvin to the forge"*. It works out the edits, shows you what it plans, and applies them only
after you agree. **History** lists every change it has made. Type **Help** inside it to see what it can do.

---

## 12. Making or importing a campaign

There are three ways to get a new story.

**Create your own.** Press **Campaigns**, then **Create your own campaign**. A workshop asks about your idea and helps
you shape the story. When you are happy, press **Build campaign**. It builds one act of the story, which has not been
play-tested yet, so expect rough edges.

**Import from a book you own.** Press **Import a new adventure** and follow the screens, or use the command-line
importer (`tools/import_adventure.py`). It reads the book, finds the places, people and plot, and writes a campaign.
Every import ends with an automatic check and repair pass. This works best on stories with clear places and
characters, and a small local model will make mistakes. Check the result, and use the **Campaign Doctor** (the 🩺
beside a campaign) to ask the model to find and propose fixes. You confirm each change before it is saved.

> **Import only works you have the right to use.** A campaign made from a book is for your own use: don't share it,
> and don't put it in a shared or public repository.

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

**Have Claude write one.** `CLAUDE_IMPORT.md` explains how to use the Claude skill in `.claude/skills/claude-import`
to author a complete campaign by hand from a book.

Campaigns you make from books still in copyright are for your own private use. They cannot be shared. The book
adaptations that come with the game are of public-domain works. Campaigns you create from your own ideas belong to you.

Every campaign is a folder under `campaigns/` with a `campaign.yaml` and, optionally, an `art` folder with pictures.
To check one for problems, run:

```bash
python tools/story_flow_check.py campaigns/<name>/campaign.yaml
```

It walks the story the way the engine will and reports anything that would trap or block a player.

---

## 13. Settings

Open `config.yaml` in the project folder. The ones you are likely to want:

| Setting | Meaning |
|---|---|
| `app.port` | The port the game uses. Default 8000. |
| `app.host` | `127.0.0.1` means only this computer. `0.0.0.0` shares it on your network. |
| `campaigns_pin` | The PIN for the Campaigns, Arch and Model buttons. Change it if others use your network. |
| `ollama.model` | The narrator model. Run `ollama pull <name>` first. |
| `ollama.temperature` | How creative the narration is. 0 is the most steady. |
| `tts.enabled`, `tts.default_voice` | Voice on or off, and the starting voice. |

Restart the game after you change `config.yaml`. **Model**, in the **☰** menu at the top, changes the narrator for the
current session only. It goes back to `config.yaml` at the next restart.

---

## 14. When something goes wrong

| What you see | What to do |
|---|---|
| The dot beside the model is red, or "cannot reach the narrator" | Make sure Ollama is running, and that Setup finished downloading the model. |
| The first reply is very slow | The model is loading. Later replies are faster. |
| Replies are slow every time | Use a smaller model, or a computer with an NVIDIA card. |
| The narrator invents something or forgets | Say it again in other words. Press **Hint**. |
| Typing "go east" does nothing | Press the lit Exits button. See [section 5](#5-moving-around). |
| A picture did not change after an update | Reload the page with Ctrl+Shift+R. |
| You want to start over | **Campaigns**, then restart the campaign. To erase everything, use `Reset_Game`. |

Logs are in the `logs` folder. `logs/dnd.log` is the one to send if you report a bug.

Created by Michael Niles. Use of this code, in whole or in part, requires attribution. See `ATTRIBUTION.md`.
