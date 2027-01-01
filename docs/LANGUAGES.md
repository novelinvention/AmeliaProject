# Playing in other languages

The game is set up in English. You can add Spanish, French, German, Italian, Portuguese, Japanese, Chinese
(Simplified), Korean or Russian.

**A language appears in the campaign screen's menus only once it is installed.** Installing it means downloading its
read-aloud voices. If a language is missing from **You type in** and **Narrator responds in**, it is not installed yet.

## 1. Set up the game

Run `Setup.bat` (Windows) or `./setup.sh` (Linux) first, if you have not already. You need an internet connection for
the next step too.

## 2. Add the languages you want

Open a terminal in the game's folder. Name the languages by their codes:

| Code | Language | Code | Language |
|---|---|---|---|
| `es` | Spanish | `ja` | Japanese |
| `fr` | French | `zh` | Chinese (Simplified) |
| `de` | German | `ko` | Korean |
| `it` | Italian | `ru` | Russian |
| `pt` | Portuguese | `all` | every language above |

This example adds Spanish and French.

**Windows** (in the folder, click the address bar, type `cmd` and press Enter):

```bat
venv\Scripts\python.exe tools\fetch_language_voices.py es fr
```

**Linux**

```bash
venv/bin/python tools/fetch_language_voices.py es fr
```

A voice is usually about 60 MB and most languages have several. All of them together are about 1.5 GB. For Chinese and
Japanese the command also installs one extra library.

## 3. Choose the language

Start the game, press **Campaigns**, and under **Language** pick:

- **You type in**: the language you write your actions in.
- **Narrator responds in**: the language you read and hear.

The two are separate, so you can for instance type in English and read Spanish. Choose them **before** you load a
campaign; they cannot be changed afterwards. If the game was already running, close the campaign screen and open it
again to see a newly installed language.

## How many characters sound different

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

## Checking the translation

Tick **Show a link to verify the English** under the language menus. Each turn then gets a link showing the English the
game understood and the English the narrator wrote before translating.

## Good to know

When you start a game in another language, a note at the top of the story tells the players about these limits.

- The narrator model does the translating, on your computer. It can make mistakes, and replies take longer.
- Menus and buttons stay in English. Names of people and places keep their English spelling.
- **Characters keep their own voices, as far as the language has them** (see the table below). Only voices for your
  chosen language are used. Now and then, if the translation drops or splits a line of speech, the narrator reads that
  passage.
- Removing a language: delete its files from `data/tts/piper` (for Spanish, those starting `es_`).

## If a language does not appear

- Run the command from step 2 again. It skips what you already have and fetches what is missing.
- Check that `data/tts/piper` holds both a `.onnx` and a `.onnx.json` file for the voice.
- Check that read-aloud is on (`tts.enabled: true` in `config.yaml`). Without it only English is offered.
