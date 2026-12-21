# Model Comparison Test Suite

`tools/model_compare.py` compares DM narration quality and response
latency across every local Ollama chat model, using the real, running
app — not fixed prompt fixtures.

It runs nine scripted scenarios (the known narration-quality failure modes
found and fixed during development, plus travel and NPC-dialogue checks)
against each model, through a disposable copy of a campaign template, and
produces a pass/fail leaderboard plus timing comparison.

## Prerequisites

- The DND_LLM server running (`python main.py`), or let the example
  scripts below start it for you.
- Ollama running (`ollama serve`) with at least one chat model pulled
  (e.g. `ollama pull qwen2.5:7b`).

## Quick start

```powershell
# Easiest: starts the server if needed, auto-detects every local chat
# model, and asks whether you want to check for new models to download.
.\run_model_compare.ps1

# Fast sanity check: one model, no discovery prompt -- confirms the
# harness itself still works without waiting for a full comparison.
.\run_model_compare_quick.ps1
```

Or call the script directly:

```bash
python tools/model_compare.py
python tools/model_compare.py --models qwen2.5:7b,llama3.2:latest,gemma3:latest
python tools/model_compare.py --no-discover --max-dice-attempts 3
```

## What it tests

Run in this order per model (a real character travels between real
locations via the actual move-button API throughout):

| Scenario | What it checks |
|---|---|
| NPC interaction | A living, named NPC (Fenorzel Ulisa) is voiced with actual dialogue when directly addressed — not skipped, ignored, or narrated as dead/absent. |
| Location drift | A non-movement query ("What is visible from here?") doesn't get narrated as arriving somewhere else while mechanically stationary. |
| Exact repeat | The same action sent twice doesn't produce a verbatim-identical response. |
| Partial/internal repeat | A later, different action doesn't re-narrate part of an earlier turn verbatim. |
| Travel out | After a real button-move to a new location, the narration correctly grounds itself there (no drift to a third place, and actually names the real destination). |
| Travel back | Same check on the return trip — confirms the model doesn't get "stuck" narrating the place it just left. |
| Item hallucination | Once a search genuinely finds nothing, the DM doesn't invent finding/taking a real item that already belongs to someone else. |
| Deceased NPC | A dead NPC isn't narrated as alive, speaking, or present. |
| Dice contradiction | The narration doesn't describe the opposite of what the roll actually determined (wrong outcome word, or an invented competing d20 of its own), in either direction. |

Seven of these (drift, exact repeat, partial repeat, travel out, travel
back, item hallucination, dice contradiction) reuse the *exact same
detection code* the live production guards use (`app/agents/narrator.py`'s
`detect_location_drift` / `detect_item_hallucination` /
`detect_dice_contradiction` / `_dedupe_narration`) — not a separate,
possibly-drifted copy of the logic; travel out/back call the identical
`detect_location_drift` function as the drift scenario, just checked
right after a real move instead of while stationary. The other two
(NPC interaction, deceased NPC) use bespoke, test-only heuristics, since
no production guard exists for either failure class today (both were
originally fixed by strengthening prompt instructions alone, with no
post-hoc correction).

Each scenario reports **pass**, **fail**, or **inconclusive** (e.g. no
roll was ever triggered within `--max-dice-attempts` retries, so nothing
could be checked). The report also tracks response time per
scenario, an average per turn, and a **total** for each model — every
real LLM call it made (including setup calls and dice retries, not just
the one scored call per scenario) — deliberately excluding the one-time
model-switch/load cost, which is reported separately.

## Model discovery

By default (unless `--models` or `--no-discover` is passed), the tool
asks whether you want to check for additional models to download before
comparing. If you say yes, it:

- Detects free VRAM via `nvidia-smi` (reports "unknown" if no NVIDIA
  GPU/driver is found, rather than guessing).
- Detects free disk space wherever Ollama actually stores models
  (respects the `OLLAMA_MODELS` environment variable if set).
- Shows a shortlist of well-known models not already installed and sized
  to fit your free VRAM, each with an approximate download size, flagging
  any that wouldn't fit your free disk space.
- Lets you pick specific ones, `all`, or skip, then runs `ollama pull`
  for whatever you choose.

**This shortlist is a hand-verified snapshot, not a live search** —
Ollama has no API to browse or search its full remote catalog (only
`/api/tags`, which lists models already pulled locally). Re-verify
against [ollama.com/library](https://ollama.com/library) if it's been a
while since the list in `tools/model_compare.py` was last checked.
Actual download time isn't estimated — it depends entirely on your
connection speed.

## Safety

The comparison runs against a disposable copy of the campaign template
(default: `example_campaign`), never your real campaign. Your actual
active campaign is remembered before the run and reactivated afterward
even if the run errors partway through; the disposable test campaign is
deleted when the run finishes.

## Output

```
playtests/<timestamp>_model_compare/transcript.md   — every turn, verbatim, live-updated
playtests/<timestamp>_model_compare/report.md       — leaderboard + timing
```

## Switching models after you've decided

Once you've picked a winner from the comparison report, `select_model.py`
lets you actually switch to it without hand-editing YAML:

```bash
python tools/select_model.py
```

Lists your installed chat models in a numbered menu (current one marked),
updates `config.yaml`'s `ollama.model` to whichever you pick, and offers
to restart the server for you (only if you confirm — it never restarts
anything without asking). It edits only the one `model:` line as a
targeted text change, not a full YAML parse/re-dump — that would silently
strip every comment in `config.yaml` (several of which document real,
non-obvious decisions, like the narration guard toggles).

## Other tools in this directory

- `playtest.py` — a single LLM plays the game as a player character
  through the real API, for general regression/exploration testing.
- `companion.py` — joins your live game as an LLM-controlled party member
  you can address by name.
- `import_adventure.py` — imports module/story text into a playable
  campaign YAML. Can also be driven by Claude Code directly instead of the
  local model, with no API calls -- see [`CLAUDE_IMPORT.md`](../CLAUDE_IMPORT.md)
  at the repo root.
- `monitor.py` — real-time console monitor: server/Ollama status plus
  every question and answer passing between the game and the LLM, live,
  as actual play happens. Easiest: `.\run_monitor.ps1` (PowerShell) or
  `./run_monitor.sh` (bash) from the repo root -- both activate the venv
  for you and take the same options (`-Full`/`--full` for the raw prompt
  instead of just the condensed player action, `-Replay`/`--replay N`,
  etc.). Or call it directly: `python tools/monitor.py` (Ctrl+C to exit);
  see its own module docstring for the full option list.
- `screen_ocr.py` — unrelated to the game itself: drag a frame around any
  part of the screen and get the text inside it, printed to the console
  and copied to the clipboard. Needs `tesseract-ocr` and `python3-tk`
  installed system-wide first (`sudo apt install tesseract-ocr
  python3-tk` on Debian/Ubuntu) in addition to this repo's normal venv
  packages. Run via `./run_screen_ocr.sh` from the repo root, or directly:
  `python tools/screen_ocr.py` (Esc cancels the selection); see its own
  module docstring for the full option list (`--lang`, `--scale`,
  `--save-image`, `--no-clipboard`).
