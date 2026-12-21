# Choosing a model for each import role

**Short version.** If you run the importer through the `ollama-o-llama` router, do nothing: every stage uses the one
`--model` (the router's `import` name), exactly as before. If you run plain Ollama, you can let each *role* of the
import use a different installed model, and the importer can suggest which.

Status: built in two steps. Step 1: the command line, `config.yaml`, checks, suggestions and saved choices. Step 2: a
per-role section on the /importer web page (below).

## Why

Reading a 90,000-word book is a different job from deciding whether two NPC names are duplicates. A big, slow model is
worth it for the first and wasted on the second. With one model per import you pay for the biggest model on every small
check; with a model per role you can give the heavy roles your best model and the checks a smaller, faster one.

## Roles

| role | what it covers | weight |
|---|---|---|
| `extraction` | overview, chapter detection, the chunk-by-chunk extraction of places, people, quests, quotes | heavy |
| `checks` | duplicate and fragment detection, protagonist checks, quest and chapter bookkeeping, validation | light |
| `cast` | the Cast Guide: who knows whom, since when; each major character's background and voice | heavy |
| `prose` | room descriptions, secrets and traps, encounter branches, story hook, chapter recaps, NPC lines | heavy |
| `grounded` | the book's own dialogue, deaths by chapter, pronunciations, story polish, player orientation | heavy |
| `review` | the final proofread and the consistency check | heavy |
| `embedding` | the small model that matches an NPC name against the book | embedding |

`import_adventure.py --list-stages` prints this with the individual stage ids. A single stage can be given its own model;
a stage beats its role.

## Using it (plain Ollama)

```bash
# What is installed, and what would be suggested for each role (read-only)
venv/bin/python tools/import_adventure.py --suggest-models --ollama-url http://localhost:11434

# Take the suggestions for every role you did not choose yourself
venv/bin/python tools/import_adventure.py book.pdf --auto-models

# Or choose: a role, and one stage that differs
venv/bin/python tools/import_adventure.py book.pdf --model gemma3:27b \
    --stage-model checks=gemma3:12b --stage-model story_hook=phi4:14b
```

The same choices can live in `config.yaml` (import-only, like `import_model`):

```yaml
ollama:
  stage_models: {checks: "gemma3:12b", cast: "phi4:14b"}
```

Order of precedence for one stage: `--stage-model` (stage, then role) > the choices the campaign's earlier import saved >
`config.yaml` > `--auto-models` > the single `--model`.

## What the importer does with your choices

- **Checks them first (plain Ollama).** Every model you chose must be installed (otherwise the import stops before doing
  any work, naming what is installed and the `ollama pull` command). It warns when a model's context window is under 32k
  (the importer always asks for 32k or more), when it is under 7B for a heavy role, and notes when a model "thinks"
  before answering (slower on every call). An embedding model cannot be used for text, or the reverse.
- **Saves them.** The choices go into the campaign's `_extracts/overview.json`, so `--from-extracts` and the `--backfill-*`
  modes use the models that wrote the campaign unless you say otherwise. A rebuild with new choices updates the saved ones.
- **Logs them.** `_import_log.jsonl` records the first use of each stage with its model.

## What the suggestions do (and do not) know

`--suggest-models` and `--auto-models` read each installed model's size, parameter count and context window from the
server. Heavy roles get the biggest model that has a 32k+ window and does not think out loud; the many small checks get
the smallest model that is still 7B or more; the embedding role gets an installed embedding model. They **do not know how
much GPU memory you have**: a suggestion larger than your GPU runs partly on the CPU, which is much slower, and the
suggestion says so when it is over 20 GB. Treat them as a starting point.

## With the ollama-o-llama router

The router is detected by asking it for `/router/status`. When it answers, nothing is suggested or checked and every stage
keeps the single model. You can still pass `--stage-model` if you want to: the names are then the router's own and are not
checked. `--auto-models` is ignored with a note.

## On the /importer web page

The page has a **Models for each part of the import** section under *Model*, one dropdown per role, each showing the
installed models with their size and context window (embedding models only under the embedding role).

- **Plain Ollama:** the section is open and **pre-filled with the suggestions**, so you can see exactly what will run
  (every choice also shows in the command preview as a `--stage-model`). *Use the suggestions* restores them;
  *Same model for everything* clears every choice. Each row notes a context window under 32k or a model that thinks.
- **ollama-o-llama router:** the section is collapsed under **Advanced: models for each part of the import (not needed with
  the router)**. Nothing is pre-filled and nothing is sent unless you choose something there; then it is honoured.
- **Rebuild from extracts and the backfills:** nothing is pre-filled. The page says the campaign keeps the models it was
  imported with (rows show "Keep: ..." from the campaign's saved choices) unless you change a part. A full import and a
  rebuild keep separate choices, so one never leaks into the other.
- **No model calls** (check a campaign, audit creatures, apply relationships): no chooser. **Server unreachable:** a note
  instead of dropdowns. Choices are remembered in the browser; any that are no longer installed are dropped with a notice.
- The page asks the server (`GET /api/importer/stage-models`) what kind of server it is and what is installed, and sends the
  choices as `stage_models` with the import request. Where `tools/stage_models.py` is absent (the Windows build) the section
  is simply not offered.

## Costs and cautions

- Each switch between models loads that model (30 to 120 seconds for a big one) and, on a shared GPU, can evict the model
  your live game uses. Two or three distinct models is sensible; seven is slow.
- Different models follow JSON and prompt style differently. The prompts were tuned on phi-4 and Gemma-class models.
- Not tested against a real plain Ollama on the machine this was written on (Ollama is not installed there): the model
  list, the per-model details and the router check were tested against a stand-in server. Ollama's `/api/show` fields
  have varied between versions; if details are missing the importer falls back to guessing from the model name and
  says the context window is unknown.
