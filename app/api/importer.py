"""Adventure Importer — web front end for tools/import_adventure.py.

This router does NOT reimplement the importer. It:
  * serves an annotated catalog of every CLI option as structured objects
    (GET /api/importer/options) so a UI can render pickers for them,
  * lists the candidate source files in to_import/ and the models on the
    import Ollama host,
  * builds the exact argv (build_import_argv — a pure, tested function),
  * runs `python tools/import_adventure.py …` as one subprocess at a time
    and streams its stdout back, parsing the tool's own banner/section
    lines into a live progress view.

Every value that reaches the subprocess is validated here: `source` must
be a real file under to_import/ or an http(s) URL; `output` and every
campaign-directory argument must resolve under campaigns/. Args are passed
as a list (never a shell string).

Import host rule (config.yaml, as revised 2026-09-13): an import runs on
the host and model named by `ollama.import_base_url` / `ollama.import_model`,
never silently on the live game's own model. A localhost host is the
normal setup (the import model is served from this machine, told apart
from the live game's model by name), so it is neither refused nor
flagged. What is flagged, as a warning, is a request that would run on
the live game's own host and model -- by choice, or because config.yaml
has no import keys to fall back on.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import os
import re
import sys
import time
import uuid
from collections import deque
from pathlib import Path
from typing import Any, Literal

import httpx
import yaml
from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from app.world.safe_url import safe_web_url  # noqa: E402

router = APIRouter(prefix="/api/importer", tags=["importer"])

REPO_ROOT = Path(__file__).resolve().parents[2]
TO_IMPORT_DIR = REPO_ROOT / "to_import"
CAMPAIGNS_DIR = REPO_ROOT / "campaigns"
IMPORT_SCRIPT = REPO_ROOT / "tools" / "import_adventure.py"
LOG_DIR = REPO_ROOT / "logs" / "imports"

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
_URL_RE = re.compile(r"^https?://", re.IGNORECASE)
_BANNER_RE = re.compile(r"^\s*║\s+(\S.*?\S)\s+║\s*$")      # print_banner title line
_SECTION_RE = re.compile(r"^\s*│\s+(\S.*?\S)\s+│\s*$")     # print_section title line
_RESULT_RE = re.compile(r"(?:Wrote\s+\d+\s*KB\s+to|Output:)\s+(\S.*campaign\.yaml)\s*$")
_TEXT_EXTS = {".txt", ".md", ".rst", ".markdown", ".text", ".adoc", ".html", ".htm"}


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
def _read_import_defaults() -> tuple[str, str]:
    """(import Ollama base URL, default import model) — mirrors
    tools/import_adventure.py's read_app_config(): the `import_*` keys,
    never the live-game `ollama.base_url`/`model`."""
    try:
        raw = yaml.safe_load((REPO_ROOT / "config.yaml").read_text("utf-8")) or {}
        o = raw.get("ollama", {})
        return (
            o.get("import_base_url") or o.get("base_url", "http://localhost:11434"),
            o.get("import_model") or o.get("model", "gemma4:e2b"),
        )
    except Exception:
        return "http://localhost:11434", "gemma4:e2b"


_STAGE_MODELS_MOD: Any = None


def _stage_models():
    """tools/stage_models.py (roles, suggestions, checks), or None where it is absent -- the Windows build ships no
    tools/ folder, and the page then simply offers no per-role choices."""
    global _STAGE_MODELS_MOD
    if _STAGE_MODELS_MOD is None:
        path = REPO_ROOT / "tools" / "stage_models.py"
        _STAGE_MODELS_MOD = False
        if path.is_file():
            if str(path.parent) not in sys.path:
                sys.path.insert(0, str(path.parent))
            try:
                import stage_models as _m  # type: ignore
                _STAGE_MODELS_MOD = _m
            except Exception:
                _STAGE_MODELS_MOD = False
    return _STAGE_MODELS_MOD or None


_STAGE_KEY_RE = re.compile(r"[a-z][a-z_]{0,40}")
_MODEL_NAME_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/@+\-]{0,199}")


def _read_live_game_defaults() -> tuple[str, str]:
    """(live-game Ollama base URL, live-game model) -- what an active
    campaign narrates with. ("", "") when config.yaml cannot be read."""
    try:
        raw = yaml.safe_load((REPO_ROOT / "config.yaml").read_text("utf-8")) or {}
        o = raw.get("ollama", {})
        return str(o.get("base_url") or ""), str(o.get("model") or "")
    except Exception:
        return "", ""


def _same_host(a: str, b: str) -> bool:
    """The same Ollama server, with every spelling of this machine
    (localhost, 127.0.0.1, 0.0.0.0, [::1]) counted as one."""
    def norm(url: str) -> str:
        u = (url or "").strip().lower().rstrip("/")
        return re.sub(r"(//|@)(127\.0\.0\.1|0\.0\.0\.0|\[::1\])(?=:|/|$)", r"\1localhost", u)
    return bool(a and b) and norm(a) == norm(b)


# ---------------------------------------------------------------------------
# Option catalog — every CLI flag as an annotated object
# ---------------------------------------------------------------------------
def _option_catalog() -> dict[str, Any]:
    _url, model = _read_import_defaults()
    return {
        "import_host": _url,
        "default_model": model,
        "operations": [
            {"id": "import", "label": "Full import",
             "help": "Read the source and build a complete campaign.yaml."},
            {"id": "list-chapters", "label": "List chapters only",
             "help": "Detect chapter/section titles and their page ranges, then stop. "
                     "Use the page numbers with the page-range options below."},
            {"id": "extract-only", "label": "Extract text only",
             "help": "Print the extracted source text and stop (for debugging a PDF)."},
            {"id": "from-extracts", "label": "Rebuild from extracts",
             "help": "Reassemble campaign.yaml from an existing _extracts/ folder — "
                     "no LLM calls. Point 'source' at the campaign directory."},
            {"id": "check-campaign", "label": "Check a campaign (read-only)",
             "help": "Cross-reference an existing campaign.yaml (connections, NPC / "
                     "encounter / quest references, stage order, chapters). No changes."},
            {"id": "audit-creatures", "label": "Audit creatures",
             "help": "Scan a campaign's encounters and report how each creature resolves "
                     "-- matched to a real stat block, or falling back to a generic bandit. "
                     "With 'Inline matched stat blocks' on, copies the matched SRD blocks "
                     "into the campaign's own bestiary: block so it plays right anywhere."},
            {"id": "research-relationships", "label": "Research NPC relationships",
             "help": "Step 1 of 2. For every named NPC already in the campaign, search "
                     "Wikipedia (no API key needed) and, grounded ONLY in what that page "
                     "directly states, distill any relationship to another NPC already in "
                     "this campaign's cast -- history a single imported book can't supply on "
                     "its own for a character from a long-running series. Never touches "
                     "campaign.yaml: writes _relationship_research_report.md (read this) and "
                     "_relationship_research_draft.yaml (edit or delete entries, then run "
                     "'Apply researched relationships')."},
            {"id": "apply-relationships", "label": "Apply researched relationships",
             "help": "Step 2 of 2. Reads _relationship_research_draft.yaml (whatever you left "
                     "in it after reviewing) and merges it into campaign.yaml's NPCs as "
                     "known_relationships. Writes campaign.yaml.bak first. Makes no model "
                     "calls -- run 'Research NPC relationships' first."},
            {"id": "backfill-cast", "label": "Backfill Cast Guide",
             "help": "Give an existing campaign (imported or hand-authored) its relationship "
                     "web: re-reads the book pair by pair so NPCs know who they already know, "
                     "since when, and what they call each other, plus each major character's "
                     "background and speaking voice. Only adds what is missing, never "
                     "overwrites; writes campaign.yaml.bak first. Pick the book as the source "
                     "file (optional if this campaign was imported with source text saved) "
                     "and the campaign to update."},
            {"id": "add-quotes", "label": "Add quotes to a campaign",
             "help": "Story mode: re-scan the source for notable quotes only and merge "
                     "them into an already-imported campaign (writes a .bak first)."},
            {"id": "backfill-prose", "label": "Backfill location prose",
             "help": "Generate per-location narration for an imported campaign without "
                     "re-importing. Needs no source file."},
            {"id": "backfill-dialogue", "label": "Backfill NPC dialogue",
             "help": "Generate per-NPC conversation lines for an imported campaign "
                     "without re-importing. Needs no source file."},
        ],
        "groups": [
            {
                "id": "identity",
                "title": "Source & identity",
                "options": [
                    {"key": "mode", "flag": "--mode", "type": "choice",
                     "choices": [
                         {"value": "", "label": "Auto-detect"},
                         {"value": "story", "label": "Story (novel / fiction)"},
                         {"value": "module", "label": "Module (TTRPG adventure)"},
                     ],
                     "default": "",
                     "label": "Import mode",
                     "help": "'story' turns a novel or short story into a playable campaign; "
                             "'module' imports a structured TTRPG adventure. Auto-detect lets "
                             "the model classify the text — and since this runs unattended, "
                             "its answer is used automatically. Pick Story or Module to be sure."},
                    {"key": "name", "flag": "--name", "type": "text",
                     "default": "", "label": "Campaign name",
                     "placeholder": "(use the title from the source)",
                     "help": "Overrides the campaign name shown in-app."},
                    {"key": "protagonist", "flag": "--protagonist", "type": "text",
                     "default": "", "label": "Protagonist name", "story_only": True,
                     "placeholder": "(auto-detected from the opening pages)",
                     "help": "Story mode. Set this when the book opens on a different "
                             "character's POV before introducing the real protagonist."},
                    {"key": "pov", "flag": "--pov", "type": "text",
                     "default": "", "label": "Play only this viewpoint", "story_only": True,
                     "placeholder": "(keep every viewpoint)",
                     "help": "Story mode, for a book that alternates viewpoint characters. "
                             "Name the one the game is played as (\"James Ward\"): only "
                             "the chapters told from that character's point of view are "
                             "imported, every other viewpoint's chapters are dropped first. "
                             "Also sets the protagonist. The importer front end offers this as a "
                             "dropdown of prospective protagonists detected from the source's own "
                             "chapters (GET /api/importer/pov-candidates, tools/pov_candidates.py) "
                             "with a free-text fallback; a plain API client can still just pass any "
                             "name as --pov directly."},
                    {"key": "output", "flag": "--output", "type": "text",
                     "default": "", "label": "Output folder", "under": "campaigns/",
                     "placeholder": "campaigns/<auto-slug>/",
                     "help": "Campaign directory to write. Must be under campaigns/. "
                             "Defaults to a slug of the campaign name."},
                ],
            },
            {
                "id": "model",
                "title": "Model",
                "options": [
                    {"key": "model", "flag": "--model", "type": "model",
                     "default": model, "label": "Import model",
                     "help": "Ollama model on the import host that does the extraction / "
                             "enrichment passes. Bigger is better here — this is not the "
                             "live-game model."},
                    {"key": "ollama_url", "flag": "--ollama-url", "type": "text",
                     "default": _url, "label": "Import Ollama host", "advanced": True,
                     "help": "Where the import model is served. It defaults to "
                             "ollama.import_base_url from config.yaml; this machine "
                             "(localhost) is fine."},
                ],
            },
            {
                "id": "extraction",
                "title": "Extraction",
                "options": [
                    {"key": "extraction_strategy", "flag": "--extraction-strategy",
                     "type": "choice",
                     "choices": [
                         {"value": "chunked", "label": "Chunked (default)"},
                         {"value": "deterministic-hybrid", "label": "Deterministic-hybrid (story, experimental)"},
                     ],
                     "default": "chunked", "label": "Strategy",
                     "help": "'chunked' reads the book chunk by chunk. 'deterministic-hybrid' "
                             "finds entities/quotes/chapters over the whole book first with "
                             "zero LLM calls, then one bounded call per confirmed entity. "
                             "Story mode only, still being proven."},
                    {"key": "grounding_filter", "flag": "--grounding-filter", "type": "choice",
                     "choices": [
                         {"value": "off", "label": "Off"},
                         {"value": "warn", "label": "Warn (default)"},
                         {"value": "enforce", "label": "Enforce"},
                     ],
                     "default": "warn", "label": "Grounding filter",
                     "help": "Drops an extracted NPC/location whose name never appears in the "
                             "source text. 'warn' logs candidates; 'enforce' removes them; "
                             "'off' disables. The single biggest precision lever."},
                    {"key": "skip_thin_chunks", "flag": "--skip-thin-chunks", "type": "flag",
                     "default": False, "label": "Skip thin chunks",
                     "help": "Skip the LLM call for a chunk with no new proper noun, no "
                             "dialogue, and no stated time. Cheaper on long novels, at some "
                             "risk of missing content."},
                ],
            },
            {
                "id": "quality",
                "title": "Enrichment passes",
                "options": [
                    {"key": "no_auto_doctor", "flag": "--no-auto-doctor", "type": "flag",
                     "default": False, "label": "Skip the automatic Campaign Doctor",
                     "help": "After the import the Doctor checks the campaign and lets the model fix "
                             "what it finds, without deleting anything, until the checks are clean or "
                             "it stops making progress. On by default; skipping it saves time."},
                    {"key": "no_cast_guide", "flag": "--no-cast-guide", "type": "flag",
                     "default": False, "label": "Skip the Cast Guide",
                     "help": "The Cast Guide re-reads the book so every NPC knows how they "
                             "relate to the others and to the protagonist (the fix for "
                             "characters acting like strangers), plus a background and a voice. "
                             "On by default; skipping it saves time and loses all of that."},
                    {"key": "generate_traps", "flag": "--generate-traps", "type": "flag",
                     "default": False, "label": "Generate traps",
                     "help": "Also ask for a plausible trap per location during the Secrets "
                             "& Traps pass. Off by default — traps land on ~15% of locations "
                             "even when asked for, so the pass mostly pays for thrown-away work."},
                    {"key": "batch_prose", "flag": "--batch-prose", "type": "flag",
                     "default": False, "label": "Batch location prose",
                     "help": "Generate location narration several locations per call instead "
                             "of one. Much faster against a slow remote model; output quality "
                             "vs. the one-at-a-time path not yet evaluated."},
                    {"key": "batch_secrets_traps", "flag": "--batch-secrets-traps", "type": "flag",
                     "default": False, "label": "Batch secrets & traps",
                     "help": "Same batching idea for the Secrets & Traps pass. Prototype."},
                    {"key": "batch_encounter_branches", "flag": "--batch-encounter-branches",
                     "type": "flag", "default": False, "label": "Batch encounter branches",
                     "help": "Same batching idea for the Encounter Branches pass (smaller "
                             "batches — that pass's per-item output is large). Prototype."},
                ],
            },
            {
                "id": "pages",
                "title": "Page range (PDF)",
                "options": [
                    {"key": "start_page", "flag": "--start-page", "type": "int",
                     "default": None, "label": "Start page", "min": 1,
                     "help": "Import from this page onward. PDF only. Requires an end page. "
                             "Use 'List chapters' to find page numbers."},
                    {"key": "end_page", "flag": "--end-page", "type": "int",
                     "default": None, "label": "End page", "min": 1,
                     "help": "Import up to and including this page. PDF only. Requires a start page."},
                    {"key": "keep_chapters", "flag": "--keep-chapters", "type": "flag",
                     "default": False, "label": "Keep chapters in a page range",
                     "help": "A page-restricted import normally strips chapter data. Set this "
                             "when the range is effectively the whole book minus front/back "
                             "matter, so chapter structure is still trustworthy."},
                    {"key": "skip_preamble", "flag": "--skip-preamble", "type": "flag",
                     "default": False, "label": "Skip a cold-open preamble", "story_only": True,
                     "help": "Story mode. If the book opens on a prologue centered on someone "
                             "other than the protagonist, start play at the protagonist's own "
                             "first chapter and strip preamble-only lore/quotes/stages."},
                ],
            },
            {
                "id": "output_extras",
                "title": "Output extras",
                "options": [
                    {"key": "export_module", "flag": "--export-module", "type": "flag",
                     "default": False, "label": "Also render a GM module doc",
                     "help": "Write a paper-playable GM toolkit to <output>/module.md — "
                             "location write-ups, secrets/traps/NPCs/encounters, stat tables. "
                             "Adds a proofread pass."},
                    {"key": "skip_proofread", "flag": "--skip-proofread", "type": "flag",
                     "default": False, "label": "Skip proofread pass", "advanced": True,
                     "help": "With 'Also render a GM module doc': skip the LLM proofread pass "
                             "over the whole rendered module. Most real books are too large to "
                             "fit in one LLM call's context window (a full novel can be 100K+ "
                             "tokens; a typical local server is configured for far less) -- for "
                             "anything beyond a short module, expect the proofread pass to fail "
                             "outright. It no longer aborts the import when that happens, but "
                             "checking this skips the doomed multi-minute call entirely."},
                    {"key": "dungeongen_url", "flag": "--dungeongen-url", "type": "text",
                     "default": "http://localhost:5050", "label": "Dungeongen URL",
                     "advanced": True,
                     "help": "Optional map-generation server used by the module doc for "
                             "dungeon floor plans. Skipped silently if unreachable."},
                    {"key": "force_prose", "flag": "--force-prose", "type": "flag",
                     "default": False, "label": "Force regenerate (backfill)",
                     "help": "With a backfill operation, regenerate entries that already "
                             "have prose/dialogue instead of skipping them."},
                    {"key": "inline", "flag": "--inline", "type": "flag",
                     "default": False, "label": "Inline matched stat blocks (audit)",
                     "help": "With 'Audit creatures': write the matched SRD stat blocks "
                             "into campaign.yaml's bestiary: block (writes a .bak first)."},
                    {"key": "debug_llm", "flag": "--debug-llm", "type": "flag",
                     "default": False, "label": "Debug LLM responses", "advanced": True,
                     "help": "Print the raw model response for every pass."},
                ],
            },
        ],
    }


# ---------------------------------------------------------------------------
# Request model + argv builder (pure, tested)
# ---------------------------------------------------------------------------
Operation = Literal[
    "import", "list-chapters", "extract-only", "from-extracts",
    "check-campaign", "audit-creatures", "add-quotes",
    "backfill-prose", "backfill-dialogue", "backfill-cast",
    "research-relationships", "apply-relationships",
]


class ImportSpec(BaseModel):
    operation: Operation = "import"
    source: str | None = None
    name: str | None = None
    protagonist: str | None = None
    pov: str | None = None
    mode: str | None = None
    output: str | None = None
    model: str | None = None
    ollama_url: str | None = None
    inline: bool = False
    extraction_strategy: str = "chunked"
    grounding_filter: str = "warn"
    skip_thin_chunks: bool = False
    generate_traps: bool = False
    batch_prose: bool = False
    batch_secrets_traps: bool = False
    batch_encounter_branches: bool = False
    no_cast_guide: bool = False
    no_auto_doctor: bool = False
    start_page: int | None = None
    end_page: int | None = None
    keep_chapters: bool = False
    skip_preamble: bool = False
    export_module: bool = False
    skip_proofread: bool = False
    dungeongen_url: str | None = None
    debug_llm: bool = False
    force_prose: bool = False
    # {role-or-stage: model} for --stage-model (plain Ollama; tools/stage_models.py). A blank model means "the main one".
    stage_models: dict[str, str] | None = None


def _resolve_source_file(name: str) -> str:
    p = (TO_IMPORT_DIR / name).resolve()
    if TO_IMPORT_DIR not in p.parents or not p.is_file():
        raise ValueError(f"source file {name!r} not found in to_import/")
    return str(p)


def _resolve_campaign_dir(name: str, *, must_exist: bool = True) -> str:
    p = (CAMPAIGNS_DIR / name).resolve()
    if CAMPAIGNS_DIR not in p.parents:
        raise ValueError(f"{name!r} is not under campaigns/")
    if must_exist and not (p / "campaign.yaml").is_file():
        raise ValueError(f"campaigns/{name}/campaign.yaml not found")
    return str(p)


def build_import_argv(spec: ImportSpec) -> tuple[list[str], list[str]]:
    """Return (args_after_the_script, warnings). Raises ValueError on bad input.

    The returned list is everything that goes AFTER
    `python tools/import_adventure.py`.
    """
    args: list[str] = []
    warns: list[str] = []
    op = spec.operation

    _url, default_model = _read_import_defaults()
    ollama_url = (spec.ollama_url or "").strip() or _url
    model = (spec.model or "").strip() or default_model
    _needs_model = op not in ("check-campaign", "audit-creatures", "apply-relationships")
    if _needs_model:
        # The rule as revised 2026-09-13 (config.yaml): a localhost import host is
        # the normal setup. What must not happen unnoticed is an import running on
        # the live game's own model -- picked by hand, or fallen back to because
        # config.yaml has no import keys.
        live_url, live_model = _read_live_game_defaults()
        if live_model and model == live_model and _same_host(ollama_url, live_url):
            warns.append(
                f"This would run the import on the live game's own model ({live_model}). "
                "Imports are meant to use the import model, set in config.yaml as "
                "ollama.import_model."
            )

    def _positional_source() -> str:
        s = (spec.source or "").strip()
        if not s:
            raise ValueError("source is required for this operation")
        return s if _URL_RE.match(s) else _resolve_source_file(s)

    # ---- operation shape -------------------------------------------------
    if op in ("import", "list-chapters", "extract-only"):
        args.append(_positional_source())
        if op == "list-chapters":
            args.append("--list-chapters")
        elif op == "extract-only":
            args.append("--extract-only")
    elif op == "from-extracts":
        if not spec.source:
            raise ValueError("point 'source' at the campaign directory to rebuild")
        args += [_resolve_campaign_dir(spec.source), "--from-extracts"]
    elif op == "check-campaign":
        if not spec.source:
            raise ValueError("'source' must be the campaign directory to check")
        args += ["--check-campaign", _resolve_campaign_dir(spec.source)]
    elif op == "audit-creatures":
        if not spec.source:
            raise ValueError("'source' must be the campaign directory to audit")
        args += ["--audit-creatures", _resolve_campaign_dir(spec.source)]
        if spec.inline:
            args.append("--inline")
    elif op == "add-quotes":
        args.append(_positional_source())
        if not spec.output:
            raise ValueError("'output' must be the existing campaign directory to add quotes to")
        args += ["--add-quotes-to", _resolve_campaign_dir(spec.output)]
    elif op == "backfill-prose":
        if not spec.source:
            raise ValueError("'source' must be the campaign directory to backfill")
        args += ["--backfill-prose", _resolve_campaign_dir(spec.source)]
        if spec.force_prose:
            args.append("--force-prose")
    elif op == "backfill-dialogue":
        if not spec.source:
            raise ValueError("'source' must be the campaign directory to backfill")
        args += ["--backfill-dialogue", _resolve_campaign_dir(spec.source)]
        if spec.force_prose:
            args.append("--force-prose")
    elif op == "backfill-cast":
        if not spec.output:
            raise ValueError("'output' must be the existing campaign directory to backfill")
        args += ["--backfill-cast", _resolve_campaign_dir(spec.output)]
        book = (spec.source or "").strip()
        if book:
            args += ["--source-text", _resolve_source_file(book)]
    elif op == "research-relationships":
        if not spec.source:
            raise ValueError("'source' must be the campaign directory to research relationships for")
        args += ["--research-relationships", _resolve_campaign_dir(spec.source)]
    elif op == "apply-relationships":
        if not spec.source:
            raise ValueError("'source' must be the campaign directory to apply relationships to")
        args += ["--apply-relationships", _resolve_campaign_dir(spec.source)]

    # ---- shared model flags (every op talks to Ollama except the pure
    #      read-only / deterministic campaign inspectors) ----
    if op not in ("check-campaign", "audit-creatures", "apply-relationships"):
        args += ["--model", model, "--ollama-url", ollama_url]

    # ---- a model per import role (--stage-model); blank = the main model ----
    if _needs_model and spec.stage_models:
        sm = _stage_models()
        for key, chosen in list(spec.stage_models.items())[:80]:
            key, chosen = str(key).strip(), str(chosen or "").strip()
            if not chosen:
                continue
            if not _MODEL_NAME_RE.fullmatch(chosen):
                raise ValueError(f"the model name {chosen!r} chosen for {key!r} has characters a model name cannot have")
            if sm is not None:
                try:
                    sm.parse_assignments([f"{key}={chosen}"])
                except ValueError as exc:
                    raise ValueError(str(exc)) from exc
            elif not _STAGE_KEY_RE.fullmatch(key):
                raise ValueError(f"{key!r} is not a role or stage name")
            args += ["--stage-model", f"{key}={chosen}"]

    # ---- flags that only make sense for a fresh import / rebuild --------
    if op in ("import", "from-extracts", "list-chapters", "extract-only", "add-quotes"):
        if spec.name and spec.name.strip():
            args += ["--name", spec.name.strip()]
    if op in ("import", "from-extracts"):
        if spec.output:
            args += ["--output", _resolve_campaign_dir(spec.output, must_exist=False)]
        if spec.mode in ("story", "module"):
            args += ["--mode", spec.mode]
        if spec.protagonist and spec.protagonist.strip():
            args += ["--protagonist", spec.protagonist.strip()]
        if op == "import" and spec.pov and spec.pov.strip():
            args += ["--pov", spec.pov.strip()]
        if spec.extraction_strategy == "deterministic-hybrid":
            args += ["--extraction-strategy", "deterministic-hybrid"]
        if spec.grounding_filter in ("off", "enforce"):
            args += ["--grounding-filter", spec.grounding_filter]
        for cond, flag in (
            (spec.skip_thin_chunks, "--skip-thin-chunks"),
            (spec.no_cast_guide, "--no-cast-guide"),
            (spec.no_auto_doctor, "--no-auto-doctor"),
            (spec.generate_traps, "--generate-traps"),
            (spec.batch_prose, "--batch-prose"),
            (spec.batch_secrets_traps, "--batch-secrets-traps"),
            (spec.batch_encounter_branches, "--batch-encounter-branches"),
            (spec.keep_chapters, "--keep-chapters"),
            (spec.skip_preamble, "--skip-preamble"),
            (spec.export_module, "--export-module"),
            (spec.export_module and spec.skip_proofread, "--skip-proofread"),
        ):
            if cond:
                args.append(flag)
        if spec.export_module and spec.dungeongen_url:
            args += ["--dungeongen-url", spec.dungeongen_url.strip()]

    # page range — import / list-chapters / extract-only, and the book range
    # a backfill-cast reads
    if op in ("import", "list-chapters", "extract-only", "backfill-cast"):
        if (spec.start_page is None) != (spec.end_page is None):
            raise ValueError("start page and end page must be set together")
        if spec.start_page is not None:
            if spec.start_page < 1 or spec.end_page < spec.start_page:
                raise ValueError("invalid page range")
            args += ["--start-page", str(spec.start_page), "--end-page", str(spec.end_page)]

    if spec.debug_llm:
        args.append("--debug-llm")

    return args, warns


# ---------------------------------------------------------------------------
# Job runner — one import at a time
# ---------------------------------------------------------------------------
class _Job:
    def __init__(self, job_id: str, argv: list[str], exe: str | None = None, script: Path | None = None,
                 kind: str = "import"):
        self.id = job_id
        self.argv = argv
        self.exe = exe or sys.executable
        self.script = script or IMPORT_SCRIPT
        self.kind = kind
        self.status = "running"          # running | succeeded | failed | cancelled
        self.started_at = time.time()
        self.ended_at: float | None = None
        self.returncode: int | None = None
        self.phase = ""
        self.sections: list[str] = []
        self.result_yaml: str | None = None
        self.error: str | None = None
        self.tail: deque[str] = deque(maxlen=400)
        self.proc: asyncio.subprocess.Process | None = None
        self._subs: list[asyncio.Queue] = []
        self.log_path = LOG_DIR / f"{job_id}.log"
        #: Models the model server had loaded before a GPU-using job started (art); put back when it ends.
        self.baseline: dict[str, Any] | None = None

    # -- event fan-out --------------------------------------------------
    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue()
        self._subs.append(q)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        with contextlib.suppress(ValueError):
            self._subs.remove(q)

    def _emit(self, event: dict) -> None:
        for q in list(self._subs):
            q.put_nowait(event)

    def snapshot(self) -> dict:
        return {
            "id": self.id,
            "kind": self.kind,
            "status": self.status,
            "argv": self.argv,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "elapsed": round((self.ended_at or time.time()) - self.started_at, 1),
            "returncode": self.returncode,
            "phase": self.phase,
            "sections": self.sections,
            "result_yaml": self.result_yaml,
            "result_campaign": (
                Path(self.result_yaml).parent.name if self.result_yaml else None
            ),
            "error": self.error,
            "tail": list(self.tail),
        }


_JOBS: dict[str, _Job] = {}
_JOB_ORDER: deque[str] = deque(maxlen=25)
_RUN_LOCK = asyncio.Lock()


def _current_running() -> _Job | None:
    return next((j for j in _JOBS.values() if j.status == "running"), None)



async def snapshot_models(base: str, transport: Any = None) -> dict[str, Any]:
    """What the model server has loaded right now: {"kind": "router"|"ollama", "loaded": [names], "pinned": [names]}.
    Empty ("kind": "") when it cannot be reached."""
    import httpx
    snap: dict[str, Any] = {"kind": "", "loaded": [], "pinned": []}
    try:
        async with httpx.AsyncClient(timeout=15, transport=transport) as c:
            r = await c.get(f"{base}/router/models")
            if r.status_code == 200 and "models" in r.json():
                rows = r.json()["models"]
                return {"kind": "router", "loaded": [m["model"] for m in rows if m.get("loaded")],
                        "pinned": [m["model"] for m in rows if m.get("pinned")]}
            r = await c.get(f"{base}/api/ps")
            if r.status_code == 200:
                return {"kind": "ollama", "loaded": [m.get("name") for m in r.json().get("models", []) if m.get("name")],
                        "pinned": []}
    except Exception:
        pass
    return snap


async def restore_models(base: str, snap: dict[str, Any], transport: Any = None) -> list[str]:
    """Load again whatever `snap` had loaded and is not loaded now. Router: pinning loads the model now, so a model
    that was not pinned is unpinned straight after (that does not unload it). Plain Ollama: an empty generate loads it.
    Returns the names brought back; a failure is skipped, never raised."""
    import httpx
    if not snap.get("kind") or not snap.get("loaded"):
        return []
    now = await snapshot_models(base, transport)
    if not now["kind"]:
        return []
    back: list[str] = []
    async with httpx.AsyncClient(timeout=600, transport=transport) as c:
        for name in snap["loaded"]:
            if name in now["loaded"]:
                continue
            try:
                if snap["kind"] == "router":
                    r = await c.post(f"{base}/router/models/{name}/pin")
                    if r.status_code < 300 and name not in snap["pinned"]:
                        await c.post(f"{base}/router/models/{name}/unpin")
                else:
                    r = await c.post(f"{base}/api/generate", json={"model": name})
                if r.status_code < 300:
                    back.append(name)
            except Exception:
                continue
    return back


async def _restore_baseline(job: "_Job") -> None:
    """Put the model server back the way it was before the job (the art job frees or fills the GPUs)."""
    snap, job.baseline = job.baseline, None
    if not snap:
        return
    try:
        url, _ = _read_import_defaults()
        job.tail.append("Putting the model server back as it was...")
        job._emit({"type": "line", "text": "Putting the model server back as it was..."})
        back = await restore_models(url.rstrip("/"), snap)
        msg = ("Reloaded: " + ", ".join(back)) if back else "Nothing needed reloading."
        job.tail.append(msg)
        job._emit({"type": "line", "text": msg})
    except Exception as exc:                        # never let this hide the job's own result
        job.tail.append(f"Could not restore the models: {exc}")


async def _pump(job: _Job) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONUNBUFFERED": "1", "NO_COLOR": "1"}
    try:
        job.proc = await asyncio.create_subprocess_exec(
            job.exe, str(job.script), *job.argv,
            cwd=str(REPO_ROOT), env=env,
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.STDOUT,
        )
    except Exception as exc:                       # pragma: no cover - spawn failure
        job.status, job.error, job.ended_at = "failed", f"could not start: {exc}", time.time()
        await _restore_baseline(job)
        job._emit({"type": "done", **job.snapshot()})
        return

    with job.log_path.open("w", encoding="utf-8") as fh:
        assert job.proc.stdout is not None
        async for raw in job.proc.stdout:
            line = _ANSI_RE.sub("", raw.decode("utf-8", "replace")).rstrip("\n")
            fh.write(line + "\n")
            fh.flush()
            job.tail.append(line)
            if m := _BANNER_RE.match(line):
                job.phase = m.group(1)
                job._emit({"type": "phase", "phase": job.phase})
            elif m := _SECTION_RE.match(line):
                sec = m.group(1)
                if sec not in job.sections:
                    job.sections.append(sec)
                job._emit({"type": "section", "section": sec})
            elif m := _RESULT_RE.search(line):
                job.result_yaml = m.group(1).strip()
            job._emit({"type": "line", "text": line})

    job.returncode = await job.proc.wait()
    job.ended_at = time.time()
    if job.status == "cancelled":
        pass
    elif job.returncode == 0:
        job.status = "succeeded"
    else:
        job.status = "failed"
        job.error = job.error or f"{job.kind} exited with code {job.returncode}"
    await _restore_baseline(job)
    job._emit({"type": "done", **job.snapshot()})


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@router.get("/options")
async def get_options() -> dict[str, Any]:
    return _option_catalog()


@router.get("/sources")
async def list_sources() -> list[dict[str, Any]]:
    if not TO_IMPORT_DIR.is_dir():
        return []
    out = []
    for p in sorted(TO_IMPORT_DIR.iterdir()):
        if not p.is_file() or p.name.startswith("."):
            continue
        ext = p.suffix.lower()
        out.append({
            "name": p.name,
            "ext": ext,
            "kind": "PDF" if ext == ".pdf" else ("text" if ext in _TEXT_EXTS else "file"),
            "size_kb": p.stat().st_size // 1024,
        })
    return out


def _campaign_title(yaml_path: Path) -> str:
    """The campaign's own title (its top-level `name:`), read cheaply from the head of the file so a list of large
    campaigns stays fast. "" when there is none. The folder name is often just the source file ("pg62")."""
    try:
        with open(yaml_path, "r", encoding="utf-8") as f:
            head = f.read(4096)
    except OSError:
        return ""
    m = re.search(r"^name:\s*(.+?)\s*$", head, re.M)
    if not m:
        return ""
    t = m.group(1).strip()
    if len(t) >= 2 and t[0] == t[-1] and t[0] in "\"'":
        t = t[1:-1]
    return t.strip()


@router.get("/campaigns")
async def list_campaign_dirs() -> list[dict[str, Any]]:
    if not CAMPAIGNS_DIR.is_dir():
        return []
    out = []
    for p in sorted(CAMPAIGNS_DIR.iterdir()):
        if not p.is_dir():
            continue
        out.append({
            "name": p.name,
            "title": _campaign_title(p / "campaign.yaml"),
            "has_yaml": (p / "campaign.yaml").is_file(),
            "has_extracts": (p / "_extracts").is_dir(),
        })
    return out


@router.get("/models")
async def list_models() -> dict[str, Any]:
    url, default_model = _read_import_defaults()
    names: list[str] = []
    error = None
    try:
        async with httpx.AsyncClient(timeout=6.0) as client:
            r = await client.get(url.rstrip("/") + "/api/tags")
            r.raise_for_status()
            names = sorted(m["name"] for m in r.json().get("models", []))
    except Exception as exc:
        error = f"could not reach import host {url}: {exc}"
    if default_model not in names:
        names.insert(0, default_model)
    return {"host": url, "models": names, "default": default_model, "error": error}


# ---------------------------------------------------------------------------
# Models per import role (tools/stage_models.py; IMPORTER_STAGE_MODELS.md). What kind of server this is, what it has
# installed, what would be suggested for each role, and what a campaign's earlier import saved. With the ollama-o-llama
# router the page keeps this behind an Advanced toggle; with plain Ollama it is shown and pre-filled.
# ---------------------------------------------------------------------------
_STAGE_PROBE_CACHE: dict[str, tuple[float, str, list]] = {}
_STAGE_PROBE_TTL = 20.0


def _probe_models(mod, url: str) -> tuple[str, list]:
    """(backend, installed models); cached briefly because the page asks again on every operation change."""
    hit = _STAGE_PROBE_CACHE.get(url)
    if hit and time.time() - hit[0] < _STAGE_PROBE_TTL:
        return hit[1], hit[2]
    backend = mod.detect_backend(url)
    installed = [] if backend == "unreachable" else mod.list_installed(url, details=(backend == "ollama"))
    _STAGE_PROBE_CACHE[url] = (time.time(), backend, installed)
    return backend, installed


def _builtin_embed_configured() -> bool:
    try:
        import yaml
        raw = yaml.safe_load((REPO_ROOT / "config.yaml").read_text("utf-8")) or {}
        return str((raw.get("memory") or {}).get("embed_provider", "builtin")).lower() == "builtin"
    except Exception:
        return True


@router.get("/stage-models")
async def stage_models_info(host: str | None = None, campaign: str | None = None) -> dict[str, Any]:
    mod = _stage_models()
    if mod is None:
        return {"available": False}
    url, default_model = _read_import_defaults()
    if host and host.strip():
        url = safe_web_url(host.strip())
        if not url:
            raise HTTPException(422, "host must be a plain http(s) URL")
    saved: dict[str, dict[str, str]] = {"roles": {}, "stages": {}}
    if campaign and campaign.strip():
        try:
            overview = Path(_resolve_campaign_dir(campaign.strip())) / "_extracts" / "overview.json"
            roles, stages = mod.saved_choices(json.loads(overview.read_text("utf-8")))
            saved = {"roles": roles, "stages": stages}
        except (ValueError, OSError):
            pass                                      # no such campaign, or nothing saved: no saved choices to show
    backend, installed = await asyncio.to_thread(_probe_models, mod, url)
    suggestions = ({role: {"model": x.model, "reason": x.reason} for role, x in mod.suggest(installed).items()}
                   if backend == "ollama" else {})
    # The app's own in-process CPU embedder does the name matching (config memory.embed_provider
    # "builtin", the default), so there is no embedding model to choose.
    builtin_embed = _builtin_embed_configured()
    if builtin_embed:
        suggestions.pop("embedding", None)
    return {
        "available": True,
        "host": url,
        "backend": backend,                           # "router" | "ollama" | "unreachable"
        "default_model": default_model,
        "min_ctx": mod.MIN_CTX,
        "roles": [{"id": rid, "title": info["title"], "weight": info["weight"], "blurb": info["blurb"],
                   "stages": [st for st, r in mod.STAGES.items() if r == rid]} for rid, info in mod.ROLES.items()
                  if not (builtin_embed and rid == "embedding")],
        "builtin_embedder": builtin_embed,
        "installed": [{"name": m.name, "size_gb": round(m.size_gb, 1), "params_b": m.params_b, "context_length": m.context_length,
                       "thinking": m.thinking, "embedding": m.embedding, "describe": m.describe()} for m in installed],
        "suggestions": suggestions,
        "saved": saved,
        "error": f"could not reach a model server at {url}" if backend == "unreachable" else None,
    }


# ---------------------------------------------------------------------------
# Art -- tools/scene_art.py (location backgrounds + NPC portraits) as a second
# job after an import. Linux only for now: it needs the separate art venv (torch,
# diffusers, rembg) and free GPU memory, so it runs in that venv's Python, one job
# at a time, and never while an import runs. Windows build: not offered.
# ---------------------------------------------------------------------------
ART_SCRIPT = REPO_ROOT / "tools" / "scene_art.py"


def _art_python() -> str | None:
    """The art venv's Python: config.yaml importer.art_python, else ../location_art_poc/venv. None when absent
    or not Linux (the feature is simply not offered)."""
    if not sys.platform.startswith("linux"):
        return None
    cands: list[Path] = []
    try:
        import yaml
        raw = yaml.safe_load((REPO_ROOT / "config.yaml").read_text("utf-8")) or {}
        if (raw.get("importer") or {}).get("art_python"):
            cands.append(Path(str(raw["importer"]["art_python"])).expanduser())
    except Exception:
        pass
    cands += [REPO_ROOT.parent / "location_art_poc" / "venv" / "bin" / "python",
              Path.home() / "source" / "location_art_poc" / "venv" / "bin" / "python"]
    return next((str(c) for c in cands if c.is_file()), None)


def _gpu_free() -> list[dict[str, Any]]:
    import subprocess
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.free,memory.total",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout
    except Exception:
        return []
    gpus = []
    for line in out.strip().splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) == 4 and parts[2].isdigit() and parts[3].isdigit():
            gpus.append({"index": int(parts[0]), "name": parts[1], "free_mib": int(parts[2]), "total_mib": int(parts[3])})
    return gpus


def _art_counts(campaign_dir: Path) -> dict[str, Any]:
    out: dict[str, Any] = {"locations": 0, "npcs": 0, "has_manifest": False}
    try:
        m = json.loads((campaign_dir / "art" / "manifest.json").read_text("utf-8"))
        out.update(has_manifest=True, locations=len(m.get("locations") or {}), npcs=len(m.get("npcs") or {}))
    except Exception:
        pass
    try:
        import yaml
        c = yaml.safe_load((campaign_dir / "campaign.yaml").read_text("utf-8")) or {}
        out["wanted_locations"] = len(c.get("locations") or [])
        out["wanted_npcs"] = len(c.get("npcs") or [])
    except Exception:
        pass
    return out


@router.get("/art/status")
async def art_status(campaign: str | None = None) -> dict[str, Any]:
    py = _art_python()
    if not py:
        return {"available": False,
                "reason": "Art needs a Linux machine with the separate art environment (location_art_poc/venv)."}
    info: dict[str, Any] = {"available": True, "python": py, "gpus": await asyncio.to_thread(_gpu_free)}
    if campaign and campaign.strip():
        try:
            info["campaign"] = _art_counts(Path(_resolve_campaign_dir(campaign.strip())))
        except ValueError as exc:
            raise HTTPException(422, str(exc))
    return info


class ArtSpec(BaseModel):
    campaign: str
    model: Literal["sdxl", "turbo"] = "sdxl"
    full_vram: bool = False
    force: bool = False
    #: Unload the models the model server holds (router or Ollama) first, to free the GPUs. Off by default:
    #: this also unloads the live game's narrator.
    unload_models: bool = False
    #: Redraw only these pictures (location ids / NPC names / bestiary keys). Any of them set means "just these,
    #: and redraw even if a picture exists"; the old picture is kept under art/_previous/ so it can be restored.
    locations: list[str] | None = None
    npcs: list[str] | None = None
    monsters: list[str] | None = None
    #: Draw the book cover (art/cover.png). Alone, it draws only the cover.
    cover: bool = False


async def _unload_server_models(base: str) -> list[str]:
    """Ask the model server to drop its loaded models. Router: POST /router/models/<name>/unload;
    plain Ollama: a keep_alive 0 request per loaded model. Returns what was unloaded."""
    import httpx
    done: list[str] = []
    async with httpx.AsyncClient(timeout=30) as c:
        try:
            r = await c.get(f"{base}/router/status")
            if r.status_code == 200 and "models" in r.json():
                for m in r.json()["models"]:
                    name = m.get("model")
                    if name and (await c.post(f"{base}/router/models/{name}/unload")).status_code < 300:
                        done.append(name)
                return done
        except Exception:
            pass
        try:
            ps = (await c.get(f"{base}/api/ps")).json().get("models", [])
            for m in ps:
                name = m.get("name")
                if name:
                    await c.post(f"{base}/api/generate", json={"model": name, "keep_alive": 0})
                    done.append(name)
        except Exception:
            pass
    return done


async def _launch_job(argv: list[str], exe: str, script: Path, kind: str, baseline: dict[str, Any] | None = None) -> _Job:
    async with _RUN_LOCK:
        if _current_running() is not None:
            raise HTTPException(409, "An import, art or music job is already running.")
        job_id = uuid.uuid4().hex[:12]
        job = _Job(job_id, argv, exe=exe, script=script, kind=kind)
        job.baseline = baseline
        _JOBS[job_id] = job
        _JOB_ORDER.append(job_id)
        for stale in list(_JOBS):
            if stale not in _JOB_ORDER:
                _JOBS.pop(stale, None)
        asyncio.create_task(_pump(job))
    return job


@router.post("/art/run")
async def run_art(spec: ArtSpec) -> dict[str, Any]:
    py = _art_python()
    if not py:
        raise HTTPException(422, "Art generation is not available on this machine.")
    try:
        cdir = Path(_resolve_campaign_dir(spec.campaign))
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    if _current_running() is not None:
        raise HTTPException(409, "An import or art job is already running. Wait for it to finish or cancel it.")
    unloaded: list[str] = []
    url, _ = _read_import_defaults()
    baseline = await snapshot_models(url.rstrip("/"))      # what to put back when the art job ends
    if spec.unload_models:
        unloaded = await _unload_server_models(url.rstrip("/"))
    argv = [str(cdir / "campaign.yaml"), "--model", spec.model]
    if spec.full_vram:
        argv.append("--full-vram")
    selected = {"location": spec.locations, "npc": spec.npcs, "monster": spec.monsters,
                "cover": ["cover"] if spec.cover else []}
    picked = any(v for v in selected.values())
    if spec.force or picked:
        argv.append("--force")
    if picked:
        # A scoped run draws only what it is told to; an empty list means "none of this kind".
        argv += ["--locations", *(spec.locations or [])]
        argv += ["--npcs", *(spec.npcs or [])]
        argv += ["--monsters", *(spec.monsters or [])]
        if spec.cover:
            argv.append("--cover")
        sa = _scene_art()
        if sa:
            for kind, keys in selected.items():
                for key in keys or []:
                    _keep_previous(cdir / "art", sa.asset_relpath(kind, key))
    job = await _launch_job(argv, py, ART_SCRIPT, "art", baseline=baseline)
    job_id = job.id
    return {"job_id": job_id, "unloaded": unloaded, "snapshot": job.snapshot()}


# -- Art gallery: list what is drawn, show/edit the prompt behind each picture, redraw chosen ones ----------------
_SCENE_ART_MOD: Any = None


def _scene_art():
    """tools/scene_art.py (prompt builders + overrides; torch is imported lazily there, so this is cheap), or None
    where the tools/ folder is absent."""
    global _SCENE_ART_MOD
    if _SCENE_ART_MOD is None:
        path = REPO_ROOT / "tools" / "scene_art.py"
        _SCENE_ART_MOD = False
        if path.is_file():
            if str(path.parent) not in sys.path:
                sys.path.insert(0, str(path.parent))
            try:
                import scene_art as _m  # type: ignore
                _SCENE_ART_MOD = _m
            except Exception:
                _SCENE_ART_MOD = False
    return _SCENE_ART_MOD or None


_ART_KINDS = ("location", "npc", "monster", "cover")


def _art_context(campaign: str, kind: str | None = None) -> tuple[Path, dict[str, Any], Any]:
    sa = _scene_art()
    if not sa:
        raise HTTPException(422, "Art tools are not available on this machine.")
    if kind is not None and kind not in _ART_KINDS:
        raise HTTPException(422, f"kind must be one of {', '.join(_ART_KINDS)}")
    try:
        cdir = Path(_resolve_campaign_dir(campaign.strip()))
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    try:
        data = yaml.safe_load((cdir / "campaign.yaml").read_text("utf-8")) or {}
    except Exception as exc:
        raise HTTPException(422, f"Could not read campaign.yaml: {exc}")
    return cdir, data, sa


def _keep_previous(art_dir: Path, rel: str) -> None:
    """Copy a picture that is about to be redrawn to art/_previous/<rel> (one generation back)."""
    import shutil
    src = art_dir / rel
    if src.is_file():
        dst = art_dir / "_previous" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def _art_image_info(art_dir: Path, rel: str) -> dict[str, Any]:
    f = art_dir / rel
    prev = art_dir / "_previous" / rel
    return {"image": rel if f.is_file() else None,
            "v": int(f.stat().st_mtime) if f.is_file() else 0,
            "has_previous": prev.is_file()}


@router.get("/art/items")
async def art_items(campaign: str) -> dict[str, Any]:
    cdir, data, sa = _art_context(campaign)
    art_dir = cdir / "art"
    ov = sa.load_prompt_overrides(art_dir)
    locs = []
    for l in data.get("locations") or []:
        if l.get("id"):
            locs.append({"key": l["id"], "name": l.get("name") or l["id"], "edited": l["id"] in ov["locations"],
                         **_art_image_info(art_dir, sa.asset_relpath("location", l["id"]))})
    npcs = []
    for n in data.get("npcs") or []:
        if n.get("name"):
            npcs.append({"key": n["name"], "name": n["name"], "edited": n["name"] in ov["npcs"],
                         **_art_image_info(art_dir, sa.asset_relpath("npc", n["name"]))})
    mons = []
    for k, e in (data.get("bestiary") or {}).items():
        if isinstance(e, dict):
            mons.append({"key": k, "name": e.get("name") or k, "edited": k in ov["monsters"],
                         **_art_image_info(art_dir, sa.asset_relpath("monster", k))})
    cover = [{"key": "cover", "name": "Book cover", "edited": "cover" in ov["covers"],
              **_art_image_info(art_dir, sa.asset_relpath("cover", "cover"))}]
    return {"locations": locs, "npcs": npcs, "monsters": mons, "covers": cover}


@router.get("/art/prompt")
async def art_prompt(campaign: str, kind: str, key: str) -> dict[str, Any]:
    cdir, data, sa = _art_context(campaign, kind)
    built = sa.built_prompt(data, kind, key)
    if built is None:
        raise HTTPException(404, f"No {kind} called {key!r} in this campaign.")
    row = sa.load_prompt_overrides(cdir / "art")[sa._ASSET_GROUPS[kind]].get(key)
    return {"built_prompt": built[0], "built_negative": built[1], "edited": bool(row),
            "prompt": row["prompt"] if row else built[0],
            "negative": (row.get("negative") or built[1]) if row else built[1]}


class ArtPromptSpec(BaseModel):
    campaign: str
    kind: Literal["location", "npc", "monster", "cover"]
    key: str
    #: The whole prompt for this picture. Empty = go back to the prompt built from the book.
    prompt: str = ""
    negative: str = ""


@router.put("/art/prompt")
async def save_art_prompt(spec: ArtPromptSpec) -> dict[str, Any]:
    cdir, data, sa = _art_context(spec.campaign, spec.kind)
    built = sa.built_prompt(data, spec.kind, spec.key)
    if built is None:
        raise HTTPException(404, f"No {spec.kind} called {spec.key!r} in this campaign.")
    prompt, negative = spec.prompt.strip(), spec.negative.strip()
    # Saving the built text unchanged is not an edit.
    if prompt == built[0].strip() and (not negative or negative == built[1].strip()):
        prompt = negative = ""
    sa.save_prompt_override(cdir / "art", spec.kind, spec.key, prompt, negative)
    return {"edited": bool(prompt)}


class ArtRestoreSpec(BaseModel):
    campaign: str
    kind: Literal["location", "npc", "monster", "cover"]
    key: str


@router.post("/art/restore")
async def restore_art(spec: ArtRestoreSpec) -> dict[str, Any]:
    """Put back the picture that was there before the last redraw (the two swap, so this can be undone too)."""
    import shutil
    cdir, _data, sa = _art_context(spec.campaign, spec.kind)
    if _current_running() is not None:
        raise HTTPException(409, "An art job is running; wait for it to finish.")
    art_dir = cdir / "art"
    rel = sa.asset_relpath(spec.kind, spec.key)
    prev, cur = art_dir / "_previous" / rel, art_dir / rel
    if not prev.is_file():
        raise HTTPException(404, "There is no earlier picture to put back.")
    tmp = cur.with_suffix(".swap")
    if cur.is_file():
        shutil.copy2(cur, tmp)
    shutil.copy2(prev, cur)
    if tmp.is_file():
        tmp.replace(prev)
    else:
        prev.unlink()
    return {"ok": True}


@router.get("/art/image")
async def art_image(campaign: str, path: str):
    from fastapi.responses import FileResponse
    try:
        cdir = Path(_resolve_campaign_dir(campaign.strip()))
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    art_dir = (cdir / "art").resolve()
    f = (art_dir / path).resolve()
    if art_dir not in f.parents or f.suffix.lower() != ".png" or not f.is_file():
        raise HTTPException(404, "No such picture.")
    return FileResponse(f, headers={"Cache-Control": "no-cache"})


# ---------------------------------------------------------------------------
# Music -- tools/music_fetch.py: free ambient music for a campaign, downloaded, placed and credited.
# Linux only for now (the Windows build has no importer). Runs in this server's own Python; needs only internet.
# ---------------------------------------------------------------------------
MUSIC_SCRIPT = REPO_ROOT / "tools" / "music_fetch.py"


def _music_available() -> bool:
    return sys.platform.startswith("linux") and MUSIC_SCRIPT.is_file()


def _music_state(campaign_dir: Path) -> dict[str, Any]:
    out: dict[str, Any] = {"files": 0, "has_block": False}
    try:
        out["files"] = len([f for f in (campaign_dir / "music").iterdir() if f.suffix.lower() in (".mp3", ".ogg", ".wav", ".m4a")])
    except OSError:
        pass
    try:
        import yaml
        c = yaml.safe_load((campaign_dir / "campaign.yaml").read_text("utf-8")) or {}
        m = c.get("music") if isinstance(c.get("music"), dict) else {}
        out["has_block"] = bool(m)
        out["placed"] = len(m.get("locations") or {})
        out["wanted_locations"] = len(c.get("locations") or [])
    except Exception:
        pass
    return out


@router.get("/music/status")
async def music_status(campaign: str | None = None) -> dict[str, Any]:
    if not _music_available():
        return {"available": False, "reason": "Music fetching needs a Linux machine with the importer."}
    info: dict[str, Any] = {"available": True}
    if campaign and campaign.strip():
        try:
            info["campaign"] = _music_state(Path(_resolve_campaign_dir(campaign.strip())))
        except ValueError as exc:
            raise HTTPException(422, str(exc))
    return info


class MusicSpec(BaseModel):
    campaign: str
    plan_only: bool = False
    #: Replace a `music:` block the campaign already has (the old file is backed up first).
    replace_existing: bool = False


@router.post("/music/run")
async def run_music(spec: MusicSpec) -> dict[str, Any]:
    if not _music_available():
        raise HTTPException(422, "Music fetching is not available on this machine.")
    try:
        cdir = Path(_resolve_campaign_dir(spec.campaign))
    except ValueError as exc:
        raise HTTPException(422, str(exc))
    argv = [str(cdir / "campaign.yaml")]
    if spec.plan_only:
        argv.append("--plan")
    if spec.replace_existing:
        argv.append("--force")
    job = await _launch_job(argv, sys.executable, MUSIC_SCRIPT, "music")
    return {"job_id": job.id, "snapshot": job.snapshot()}


# ---------------------------------------------------------------------------
# POV candidates -- tools/pov_candidates.py, run out-of-process like the
# importer itself (it does real PDF extraction, seconds to a minute on a
# long book). Cached by (resolved path, mtime, size, page range) so
# flipping "Import mode" or re-rendering the identity panel doesn't re-run
# it; a source file changing on disk invalidates its own cache entry.
# ---------------------------------------------------------------------------
POV_CANDIDATES_SCRIPT = REPO_ROOT / "tools" / "pov_candidates.py"
_POV_CACHE: dict[tuple[str, float | None, int | None, int | None, int | None], dict[str, Any]] = {}
_POV_CACHE_ORDER: deque[tuple] = deque(maxlen=20)


@router.get("/pov-candidates")
async def pov_candidates(source: str, start_page: int | None = None,
                          end_page: int | None = None) -> dict[str, Any]:
    """Prospective protagonists for the --pov dropdown, detected from the
    source's own chapter structure (tools/pov_candidates.py) -- no model
    call, so this is safe to run as soon as a source is picked."""
    src = (source or "").strip()
    if not src:
        return {"ok": False, "error": "no source selected"}
    try:
        resolved = src if _URL_RE.match(src) else _resolve_source_file(src)
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}

    stat = None if _URL_RE.match(resolved) else Path(resolved).stat()
    cache_key = (resolved, stat.st_mtime if stat else None, stat.st_size if stat else None,
                start_page, end_page)
    if cache_key in _POV_CACHE:
        return _POV_CACHE[cache_key]

    argv = ["venv/bin/python" if (REPO_ROOT / "venv/bin/python").exists() else sys.executable,
            str(POV_CANDIDATES_SCRIPT), resolved, "--json"]
    if start_page is not None and end_page is not None:
        argv += ["--start-page", str(start_page), "--end-page", str(end_page)]
    try:
        proc = await asyncio.create_subprocess_exec(
            *argv, cwd=str(REPO_ROOT), stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=180)
    except asyncio.TimeoutError:
        proc.kill()
        return {"ok": False, "error": "timed out detecting POV candidates (source too large?)"}
    if proc.returncode != 0:
        return {"ok": False, "error": stderr.decode(errors="replace").strip()[-2000:] or "pov_candidates.py failed"}
    try:
        result = {"ok": True, **json.loads(stdout.decode(errors="replace"))}
    except json.JSONDecodeError:
        return {"ok": False, "error": "could not parse pov_candidates.py output"}

    if len(_POV_CACHE_ORDER) == _POV_CACHE_ORDER.maxlen:
        _POV_CACHE.pop(_POV_CACHE_ORDER[0], None)
    _POV_CACHE_ORDER.append(cache_key)
    _POV_CACHE[cache_key] = result
    return result


@router.post("/preview")
async def preview(spec: ImportSpec) -> dict[str, Any]:
    try:
        args, warns = build_import_argv(spec)
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}
    cmd = ["python", "tools/import_adventure.py", *args]
    return {"ok": True, "argv": args, "command": " ".join(_shquote(c) for c in cmd),
            "warnings": warns}


def _shquote(s: str) -> str:
    return s if re.fullmatch(r"[\w@%+=:,./-]+", s or "") else "'" + s.replace("'", "'\\''") + "'"


@router.post("/run")
async def run_import(spec: ImportSpec) -> dict[str, Any]:
    if _current_running() is not None:
        raise HTTPException(409, "An import is already running. Wait for it to finish or cancel it.")
    try:
        args, warns = build_import_argv(spec)
    except ValueError as exc:
        raise HTTPException(422, str(exc))

    async with _RUN_LOCK:
        if _current_running() is not None:
            raise HTTPException(409, "An import is already running.")
        job_id = uuid.uuid4().hex[:12]
        job = _Job(job_id, args)
        _JOBS[job_id] = job
        _JOB_ORDER.append(job_id)
        # prune old finished jobs beyond the ring
        for stale in list(_JOBS):
            if stale not in _JOB_ORDER:
                _JOBS.pop(stale, None)
        asyncio.create_task(_pump(job))
    return {"job_id": job_id, "warnings": warns, "snapshot": job.snapshot()}


@router.get("/jobs")
async def list_jobs() -> list[dict[str, Any]]:
    return [_JOBS[j].snapshot() for j in reversed(_JOB_ORDER) if j in _JOBS]


@router.get("/jobs/{job_id}")
async def get_job(job_id: str) -> dict[str, Any]:
    job = _JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "job not found")
    return job.snapshot()


@router.post("/jobs/{job_id}/cancel")
async def cancel_job(job_id: str) -> dict[str, Any]:
    job = _JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "job not found")
    if job.status != "running" or job.proc is None:
        return job.snapshot()
    job.status = "cancelled"
    with contextlib.suppress(ProcessLookupError):
        job.proc.terminate()
    return job.snapshot()


@router.get("/jobs/{job_id}/stream")
async def stream_job(job_id: str):
    job = _JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "job not found")

    async def gen():
        # replay current state so a late subscriber isn't blank
        yield f"data: {_json({'type': 'snapshot', **job.snapshot()})}\n\n"
        if job.status != "running":
            yield f"data: {_json({'type': 'done', **job.snapshot()})}\n\n"
            return
        q = job.subscribe()
        try:
            while True:
                try:
                    ev = await asyncio.wait_for(q.get(), timeout=15.0)
                except asyncio.TimeoutError:
                    yield ": keepalive\n\n"
                    continue
                yield f"data: {_json(ev)}\n\n"
                if ev.get("type") == "done":
                    return
        finally:
            job.unsubscribe(q)

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


def _json(obj: Any) -> str:
    import json
    return json.dumps(obj, default=str)
