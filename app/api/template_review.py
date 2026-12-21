"""Campaign doctor -- the import model reviews and fixes a campaign TEMPLATE.

Opened from the campaign selection screen. The user describes what is wrong
("Kelonis is called 'Flat Area'", "the innkeeper is in the wrong chapter"); the
import model (config.yaml ollama.import_base_url / import_model -- never the
live narrator) looks through campaigns/<name>/campaign.yaml with READ tools
and PROPOSES edits with WRITE tools (app/campaign_loader/template_edit.py).

Same safety shape as Arch (app/api/arch.py), but for the template file:
  * PIN re-verified server-side on every endpoint;
  * chat() never touches disk -- it edits an in-memory working copy and
    returns the proposed actions;
  * apply() re-runs the confirmed actions against the file as it is NOW,
    refuses edits that introduce new integrity problems, keeps
    campaign.yaml.bak, and appends to campaigns/<name>/review_log.jsonl.
Existing saves are untouched: restart a campaign to load the fixed template.
"""
from __future__ import annotations

import copy
import httpx
import importlib.util
import json
import logging
import re
import sys
import time
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.api.arch import _verify_pin
from app.api.campaigns import _template_yaml_path
from app.campaign_loader import story_flow, story_repair, template_edit as te
from app.config import OllamaConfig
from app.llm.client import OllamaClient
from app.llm.json_extract import extract_json
from app.llm.prompt_loader import load_prompt

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/campaigns/templates", tags=["template-review"])

MAX_STEPS = 14           # model rounds per user message
MAX_CALLS_PER_STEP = 6
MAX_PENDING = 25         # staged changes at once
MAX_RESULT_CHARS = 6000  # per tool result fed back to the model
MAX_HISTORY = 8
CALL_TIMEOUT = 240       # s per call. Must exceed the ~155 s a runaway-thinking call takes to hit the server's
                         # 20k-token cap: the model has ONE slot and keeps generating an abandoned request,
                         # so giving up early just queues the retry behind it.
MAX_EMPTY_RETRIES = 2    # extra tries when a call returns no answer
MAX_REPAIRS = 2          # times the model is sent back to fix its own broken proposal
REPO_ROOT = Path(__file__).resolve().parents[2]


class ReviewAction(BaseModel):
    tool: str
    args: dict[str, Any] = Field(default_factory=dict)
    summary: str = ""
    action_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:8])


class ReviewChatRequest(BaseModel):
    pin: str
    message: str
    model: str = ""      # chosen in the Doctor's dropdown; empty = the server's import model
    history: list[dict[str, str]] = Field(default_factory=list)
    pending: list[ReviewAction] = Field(default_factory=list)


class ReviewApplyRequest(BaseModel):
    pin: str
    actions: list[ReviewAction]


class PinOnly(BaseModel):
    pin: str


class RepairRequest(BaseModel):
    pin: str
    apply: bool = False   # False = preview only; nothing is written


# ---------------------------------------------------------------------------
# Model + checks
# ---------------------------------------------------------------------------
def _make_llm(model_override: str = "") -> OllamaClient:
    """Client for the IMPORT host. The model is the one the user picked in the Doctor, else the server's import
    model (same host/model the importer uses)."""
    from app.api.importer import _read_import_defaults
    base, model = _read_import_defaults()
    chosen = (model_override or "").strip()
    if chosen and len(chosen) <= 200 and "\n" not in chosen:
        model = chosen
    return OllamaClient(OllamaConfig(
        base_url=base, model=model, timeout=600, temperature=0.1, num_ctx=32768,
    ))


_MODELS_CACHE: dict[str, tuple[float, list[str]]] = {}
_MODELS_TTL = 15.0


async def _installed_models(base: str) -> list[str] | None:
    """Model names the import host has (its /api/tags), or None when it cannot be reached. Cached briefly so
    every chat message does not ask again."""
    hit = _MODELS_CACHE.get(base)
    if hit and time.time() - hit[0] < _MODELS_TTL:
        return hit[1]
    try:
        async with httpx.AsyncClient(timeout=6.0) as client:
            r = await client.get(base.rstrip("/") + "/api/tags")
            r.raise_for_status()
            names = sorted(m["name"] for m in r.json().get("models", []))
    except Exception:
        return None
    _MODELS_CACHE[base] = (time.time(), names)
    return names


async def _default_model() -> tuple[str, str, list[str] | None]:
    """(model to use when the user picked none, "import" | "narrator", installed models or None).

    The configured import model when the import host has it. Otherwise (plain Ollama, where "import" is a router
    group name that does not exist) the narrator model, which the user can change in the Doctor's dropdown. If the
    host cannot be asked, the configured import model is used as it always was."""
    from app.api.importer import _read_import_defaults
    base, imp = _read_import_defaults()
    names = await _installed_models(base)
    if names is None or imp in names:
        return imp, "import", names
    try:
        from app.config import get_config
        narrator = (get_config().ollama.model or "").strip()
    except Exception:
        narrator = ""
    if narrator and narrator in names:
        return narrator, "narrator", names
    return imp, "import", names


_CHECKER: Any = None

# ---------------------------------------------------------------------------
# Book source (optional): the same saved text the importer's Cast Guide and
# source grounding read. Absent for hand-made or shipped-without-source
# templates, and in the Windows build (no tools/ folder) -- all fail open.
# ---------------------------------------------------------------------------
_SOURCE_FILES = ("_claude_import/fulltext.txt", "_fulltext.txt", "_extracts/_source_text.txt")
_SOURCE_CACHE: dict[tuple[str, float], Any] = {}
SOURCE_TOOLS = ("source_search", "source_quote")


def _source_retriever(template_dir: Path) -> Any:
    """PassageRetriever over the template's saved book text, or None."""
    gp = REPO_ROOT / "tools" / "source_grounding.py"
    if not gp.is_file():
        return None
    for rel in _SOURCE_FILES:
        f = template_dir / rel
        if not f.is_file():
            continue
        key = (str(f), f.stat().st_mtime)
        if key not in _SOURCE_CACHE:
            try:
                if str(gp.parent) not in sys.path:
                    sys.path.insert(0, str(gp.parent))
                from source_grounding import PassageRetriever  # type: ignore
                text = f.read_text(encoding="utf-8", errors="replace")
                # "===== [PAGE 7] =====" (claude-import / PDF text) -> "[PAGE 7]"
                text = re.sub(r"(?m)^\s*=+\s*(\[PAGE \d+\])\s*=*\s*$", r"\1", text)
                _SOURCE_CACHE.clear()
                _SOURCE_CACHE[key] = PassageRetriever.from_source(text) if text.strip() else None
            except Exception:
                logger.info("book source unavailable", exc_info=True)
                return None
        return _SOURCE_CACHE[key]
    return None


def _squash(text: str) -> str:
    t = (text or "").replace("\u2019", "'").replace("\u2018", "'") \
        .replace("\u201c", '"').replace("\u201d", '"')
    return " ".join(t.lower().split())


def run_source_tool(retriever: Any, tool: str, args: dict) -> Any:
    if retriever is None:
        raise te.EditError("no book source is available for this campaign; "
                           "say so and tell the user the fix is unchecked against the book")
    if tool == "source_search":
        query = str(args.get("query") or "").strip()
        if len(query) < 3:
            raise te.EditError("query too short")
        hits = retriever.search(query, emphasis=str(args.get("name") or ""),
                                k=4, budget_chars=2800)
        return {"passages": [{"page": p.page, "text": p.text} for p in hits]
                or "(nothing relevant found in the book)"}
    needle = _squash(str(args.get("text") or ""))
    if len(needle) < 8:
        raise te.EditError("text too short to check")
    pages = [p.page for p in retriever.passages if needle in _squash(p.text)]
    return {"found_verbatim": bool(pages), "pages": pages[:5],
            "note": "" if pages else "not found as one continuous passage (a quote split across "
                                     "a page break can be missed)"}


def _importer_checks(doc: dict) -> list[str]:
    """tools/import_adventure.check_campaign_yaml (read-only), or [] where
    tools/ is absent (Windows build) or the importer's deps are missing."""
    global _CHECKER
    if _CHECKER is None:
        _CHECKER = False
        path = REPO_ROOT / "tools" / "import_adventure.py"
        if path.is_file():
            try:
                if str(path.parent) not in sys.path:
                    sys.path.insert(0, str(path.parent))
                spec = importlib.util.spec_from_file_location("_import_adventure_checks", path)
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                _CHECKER = mod.check_campaign_yaml
            except Exception:
                logger.info("importer checks unavailable", exc_info=True)
    if not _CHECKER:
        return []
    try:
        return [str(p) for p in _CHECKER(doc)]
    except Exception:
        logger.warning("check_campaign_yaml failed", exc_info=True)
        return []


def all_problems(doc: dict) -> list[str]:
    seen: dict[str, None] = {}
    for p in te.integrity_problems(doc) + story_flow.problems(doc) + _importer_checks(doc):
        seen.setdefault(p)
    return list(seen)


def _load(template_name: str) -> tuple[Path, dict]:
    path = _template_yaml_path(template_name)
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Template '{template_name}' not found")
    try:
        return path, te.load_doc(path)
    except Exception as exc:
        raise HTTPException(status_code=422, detail=f"Cannot read template: {exc}")


def _stage(working: dict, action: ReviewAction) -> dict:
    """Apply one write to a copy; return it only on success (atomic)."""
    trial = copy.deepcopy(working)
    action.summary = te.run_write(trial, action.tool, action.args)
    return trial


def _fmt_result(obj: Any) -> str:
    text = json.dumps(obj, ensure_ascii=False, default=str)
    if len(text) > MAX_RESULT_CHARS:
        text = text[:MAX_RESULT_CHARS] + f"... [truncated, {len(text) - MAX_RESULT_CHARS} more chars]"
    return text


async def _ask(llm: OllamaClient, messages: list[dict[str, str]]) -> str:
    """One model call that cannot hang on runaway reasoning. The import model can
    spend its whole output budget thinking and answer nothing (~155 s, empty), and
    the router ignores a client's `think` / `num_predict`. So when a call comes back
    empty we sample again with a different temperature and a nudge (MAX_EMPTY_RETRIES
    more); see CALL_TIMEOUT for why we never abandon a call early."""
    raw = ""
    for attempt in range(1 + MAX_EMPTY_RETRIES):
        msgs = messages
        if attempt:  # a near-identical retry would reason itself into the same hole
            msgs = [dict(m) for m in messages]
            msgs[-1]["content"] += ("\n\n(Your previous attempt never produced an answer. Do not "
                                   "reason at length: reply now with the JSON object only.)")
        try:
            raw = await llm.chat(msgs, temperature=(0.1, 0.7, 1.0)[min(attempt, 2)],
                                 timeout=CALL_TIMEOUT)
        except httpx.TimeoutException:
            raw = ""
        if (raw or "").strip():
            return raw
    return ""


def _broken_feedback(broken: list[str]) -> str:
    return ("WARNING: your staged changes currently BREAK the campaign and cannot be saved: "
            + "; ".join(broken[:8])
            + ". Fix these with more calls (point every exit at a location that exists, add the "
              "missing room, or undo the change). Do not finish while this warning stands.")


def _system_prompt(doc: dict, problems: list[str], has_source: bool = False) -> str:
    shown = problems[:30]
    ptxt = "\n".join(f"- {p}" for p in shown) or "(none)"
    if len(problems) > 30:
        ptxt += f"\n- ... and {len(problems) - 30} more"
    return (load_prompt("template_review.txt")
            .replace("<<CAMPAIGN_NAME>>", str(doc.get("name")))
            .replace("<<OVERVIEW>>", json.dumps(te.overview(doc), ensure_ascii=False))
            .replace("<<PROBLEMS>>", ptxt)
            .replace("<<SOURCE>>", load_prompt("template_review.txt", section="source_yes")
                     if has_source else load_prompt("template_review.txt", section="source_no")))


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@router.get("/{template_name}/review/models")
async def review_models(template_name: str):
    """Models the Doctor can use: what the import host has (embedding models left out), plus the one it uses
    when none is picked and where that came from (see _default_model)."""
    from app.api.importer import _read_import_defaults
    base, _imp = _read_import_defaults()
    default, source, names = await _default_model()
    models = [n for n in (names or []) if "embed" not in n.lower()]
    return {
        "host": base, "default": default, "default_source": source, "models": models,
        "error": None if names is not None else f"could not reach {base}",
    }


@router.post("/{template_name}/review/checks")
async def review_checks(template_name: str, body: PinOnly):
    _verify_pin(body.pin)
    _, doc = _load(template_name)
    return {"name": doc.get("name"), "problems": all_problems(doc),
            "repairable": bool(story_repair.repair(copy.deepcopy(doc))),
            "overview": te.overview(doc),
            "has_source": _source_retriever(_template_yaml_path(template_name).parent) is not None}


@router.post("/{template_name}/review/chat")
async def review_chat(template_name: str, body: ReviewChatRequest):
    _verify_pin(body.pin)
    _, disk = _load(template_name)
    baseline = te.integrity_problems(disk)
    flow_before = story_flow.analyze(disk)

    # Replay still-pending proposals so a follow-up builds on them.
    working = copy.deepcopy(disk)
    staged: list[ReviewAction] = []
    for a in body.pending[:MAX_PENDING]:
        try:
            working = _stage(working, a)
            staged.append(a)
        except te.EditError:
            continue

    retriever = _source_retriever(_template_yaml_path(template_name).parent)
    messages: list[dict[str, str]] = [
        {"role": "system", "content": _system_prompt(disk, all_problems(disk), retriever is not None)},
    ]
    for h in body.history[-MAX_HISTORY:]:
        if h.get("role") in ("user", "assistant") and h.get("content"):
            messages.append({"role": h["role"], "content": h["content"][:4000]})
    messages.append({"role": "user", "content": body.message})

    chosen = (body.model or "").strip() or (await _default_model())[0]
    llm = _make_llm(chosen)
    reply = ""
    repairs = 0
    trace: list[dict[str, Any]] = []
    for step in range(MAX_STEPS):
        try:
            raw = await _ask(llm, messages)
        except Exception as exc:
            logger.warning("template review model call failed", exc_info=True)
            raise HTTPException(status_code=502,
                                detail=f"Import model unreachable ({exc.__class__.__name__}: {exc})")
        parsed = extract_json(raw, fallback=None, label="template_review")
        if not isinstance(parsed, dict):
            reply = raw.strip() or reply  # plain-text answer; never wipe an earlier "say"
            if not raw.strip():
                reply = (reply + "\n\n" if reply else "") + \
                    "(The model stopped answering mid-way; send your message again or ask it to continue.)"
            break
        reply = str(parsed.get("say") or reply or "").strip()
        calls = parsed.get("calls")
        if not isinstance(calls, list) or not calls:
            broken = [p for p in te.integrity_problems(working) if p not in baseline]
            if broken and repairs < MAX_REPAIRS:
                repairs += 1
                messages.append({"role": "assistant", "content": raw})
                messages.append({"role": "user", "content": _broken_feedback(broken)})
                continue
            break
        results: list[str] = []
        for call in calls[:MAX_CALLS_PER_STEP]:
            tool = str((call or {}).get("tool", "")) if isinstance(call, dict) else ""
            args = (call.get("args") if isinstance(call, dict) else None) or {}
            try:
                if tool in te.READ_TOOLS:
                    out: Any = te.run_read(working, tool, args)
                    results.append(f"{tool} -> {_fmt_result(out)}")
                elif tool in SOURCE_TOOLS:
                    results.append(f"{tool} -> {_fmt_result(run_source_tool(retriever, tool, args))}")
                elif tool in te.WRITE_TOOLS:
                    if len(staged) >= MAX_PENDING:
                        raise te.EditError(f"too many pending changes (max {MAX_PENDING})")
                    action = ReviewAction(tool=tool, args=args)
                    working = _stage(working, action)
                    staged.append(action)
                    results.append(f"{tool} -> STAGED: {action.summary}")
                else:
                    raise te.EditError(f"unknown tool '{tool}'")
            except te.EditError as exc:
                results.append(f"{tool} -> ERROR: {exc}")
            except Exception as exc:  # malformed args etc. -- tell the model, never 500
                results.append(f"{tool} -> ERROR: bad arguments ({exc.__class__.__name__}: {exc})")
            trace.append({"tool": tool, "args": args, "result": results[-1][:300]})
        broken = [p for p in te.integrity_problems(working) if p not in baseline]
        messages.append({"role": "assistant", "content": raw})
        messages.append({"role": "user", "content": "TOOL RESULTS:\n" + "\n".join(results)
                         + (("\n" + _broken_feedback(broken)) if broken else "")
                         + "\nContinue, or finish with \"calls\": [] and a summary in \"say\"."})
    else:
        reply = (reply + "\n\n" if reply else "") + \
            "(I stopped after the maximum number of lookups; ask me to continue if needed.)"

    after = te.integrity_problems(working)
    unsafe = [p for p in after if p not in baseline]
    if unsafe:  # could not repair: offer nothing rather than a proposal that cannot be saved
        reply = ("I could not find a set of changes that fixes this without breaking the campaign, "
                 "so I am proposing nothing. Problems my attempt left: " + "; ".join(unsafe[:5])
                 + ". Try describing the fix more specifically (for example the exact room and exit).")
        staged = []
        working = copy.deepcopy(disk)
        after = baseline
    return {
        "reply": reply or "(no answer)",
        "actions": [a.model_dump() for a in staged],
        "new_problems": [p for p in after if p not in baseline]
                        + story_flow.regressions(flow_before, story_flow.analyze(working)),
        "resolved_problems": [p for p in baseline if p not in after],
        "trace": trace,
        "has_source": retriever is not None,
    }


@router.post("/{template_name}/review/apply")
async def review_apply(template_name: str, body: ReviewApplyRequest):
    _verify_pin(body.pin)
    if not body.actions:
        raise HTTPException(status_code=422, detail="No actions to apply")
    if len(body.actions) > MAX_PENDING:
        raise HTTPException(status_code=422, detail=f"At most {MAX_PENDING} changes at once")
    path, disk = _load(template_name)
    before = te.integrity_problems(disk)
    flow_before = story_flow.analyze(disk)

    working = copy.deepcopy(disk)
    summaries: list[str] = []
    for i, a in enumerate(body.actions, 1):
        try:
            summaries.append(te.run_write(working, a.tool, a.args))
        except te.EditError as exc:
            raise HTTPException(
                status_code=422,
                detail=f"Change {i} ({a.tool}) no longer applies: {exc}. Nothing was written.")
        except Exception as exc:
            raise HTTPException(
                status_code=422,
                detail=f"Change {i} ({a.tool}) has bad arguments: {exc}. Nothing was written.")
    introduced = [p for p in te.integrity_problems(working) if p not in before]
    introduced += story_flow.regressions(flow_before, story_flow.analyze(working))
    if introduced:
        raise HTTPException(
            status_code=422,
            detail="These changes would break the campaign, so nothing was written: "
                   + "; ".join(introduced[:8]))

    bak = te.save_doc(path, working)
    try:
        with open(path.parent / "review_log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({
                "ts": time.time(),
                "actions": [{"tool": a.tool, "args": a.args, "summary": s}
                            for a, s in zip(body.actions, summaries)],
            }, ensure_ascii=False) + "\n")
    except OSError:
        logger.warning("could not write review_log.jsonl", exc_info=True)
    return {
        "success": True,
        "applied": summaries,
        "backup": str(bak),
        "problems": all_problems(working),
        "note": "Saved to the template. Restart a campaign built from it to see the changes.",
    }


@router.post("/{template_name}/review/repair")
async def review_repair(template_name: str, body: RepairRequest):
    """Deterministic story-flow repair (app/campaign_loader/story_repair.py):
    preview what it would change, or (apply=true) save it. Same guards as
    apply(): nothing is written if it would add integrity problems or make the
    story stop earlier, the previous file is kept as .bak, and the edit is
    logged in review_log.jsonl."""
    _verify_pin(body.pin)
    path, disk = _load(template_name)
    flow_before = story_flow.analyze(disk)
    working = copy.deepcopy(disk)
    log = story_repair.repair(working)
    flow_after = story_flow.analyze(working)
    result = {
        "changes": log,
        "walkable_before": [flow_before["walkthrough"]["completed"], flow_before["walkthrough"]["beats"]],
        "walkable_after": [flow_after["walkthrough"]["completed"], flow_after["walkthrough"]["beats"]],
        "errors_after": flow_after["errors"],
        "applied": False,
    }
    if not log or not body.apply:
        return result
    introduced = [p for p in te.integrity_problems(working) if p not in te.integrity_problems(disk)]
    introduced += story_flow.regressions(flow_before, flow_after)
    if introduced:
        raise HTTPException(status_code=422,
                            detail="The repair would break the campaign, so nothing was written: "
                                   + "; ".join(introduced[:8]))
    bak = te.save_doc(path, working)
    try:
        with open(path.parent / "review_log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": time.time(), "story_repair": log}, ensure_ascii=False) + "\n")
    except OSError:
        logger.warning("could not write review_log.jsonl", exc_info=True)
    result.update(applied=True, backup=str(bak),
                  note="Saved to the template. Restart a campaign built from it to see the changes.")
    return result
