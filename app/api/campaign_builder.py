"""The story workshop's web API (the "Create your own" screen in the Campaigns window).

The work is in tools/campaign_builder/; this serves it. Model calls take minutes, so they run as jobs the page
polls, one at a time. Every request loads the project from disk, so a failed model call changes nothing.
Where there is no tools/ folder (the Windows build) the screen is simply not offered.
"""
from __future__ import annotations

import asyncio
import logging
import sys
import uuid
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable

import yaml
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.api.arch import _verify_pin

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/builder", tags=["campaign builder"])

REPO_ROOT = Path(__file__).resolve().parents[2]
CAMPAIGNS_DIR = REPO_ROOT / "campaigns"
_TOOLS = REPO_ROOT / "tools"
MAX_TEXT = 200_000

if (_TOOLS / "campaign_builder").is_dir():
    if str(_TOOLS) not in sys.path:
        sys.path.append(str(_TOOLS))
    from campaign_builder import draft as d, workshop as w
    from campaign_builder.project import Project
else:                                            # pragma: no cover - engine-only build
    d = w = Project = None

_JOBS: "OrderedDict[str, dict]" = OrderedDict()
_TASKS: set = set()


class Pin(BaseModel):
    pin: str


class Text(Pin):
    text: str = Field(default="", max_length=MAX_TEXT)


class Start(Text):
    chosen: str = Field(default="", max_length=20_000)


class Reply(BaseModel):
    question: str
    field: str = ""
    options: list[str] = Field(default_factory=list)
    confirm: bool = False
    reply: str = Field(default="", max_length=20_000)


class Answers(Pin):
    answers: list[Reply]


class Item(Pin):
    action: str                  # lock | unlock | remove | edit | reroll
    id: str
    name: str = ""
    text: str = Field(default="", max_length=MAX_TEXT)


class Held(Pin):
    allow: bool


class Approve(Pin):
    version: int                 # the version the user was shown


# ---------------------------------------------------------------------------
async def _model() -> tuple[str, str]:
    """The import model (the narrator model where no import model is installed), as the Campaign Doctor picks it."""
    from app.api.importer import _read_import_defaults
    from app.api.template_review import _default_model
    model, _kind, _names = await _default_model()
    return model, _read_import_defaults()[0]


async def _llm() -> Callable:
    from campaign_builder.llm import make_llm
    return make_llm(*await _model())


def _check(pin: str) -> None:
    _verify_pin(pin)
    if Project is None:
        raise HTTPException(501, "The campaign builder is not part of this build.")


def _busy() -> bool:
    return any(j["status"] == "running" for j in _JOBS.values())


def _idle(pin: str) -> None:
    _check(pin)
    if _busy():
        raise HTTPException(409, "The model is still working on the last request.")


def _open(name: str, llm: Callable | None = None) -> Any:
    if not name or name in (".", "..") or Path(name).name != name or "\\" in name:
        raise HTTPException(404, "No such draft.")
    project = Project(llm, CAMPAIGNS_DIR, name)
    if not project.load():
        raise HTTPException(404, "No such draft.")
    return project


def _held_path(project: Any) -> Path:
    return project.build_dir / "held.yaml"


def _held(project: Any) -> list[dict]:
    path = _held_path(project)
    return (yaml.safe_load(path.read_text(encoding="utf-8")) or []) if path.exists() else []


def _set_held(project: Any, held: list[dict]) -> None:
    if held:
        project._write(_held_path(project), held)
    else:
        _held_path(project).unlink(missing_ok=True)


def _building(name: str) -> str | None:
    """The id of the build now running for this draft, so a reloaded page can pick it up again."""
    return next((i for i, j in _JOBS.items() if j["status"] == "running" and j.get("building") == name), None)


def _state(project: Any, changed: list[str] | None = None, **extra: Any) -> dict:
    draft = project.draft
    return {
        "name": project.name,
        "version": project.versions,
        "approved": project.approved,
        "building": _building(project.name),
        "built": (CAMPAIGNS_DIR / project.name / "campaign.yaml").exists(),
        "items": [{"id": i, "section": i.partition(":")[0], **v} for i, v in draft.ordered()],
        "missing": draft.missing(),
        "held": [{**op, "old": draft.items.get(op["id"], {}).get("text", "")} for op in _held(project)],
        "changed": changed or [],
        **extra,
    }


def _finish(project: Any, changed: list[str], held: list[dict], **extra: Any) -> dict:
    project.save()
    _set_held(project, held)
    return _state(project, changed, **extra)


async def _start_job(work: Callable[[Callable], dict], **info: Any) -> dict:
    llm = await _llm()
    if _busy():
        raise HTTPException(409, "The model is still working on the last request.")
    job = {"status": "running", "result": None, "error": "", **info}
    job_id = uuid.uuid4().hex
    _JOBS[job_id] = job
    while len(_JOBS) > 20:
        _JOBS.popitem(last=False)

    async def run() -> None:
        try:
            job["result"] = await asyncio.to_thread(work, llm)
            job["status"] = "done"
        except BaseException as exc:          # ollama_generate exits on a model fault; that is a failed job here
            logger.warning("campaign builder job failed", exc_info=True)
            detail = getattr(exc, "detail", None) or str(exc)
            if isinstance(exc, SystemExit):
                detail = "The model returned nothing twice. See the server log."
            job["error"], job["status"] = str(detail) or type(exc).__name__, "failed"

    task = asyncio.create_task(run())
    _TASKS.add(task)
    task.add_done_callback(_TASKS.discard)
    return {"job": job_id}


# ---------------------------------------------------------------------------
@router.get("/available")
async def available():
    return {"available": Project is not None}


@router.get("/jobs/{job_id}")
async def job_status(job_id: str):
    job = _JOBS.get(job_id)
    if not job:
        raise HTTPException(404, "No such job (was the game restarted?).")
    return job


@router.post("/projects")
async def projects(body: Pin):
    _check(body.pin)
    rows = []
    for folder in CAMPAIGNS_DIR.glob("*/_build/drafts"):
        project = Project(None, CAMPAIGNS_DIR, folder.parent.parent.name)
        try:
            if not project.load():
                continue
            title = project.draft.items.get("title", {}).get("text") or project.name
            rows.append({"name": project.name, "title": title, "approved": project.approved,
                         "changed_at": max(f.stat().st_mtime for f in folder.glob("*.yaml"))})
        except (OSError, ValueError, yaml.YAMLError):
            logger.warning("unreadable draft in %s", folder, exc_info=True)
    return {"projects": sorted(rows, key=lambda r: -r["changed_at"])}


@router.post("/pitches")
async def pitches(body: Text):
    """A very short idea gets directions to choose from; anything longer goes straight to a draft."""
    _idle(body.pin)
    text = body.text.strip()
    if not text:
        raise HTTPException(422, "Write an idea first.")
    if not w.is_thin(text):
        return {"job": None}
    return await _start_job(lambda llm: {"pitches": w.pitches(llm, text)})


@router.post("/start")
async def start(body: Start):
    _idle(body.pin)
    text = body.text.strip()
    if not text:
        raise HTTPException(422, "Write an idea first.")

    def work(llm: Callable) -> dict:
        project = Project(llm, CAMPAIGNS_DIR)
        project.draft = w.new_draft(llm, text, body.chosen.strip())
        if not project.draft.items:
            raise RuntimeError("The model returned no draft. Try again.")
        return _finish(project, [], [])

    return await _start_job(work)


@router.post("/{name}/state")
async def state(name: str, body: Pin):
    _check(body.pin)
    return _state(_open(name))


@router.post("/{name}/questions")
async def questions(name: str, body: Pin):
    _idle(body.pin)
    _open(name)
    return await _start_job(lambda llm: {"questions": w.next_questions(llm, _open(name).draft)})


@router.post("/{name}/answers")
async def answers(name: str, body: Answers):
    _idle(body.pin)
    _open(name)
    replies = [(a.model_dump(exclude={"reply"}), a.reply) for a in body.answers]

    def work(llm: Callable) -> dict:
        project = _open(name, llm)
        return _finish(project, *project.answer(replies))

    return await _start_job(work)


@router.post("/{name}/change")
async def change(name: str, body: Text):
    _idle(body.pin)
    _open(name)
    text = body.text.strip()
    if not text:
        raise HTTPException(422, "Say what to change.")

    def work(llm: Callable) -> dict:
        project = _open(name, llm)
        return _finish(project, *w.change(llm, project.draft, text))

    return await _start_job(work)


@router.post("/{name}/rewrite")
async def rewrite(name: str, body: Text):
    """Replace the draft with the user's own story. Undo brings the old one back."""
    _idle(body.pin)
    _open(name)
    text = body.text.strip()
    if not text:
        raise HTTPException(422, "Write your version first.")

    def work(llm: Callable) -> dict:
        project = _open(name, llm)
        fresh = w.new_draft(llm, text)
        if not fresh.items:
            raise RuntimeError("The model returned no draft. Your old one is unchanged.")
        project.draft = fresh
        return _finish(project, [], [])

    return await _start_job(work)


@router.post("/{name}/item")
async def item(name: str, body: Item):
    _idle(body.pin)
    project = _open(name)
    item_id = d.clean_id(body.id, body.name)
    if not item_id or (item_id not in project.draft.items and body.action != "edit"):
        raise HTTPException(404, "That item is no longer in the draft.")
    if body.action == "reroll":
        if project.draft.protected(item_id):
            raise HTTPException(409, "That one is yours or locked.")

        def work(llm: Callable) -> dict:
            fresh = _open(name, llm)
            return _finish(fresh, w.reroll(llm, fresh.draft, item_id), [])

        return await _start_job(work)
    if body.action in ("lock", "unlock"):
        project.draft.items[item_id]["locked"] = body.action == "lock"
        project.draft.items[item_id]["settled"] = True
    elif body.action == "remove":
        project.draft.remove(item_id)
    elif body.action == "edit" and body.text.strip():
        project.set_item(item_id, body.name.strip(), body.text.strip())
    else:
        raise HTTPException(422, "Nothing to do.")
    return _finish(project, [item_id], _held(project))


@router.post("/{name}/held")
async def held(name: str, body: Held):
    """Allow or refuse the first waiting change to something of the user's."""
    _idle(body.pin)
    project = _open(name)
    waiting = _held(project)
    if not waiting:
        raise HTTPException(404, "Nothing is waiting.")
    op = waiting.pop(0)
    if body.allow:
        d.apply_held(project.draft, op)
    return _finish(project, [op["id"]] if body.allow else [], waiting)


@router.post("/{name}/undo")
async def undo(name: str, body: Pin):
    _idle(body.pin)
    project = _open(name)
    if not project.step_back():
        raise HTTPException(409, "Nothing to undo.")
    _set_held(project, [])
    return _state(project)


@router.post("/{name}/review")
async def review(name: str, body: Pin):
    """Fill what is still missing and look for contradictions, before asking permission."""
    _idle(body.pin)
    _open(name)

    def work(llm: Callable) -> dict:
        project = _open(name, llm)
        w.fill(llm, project.draft)
        project.save()
        return _state(project, contradictions=w.contradictions(llm, project.draft))

    return await _start_job(work)


@router.post("/{name}/approve")
async def approve(name: str, body: Approve):
    _idle(body.pin)
    project = _open(name)
    if body.version != project.versions:
        raise HTTPException(409, "The draft has changed since you saw it. Review it again.")
    if project.draft.missing():
        raise HTTPException(409, "Still missing: " + ", ".join(project.draft.missing()))
    if _held(project):
        raise HTTPException(409, "A change to your own material is still waiting for your answer.")
    project.approve()
    return _state(project)


@router.post("/{name}/build")
async def build(name: str, body: Pin):
    """Turn the approved story into campaigns/<name>/campaign.yaml. Takes many minutes; the job keeps a log."""
    _idle(body.pin)
    if not _open(name).approved:
        raise HTTPException(409, "Approve this version of the story first (Review and build).")
    model, url = await _model()
    log: list[str] = []

    def work(llm: Callable) -> dict:
        from campaign_builder.build import Builder
        from campaign_builder.enrich import make_enrich
        bestiary = yaml.safe_load((REPO_ROOT / "data" / "bestiary.yaml").read_text(encoding="utf-8"))
        say = lambda line: log.append(str(line).strip())
        Builder(llm, CAMPAIGNS_DIR / name, bestiary, say).run(make_enrich(model, url, say))
        return {"name": name}

    return await _start_job(work, building=name, log=log)
