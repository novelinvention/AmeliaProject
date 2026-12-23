"""Admin / utility API routes."""

from __future__ import annotations
import json
import logging

from fastapi import APIRouter, BackgroundTasks, HTTPException, Request
from fastapi.responses import StreamingResponse

from app.config import get_config as get_app_config

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/admin", tags=["admin"])


@router.get("/health")
async def health():
    return {"status": "ok", "service": get_app_config().app_name}


@router.get("/system-check")
def system_check(request: Request):
    """What did not install or load (the campaign screen's "Check installation"). A plain def: the checks block, so
    FastAPI runs them off the event loop."""
    from app.core.self_check import run_checks
    tts = getattr(request.app.state, "tts", None)
    return run_checks(tts_status=tts.status() if tts else None)


@router.get("/ollama/status")
async def ollama_status(request: Request):
    llm = request.app.state.llm
    available = await llm.is_available()
    models = []
    if available:
        try:
            models = await llm.list_models()
        except Exception:
            pass
    return {
        "available": available,
        "base_url": llm._base,
        "configured_model": llm.model,
        "available_models": models,
        # True the moment Ollama is reachable and confirms the model, so
        # the frontend can offer to pull it -- see POST /ollama/pull. Always
        # False (not None) while Ollama itself is unreachable, since there's
        # nothing to offer to pull until it comes back.
        "configured_model_installed": available and llm.model in models,
    }


@router.post("/ollama/warm")
async def warm_ollama_model(request: Request):
    """Force the configured model into Ollama's memory and block until
    that finishes, instead of letting the next real request pay the load
    cost. Used when starting/resuming a session for a campaign with any
    non-English language configured (see app/world/language_settings.py)
    -- translation shares the same model/client as narration, so warming
    it here means the first actual translation call doesn't stall with no
    feedback. See OllamaClient.preload_model for why this is safe to call
    even when the model turns out to already be loaded (best-effort,
    swallows its own failures)."""
    llm = request.app.state.llm
    await llm.preload_model(llm.model)
    return {"success": True}


@router.post("/ollama/pull")
async def pull_ollama_model(body: dict[str, str], request: Request):
    """Download a model onto this Ollama server, streaming real progress
    back over SSE -- offered to the user when the server starts up (or
    the model gets switched) and the configured model turns out not to be
    installed (see GET /ollama/status's configured_model_installed).
    Defaults to the currently configured model since that's the only
    thing the startup prompt ever needs to pull, but accepts an explicit
    `model` for the model-picker UI to reuse this same flow for any model
    not yet installed."""
    llm = request.app.state.llm
    model = (body.get("model") or "").strip() or llm.model

    async def event_stream():
        try:
            async for progress in llm.pull_model(model):
                yield f"data: {json.dumps(progress)}\n\n"
        except Exception as exc:
            logger.warning("Model pull failed for %s: %s", model, exc)
            yield f"data: {json.dumps({'status': 'error', 'error': str(exc)})}\n\n"
        finally:
            yield "data: [DONE]\n\n"

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/ollama/model")
async def set_ollama_model(body: dict[str, str], request: Request, background_tasks: BackgroundTasks):
    """Switch the model every narrator/agent call uses, live, with no
    restart -- this affects every connected player and every campaign on
    this server, since app.state.llm is one shared client. Only accepts a
    model already pulled on the target Ollama server (checked via
    /api/tags); it does not trigger a pull. Not persisted to config.yaml,
    so a server restart reverts to the configured default -- update
    config.yaml directly if the new model should stick around."""
    llm = request.app.state.llm
    cfg = request.app.state.config
    model = body.get("model", "").strip()
    if not model:
        raise HTTPException(400, "model is required")

    if not await llm.is_available():
        raise HTTPException(503, "Ollama is not reachable")
    available_models = await llm.list_models()
    if model not in available_models:
        raise HTTPException(400, f"'{model}' is not pulled on this Ollama server")

    llm.model = model
    cfg.ollama.model = model
    background_tasks.add_task(llm.preload_model, model)
    return {"configured_model": llm.model}


@router.get("/config")
async def get_config(request: Request):
    cfg = request.app.state.config
    return {
        "model": cfg.ollama.model,
        "embed_model": cfg.ollama.embed_model,
        "temperature": cfg.ollama.temperature,
        "max_context_events": cfg.max_context_events,
    }


@router.post("/verify-campaigns-pin")
async def verify_campaigns_pin(body: dict[str, str]):
    """Gate for the campaign picker (switch/create/restart/delete) -- that
    action changes the shared world for every connected player, not just
    whoever opens it. The configured PIN (config.yaml, campaigns_pin)
    never leaves the server; only a true/false match does."""
    submitted = body.get("pin", "")
    return {"valid": submitted == get_app_config().campaigns_pin}
