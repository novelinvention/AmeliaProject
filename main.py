"""Amelia Project — FastAPI application entry point.

Created by Michael Niles (GitHub: novelinvention), 2026. Copyright (c) 2026 Michael Niles. All rights reserved.
Use of this code, in whole or in part, requires attribution to Michael Niles and the Amelia Project: see ATTRIBUTION.md.
"""

from __future__ import annotations
import asyncio
import hashlib
import logging
import logging.handlers
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.requests import Request
from fastapi.responses import HTMLResponse

from app.config import get_config
from app.core import update_check
from app.db.database import init_database
from app.llm.client import OllamaClient
from app.memory.vector_store import VectorStore
from app.agents.narrator import NarratorAgent
from app.agents.npc_agent import NPCAgent
from app.combat.manager import CombatManager
from app.world.world_engine import WorldEngine
from app.agents.spell_agent import SpellAgent
from app.agents.item_agent import ItemAgent
from app.api.campaigns import router as campaigns_router, sessions_router
from app.api.characters import router as characters_router, npc_router, item_router, quest_router
from app.api.sessions import router as play_router
from app.api.admin import router as admin_router
from app.api.combat import router as combat_router
from app.api.world import router as world_router
from app.api.dev_jump import router as dev_jump_router
from app.api.events import router as events_router
from app.api.arch import router as arch_router
from app.api.tts import router as tts_router
from app.api.stt import router as stt_router
from app.api.importer import router as importer_router
from app.api.template_review import router as template_review_router
from app.api.campaign_builder import router as campaign_builder_router
from app.api.powers import router as powers_router
from app.core.tts import TTSEngine
from app.core.stt import SpeechToText
from app.core import tls
from app.world.event_bus import CampaignEventBus


def setup_logging(cfg) -> None:
    import os
    # A test run that starts the app (TestClient) must not write into the real game's logs/dnd.log, or empty the
    # voice-decision log: its warnings and blocked-call errors were read as the game's own errors.
    if "PYTEST_CURRENT_TEST" in os.environ:
        root = logging.getLogger()
        root.setLevel(logging.INFO)
        return
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)

    # The voice-decision audit log (app/core/voice_decision_log.py) is a
    # rolling record for reviewing THIS run's narration, not a permanent
    # history -- truncate it fresh on every start so it never grows
    # unbounded and a review always reflects the current session.
    try:
        (log_dir / "voice_decisions.jsonl").write_text("", encoding="utf-8")
    except Exception:
        pass

    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    root = logging.getLogger()
    root.setLevel(logging.INFO)

    console = logging.StreamHandler()
    console.setFormatter(fmt)
    root.addHandler(console)

    file_handler = logging.handlers.RotatingFileHandler(
        "logs/dnd.log", maxBytes=5_000_000, backupCount=3, encoding="utf-8"
    )
    file_handler.setFormatter(fmt)
    root.addHandler(file_handler)


@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg = get_config()
    setup_logging(cfg)

    logger = logging.getLogger(__name__)
    logger.info("Starting %s (model: %s)", cfg.app_name, cfg.ollama.model)

    # Initialise database
    await init_database()

    # Vector memory store (gracefully disabled if ChromaDB/Ollama unavailable)
    vector_store = VectorStore(
        persist_path="data/chroma",
        ollama_base_url=cfg.ollama.base_url,
        embed_model=cfg.ollama.embed_model,
        embed_provider=cfg.embed_provider,
        embed_dir=cfg.embed_dir,
        embed_download=cfg.embed_download,
        embed_threads=cfg.embed_threads,
    )
    vector_store.initialise()

    # Shared stateless agents
    npc_agent = NPCAgent()
    world_engine = WorldEngine()
    spell_agent = SpellAgent()
    item_agent = ItemAgent()
    llm = OllamaClient(cfg.ollama)
    # Warm the embedding model so the first real memory query doesn't pay
    # the cold-load cost. Measured on this machine: a cold embedding call
    # takes ~9.7s against VectorStore's 3.0s budget, while a warm one takes
    # ~0.03s -- so without this the first query of a session reliably timed
    # out and fell back to SQL search. Best-effort and non-blocking-ish: a
    # failure here just means the first query pays the cost, exactly as it
    # did before. See app/memory/vector_store.py's mark_search_failed for
    # the other half of this fix (that timeout is no longer permanent).
    if vector_store.available and cfg.embed_provider != "builtin":
        await llm.preload_model(cfg.ollama.embed_model)
    event_bus = CampaignEventBus()
    combat_manager = CombatManager()
    narrator = NarratorAgent(
        llm, cfg,
        vector_store=vector_store,
        npc_agent=npc_agent,
        world_engine=world_engine,
        spell_agent=spell_agent,
        item_agent=item_agent,
        event_bus=event_bus,
        combat_manager=combat_manager,
    )

    # Attach to app state so routes can access them
    app.state.config = cfg
    app.state.llm = llm
    app.state.vector_store = vector_store
    app.state.npc_agent = npc_agent
    app.state.world_engine = world_engine
    app.state.spell_agent = spell_agent
    app.state.item_agent = item_agent
    app.state.narrator = narrator
    app.state.combat_manager = combat_manager
    app.state.event_bus = event_bus

    # Optional narration text-to-speech ("Read to me"). Fails open: if the
    # backend package or its model files are missing, `.available` is False
    # and the feature simply never appears in the UI. `tts.engine` picks
    # the backend -- "kokoro" (default) or "piper"; both classes are
    # self-contained and expose the same interface.
    if str(getattr(cfg.tts, "engine", "kokoro")).lower() == "piper":
        from app.core.tts_piper import PiperTTSEngine
        tts_engine = PiperTTSEngine(cfg.tts)
    else:
        tts_engine = TTSEngine(cfg.tts)
    app.state.tts = tts_engine

    # Speech to text for the action line; the microphone appears only if its model is installed.
    app.state.stt = SpeechToText(cfg.stt)
    if tts_engine.available:
        import asyncio as _asyncio
        _asyncio.get_running_loop().run_in_executor(None, tts_engine.warm)
        logger.info("Narration TTS enabled (engine: %s)", cfg.tts.engine)
    elif cfg.tts.enabled:
        logger.info("Narration TTS configured but unavailable: %s",
                    tts_engine.status().get("error") or "model files not found")

    available = await llm.is_available()
    if not available:
        logger.warning(
            "Ollama not reachable at %s — narrative features will fail until it starts.",
            cfg.ollama.base_url,
        )
    else:
        logger.info("Connected to Ollama at %s", cfg.ollama.base_url)
        # The web UI is this app's only real notification channel (there's
        # no one watching this console at all once it's running as a
        # service) -- checkOllama() in static/js/app.js polls GET
        # /api/admin/ollama/status, which reports configured_model_installed
        # live, and offers a "pull it now?" prompt the moment someone has
        # the page open. This log line is just the server-console echo of
        # the same fact for whoever IS watching this console right now.
        try:
            installed_models = await llm.list_models()
            if cfg.ollama.model not in installed_models:
                logger.warning(
                    "Configured model '%s' is not installed on this Ollama "
                    "server — the web UI will offer to pull it once opened.",
                    cfg.ollama.model,
                )
        except Exception:
            logger.warning("Could not check installed models at startup", exc_info=True)

    yield

    logger.info("Shutting down %s", cfg.app_name)


from app.version import ATTRIBUTION, AUTHOR, COPYRIGHT, LABEL as VERSION_LABEL, STAGE as VERSION_STAGE, VERSION


def create_app() -> FastAPI:
    cfg = get_config()

    app = FastAPI(
        title=cfg.app_name,
        version=VERSION,
        description="Local AI-powered D&D 5e Dungeon Master",
        lifespan=lifespan,
    )

    # Static files & templates
    static_path = Path("static")
    static_path.mkdir(exist_ok=True)
    app.mount("/static", StaticFiles(directory="static"), name="static")

    templates = Jinja2Templates(directory="templates")

    # Cache-bust the SPA's own JS/CSS: without a changing query string a
    # browser will happily keep serving a stale app.js after a deploy (the
    # StaticFiles mount sends no Cache-Control), which reads to the user as
    # "my fixes got reverted". Hash of the two files, recomputed each start.
    def _asset_version() -> str:
        h = hashlib.md5()
        for p in ("static/js/app.js", "static/js/music.js", "static/js/builder.js", "static/css/style.css"):
            try:
                h.update(Path(p).read_bytes())
            except OSError:
                pass
        return h.hexdigest()[:12]

    asset_v = _asset_version()

    @app.middleware("http")
    async def _to_https(request: Request, call_next):
        page = tls.hop_page(request)
        return HTMLResponse(page, headers={"Cache-Control": "no-store"}) if page else await call_next(request)

    @app.get("/api/version")
    async def engine_version():
        """The engine's own version, e.g. {"version": <the VERSION file>, "stage": ..., "label": ...}."""
        return {"version": VERSION, "stage": VERSION_STAGE, "label": VERSION_LABEL, "author": AUTHOR,
                "copyright": COPYRIGHT, "attribution": ATTRIBUTION}

    @app.get("/api/update")
    async def pending_update():
        """A newer published version, if there is one (app/core/update_check.py): off in config.yaml, or offline, is none."""
        latest = await asyncio.to_thread(update_check.latest_version) if get_config().check_for_updates else ""
        return {"available": update_check.newer(latest, VERSION), "current": VERSION, "latest": latest,
                "changelog_url": update_check.CHANGELOG_URL, "repo_url": update_check.REPO_URL}

    @app.get("/api/asset-version")
    async def asset_version():
        """The hash of the page's own script/style files. The page asks for this now and then and offers a reload
        when the game has been updated underneath it (an open tab keeps running the old script until reloaded)."""
        return {"version": asset_v}

    # Serve the SPA on all non-API routes
    @app.get("/", response_class=HTMLResponse)
    async def index(request: Request):
        return templates.TemplateResponse("index.html", {"request": request, "asset_v": asset_v})

    # Spectator page: read-only, invisible live view of a running campaign
    # (app/api/events.py's /api/campaigns/{id}/spectate; PIN-gated).
    @app.get("/spectate", response_class=HTMLResponse)
    async def spectate_page(request: Request):
        return templates.TemplateResponse("spectate.html", {"request": request, "asset_v": asset_v})

    # Adventure Importer front end (app/api/importer.py serves its data)
    @app.get("/importer", response_class=HTMLResponse)
    async def importer_page(request: Request):
        return templates.TemplateResponse("importer.html", {"request": request, "asset_v": asset_v})

    # Register API routers
    for r in (
        campaigns_router,
        sessions_router,
        characters_router,
        npc_router,
        item_router,
        quest_router,
        play_router,
        admin_router,
        combat_router,
        world_router,
        dev_jump_router,
        events_router,
        arch_router,
        tts_router,
        stt_router,
        importer_router,
        template_review_router,
        campaign_builder_router,
        powers_router,
    ):
        app.include_router(r)

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn

    cfg = get_config()
    # Open to the network: also serve https, which browsers require before they hand over the microphone.
    if not (tls.wanted(cfg) and tls.serve(app, cfg)):
        uvicorn.run(
            "main:app",
            host=cfg.host,
            port=cfg.port,
            reload=cfg.debug,
            log_level="info",
        )
