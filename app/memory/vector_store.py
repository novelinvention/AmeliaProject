"""ChromaDB vector store with Ollama embeddings.

Falls back to a no-op in-memory stub if ChromaDB is not installed or
Ollama's embedding model is unavailable — so the rest of the app works
without vector memory.
"""

from __future__ import annotations
import asyncio
import logging
import time
from typing import Any

logger = logging.getLogger(__name__)

# How long to wait for a ChromaDB embedding call on the READ path before
# giving up and letting CampaignMemory fall back to SQL. A player is waiting
# on this one -- it runs while the turn's prompt is being assembled -- so the
# budget stays short and the SQL fallback stays instant.
_VECTOR_TIMEOUT = 3.0  # seconds

# The WRITE path gets a longer budget because nobody is waiting on it: the
# upsert happens after the narration has already been delivered. Holding it to
# the read path's "player never waits" budget bought nothing and cost real
# memories -- 41 upserts were dropped this way, and a dropped upsert is
# permanent, unlike a dropped read.
_VECTOR_WRITE_TIMEOUT = 8.0  # seconds

# A read that times out is retried once after this pause before giving up on
# vectors. See _query_raw: the stall is a model-load collision that clears in
# well under a second, and measured retries came back in ~29ms.
_VECTOR_RETRY_PAUSE = 0.35  # seconds

# How long to stay on the SQL fallback after a TIMEOUT before trying vectors
# again. Long enough that a cold model finishes loading (measured ~9.7s on
# this machine), short enough that one hiccup doesn't cost a whole session.
_VECTOR_RETRY_COOLDOWN = 30.0  # seconds

# ---------------------------------------------------------------------------
# Embedding function using Ollama (chromadb built-in helper)
# ---------------------------------------------------------------------------

def _make_ollama_ef(base_url: str, model: str):
    """Return a ChromaDB OllamaEmbeddingFunction, or None on import error."""
    try:
        from chromadb.utils.embedding_functions import OllamaEmbeddingFunction
        return OllamaEmbeddingFunction(
            url=f"{base_url.rstrip('/')}/api/embeddings",
            model_name=model,
        )
    except Exception as exc:
        logger.warning("Could not create Ollama embedding function: %s", exc)
        return None


# ---------------------------------------------------------------------------
# Thin async wrapper around a ChromaDB collection
# ---------------------------------------------------------------------------

class VectorCollection:
    """Async wrapper around a single ChromaDB collection."""

    def __init__(self, collection) -> None:
        self._col = collection

    async def add(
        self,
        doc_id: str,
        text: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        await asyncio.to_thread(
            self._col.add,
            documents=[text],
            ids=[doc_id],
            metadatas=[metadata or {}],
        )

    async def upsert(
        self,
        doc_id: str,
        text: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        await asyncio.wait_for(
            asyncio.to_thread(
                self._col.upsert,
                documents=[text],
                ids=[doc_id],
                metadatas=[metadata or {}],
            ),
            timeout=_VECTOR_WRITE_TIMEOUT,
        )

    async def query(
        self,
        query_text: str,
        n_results: int = 5,
        where: dict[str, Any] | None = None,
    ) -> list[str]:
        """Return the most relevant document texts for the query."""
        docs, _ids = await self._query_raw(query_text, n_results, where)
        return docs

    async def query_with_ids(
        self,
        query_text: str,
        n_results: int = 5,
        where: dict[str, Any] | None = None,
    ) -> list[tuple[str, str]]:
        """Return (id, document) pairs for the query -- lets a caller
        cross-reference results against state that lives outside ChromaDB
        (e.g. memories.discovered in SQLite; see CampaignMemory.retrieve_lore,
        PHASES.md Phase 13.2), which plain document text can't be matched
        back to reliably."""
        docs, ids = await self._query_raw(query_text, n_results, where)
        return list(zip(ids, docs))

    async def _query_raw(
        self,
        query_text: str,
        n_results: int,
        where: dict[str, Any] | None,
    ) -> tuple[list[str], list[str]]:
        kwargs: dict[str, Any] = {
            "query_texts": [query_text],
            "n_results": min(n_results, max(1, await self._count())),
        }
        if where:
            kwargs["where"] = where
        try:
            results = await asyncio.wait_for(
                asyncio.to_thread(self._col.query, **kwargs),
                timeout=_VECTOR_TIMEOUT,
            )
        except TimeoutError:
            # A timeout here is nearly always a model-load collision, not a
            # slow embedding model: an embed that lands while Ollama is
            # pulling a DIFFERENT model into VRAM waits behind that load.
            # Measured on this machine -- warm embeds run ~25ms, and embeds
            # fired during a cold narrator load took 1.2s, 2.5s, 4.8s and
            # 4.9s across four trials against a 3.0s budget. The load window
            # is short, so the very next call came back in ~29ms.
            #
            # One cheap retry converts most of those into hits instead of
            # knocking vector search out for a 30s cooldown. The player's
            # worst case grows by the pause plus one more budget, which only
            # happens on a turn that was already going to fall back to SQL.
            await asyncio.sleep(_VECTOR_RETRY_PAUSE)
            results = await asyncio.wait_for(
                asyncio.to_thread(self._col.query, **kwargs),
                timeout=_VECTOR_TIMEOUT,
            )
        docs = results.get("documents", [[]])[0]
        ids  = results.get("ids", [[]])[0]
        paired = [(d, i) for d, i in zip(docs, ids) if d]
        return [d for d, _ in paired], [i for _, i in paired]

    async def delete(self, doc_id: str) -> None:
        await asyncio.to_thread(self._col.delete, ids=[doc_id])

    async def _count(self) -> int:
        return await asyncio.to_thread(self._col.count)


# ---------------------------------------------------------------------------
# No-op stub used when ChromaDB / Ollama are unavailable
# ---------------------------------------------------------------------------

class _NullCollection:
    async def add(self, *_, **__) -> None: pass
    async def upsert(self, *_, **__) -> None: pass
    async def query(self, *_, **__) -> list[str]: return []
    async def query_with_ids(self, *_, **__) -> list[tuple[str, str]]: return []
    async def delete(self, *_, **__) -> None: pass


# ---------------------------------------------------------------------------
# VectorStore — manages multiple named collections
# ---------------------------------------------------------------------------

class VectorStore:
    """Persistent ChromaDB store, one collection per campaign."""

    def __init__(
        self,
        persist_path: str,
        ollama_base_url: str,
        embed_model: str,
        embed_provider: str = "ollama",
        embed_dir: str | None = None,
        embed_download: bool = True,
        embed_threads: int = 0,
    ) -> None:
        self._provider = embed_provider
        self._downloading = False
        self._ef_ready = False
        self._embed_dir = embed_dir
        self._embed_download = embed_download
        self._embed_threads = embed_threads
        self._path = persist_path
        self._base_url = ollama_base_url
        self._embed_model = embed_model
        self._client = None
        self._ef = None
        self._available = False
        #: Set when a TIMEOUT (as opposed to a real failure) knocks vector
        #: search out. Search stays off until this passes, then retries --
        #: see mark_search_failed for why a timeout must not be permanent.
        self._retry_after = 0.0
        #: Set by a genuine (non-timeout) failure. Tracked explicitly rather
        #: than inferred from _retry_after being unset, so "this is broken,
        #: stop trying" can never be undone by a stray cooldown value.
        self._permanently_off = False

    def initialise(self) -> None:
        """Call once at startup (sync, before the event loop is needed)."""
        try:
            # ChromaDB 0.5.x was written for posthog <7.x where capture() took
            # (distinct_id, event, properties).  posthog 7+ removed distinct_id,
            # so every ChromaDB telemetry call raises TypeError and spams the log.
            # Replace it with a silent no-op before the client is created.
            try:
                import posthog as _posthog
                _posthog.disabled = True
                _posthog.capture = lambda *_, **__: None
            except Exception:
                pass

            import chromadb
            from chromadb.config import Settings
            self._client = chromadb.PersistentClient(
                path=self._path,
                settings=Settings(anonymized_telemetry=False),
            )
            if self._provider == "builtin":
                self._ef = self._make_builtin_ef()
                self._embed_model = "built-in nomic-embed-text-v1.5 (CPU)"
            else:
                self._ef = _make_ollama_ef(self._base_url, self._embed_model)
            self._available = bool(self._ef)
            if self._available:
                logger.info(
                    "ChromaDB initialised at %s (embed model: %s)",
                    self._path, self._embed_model,
                )
            else:
                logger.info(
                    "ChromaDB ready but embedding model unavailable — using SQL search fallback."
                )
        except Exception as exc:
            logger.warning(
                "ChromaDB unavailable (%s) — vector memory disabled.", exc
            )
            self._available = False

    def _make_builtin_ef(self):
        """Built-in CPU embedder. If its files are missing, download them in a
        background thread (never blocking startup); semantic memory switches
        on by itself when the download finishes, SQL search covers until then."""
        try:
            from app.memory.builtin_embedder import (
                ChromaBuiltinEF, get_embedder, is_present, resolve_dir)
            d = resolve_dir(self._embed_dir)
            if is_present(d):
                emb = get_embedder(d, self._embed_threads, False)
                return ChromaBuiltinEF(emb) if emb else None
            if self._embed_download and not self._downloading:
                self._downloading = True
                import threading

                def _fetch() -> None:
                    try:
                        emb = get_embedder(d, self._embed_threads, True,
                                           progress=lambda m: logger.info(m))
                        if emb:
                            self._ef = ChromaBuiltinEF(emb)
                            self._ef_ready = True
                    finally:
                        self._downloading = False
                threading.Thread(target=_fetch, name="embed-download", daemon=True).start()
                logger.info("Embedding model not found in %s; downloading it in the background "
                            "(SQL memory search is used until it is ready).", d)
            return None
        except Exception as exc:
            logger.warning("Could not create the built-in embedder: %s", exc)
            return None

    @property
    def available(self) -> bool:
        if self._ef_ready and not self._available and self._client is not None and not self._permanently_off:
            self._ef_ready = False
            self._available = True
            logger.info("Built-in embedding model ready; semantic memory is on.")
        # A timeout only suspends search; once the cooldown passes it is
        # worth another attempt, because by then the embedding model has
        # almost certainly finished loading.
        if (not self._available and not self._permanently_off
                and self._retry_after and time.monotonic() >= self._retry_after):
            logger.info(
                "Retrying vector search for embed model %r after timeout cooldown.",
                self._embed_model,
            )
            self._available = True
            self._retry_after = 0.0
        return self._available

    def mark_search_failed(self, exc: Exception) -> None:
        """Called when a live query fails.

        A TIMEOUT is treated as transient, everything else as permanent for
        the session. That distinction is the whole point: measured on this
        machine, a COLD embedding call takes ~9.7s against a 3.0s budget
        while a warm one takes ~0.03s, and the embedding model is evicted
        regularly because it shares one 8GB card with the narration model.
        Treating that first slow call as permanent meant a single ~10s cold
        start silently disabled semantic memory for the whole session --
        103 times since 2026-07-04 -- even though every following call
        would have returned in milliseconds.

        Timing out does not cancel Ollama's load, so the model keeps
        warming in the background; by the time the cooldown lapses the next
        attempt is nearly always fast. The short timeout is deliberately
        kept (the player gets an instant SQL fallback rather than a 10s
        stall) -- only the permanence is wrong.
        """
        if self._available:
            exc_name = type(exc).__name__
            if isinstance(exc, TimeoutError):
                self._retry_after = time.monotonic() + _VECTOR_RETRY_COOLDOWN
                # Deliberately does NOT blame the embedding model. It reads
                # that way, but measurement says otherwise: warm embeds are
                # ~25ms and the model itself cold-loads in ~0.6s. The stall
                # is another model's load holding the Ollama queue, and the
                # old wording sent at least one investigation down the wrong
                # path.
                logger.warning(
                    "Embedding call for '%s' timed out after %.1fs (usually another "
                    "model loading into VRAM, not this one) — using SQL search, "
                    "retrying in %ds.",
                    self._embed_model, _VECTOR_TIMEOUT, int(_VECTOR_RETRY_COOLDOWN),
                )
                self._available = False
                return
            else:
                logger.warning(
                    "Vector search failed (%s: %s) — switching to SQL search for this session.",
                    exc_name, exc,
                )
                self._permanently_off = True
            self._available = False

    def get_collection(self, name: str) -> VectorCollection | _NullCollection:
        """Get or create a named collection. Returns null stub if unavailable."""
        if not self._available or self._client is None:
            return _NullCollection()
        try:
            col = self._client.get_or_create_collection(
                name=name,
                embedding_function=self._ef,
                metadata={"hnsw:space": "cosine"},
            )
            return VectorCollection(col)
        except Exception as exc:
            logger.warning("Could not get collection %r: %s", name, exc)
            return _NullCollection()

    def campaign_memories(self, campaign_id: int) -> VectorCollection | _NullCollection:
        return self.get_collection(f"campaign_{campaign_id}_memories")

    def campaign_lore(self, campaign_id: int) -> VectorCollection | _NullCollection:
        return self.get_collection(f"campaign_{campaign_id}_lore")

    def campaign_npcs(self, campaign_id: int) -> VectorCollection | _NullCollection:
        return self.get_collection(f"campaign_{campaign_id}_npcs")
