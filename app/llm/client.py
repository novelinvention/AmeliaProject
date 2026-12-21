"""Async Ollama client with streaming support via the /api/chat endpoint."""

from __future__ import annotations
import json
import logging
import time
from pathlib import Path
from typing import AsyncIterator

import httpx

from app.config import OllamaConfig

logger = logging.getLogger(__name__)

Message = dict[str, str]  # {"role": "user"|"assistant"|"system", "content": str}

# Real-time transcript of every LLM call this app makes, for
# tools/monitor.py to tail live -- deliberately independent of the app's
# own logging.py config (level/handlers/rotation) so it's never
# suppressed by the configured log level and never mixed into logs/dnd.log
# alongside ordinary app log lines. One JSON object per line, append-only.
# Written directly here (not per-agent) since every LLM call in the app --
# narrator turns, quest summarising, genre classification, NPC dialogue --
# already funnels through this one client class.
_TRANSCRIPT_PATH = Path("logs/llm_transcript.jsonl")


def _write_transcript(kind: str, model: str, messages: list[Message], response: str, duration_ms: float) -> None:
    try:
        _TRANSCRIPT_PATH.parent.mkdir(parents=True, exist_ok=True)
        # The last user message is the actual "question" driving this call
        # (a player action, or an internal one-off prompt) -- the system
        # message is typically several KB of standing instructions that
        # doesn't change turn to turn and would drown out the part a human
        # watching actually wants to see.
        question = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
        entry = {
            "ts": time.time(),
            "kind": kind,
            "model": model,
            "question": question,
            "response": response,
            "duration_ms": round(duration_ms, 1),
        }
        with open(_TRANSCRIPT_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception:
        logger.warning("Failed to write LLM transcript entry", exc_info=True)


def _write_full_prompt(model: str, messages: list[Message], options: dict, response: str) -> None:
    """Opt-in (ollama.log_full_prompts): the complete messages of a narrator call, so tools/narrator_consistency.py can
    replay a real turn exactly."""
    try:
        with open(Path("logs/llm_full.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": time.time(), "model": model, "options": options,
                                "messages": messages, "response": response}, ensure_ascii=False) + "\n")
    except Exception:
        logger.warning("Failed to write full prompt entry", exc_info=True)


def _record_timing(kind: str, messages: list[Message], dur_s: float, ttft_s: float | None) -> None:
    """Feed the per-turn timing log (app/core/turn_timing.py). Never raises."""
    try:
        from app.core import turn_timing
        if kind == "stream_chat":
            label = "narration"
        else:
            q = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
            label = " ".join(str(q).split())[:40]
        turn_timing.record_call(kind, label, dur_s, ttft_s)
    except Exception:
        pass


class OllamaClient:
    def __init__(self, cfg: OllamaConfig) -> None:
        self._base = cfg.base_url.rstrip("/")
        self.model = cfg.model
        self.embed_model = cfg.embed_model
        self.timeout = cfg.timeout
        self.temperature = cfg.temperature
        self.num_ctx = cfg.num_ctx
        self.think = getattr(cfg, "think", None)
        self.sampling = dict(getattr(cfg, "sampling", None) or {})
        self.log_full_prompts = bool(getattr(cfg, "log_full_prompts", False))

    def _options(self, temperature: float | None) -> dict:
        """The Ollama options for one call: temperature and context size, plus any configured sampling extras."""
        opts = {
            "temperature": temperature if temperature is not None else self.temperature,
            "num_ctx": self.num_ctx,
        }
        for key, value in self.sampling.items():
            opts.setdefault(key, value)
        return opts

    # ------------------------------------------------------------------
    # Streaming chat
    # ------------------------------------------------------------------
    async def stream_chat(
        self,
        messages: list[Message],
        model: str | None = None,
        temperature: float | None = None,
        timeout: float | None = None,
    ) -> AsyncIterator[str]:
        """Yield response text chunks as they arrive from Ollama.

        `timeout` overrides the configured default for this call only --
        needed when `model` names something other than the server's
        already-loaded default, since Ollama loads a newly-referenced
        model into memory synchronously as part of handling the request,
        which can take minutes for a large model. Real gameplay never
        passes either override (see NarratorAgent.process_action's
        model_override, used only by tools/model_compare.py).
        """
        payload = {
            "model": model or self.model,
            "messages": messages,
            "stream": True,
            "options": self._options(temperature),
        }
        if self.think is not None:
            payload["think"] = self.think
        start = time.monotonic()
        full_response: list[str] = []
        _first_token: float | None = None
        async with httpx.AsyncClient(timeout=timeout if timeout is not None else self.timeout) as client:
            async with client.stream(
                "POST",
                f"{self._base}/api/chat",
                json=payload,
            ) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line:
                        continue
                    try:
                        data = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    content = data.get("message", {}).get("content", "")
                    if content:
                        if _first_token is None:
                            _first_token = time.monotonic() - start
                        full_response.append(content)
                        yield content
                    if data.get("done"):
                        break
        _write_transcript(
            "stream_chat", model or self.model, messages,
            "".join(full_response), (time.monotonic() - start) * 1000,
        )
        if self.log_full_prompts:
            _write_full_prompt(model or self.model, messages, payload["options"], "".join(full_response))
        _record_timing("stream_chat", messages, time.monotonic() - start, _first_token)

    # ------------------------------------------------------------------
    # Non-streaming chat (for short internal queries)
    # ------------------------------------------------------------------
    async def chat(
        self,
        messages: list[Message],
        model: str | None = None,
        temperature: float | None = None,
        timeout: float | None = None,
    ) -> str:
        payload = {
            "model": model or self.model,
            "messages": messages,
            "stream": False,
            "options": self._options(temperature),
        }
        if self.think is not None:
            payload["think"] = self.think
        start = time.monotonic()
        async with httpx.AsyncClient(timeout=timeout if timeout is not None else self.timeout) as client:
            resp = await client.post(f"{self._base}/api/chat", json=payload)
            resp.raise_for_status()
            text = resp.json()["message"]["content"]
        _write_transcript("chat", model or self.model, messages, text, (time.monotonic() - start) * 1000)
        _record_timing("chat", messages, time.monotonic() - start, None)
        return text

    # ------------------------------------------------------------------
    # Health check
    # ------------------------------------------------------------------
    async def is_available(self) -> bool:
        try:
            async with httpx.AsyncClient(timeout=5) as client:
                r = await client.get(f"{self._base}/api/tags")
                return r.status_code == 200
        except Exception:
            return False

    async def list_models(self) -> list[str]:
        async with httpx.AsyncClient(timeout=10) as client:
            r = await client.get(f"{self._base}/api/tags")
            r.raise_for_status()
            return [m["name"] for m in r.json().get("models", [])]

    async def preload_model(self, model: str) -> None:
        """Load `model` into Ollama's memory ahead of the next real request.

        Ollama loads a newly-referenced model synchronously as part of
        handling a normal /api/chat request, which can take minutes for a
        large model (see stream_chat's docstring) -- switching the active
        model from the admin UI would otherwise stall whichever player
        happens to take the next turn. Sending an empty prompt to
        /api/generate is Ollama's documented way to force a load with no
        actual generation. Best-effort: failures here just mean the next
        real request pays the load cost instead, same as before this
        existed.

        EMBEDDING models must go to /api/embeddings instead. /api/generate
        rejects them outright -- `{"error": "\"nomic-embed-text\" does not
        support generate"}`, HTTP 400 -- and because the old code never
        checked the status, this call failed silently on every startup and
        warmed nothing at all.

        That silent failure was expensive. It left the first embed of each
        session to land while the NARRATION model was still cold-loading,
        which is exactly when Ollama stalls other requests: 55 of 105 logged
        embedding timeouts (52%) fell within 60s of a server start. The
        status check below is what makes the fallback possible, so keep it.
        """
        try:
            async with httpx.AsyncClient(timeout=self.timeout) as client:
                resp = await client.post(
                    f"{self._base}/api/generate",
                    json={"model": model, "prompt": "", "stream": False},
                )
                if resp.status_code == 400 and "generate" in resp.text:
                    resp = await client.post(
                        f"{self._base}/api/embeddings",
                        json={"model": model, "prompt": ""},
                    )
                if resp.status_code >= 400:
                    logger.warning(
                        "Model preload for %s returned HTTP %s: %s",
                        model, resp.status_code, resp.text[:200],
                    )
                else:
                    logger.info("Model %s preloaded.", model)
        except Exception:
            logger.warning("Model preload failed for %s", model, exc_info=True)

    async def pull_model(self, model: str) -> AsyncIterator[dict]:
        """Download `model` onto this Ollama server, yielding each raw
        progress object Ollama's own /api/pull streams back (e.g.
        {"status": "pulling manifest"}, {"status": "downloading ...",
        "total": N, "completed": N}, ..., {"status": "success"}) -- lets a
        caller (app/api/admin.py's SSE endpoint) show real download
        progress instead of a silent multi-minute wait. No timeout: a
        multi-gigabyte model download can legitimately take a long time.
        """
        async with httpx.AsyncClient(timeout=None) as client:
            async with client.stream(
                "POST", f"{self._base}/api/pull", json={"model": model, "stream": True}
            ) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line:
                        continue
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError:
                        continue
