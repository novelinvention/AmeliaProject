"""The simulated player's memory: what it has done, tried and been told, retrieved by meaning (RAG).

The player model is stateless: each turn it sees only the current state and its last four lines. This gives it a long-term
memory of the run so it can say "I already asked Yarurek about that" or "I already tried pushing the wall".

Stored as one JSONL file per run (header line + one entry per line, each with an embedding). Retrieval is cosine similarity on
embeddings from the router; if embedding is unavailable it falls back to word overlap, so the player never loses its memory
because the embedder is busy.

The memory is WIPED when the campaign, the run (restarting a campaign) or the persona changes: the header records all three
and a mismatch on open starts it empty. A plain restart after a fix keeps it.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import httpx

EMBED_MODEL = "nomic-embed-text"
KINDS = ("event", "accomplished", "failed", "told")      # told = a hint or an instruction the player was given


def _tokens(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]{3,}", (text or "").lower())}


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


class PlayerMemory:
    def __init__(self, path: Path, campaign: str, persona: str, run: str, base: str = "http://localhost:11434") -> None:
        self.path, self.base = Path(path), base
        self.header = {"campaign": campaign, "persona": persona, "run": run}
        self.entries: list[dict] = []
        self.embed_ok = True
        self._open()

    # -- lifecycle ----------------------------------------------------------
    def _open(self) -> None:
        if self.path.exists():
            try:
                lines = self.path.read_text(encoding="utf-8").splitlines()
                head = json.loads(lines[0]) if lines else {}
                if head == self.header:
                    self.entries = [json.loads(l) for l in lines[1:] if l.strip()]
                    return
            except (OSError, ValueError):
                pass
        self.wipe()

    def wipe(self) -> None:
        """Start empty (campaign, run or persona changed)."""
        self.entries = []
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.header) + "\n", encoding="utf-8")

    # -- writing -------------------------------------------------------------
    def _embed(self, text: str) -> list[float] | None:
        if not self.embed_ok:
            return None
        try:
            r = httpx.post(f"{self.base}/api/embeddings", json={"model": EMBED_MODEL, "prompt": text[:1500]}, timeout=30)
            r.raise_for_status()
            return r.json().get("embedding")
        except Exception:
            self.embed_ok = False          # fall back to word overlap for the rest of this process
            return None

    def add(self, kind: str, turn: int, where: str, text: str) -> None:
        text = re.sub(r"\s+", " ", text or "").strip()[:420]
        if not text:
            return
        entry = {"kind": kind, "turn": turn, "where": where, "text": text, "vec": self._embed(f"{where}. {text}")}
        self.entries.append(entry)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")

    # -- reading -------------------------------------------------------------
    def accomplished(self, limit: int = 6) -> list[str]:
        """The most recent things the player achieved, always shown."""
        done = [e for e in self.entries if e["kind"] == "accomplished"]
        return [f"turn {e['turn']}: {e['text']}" for e in done[-limit:]]

    def recall(self, query: str, k: int = 4, skip_after_turn: int | None = None) -> list[str]:
        """Earlier things most like the current situation (not the last few turns, which the player already sees)."""
        pool = [e for e in self.entries if skip_after_turn is None or e["turn"] <= skip_after_turn]
        if not pool or not query.strip():
            return []
        qv = self._embed(query) if self.embed_ok else None
        scored = []
        qt = _tokens(query)
        for e in pool:
            if qv and e.get("vec"):
                s = _cosine(qv, e["vec"])
            else:
                et = _tokens(e["text"] + " " + e["where"])
                s = len(qt & et) / (len(qt | et) or 1)
            # failed attempts and instructions are the most useful things to remember
            s += 0.05 if e["kind"] in ("failed", "told") else 0.0
            scored.append((s, e))
        scored.sort(key=lambda p: p[0], reverse=True)
        return [f"turn {e['turn']} ({e['kind']}, {e['where']}): {e['text']}" for s, e in scored[:k] if s > 0.15]
