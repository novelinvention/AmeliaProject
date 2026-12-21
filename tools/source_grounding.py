"""Source grounding for the importer's enrichment passes.

Why this exists
---------------
Every late-stage pass that WRITES content -- location prose (arrival/look/
listen/examine/search/ambient) and encounter branches (situation,
confrontation lead-in, alternatives, outcomes) -- used to see only the
one-line summary extraction left behind: a location's `description`, an
encounter's `behavior`. None of them ever saw the book. The prose prompt
even said "invent sensory texture freely", because there was nothing else
to work from. That is where generic fantasy filler comes from, and why a
reader of the source notices the room is wrong.

This module finds the book's own passages about a place or a scene and
hands them to those passes: a small BM25 retriever over the same page-
tagged passages the Cast Guide builds (tools/cast_guide.py), queried with
the entity's own name (weighted heavily) plus its description / notes /
behavior. Nothing is retrieved when nothing scores clearly -- a pass then
runs exactly as it did before, from the summary alone.

Pure Python, no model calls, no dependency on tools/import_adventure.py.
"""

from __future__ import annotations

import math
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cast_guide import Passage, build_cast, split_passages  # noqa: E402

NO_PASSAGES = "(No passages from the book were found for this; work from the facts above.)"

_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z’'-]{2,}")
_STOPWORDS = set("""
the and for are but not you all any can had her was one our out his has him how man new now
old see two way who did get may say she too use that with have this will your from they know
want been good much some time very when come here just like long make many more only over such
take than them well were what into also back after first even most other then these think where
which while about could every never there their those would should shall again still being
because before under between through during without within upon onto said says asked told went
came made took gave looked looking seemed seems each little great right left down off yet own
same just ever ago once him himself herself itself themselves myself yourself its let lets
""".split())
_K1 = 1.2
_B = 0.75


def _tokens(text: str) -> list[str]:
    out = []
    for m in _TOKEN_RE.finditer(text or ""):
        tok = re.sub(r"[’']s$", "", m.group().lower()).strip("’'-")
        if len(tok) >= 3 and tok not in _STOPWORDS:
            out.append(tok)
    return out


class PassageRetriever:
    """BM25 over page-tagged passages. `search` returns the best-scoring
    passages that fit a character budget, in reading order."""

    def __init__(self, passages: list[Passage]):
        self.passages = passages
        self._tf = [Counter(_tokens(p.text)) for p in passages]
        self._len = [sum(tf.values()) or 1 for tf in self._tf]
        self._avg = (sum(self._len) / len(self._len)) if self._len else 1.0
        df: Counter = Counter()
        for tf in self._tf:
            df.update(tf.keys())
        n = len(passages)
        self._idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    @classmethod
    def from_source(cls, source_text: str) -> "PassageRetriever":
        return cls(split_passages(source_text))

    def __len__(self) -> int:
        return len(self.passages)

    def _score(self, i: int, weights: dict[str, float]) -> float:
        tf = self._tf[i]
        norm = _K1 * (1 - _B + _B * self._len[i] / self._avg)
        score = 0.0
        for term, w in weights.items():
            f = tf.get(term, 0)
            if f:
                score += w * self._idf.get(term, 0.0) * f * (_K1 + 1) / (f + norm)
        return score

    def search(self, query: str, emphasis: str = "", k: int = 6,
               budget_chars: int = 3000, min_relative: float = 0.35) -> list[Passage]:
        """`emphasis` terms (a name) weigh 3x the ordinary `query` terms.
        Passages scoring under `min_relative` of the best are dropped, and
        nothing is returned unless the best match hits a name term or at
        least two distinct query terms -- a lone common word is not
        evidence that a passage is about this place."""
        if not self.passages:
            return []
        weights: dict[str, float] = {}
        for t in _tokens(query):
            weights[t] = max(weights.get(t, 0.0), 1.0)
        emph = set(_tokens(emphasis))
        for t in emph:
            weights[t] = 3.0
        weights = {t: w for t, w in weights.items() if t in self._idf}
        if not weights:
            return []
        scored = sorted(
            ((self._score(i, weights), i) for i in range(len(self.passages))),
            reverse=True,
        )
        best, best_i = scored[0]
        if best <= 0:
            return []
        hits = {t for t in weights if self._tf[best_i].get(t)}
        if not (hits & emph) and len(hits) < 2:
            return []
        chosen: list[int] = []
        used = 0
        for score, i in scored[: max(k * 3, k)]:
            if score < best * min_relative or len(chosen) >= k:
                break
            size = len(self.passages[i].text) + 16
            if used + size > budget_chars:
                continue
            chosen.append(i)
            used += size
        return [self.passages[i] for i in sorted(chosen)]

    def for_location(self, loc: dict, budget_chars: int = 3000, k: int = 5) -> list[Passage]:
        name = str(loc.get("name") or str(loc.get("id") or "").replace("_", " "))
        query = " ".join(str(loc.get(key) or "") for key in ("name", "description", "dm_notes"))
        return self.search(query, emphasis=_strip_generic(name), k=k, budget_chars=budget_chars)

    def for_encounter(self, loc: dict, enc: dict, budget_chars: int = 3000, k: int = 5) -> list[Passage]:
        names = [str(enc.get("npc_participant") or "")]
        for c in enc.get("creatures") or []:
            if isinstance(c, dict):
                names.append(str(c.get("name") or c.get("ref") or ""))
        query = " ".join([
            str(enc.get("behavior") or ""), str(enc.get("canon_note") or ""),
            str(loc.get("name") or ""), str(loc.get("description") or ""),
        ])
        return self.search(query, emphasis=_strip_generic(" ".join(names)), k=k, budget_chars=budget_chars)


def _strip_generic(name: str) -> str:
    """Drop articles/titles from a name used for emphasis -- "The Hound" should
    weigh "fox", not "the"."""
    return re.sub(r"\b(?:the|a|an|of|and)\b", " ", name, flags=re.IGNORECASE)


def render_for_prompt(passages: Iterable[Passage], none_text: str = NO_PASSAGES) -> str:
    lines = []
    for p in passages:
        where = f"p. {p.page}" if p.page is not None else f"passage {p.idx + 1}"
        lines.append(f"[{where}] {p.text}")
    return "\n\n".join(lines) if lines else none_text


# ---------------------------------------------------------------------------
# Guard: reusable room prose must not stage the cast
# ---------------------------------------------------------------------------

def cast_patterns(campaign: dict, passages: list[Passage]) -> list[re.Pattern]:
    """One compiled pattern per cast member's proper name forms (never the
    common-word role labels -- "a ferryman's rope" is scenery, "Tomas" is a
    person)."""
    pats = []
    for member in build_cast(campaign, passages):
        forms = [f for f in member.proper_forms if f]
        if forms:
            alt = "|".join(re.escape(f) for f in sorted(set(forms), key=len, reverse=True))
            pats.append(re.compile(rf"(?<![\w’'-])(?:{alt})(?![\w-])"))
    return pats


_SENT_RE = re.compile(r"(?<=[.!?…])\s+")


def strip_cast_mentions(prose: dict[str, Any], patterns: list[re.Pattern]) -> tuple[dict[str, Any], int]:
    """Remove every sentence of `prose` that names a cast member. Location
    prose is replayed on every visit, long after whoever the book put in
    the room has left or died -- the prompt forbids people, and this is the
    deterministic backstop for the passages the prompt now shows, which
    are full of them. Returns (cleaned prose, sentences removed); a slot
    left empty is dropped."""
    removed = 0
    out: dict[str, Any] = {}

    def clean(text: str) -> str:
        nonlocal removed
        kept = []
        for sent in _SENT_RE.split(text.strip()):
            if any(p.search(sent) for p in patterns):
                removed += 1
                continue
            kept.append(sent)
        return " ".join(kept).strip()

    for slot, value in prose.items():
        if isinstance(value, str):
            paragraphs = [clean(par) for par in value.split("\n")]
            text = "\n".join(par for par in paragraphs if par)
            if text:
                out[slot] = text
        elif isinstance(value, list):
            items = [clean(str(v)) for v in value]
            items = [v for v in items if v]
            if items:
                out[slot] = items
        else:
            out[slot] = value
    return out, removed
