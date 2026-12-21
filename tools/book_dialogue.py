"""`book_dialogue` for every quest step that has the player talk to someone: the source novel's own lines.

The engine (QuestStage.book_dialogue, app/llm/prompts.py) hands these lines to the narrator word for word when the
player's action completes the step, so the NPC answers as the book has them answer instead of in invented words. The
claude-import skill authors them by hand (see campaigns/example_campaign); this does the same with the large import model,
under the rule that nothing unverified survives:

  * passages are found by code (BM25 over the step's chapter and the one before it) and numbered
  * the model returns lines with a passage number; each line must appear in that passage word for word (a tolerant
    4-word-run match is allowed for OCR slips), carry quote marks, and name a cast member as speaker
  * the exchange must include at least one line from the NPC the step is about
  * a step that already has book_dialogue is never touched

Pure code plus an injected `llm_calls` (same shape as tools/cast_guide.py) so it runs without a model in tests.
"""
from __future__ import annotations

import dataclasses
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO))
sys.path.insert(0, str(_REPO / "app" / "llm"))
sys.path.insert(0, str(_REPO / "tools"))

from prompt_loader import load_prompt  # noqa: E402
import cast_guide  # noqa: E402
from source_grounding import PassageRetriever  # noqa: E402

_PROMPT = load_prompt("importer/book_dialogue.txt")
_LLM_OPTS = {"expect_json": True, "temperature": 0.0}
MAX_LINES = 12
ORDER_SLACK = 2           # pages an exchange may sit before the previous one and still count as in order
_CHATTER = {"hi", "hello", "hey", "captain", "what", "status", "report", "ok", "okay", "talk", "tell me", "greg"}
MAX_CHARS = 2600
SPAN_PAGES = 2            # an exchange's lines must lie within this many pages of each other
PASSAGE_BUDGET = 10000
_QUOTE_CHARS = "\"“”"


@dataclass
class Outcome:
    quest: str
    stage: int
    npc: str
    status: str            # "written", "no passages", "model failed", "unverified", "skipped"
    detail: str = ""


@dataclass
class Report:
    outcomes: list[Outcome] = field(default_factory=list)
    written: int = 0
    dropped_lines: int = 0
    answers: list[dict] = field(default_factory=list)          # raw model answers, for replay without a model
    needs_review: list[str] = field(default_factory=list)


_OCR_SLIPS = [
    (re.compile(r"\bT(?=['’](?:ll|m|ve|d|re)\b)"), "I"),        # T'll -> I'll, T'm -> I'm (scanned "I" read as "T")
    (re.compile(r"\bTm\b"), "I'm"),
    (re.compile(r"\bTll\b"), "I'll"),
    (re.compile(r"\bTt\b"), "It"),                               # "It" read as "Tt"
]


_CONTRACTION = {"im": "m", "ill": "ll", "ive": "ve", "id": "d"}


def fix_ocr_slips(text: str) -> str:
    """Repair the commonest scan slip -- a first-person "I" read as "T" in contractions -- so quoted lines come out as
    the author wrote them. Used on the passages shown to the model AND on the book before a line is checked."""
    for pat, rep in _OCR_SLIPS:
        text = pat.sub(rep, text)
    return text


def _norm_words(text: str) -> list[str]:
    t = (text or "").lower().replace("-\n", "").replace("’", "'").replace("‘", "'").replace("-", "").replace("'", "")
    # a scanned "I'm" often loses its "I" ("’m"): compare contractions without it, on both sides
    return [_CONTRACTION.get(w, w) for w in re.findall(r"[a-z0-9à-ÿ]+", t)]


def _shingles(ws: list[str], n: int = 4) -> list[tuple]:
    return [tuple(ws[i:i + n]) for i in range(max(1, len(ws) - n + 1))]


def line_is_in(text: str, passage_text: str) -> bool:
    """Word for word in the passage (case, punctuation, quote style, hyphenation and line breaks ignored); a long line
    may differ by an OCR slip or two (90% of its 4-word runs present)."""
    a, b = _norm_words(text), _norm_words(passage_text)
    if not a or not b:
        return False
    joined_b = " " + " ".join(b) + " "
    if " " + " ".join(a) + " " in joined_b:
        return True
    if len(a) < 8:
        return False
    have = set(_shingles(b))
    sh = _shingles(a)
    return sum(1 for s in sh if s in have) / len(sh) >= 0.9


def talk_stages(campaign: dict) -> list[tuple[dict, int, dict, str]]:
    """(quest, stage index, stage, npc name) for every talk step without book_dialogue, in story order."""
    cast = {str(n.get("name")) for n in campaign.get("npcs") or []}
    out = []
    for q in campaign.get("quests") or []:
        for i, st in enumerate(q.get("stages") or []):
            who = (st.get("advance_when") or {}).get("talked_to")
            who = who[0] if isinstance(who, list) and who else who
            if who and str(who) in cast and not str(st.get("book_dialogue") or "").strip():
                out.append((q, i, st, str(who)))
    return out


def _window_pages(stage: dict, chapters: list[str], ranges: list[dict], renames: dict[str, str] | None) -> tuple[int, int] | None:
    """Pages of the step's chapter and the one before it (a step's `chapter` is often the chapter it moves INTO)."""
    ch = str(stage.get("chapter") or "")
    if not ch or ch not in chapters or not ranges:
        return None
    by_title = {(renames or {}).get(r["title"], r["title"]): r for r in ranges}
    i = chapters.index(ch)
    picked = [by_title[c] for c in chapters[max(0, i - 1):i + 1] if c in by_title]
    if not picked:
        return None
    return min(r["start_page"] for r in picked), max(r["end_page"] for r in picked)


def candidate_passages(retriever: PassageRetriever, stage: dict, npc: str, window: tuple[int, int] | None,
                       budget: int = PASSAGE_BUDGET, k: int = 10) -> list:
    pool = [p for p in retriever.passages if window is None or (p.page is not None and window[0] <= p.page <= window[1])]
    if not pool:
        return []
    sub = PassageRetriever(pool)
    topics = (stage.get("advance_when") or {}).get("topic")
    topic_text = " ".join(topics if isinstance(topics, list) else [str(topics or "")])
    query = " ".join([str(stage.get("description") or ""), topic_text])
    found = sub.search(query, emphasis=npc, k=k, budget_chars=budget)
    # a conversation runs over neighbouring passages: add the next one when it still has quoted speech
    by_idx = {p.idx: p for p in pool}
    extra = []
    for p in found:
        nxt = by_idx.get(p.idx + 1)
        if nxt is not None and nxt not in found and nxt not in extra and any(c in nxt.text for c in _QUOTE_CHARS):
            extra.append(nxt)
    chosen = sorted({p.idx: p for p in found + extra}.values(), key=lambda p: p.idx)
    out, used = [], 0
    for p in chosen:
        if used + len(p.text) > budget * 1.4:
            break
        out.append(dataclasses.replace(p, text=fix_ocr_slips(p.text), narration=""))
        used += len(p.text)
    return out


def build_prompt(npc: str, protagonist: str, stage: dict, cast: list[str], passages: list,
                 where: str = "", before: str = "", after: str = "", hint: str = "") -> str:
    body = "\n\n".join(f"[{n}] (page {p.page}) {p.text}" for n, p in enumerate(passages, 1))
    topics = (stage.get("advance_when") or {}).get("topic")
    topic = ", ".join(str(t) for t in (topics if isinstance(topics, list) else [topics]) if t and len(str(t)) > 2
                      and str(t).lower() not in _CHATTER)[:200]
    return _PROMPT.format(npc=npc, protagonist=protagonist or "the player's character",
                          step=str(stage.get("description") or "").strip(),
                          where=where or "(not known)", topic=topic or "(anything)",
                          before=before or "(none)", after=after or "(none)", hint=hint,
                          cast=", ".join(cast[:80]), passages=body)


def _canonical(speaker: str, cast: list[str], protagonist: str) -> str | None:
    s = _norm_words(speaker)
    if not s:
        return None
    for name in ([protagonist] if protagonist else []) + cast:
        if _norm_words(name) == s:
            return name
    for name in ([protagonist] if protagonist else []) + cast:
        nw = _norm_words(name)
        if nw and (s == nw[:1] or s == nw[-1:]):          # "Teo" for "Teo Lororlen"
            return name
    return None


def interpret_full(answer: Any, passages: list, npc: str, protagonist: str, cast: list[str]) -> dict:
    """(finished lines, number dropped, reason it failed). Lines are `Speaker: text`, player lines carry
    "(the player's character)"; a Note line is added when the protagonist is not part of the exchange."""
    if not isinstance(answer, dict) or not isinstance(answer.get("lines"), list):
        return {"lines": [], "dropped": 0, "why": "no JSON answer", "pages": []}
    kept: list[tuple[int, int, str, str]] = []           # (passage, offset, speaker, text)
    dropped = 0
    seen: set[str] = set()
    for item in answer["lines"][:MAX_LINES * 2]:
        if not isinstance(item, dict):
            dropped += 1
            continue
        try:
            n = int(item.get("passage") or 0)
        except (TypeError, ValueError):
            n = 0
        text = " ".join(str(item.get("text") or "").split())
        speaker = _canonical(str(item.get("speaker") or ""), cast, protagonist)
        if not (1 <= n <= len(passages)) or not speaker or not any(c in text for c in _QUOTE_CHARS) or text in seen:
            dropped += 1
            continue
        if not line_is_in(text, passages[n - 1].text):
            dropped += 1
            continue
        seen.add(text)
        # reading order = where the line sits in its passage
        first = (_norm_words(text) or [""])[0]
        pw = _norm_words(passages[n - 1].text)
        offset = pw.index(first) if first in pw else 0
        kept.append((n, offset, speaker, text))
    kept.sort(key=lambda t: (t[0], t[1]))
    # One exchange sits in one stretch of the book: keep the lines around the busiest page, drop strays from elsewhere.
    pages_of_lines = [passages[n - 1].page for n, _o, _s, _t in kept]
    if kept and all(p is not None for p in pages_of_lines):
        counts: dict[int, int] = {}
        for p in pages_of_lines:
            counts[p] = counts.get(p, 0) + 1
        centre = max(counts, key=lambda c: sum(v for q, v in counts.items() if abs(q - c) <= SPAN_PAGES))
        survivors = [row for row, p in zip(kept, pages_of_lines) if abs(p - centre) <= SPAN_PAGES]
        dropped += len(kept) - len(survivors)
        kept = survivors
    kept = kept[:MAX_LINES]
    if not any(sp == npc for _n, _o, sp, _t in kept):
        return {"lines": [], "dropped": dropped, "why": f"no verified line from {npc}", "pages": []}
    lines = []
    for _n, _o, sp, text in kept:
        who = f"{sp} (the player's character)" if protagonist and sp == protagonist else sp
        lines.append(f"{who}: {text}")
    if not answer.get("protagonist_present") and not any(sp == protagonist for _n, _o, sp, _t in kept):
        others = sorted({sp for _n, _o, sp, _t in kept})
        lines.insert(0, "Note: In the book this exchange is between " + " and ".join(others)
                     + f", not with {protagonist or 'the player character'}; keep the words, but have them say them to the player's character.")
    text_all = "\n".join(lines)
    if len(text_all) > MAX_CHARS:
        while len("\n".join(lines)) > MAX_CHARS and len(lines) > 1:
            lines.pop()
    pages = [passages[n - 1].page for n, _o, _s, _t in kept if passages[n - 1].page is not None]
    return {"lines": lines, "dropped": dropped, "why": "", "pages": pages}


def interpret(answer: Any, passages: list, npc: str, protagonist: str, cast: list[str]) -> tuple[list[str], int, str]:
    r = interpret_full(answer, passages, npc, protagonist, cast)
    return r["lines"], r["dropped"], r["why"]


def _story_order(campaign: dict) -> list[tuple[dict, int, dict, str]]:
    """EVERY talk step (with or without lines already), in the story's global order (`order`, then listing order)."""
    cast = {str(n.get("name")) for n in campaign.get("npcs") or []}
    rows = []
    for qi, q in enumerate(campaign.get("quests") or []):
        for i, st in enumerate(q.get("stages") or []):
            who = (st.get("advance_when") or {}).get("talked_to")
            who = who[0] if isinstance(who, list) and who else who
            if who and str(who) in cast:
                order = st.get("order")
                rows.append(((order if isinstance(order, (int, float)) else 10 ** 9, qi, i), q, i, st, str(who)))
    rows.sort(key=lambda r: r[0])
    return [(q, i, st, who) for _k, q, i, st, who in rows]


def npc_place(campaign: dict, npc: str, stage: dict, chapters: list[str]) -> str:
    """Name and description of where this NPC is at the step's chapter (latest `location_by_chapter` entry at or
    before it, else their `location`)."""
    n = next((x for x in campaign.get("npcs") or [] if x.get("name") == npc), None)
    if not n:
        return ""
    loc_id = n.get("location")
    by_ch = n.get("location_by_chapter") or {}
    ch = str(stage.get("chapter") or "")
    if by_ch and ch in chapters:
        upto = chapters.index(ch)
        for c in reversed(chapters[:upto + 1]):
            if c in by_ch:
                loc_id = by_ch[c]
                break
    loc = next((l for l in campaign.get("locations") or [] if l.get("id") == loc_id), None)
    if not loc:
        return ""
    return f"{loc.get('name', loc_id)} -- {' '.join(str(loc.get('description') or '').split())[:200]}"


def _brief(step: tuple[dict, int, dict, str] | None) -> str:
    if step is None:
        return ""
    _q, _i, st, who = step
    return f"{' '.join(str(st.get('description') or '').split())[:160]} (talk to {who})"


def stage_pages(stage: dict, pages: dict[int, str]) -> list[int]:
    """The pages an existing book_dialogue's quoted lines come from (looked up in the book)."""
    out: list[int] = []
    for line in str(stage.get("book_dialogue") or "").splitlines():
        if line.startswith("Note:") or ": " not in line:
            continue
        body = line.split(": ", 1)[1]
        for n in sorted(pages):
            if line_is_in(body, pages[n]):
                out.append(n)
                break
    return out


def find_suspects(rows: list[tuple[str, int, bool]]) -> set[str]:
    """`rows` = (key, page, fixed) in story order. The exchanges of a story run forward through the book, so the
    largest set of steps whose pages never go backwards (by more than ORDER_SLACK) is trusted -- fixed anchors
    (steps that already had lines) weigh most -- and every other step is suspect."""
    n = len(rows)
    if not n:
        return set()
    weight = [1000 if r[2] else 1 for r in rows]
    best = weight[:]
    prev = [-1] * n
    for j in range(n):
        for i in range(j):
            if rows[j][1] >= rows[i][1] - ORDER_SLACK and best[i] + weight[j] > best[j]:
                best[j] = best[i] + weight[j]
                prev[j] = i
    j = max(range(n), key=lambda k: best[k])
    keep: set[int] = set()
    while j != -1:
        keep.add(j)
        j = prev[j]
    return {rows[k][0] for k in range(n) if k not in keep and not rows[k][2]}


def save_answers(report: "Report", path: Path) -> None:
    import json
    path.write_text(json.dumps(report.answers, indent=1), encoding="utf-8")


def load_answers(path: Path) -> dict[str, str]:
    import json
    try:
        return {a["key"]: a["raw"] for a in json.loads(path.read_text(encoding="utf-8")) if a.get("raw") is not None}
    except Exception:
        return {}


def run_book_dialogue(campaign: dict, source_text: str, chapter_ranges: list[dict],
                      llm_calls: Callable[[list[tuple[str, dict]]], Iterable[tuple[int, str | None, Exception | None]]],
                      chapter_renames: dict[str, str] | None = None,
                      log: Callable[[str], None] = lambda s: None,
                      saved_answers: dict[str, str] | None = None) -> Report:
    """Pass 1 asks every step in parallel; steps whose pages run against the story's order are suspect; each suspect
    is asked once more with the search narrowed to the pages between its trusted neighbours; any still out of
    place is left unwritten and listed for review. `saved_answers` ({key: raw}) replays without calling the model."""
    report = Report()
    if not source_text.strip():
        log("No source text -- skipped.")
        return report
    saved = saved_answers or {}
    protagonist = (campaign.get("protagonist_name") or "").strip()
    cast = [str(n.get("name")) for n in campaign.get("npcs") or [] if n.get("name")]
    chapters = [str(c) for c in campaign.get("chapters") or []]
    retriever = PassageRetriever.from_source(source_text)
    pages = {}
    from chapter_deaths import pages_of
    pages = pages_of(source_text)
    order = _story_order(campaign)
    pos = {(id(st)): k for k, (_q, _i, st, _w) in enumerate(order)}

    def key_of(q: dict, i: int, attempt: int) -> str:
        return f"{q.get('name', '?')}|{i}|{attempt}"

    def ask(jobs: list[tuple[str, str]]) -> dict[str, str | None]:
        """jobs = [(key, prompt)] -> {key: raw or None}; saved answers are used without a model call."""
        out: dict[str, str | None] = {}
        fresh = [(k, pr) for k, pr in jobs if k not in saved]
        for k, _pr in jobs:
            if k in saved:
                out[k] = saved[k]
        if fresh:
            for idx, raw, exc in llm_calls([(pr, dict(_LLM_OPTS)) for _k, pr in fresh]):
                k = fresh[idx][0]
                out[k] = raw if exc is None else None
                if exc is not None:
                    report.outcomes.append(Outcome("?", 0, k, "model failed", str(exc)))
        for k, raw in out.items():
            report.answers.append({"key": k, "raw": raw})
        return out

    def prepare(q, i, st, npc, window_override=None, hint=""):
        k = pos[id(st)]
        window = window_override if window_override is not None else _window_pages(st, chapters, chapter_ranges, chapter_renames)
        where = npc_place(campaign, npc, st, chapters)
        stage_for_search = dict(st)
        stage_for_search["description"] = f"{st.get('description') or ''} {where.split(' -- ')[0]}"
        passages = candidate_passages(retriever, stage_for_search, npc, window)
        if not passages:
            return None
        prompt = build_prompt(npc, protagonist, st, cast, passages, where=where,
                              before=_brief(order[k - 1] if k > 0 else None),
                              after=_brief(order[k + 1] if k + 1 < len(order) else None), hint=hint)
        return passages, prompt

    todo = [(q, i, st, npc) for (q, i, st, npc) in order if not str(st.get("book_dialogue") or "").strip()]
    prepared = {}
    for q, i, st, npc in todo:
        prep = prepare(q, i, st, npc)
        if prep is None:
            report.outcomes.append(Outcome(q.get("name", "?"), i, npc, "no passages", "nothing in the book matched"))
        else:
            prepared[id(st)] = prep
    answers = ask([(key_of(q, i, 0), prepared[id(st)][1]) for q, i, st, npc in todo if id(st) in prepared])

    result: dict[int, dict] = {}                       # id(stage) -> interpreted answer
    for q, i, st, npc in todo:
        if id(st) not in prepared:
            continue
        raw = answers.get(key_of(q, i, 0))
        if raw is None:
            continue
        r = interpret_full(cast_guide.parse_json_lenient(raw), prepared[id(st)][0], npc, protagonist, cast)
        report.dropped_lines += r["dropped"]
        if r["lines"]:
            result[id(st)] = r
        else:
            report.outcomes.append(Outcome(q.get("name", "?"), i, npc, "unverified", r["why"]))

    # ---- the story runs forward through the book: find steps whose pages go against it
    def first_page(st: dict) -> int | None:
        if id(st) in result and result[id(st)]["pages"]:
            return min(result[id(st)]["pages"])
        existing = stage_pages(st, pages) if str(st.get("book_dialogue") or "").strip() else []
        return min(existing) if existing else None

    rows = [(f"{k}", first_page(st), bool(str(st.get("book_dialogue") or "").strip()))
            for k, (_q, _i, st, _n) in enumerate(order)]
    rows = [(k, p, fx) for k, p, fx in rows if p is not None]
    suspects = find_suspects(rows)
    page_of = {k: p for k, p, _fx in rows}

    # ---- one targeted retry per suspect, searched only between its trusted neighbours
    still_bad: set[int] = set()
    retry_jobs = []
    for ks in sorted(suspects, key=int):
        k = int(ks)
        q, i, st, npc = order[k]
        before = [page_of[str(j)] for j in range(k - 1, -1, -1) if str(j) in page_of and str(j) not in suspects]
        after = [page_of[str(j)] for j in range(k + 1, len(order)) if str(j) in page_of and str(j) not in suspects]
        lo = (before[0] if before else 0) - ORDER_SLACK
        hi = (after[0] if after else 10 ** 6) + ORDER_SLACK
        if hi < lo:
            still_bad.add(id(st))
            continue
        bad_page = page_of[ks]
        hint = (f"A first attempt chose lines from around page {bad_page}, which cannot be right: this exchange sits "
                f"between pages {max(lo, 0)} and {hi if hi < 10 ** 6 else 'the end'} of the book.")
        prep = prepare(q, i, st, npc, window_override=(max(lo, 0), hi), hint=hint)
        if prep is None:
            still_bad.add(id(st))
            continue
        prepared[id(st)] = prep
        retry_jobs.append((q, i, st, npc, key_of(q, i, 1), prep))
    if retry_jobs:
        log(f"{len(retry_jobs)} step(s) came back out of story order -- asking again with a narrower search…")
        answers2 = ask([(k, prep[1]) for _q, _i, _st, _n, k, prep in retry_jobs])
        for q, i, st, npc, k, prep in retry_jobs:
            raw = answers2.get(k)
            r = interpret_full(cast_guide.parse_json_lenient(raw), prep[0], npc, protagonist, cast) if raw else None
            if r and r["lines"] and r["pages"]:
                report.dropped_lines += r["dropped"]
                result[id(st)] = r
                # in place now? it must sit inside the window it was asked to use
                p = min(r["pages"])
                before = [page_of[str(j)] for j in range(pos[id(st)] - 1, -1, -1) if str(j) in page_of and str(j) not in suspects]
                after = [page_of[str(j)] for j in range(pos[id(st)] + 1, len(order)) if str(j) in page_of and str(j) not in suspects]
                if (before and p < before[0] - ORDER_SLACK) or (after and p > after[0] + ORDER_SLACK):
                    still_bad.add(id(st))
            else:
                still_bad.add(id(st))
    # a suspect whose retry found nothing usable is dropped
    for ks in suspects:
        st = order[int(ks)][2]
        if id(st) not in {id(x[2]) for x in retry_jobs}:
            still_bad.add(id(st))

    for q, i, st, npc in todo:
        r = result.get(id(st))
        if id(st) in still_bad:
            where = f"{q.get('name', '?')} #{i + 1} ({npc})"
            report.needs_review.append(where + ": the lines found do not fit where this step sits in the story")
            report.outcomes.append(Outcome(q.get("name", "?"), i, npc, "needs review", "out of story order; left unwritten"))
            continue
        if r:
            st["book_dialogue"] = "\n".join(r["lines"])
            report.written += 1
            report.outcomes.append(Outcome(q.get("name", "?"), i, npc, "written", f"{len(r['lines'])} line(s), pages {sorted(set(r['pages']))[:4]}"))
    for o in report.outcomes:
        log(f"{o.quest} #{o.stage + 1} ({o.npc}): {o.status}" + (f" -- {o.detail}" if o.detail else ""))
    return report
