"""Deaths by chapter: keep a character alive until the story reaches their death.

The importer's extraction marks a character `fate: deceased` when the book depicts their death, but not WHEN, and the
engine starts every `deceased` character dead. So a character who is alive and talking for half the book was dead
from the first turn. For each such character this reads the book again: it gathers numbered passages that mention
them, asks the (large import) model which passage shows the death, then checks the answer in code -- the passage must
exist, the quote must be word for word in it, the character must also appear on earlier pages (otherwise they were
already dead when the story opens and stay `deceased`), and the chapter is taken from that passage's page, never from
the model. A verified mid-story death becomes `fate: alive` plus a `chapter_reached:<next chapter>` reaction (the
character is alive during the chapter in which they die, dead from the next one), and a line in `dm_notes`.

Pure code plus an injected `llm_calls` (same shape as tools/cast_guide.py), so it is testable without a model.
Report only where unsure: anything that doesn't verify is left exactly as it was.
"""
from __future__ import annotations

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

_PROMPT = load_prompt("importer/chapter_death.txt")
_PAGE_RE = re.compile(r"^\[PAGE (\d+)\]\s*$")
_DEATH_WORDS = re.compile(
    r"\b(?:die[sd]?|dying|dead|death|kill(?:ed|s)?|slain|murder(?:ed)?|corpse|body|buried|funeral|last breath|drown(?:ed)?|"
    r"execut(?:ed|ion)|shot|stabb?ed|collaps(?:ed|es)|lifeless|perish(?:ed)?|passed away|fell)\b", re.IGNORECASE)
_LLM_OPTS = {"expect_json": True, "temperature": 0.0}
_STOP = {"the", "and", "mister", "lord", "lady", "king", "queen", "captain", "doctor", "master", "sir", "ser"}
MAX_PASSAGES = 6
WINDOW = 420


@dataclass
class Outcome:
    name: str
    status: str            # "mid-story", "already dead", "last chapter", "no evidence", "unverified", "model failed"
    detail: str = ""


@dataclass
class Report:
    outcomes: list[Outcome] = field(default_factory=list)
    reactions_added: int = 0
    review: list[str] = field(default_factory=list)       # stages that talk to someone after their death


def pages_of(source_text: str) -> dict[int, str]:
    pages: dict[int, list[str]] = {}
    cur = 0
    for raw in source_text.splitlines():
        m = _PAGE_RE.match(raw.strip())
        if m:
            cur = int(m.group(1))
            continue
        pages.setdefault(cur, []).append(raw)
    return {n: "\n".join(lines) for n, lines in pages.items()}


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", (s or "").lower().replace("’", "'"))).strip()


def name_patterns(name: str) -> list[re.Pattern]:
    """The full name, then each distinctive word of it (a surname or a first name of 4+ letters)."""
    words = [w for w in re.findall(r"[A-Za-z][A-Za-z'’-]+", name) if len(w) >= 4 and w.lower() not in _STOP]
    pats = [re.compile(r"\b" + re.escape(name) + r"\b", re.IGNORECASE)] if name.strip() else []
    pats += [re.compile(r"\b" + re.escape(w) + r"\b") for w in words]
    return pats


def mention_pages(pages: dict[int, str], name: str) -> list[int]:
    pats = name_patterns(name)
    return sorted(n for n, t in pages.items() if any(p.search(t) for p in pats))


def normalize_ranges(ranges: list[dict], source_text: str) -> list[dict]:
    """Give every chapter range an end_page (the page before the next chapter starts; the last runs to the final page)."""
    if not ranges:
        return []
    last = max((int(m) for m in re.findall(r"^\[PAGE (\d+)\]\s*$", source_text, re.M)), default=0)
    rs = sorted((dict(r) for r in ranges), key=lambda r: r["start_page"])
    for i, r in enumerate(rs):
        if r.get("end_page") is None:
            r["end_page"] = (rs[i + 1]["start_page"] - 1) if i + 1 < len(rs) else max(last, r["start_page"])
    return rs


def chapter_of_page(page: int | None, ranges: list[dict], renames: dict[str, str] | None = None) -> str | None:
    if page is None:
        return None
    for ch in ranges:
        if ch["start_page"] <= page <= ch["end_page"]:
            return (renames or {}).get(ch["title"], ch["title"])
    return None


def gather_passages(pages: dict[int, str], name: str, ranges: list[dict], renames: dict[str, str] | None,
                    limit: int = MAX_PASSAGES) -> list[dict]:
    """Numbered windows around a mention of `name` that sits near a death word, in book order (at most `limit`)."""
    pats = name_patterns(name)
    found: list[dict] = []
    for n in sorted(pages):
        text = pages[n]
        for pat in pats:
            hit = False
            for m in pat.finditer(text):
                lo, hi = max(0, m.start() - WINDOW), min(len(text), m.end() + WINDOW)
                if _DEATH_WORDS.search(text[lo:hi]):
                    found.append({"page": n, "text": " ".join(text[lo:hi].split()),
                                  "chapter": chapter_of_page(n, ranges, renames)})
                    hit = True
                    break
            if hit:
                break
    if len(found) > limit:                                   # keep the first and the latest, drop the middle
        found = found[:2] + found[-(limit - 2):]
    for i, p in enumerate(found, 1):
        p["n"] = i
    return found


def build_prompt(name: str, passages: list[dict]) -> str:
    body = "\n\n".join(f"[{p['n']}] {p['text']}" for p in passages)
    return _PROMPT.format(name=name, passages=body)


def verify(answer: Any, passages: list[dict]) -> tuple[dict | None, str]:
    """(the chosen passage, "") when the model's answer checks out, else (None, why)."""
    if not isinstance(answer, dict):
        return None, "no JSON answer"
    try:
        k = int(answer.get("death_passage") or 0)
    except (TypeError, ValueError):
        return None, "bad passage number"
    if k == 0:
        return None, "model found no death in the passages"
    chosen = next((p for p in passages if p["n"] == k), None)
    if chosen is None:
        return None, f"passage {k} does not exist"
    quote = _norm(str(answer.get("quote") or ""))
    if len(quote.split()) < 3 or quote not in _norm(chosen["text"]):
        return None, "quote is not word for word in that passage"
    return chosen, ""


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def apply_death(campaign: dict, npc: dict, chosen: dict, chapters: list[str]) -> Outcome:
    """Turn a verified mid-story death into fate: alive + a chapter_reached reaction. Returns the outcome."""
    death_ch = chosen["chapter"]
    if death_ch not in chapters:
        return Outcome(npc["name"], "unverified", f"chapter {death_ch!r} is not one of the campaign's chapters")
    idx = chapters.index(death_ch)
    note = f"Dies in {death_ch} (p. {chosen['page']}); alive until the story reaches the next chapter."
    npc["fate"] = "alive"
    npc["dm_notes"] = (str(npc.get("dm_notes") or "").rstrip() + (" " if npc.get("dm_notes") else "") + note).strip()
    if idx + 1 >= len(chapters):
        return Outcome(npc["name"], "last chapter", f"dies in the final chapter {death_ch} (p. {chosen['page']}); kept alive")
    nxt = chapters[idx + 1]
    reactions = campaign.setdefault("reactions", [])
    rid = f"{_slug(npc['name'])}_dies_after_{_slug(death_ch)}"
    if not any(isinstance(r, dict) and r.get("id") == rid for r in reactions):
        reactions.append({
            "id": rid, "when": f"chapter_reached:{nxt}", "once": True,
            "then": [{"type": "npc_death", "npc": npc["name"]},
                     {"type": "world_event", "effect": f"{npc['name']} is dead."}],
        })
    return Outcome(npc["name"], "mid-story", f"dies in {death_ch} (p. {chosen['page']}); dead from {nxt}")


def candidates(campaign: dict) -> list[dict]:
    protagonist = (campaign.get("protagonist_name") or "").strip()
    fighters = {str(e.get("npc_participant") or "").strip()
                for l in campaign.get("locations") or [] for e in ((l.get("state") or {}).get("encounters") or l.get("encounters") or [])
                if isinstance(e, dict)}
    return [n for n in campaign.get("npcs") or []
            if str(n.get("fate") or "").lower() == "deceased" and n.get("name") and n.get("name") != protagonist
            and not n.get("is_protagonist_alias") and n["name"] not in fighters]


def run_chapter_deaths(campaign: dict, source_text: str, chapter_ranges: list[dict],
                       llm_calls: Callable[[list[tuple[str, dict]]], Iterable[tuple[int, str | None, Exception | None]]],
                       chapter_renames: dict[str, str] | None = None,
                       log: Callable[[str], None] = lambda s: None) -> Report:
    report = Report()
    chapters = [str(c) for c in campaign.get("chapters") or []]
    if not chapters or not chapter_ranges or not source_text.strip():
        log("Needs the book text and detected chapters -- skipped.")
        return report
    pages = pages_of(source_text)
    todo: list[tuple[dict, list[int], list[dict]]] = []
    for npc in candidates(campaign):
        seen = mention_pages(pages, npc["name"])
        passages = gather_passages(pages, npc["name"], chapter_ranges, chapter_renames)
        if not passages:
            report.outcomes.append(Outcome(npc["name"], "no evidence", "no passage near a death word"))
            continue
        todo.append((npc, seen, passages))
    calls = [(build_prompt(n["name"], p), dict(_LLM_OPTS)) for n, _s, p in todo]
    for i, raw, exc in llm_calls(calls):
        npc, seen, passages = todo[i]
        if exc is not None or raw is None:
            report.outcomes.append(Outcome(npc["name"], "model failed", str(exc)))
            continue
        chosen, why = verify(cast_guide.parse_json_lenient(raw), passages)
        if chosen is None:
            report.outcomes.append(Outcome(npc["name"], "unverified", why))
            continue
        earlier = [p for p in seen if p < chosen["page"]]
        if len(earlier) < 2:
            report.outcomes.append(Outcome(npc["name"], "already dead", f"first appears p. {seen[0] if seen else '?'}; the death is p. {chosen['page']}"))
            continue
        out = apply_death(campaign, npc, chosen, chapters)
        report.outcomes.append(out)
        if out.status == "mid-story":
            report.reactions_added += 1
            # a stage that has the player talk to them in a LATER chapter can no longer be completed
            dch = chapters.index(chosen["chapter"])
            for q in campaign.get("quests") or []:
                for st in q.get("stages") or []:
                    who = (st.get("advance_when") or {}).get("talked_to")
                    who = who if isinstance(who, list) else [who]
                    if npc["name"] in who and str(st.get("chapter")) in chapters and chapters.index(str(st["chapter"])) > dch:
                        report.review.append(f"{q.get('name')}: a stage in {st.get('chapter')} talks to {npc['name']}, who dies in {chosen['chapter']}")
    for o in report.outcomes:
        log(f"{o.name}: {o.status}" + (f" -- {o.detail}" if o.detail else ""))
    return report
