"""The model's side of the story workshop. `llm(prompt, temperature) -> parsed JSON` is passed in, so tests use
a fake and the command line uses the import model."""
from __future__ import annotations

import difflib
from typing import Any, Callable

import yaml

from prompt_loader import load_prompt

from . import draft as d

LLM = Callable[[str, float], Any]

#: Fewer words than this and the user gets pitches to choose from, not one draft.
THIN_WORDS = 25
#: A long story of the user's own is read in pieces of about this many characters.
CHUNK_CHARS = 6000
MAX_QUESTIONS = 3


def _prompt(name: str, **values: str) -> str:
    return load_prompt(f"campaign_builder/{name}.txt").format(**values)


def _dict(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def _list(value: Any) -> list:
    return value if isinstance(value, list) else []


def render_for_model(draft: d.Draft) -> str:
    rows = [{"id": i, "name": v["name"], "text": v["text"], "from_user": v["source"] == d.YOURS, "locked": v["locked"]}
            for i, v in draft.ordered()]
    return yaml.safe_dump(rows, sort_keys=False, allow_unicode=True, width=110) if rows else "(empty)"


def is_thin(text: str) -> bool:
    return len(text.split()) < THIN_WORDS


def chunks(text: str, size: int = CHUNK_CHARS) -> list[str]:
    out: list[str] = []
    current = ""
    for para in text.split("\n\n"):
        while len(para) > size:
            cut = para.rfind(" ", 0, size)
            cut = cut if cut > 0 else size
            out.extend([current] if current else [])
            out.append(para[:cut])
            current, para = "", para[cut:].lstrip()
        if current and len(current) + len(para) + 2 > size:
            out.append(current)
            current = ""
        current = f"{current}\n\n{para}" if current else para
    return [c for c in out + [current] if c.strip()]


def pitches(llm: LLM, idea: str) -> list[dict]:
    data = _dict(llm(_prompt("pitches", idea=idea), 0.9))
    return [p for p in _list(data.get("pitches")) if isinstance(p, dict) and p.get("summary")][:3]


def new_draft(llm: LLM, text: str, chosen: str = "") -> d.Draft:
    """A first draft from the user's words (and the pitch they chose, which stays a suggestion).

    A story of their own is first only recorded, so that what is marked theirs is what they wrote; the gaps are
    filled afterwards as suggestions. A short idea, or a pitch, is developed in one go.
    """
    draft = d.Draft(user_text=[text])
    if chosen or is_thin(text):
        data = _dict(llm(_prompt("draft", input=text, pitch=chosen or "(none)"), 0.7))
        d.apply_ops(draft, data.get("items"), request=text)
    else:
        _extract(llm, draft, text)
    fill(llm, draft)
    return draft


def _extract(llm: LLM, draft: d.Draft, text: str) -> None:
    """Read a long story of the user's, piece by piece. Everything recorded from it is theirs."""
    parts = chunks(text)
    for n, part in enumerate(parts, 1):
        data = _dict(llm(_prompt("extract", draft=render_for_model(draft), part=str(n), total=str(len(parts)),
                                 text=part), 0.2))
        for row in _list(data.get("items")):
            if not isinstance(row, dict):
                continue
            item_id = d.clean_id(row.get("id"), row.get("name"))
            body = str(row.get("text") or "").strip() or str(row.get("name") or "").strip()      # a name alone counts
            if not item_id or not body:
                continue
            old = draft.items.get(item_id)
            if old and item_id != "title" and d.normalize(body) not in d.normalize(old["text"]):
                body = f"{old['text']} {body}"
            draft.put(item_id, str(row.get("name") or "").strip(), body, d.YOURS)


def fill(llm: LLM, draft: d.Draft, passes: int = 2) -> None:
    """Have the model suggest whatever the checklist still needs."""
    for _ in range(passes):
        missing = draft.missing()
        if not missing:
            return
        story = "\n\n".join(draft.user_text)[:CHUNK_CHARS]
        request = (f"Fill in what is missing: {', '.join(missing)}\n"
                   "Give one act item for every act or session the length calls for, numbered from act:1.\n\n"
                   "THE PLAYER'S OWN WORDS. Use the people, names and places in them; never replace one with an "
                   f"invention of yours:\n{story}")
        _, _held = change(llm, draft, request, from_user=False)


def change(llm: LLM, draft: d.Draft, request: str, *, from_user: bool = True,
           answered: tuple[str, ...] = (), words: str | None = None) -> tuple[list[str], list[dict]]:
    """Carry out a request and whatever follows from it. Returns (changed ids, changes needing permission).

    `words` is the part of the request the user wrote, when the rest is ours (the questions they answered).
    """
    words = (request if words is None else words) if from_user else ""
    if words:
        draft.user_text.append(words)
    data = _dict(llm(_prompt("change", draft=render_for_model(draft), request=request,
                             removed=", ".join(i for i in draft.removed if i not in d.REQUIRED) or "(none)"), 0.5))
    return d.apply_ops(draft, data.get("ops"), request=words, answered=answered)


def reroll(llm: LLM, draft: d.Draft, item_id: str) -> list[str]:
    old = draft.items.pop(item_id)
    request = (f"Suggest a clearly different replacement for the item `{item_id}`. It used to be: "
               f"{old['name']} {old['text']}. Keep everything else.")
    changed, _held = change(llm, draft, request, from_user=False)
    if item_id not in draft.items and not any(c.partition(':')[0] == item_id.partition(':')[0] for c in changed):
        draft.items[item_id] = old      # nothing came back to replace it
    return changed


def _repeats(question: str, asked: list[str]) -> bool:
    q = d.normalize(question)
    return any(difflib.SequenceMatcher(None, q, d.normalize(a)).ratio() > 0.8 for a in asked)


def _current(item: dict) -> str:
    return f"{item['name']}: {item['text']}" if item["name"] and item["name"].lower() not in item["text"].lower() \
        else item["text"]


def _label(item_id: str) -> str:
    return item_id.replace("_", " ")


def next_questions(llm: LLM, draft: d.Draft) -> list[dict]:
    """Up to three: first the core items the user has not confirmed, then the model's own."""
    out = [{"field": i, "question": f"Is this right for the {_label(i)}? {_current(draft.items[i])}", "options": [],
            "confirm": True}
           for i in draft.unsettled_core()[:MAX_QUESTIONS]]
    if len(out) < MAX_QUESTIONS:
        data = _dict(llm(_prompt("questions", draft=render_for_model(draft),
                                 asked="\n".join(draft.asked) or "(none)"), 0.4))
        for q in _list(data.get("questions")):
            text = str(_dict(q).get("question") or "").strip()
            if not text or _repeats(text, draft.asked + [x["question"] for x in out]):
                continue
            out.append({"field": d.clean_id(q.get("field")) or "", "question": text,
                        "options": [str(o) for o in _list(q.get("options")) if str(o).strip()][:4]})
            if len(out) == MAX_QUESTIONS:
                break
    return out


def contradictions(llm: LLM, draft: d.Draft) -> list[dict]:
    data = _dict(llm(_prompt("check", draft=render_for_model(draft)), 0.1))
    out = []
    for c in _list(data.get("contradictions")):
        problem = str(_dict(c).get("problem") or "").strip()
        if problem:
            out.append({"problem": problem, "fix": str(c.get("fix") or "").strip()})
    return out[:MAX_QUESTIONS]
