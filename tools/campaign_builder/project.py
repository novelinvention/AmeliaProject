"""One campaign being designed: its draft, saved version by version under campaigns/<name>/_build/.
Shared by the command line (cli.py) and the web page (app/api/campaign_builder.py)."""
from __future__ import annotations

from pathlib import Path

import yaml

from . import draft as d
from . import workshop as w


class Project:
    def __init__(self, llm: w.LLM | None, root: Path, name: str = ""):
        self.llm, self.root, self.name = llm, root, name
        self.draft = d.Draft()
        self.versions = 0

    @property
    def build_dir(self) -> Path:
        return self.root / self.name / "_build"

    @property
    def approved(self) -> bool:
        """The brief on disk is this very draft."""
        path = self.build_dir / "brief.yaml"
        if not self.name or not path.exists():
            return False
        brief = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        return brief.get("items") == self.draft.items

    def _free_name(self, title: str) -> str:
        base = d.slug(title) or "new_campaign"
        name, n = base, 2
        while (self.root / name).exists():
            name, n = f"{base}_{n}", n + 1
        return name

    def save(self) -> None:
        """Every version is kept, so undo and resume work."""
        if not self.name:
            self.name = self._free_name(self.draft.items.get("title", {}).get("text", ""))
        folder = self.build_dir / "drafts"
        folder.mkdir(parents=True, exist_ok=True)
        last = folder / f"{self.versions:03d}.yaml"
        if last.exists() and yaml.safe_load(last.read_text(encoding="utf-8")) == self.draft.to_dict():
            return
        self.versions += 1
        self._write(folder / f"{self.versions:03d}.yaml", self.draft.to_dict())

    @staticmethod
    def _write(path: Path, data: object) -> None:
        path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True, width=110), encoding="utf-8")

    def load(self) -> bool:
        found = sorted((self.build_dir / "drafts").glob("*.yaml"))
        if not found:
            return False
        self.versions = int(found[-1].stem)
        self.draft = d.Draft.from_dict(yaml.safe_load(found[-1].read_text(encoding="utf-8")))
        return True

    def step_back(self) -> bool:
        if self.versions < 2:
            return False
        (self.build_dir / "drafts" / f"{self.versions:03d}.yaml").unlink()
        return self.load()

    def answer(self, answered_questions: list[tuple[dict, str]]) -> tuple[list[str], list[dict]]:
        """Record replies to questions. An empty reply means "you decide"."""
        answers: list[str] = []
        answered: list[str] = []
        words: list[str] = []
        for q, reply in answered_questions:
            reply = reply.strip()
            self.draft.asked.append(q["question"])
            item = self.draft.items.get(q.get("field", ""))
            if item:
                item["settled"] = True      # answered, so it is not asked about again
            if reply.lower() in ("", "d", "you decide", "y", "yes"):
                if not q.get("confirm"):
                    said = "yes" if reply.lower() in ("y", "yes") else "you decide, and record it in the draft"
                    answers.append(f"{q['question']} -- {said}.")
                continue
            options = q.get("options") or []
            if reply.isdigit() and 1 <= int(reply) <= len(options):
                reply = options[int(reply) - 1]
            answers.append(f"{q['question']} -- {reply}")
            words.append(reply)
            if q.get("field"):
                answered.append(q["field"])
        if not answers:
            return [], []
        return w.change(self.llm, self.draft, "The player answered:\n" + "\n".join(answers),
                        answered=tuple(answered), words="\n".join(words))

    def edit_rows(self, rows: list) -> list[str] | str:
        """A direct edit of the whole draft: whatever differs is the user's. Returns the changed ids, or why not."""
        if not isinstance(rows, list) or not rows:
            return "the file is empty or not a list"
        seen: dict[str, tuple[str, str]] = {}
        for row in rows:
            item_id = d.clean_id(row.get("id"), row.get("name")) if isinstance(row, dict) else None
            if not item_id:
                return f"this entry has no usable id: {row}"
            seen[item_id] = (str(row.get("name") or ""), str(row.get("text") or "").strip())
        changed = []
        for item_id in list(self.draft.items):
            if item_id not in seen or not seen[item_id][1]:
                self.draft.remove(item_id)
                changed.append(item_id)
        for item_id, (name, text) in seen.items():
            old = self.draft.items.get(item_id)
            if text and (not old or (old["name"], old["text"]) != (name, text)):
                self.set_item(item_id, name, text)
                changed.append(item_id)
        return changed

    def set_item(self, item_id: str, name: str, text: str) -> None:
        """The user's own wording for one item."""
        self.draft.put(item_id, name, text, d.YOURS)
        self.draft.user_text.append(f"{name} {text}".strip())

    def approve(self) -> Path:
        brief = {"approved": True, **self.draft.to_dict()}
        brief.pop("asked", None)
        self._write(self.build_dir / "brief.yaml", brief)
        return self.build_dir / "brief.yaml"
