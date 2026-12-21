"""The Campaign Doctor run unattended: check, let the model fix, keep what
provably helps, repeat.

Used at the end of an import (tools/import_adventure.py) and by
tools/auto_doctor.py. Nobody confirms the edits here, so it is stricter than
the web Doctor (app/api/template_review.py):

  * the model may delete nothing (no entity, list item, exit or non-empty value);
  * a new entity, a name or a piece of prose needs "evidence": a sentence that
    is verbatim in the saved book text. No book text, no such edit;
  * a change is kept only if the findings go down (or the story walkthrough
    gets further) with no new reference problem and no earlier stop;
  * it stops when there are no findings, when every remaining finding has had
    its tries, or after `max_rounds`.

"Clean" means the automatic checks find nothing -- not that the campaign is
faithful to the book. The file as it was is kept as campaign.yaml.pre_doctor.
"""
from __future__ import annotations

import copy
import json
import logging
import re
import shutil
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable

from app.api import template_review as tr
from app.campaign_loader import story_flow, story_repair, template_edit as te
from app.llm.json_extract import extract_json

logger = logging.getLogger(__name__)

MAX_ROUNDS = 8          # batches of findings sent to the model
BATCH = 5               # findings per batch
TRIES_PER_FINDING = 2   # batches a finding may be in before it is left for a person
MAX_STEPS = 10          # model replies per batch

BACKUP_SUFFIX = ".yaml.pre_doctor"

_TEXT_FIELDS = {
    "name", "description", "personality", "background", "voice", "setting", "tone", "author",
    "protagonist_name", "story_hook", "physical_description", "relationships", "history",
    "notable_quotes", "knowledge", "dialogue",
}

_UNATTENDED_RULES = """

UNATTENDED RUN. No person will read or confirm your changes, so these rules override the ones above:
- Do not ask questions. Fix only the findings listed in the user message.
- You may NOT delete anything: no delete_entity, no remove_item, no removing an exit, no emptying or
  shortening a value.
- create_entity, rename_location and any change to a name or to prose need an extra argument
  "evidence": one sentence copied exactly from the book (check it with source_quote first). Without
  it the change is refused. Fixes to exits, placement and chapter tags need no evidence.
- If a finding is a false alarm or cannot be fixed under these rules, leave it and say so.
"""


# ---------------------------------------------------------------------------
# Guards on unattended writes
# ---------------------------------------------------------------------------
def _empty(v: Any) -> bool:
    return v is None or v == "" or v == [] or v == {}


def _loses(old: Any, new: Any) -> bool:
    """True when replacing `old` with `new` throws content away."""
    if _empty(old):
        return False
    if _empty(new):
        return True
    if isinstance(old, list):
        return not isinstance(new, list) or len(new) < len(old)
    if isinstance(old, dict):
        return not isinstance(new, dict) or bool(set(old) - set(new))
    return False


def _current_value(doc: dict, args: dict) -> Any:
    kind = args.get("kind", "")
    node: Any = doc if kind == "campaign" else te.resolve(doc, kind, args.get("ref", ""))
    for part in str(args.get("path", "")).split("."):
        if isinstance(node, dict):
            node = node.get(part)
        elif isinstance(node, list) and part.isdigit() and int(part) < len(node):
            node = node[int(part)]
        else:
            return None
    return node


def guard(doc: dict, tool: str, args: dict, retriever: Any) -> None:
    """Raise EditError when an unattended run may not make this write."""
    if tool in ("delete_entity", "remove_item"):
        raise te.EditError("deleting is not allowed in an unattended run")
    if tool == "set_connection" and not args.get("target"):
        raise te.EditError("removing an exit is not allowed in an unattended run")

    needs_evidence = tool in ("create_entity", "rename_location")
    if tool in ("set_field", "append_item"):
        if tool == "set_field" and _loses(_current_value(doc, args), args.get("value")):
            raise te.EditError("that would remove content; deleting is not allowed in an unattended run")
        parts = str(args.get("path", "")).split(".")
        needs_evidence = bool(_TEXT_FIELDS.intersection(parts))
    if not needs_evidence:
        return
    if retriever is None:
        raise te.EditError("no book text is saved, so names and prose cannot be changed unattended")
    evidence = str(args.get("evidence") or "")
    found = tr.run_source_tool(retriever, "source_quote", {"text": evidence}) if evidence else {}
    if not found.get("found_verbatim"):
        raise te.EditError('this change needs "evidence": a sentence copied exactly from the book')
    if "notable_quotes" in str(args.get("path", "")):
        quoted = tr.run_source_tool(retriever, "source_quote", {"text": str(args.get("value") or "")})
        if not quoted.get("found_verbatim"):
            raise te.EditError("a quote must be verbatim in the book")


# ---------------------------------------------------------------------------
# Is the result better?
# ---------------------------------------------------------------------------
def _kind(finding: str) -> str:
    """A finding without its particulars, so a reworded summary ('3 NPCs ...'
    becoming '2 NPCs ...') does not count as a new one."""
    head = finding.split(":", 2)
    text = ":".join(head[:2]) if finding.startswith(("SHOW-STOPPER", "story flow")) else head[0]
    return re.sub(r"\d+|'[^']*'", "#", text)


def _measure(doc: dict) -> dict:
    flow = story_flow.analyze(doc)
    return {"findings": tr.all_problems(doc), "integrity": te.integrity_problems(doc),
            "flow": flow, "beats": flow["walkthrough"]["completed"]}


def improved(before: dict, after: dict) -> bool:
    """True only when the change helps and breaks nothing."""
    if set(after["integrity"]) - set(before["integrity"]):
        return False
    if story_flow.regressions(before["flow"], after["flow"]):
        return False
    further = after["beats"] > before["beats"]
    new = Counter(map(_kind, after["findings"])) - Counter(map(_kind, before["findings"]))
    if further:  # getting further shows the next story problem; that is not damage
        return all(k.startswith(("SHOW-STOPPER", "story flow")) for k in new)
    if new:
        return False
    size = lambda f: (len(f), sum(map(len, f)))
    return size(after["findings"]) < size(before["findings"])


# ---------------------------------------------------------------------------
# One batch: let the model look and propose
# ---------------------------------------------------------------------------
async def _propose(llm: Any, doc: dict, findings: list[str], retriever: Any) -> list[tr.ReviewAction]:
    working = copy.deepcopy(doc)
    staged: list[tr.ReviewAction] = []
    messages = [
        {"role": "system",
         "content": tr._system_prompt(doc, tr.all_problems(doc), retriever is not None) + _UNATTENDED_RULES},
        {"role": "user",
         "content": "Fix these findings:\n" + "\n".join(f"- {f}" for f in findings)},
    ]
    for _ in range(MAX_STEPS):
        raw = await tr._ask(llm, messages)
        parsed = extract_json(raw, fallback=None, label="auto_doctor")
        calls = parsed.get("calls") if isinstance(parsed, dict) else None
        if not isinstance(calls, list) or not calls:
            break
        results: list[str] = []
        for call in calls[:tr.MAX_CALLS_PER_STEP]:
            tool = str(call.get("tool", "")) if isinstance(call, dict) else ""
            args = (call.get("args") if isinstance(call, dict) else None) or {}
            try:
                if tool in te.READ_TOOLS:
                    results.append(f"{tool} -> {tr._fmt_result(te.run_read(working, tool, args))}")
                elif tool in tr.SOURCE_TOOLS:
                    results.append(f"{tool} -> {tr._fmt_result(tr.run_source_tool(retriever, tool, args))}")
                elif tool in te.WRITE_TOOLS:
                    if len(staged) >= tr.MAX_PENDING:
                        raise te.EditError("too many changes in one batch")
                    guard(working, tool, args, retriever)
                    action = tr.ReviewAction(tool=tool,
                                             args={k: v for k, v in args.items() if k != "evidence"})
                    working = tr._stage(working, action)
                    staged.append(action)
                    results.append(f"{tool} -> STAGED: {action.summary}")
                else:
                    raise te.EditError(f"unknown tool '{tool}'")
            except te.EditError as exc:
                results.append(f"{tool} -> ERROR: {exc}")
            except Exception as exc:  # malformed args: tell the model
                results.append(f"{tool} -> ERROR: bad arguments ({exc.__class__.__name__}: {exc})")
        messages.append({"role": "assistant", "content": raw})
        messages.append({"role": "user", "content": "TOOL RESULTS:\n" + "\n".join(results)
                         + "\nContinue, or finish with \"calls\": [] and a summary in \"say\"."})
    return staged


def _apply(doc: dict, actions: list[tr.ReviewAction]) -> tuple[dict, list[str]]:
    """Keep the whole batch if it helps; otherwise keep each change that does on its own."""
    before = _measure(doc)
    whole = copy.deepcopy(doc)
    try:
        summaries = [te.run_write(whole, a.tool, a.args) for a in actions]
        if improved(before, _measure(whole)):
            return whole, summaries
    except te.EditError:
        pass
    kept: list[str] = []
    for a in actions:
        trial = copy.deepcopy(doc)
        try:
            summary = te.run_write(trial, a.tool, a.args)
        except te.EditError:
            continue
        after = _measure(trial)
        if improved(before, after):
            doc, before = trial, after
            kept.append(summary)
    return doc, kept


# ---------------------------------------------------------------------------
# The loop
# ---------------------------------------------------------------------------
async def run(path: Path, llm: Any, *, max_rounds: int = MAX_ROUNDS, dry_run: bool = False,
              log: Callable[[str], None] = print) -> dict:
    """Fix campaigns/<name>/campaign.yaml in place. Returns
    {"status": clean|stuck|capped|model_error, "before": n, "after": n, "rounds": n,
     "applied": [...], "remaining": [...]}."""
    path = Path(path)
    doc = te.load_doc(path)
    retriever = tr._source_retriever(path.parent)
    before = len(tr.all_problems(doc))
    applied: list[str] = []
    tries: Counter = Counter()
    rounds = 0
    status = "clean"

    def save(new: dict, summaries: list[str]) -> None:
        applied.extend(summaries)
        if dry_run:
            return
        backup = path.with_suffix(BACKUP_SUFFIX)
        if len(applied) == len(summaries):  # first save of this run
            shutil.copy2(path, backup)
        te.save_doc(path, new)
        with open(path.parent / "review_log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": time.time(), "auto_doctor": summaries}, ensure_ascii=False) + "\n")

    # The rule-based repair first: no model needed.
    trial = copy.deepcopy(doc)
    fixes = story_repair.repair(trial)
    if fixes and improved(_measure(doc), _measure(trial)):
        doc = trial
        save(doc, fixes)
        for line in fixes:
            log(f"  fixed (rule-based repair): {line}")

    while True:
        findings = tr.all_problems(doc)
        if not findings:
            status = "clean"
            break
        # least-tried first, show-stoppers ahead of the rest
        open_ = sorted((f for f in findings if tries[f] < TRIES_PER_FINDING),
                       key=lambda f: (tries[f], not f.startswith("SHOW-STOPPER")))
        if not open_:
            status = "stuck"
            break
        if rounds >= max_rounds:
            status = "capped"
            break
        rounds += 1
        batch = open_[:BATCH]
        tries.update(batch)
        log(f"Round {rounds}: {len(findings)} finding(s), working on {len(batch)}")
        try:
            actions = await _propose(llm, doc, batch, retriever)
        except Exception as exc:
            logger.warning("auto doctor model call failed", exc_info=True)
            log(f"The model could not be reached ({exc.__class__.__name__}: {exc})")
            status = "model_error"
            break
        doc, kept = _apply(doc, actions)
        if kept:
            save(doc, kept)
        for line in kept:
            log(f"  fixed: {line}")
        log(f"  kept {len(kept)} of {len(actions)} proposed change(s)")

    remaining = tr.all_problems(doc)
    return {"status": status, "before": before, "after": len(remaining), "rounds": rounds,
            "applied": applied, "remaining": remaining}


def run_sync(path: Path, *, model: str = "", base_url: str = "", **kw: Any) -> dict:
    """For the import tool and CLI. Empty model/base_url mean the server's import settings."""
    import asyncio

    llm = tr._make_llm(model)
    if base_url:
        llm = tr.OllamaClient(tr.OllamaConfig(
            base_url=base_url, model=llm.model, timeout=600, temperature=0.1, num_ctx=32768))
    return asyncio.run(run(path, llm, **kw))
