#!/usr/bin/env python3
"""Measure how steady the narrator model is, and which settings make it steadier.

WHY
---
The narrator is a small local model. Run the same prompt twice and you can get two different scenes: a repeated
paragraph, a rule broken (air on the Moon, a voice-only character walking about), the wrong format. This tool replays
REAL narrator prompts several times under different sampling settings and scores each setting, so a change to
temperature / seed / top_k / top_p / repeat penalty is chosen from numbers instead of guessed.

HOW
---
1. Capture real prompts. Set `ollama.log_full_prompts: true` in config.yaml (do not commit it), restart the game and
   play a few minutes. Every narrator call is then written, whole, to logs/llm_full.jsonl.
2. Run:   venv/bin/python tools/narrator_consistency.py --turns 12 --reps 5
   (--presets baseline,t0.2,... picks settings; --list-presets shows them; --forbid REGEX flags a banned phrase.)
3. Read the table. Per setting, per turn, over N replays of the same prompt:
   * same%      how alike the replays are (word-triple overlap, 100 = identical). High = predictable.
   * repeat%    how much a reply copies text already in the prompt's earlier narration. High = repeating itself.
   * badfmt     replies that break the script format (`> narration`, `Name: words`, `YOU: words`) or are empty.
   * forbid     replies matching --forbid.
   * words      average reply length.
   The best setting is high same%, low repeat%, zero badfmt/forbid. It writes playtests/_consistency/<label>.json.

It only reads the log and calls the local model. It never touches a game. It uses the GPU the narrator uses, so
run it when nobody is playing.
"""
from __future__ import annotations

import argparse
import itertools
import json
import random
import re
import statistics
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

FULL_LOG = ROOT / "logs" / "llm_full.jsonl"
OUT_DIR = ROOT / "playtests" / "_consistency"

#: Named sampling presets (Ollama options layered over the configured temperature / num_ctx).
PRESETS: dict[str, dict] = {
    "baseline": {},                                                   # exactly what the game sends today
    "t0.3": {"temperature": 0.3},
    "t0.2": {"temperature": 0.2},
    "t0.0": {"temperature": 0.0},
    "t0.03": {"temperature": 0.03},
    "t0.05": {"temperature": 0.05},
    "t0.1": {"temperature": 0.1},
    "t0.35": {"temperature": 0.35},
    "t0.5": {"temperature": 0.5},
    "t0.3-seed": {"temperature": 0.3, "seed": 7},
    "t0.3-topk": {"temperature": 0.3, "top_k": 20, "top_p": 0.85},
    "t0.3-rp": {"temperature": 0.3, "repeat_penalty": 1.12, "repeat_last_n": 256},
    "t0.2-rp-topk": {"temperature": 0.2, "top_k": 20, "top_p": 0.85, "repeat_penalty": 1.1, "repeat_last_n": 256},
    "t0.5-rp": {"temperature": 0.5, "repeat_penalty": 1.12, "repeat_last_n": 256},
}

_WORD = re.compile(r"[a-z0-9']+")
_LINE_OK = re.compile(r"^(>|YOU\s*:|[A-Z][\w .'’-]{0,40}:|\()", re.I)


def words(text: str) -> list[str]:
    return _WORD.findall((text or "").lower())


def grams(text: str, n: int = 3) -> set[tuple[str, ...]]:
    w = words(text)
    return {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / max(1, len(a | b))


def same_pct(replies: list[str]) -> float:
    """Mean pairwise word-triple overlap between replays, 0-100."""
    sets = [grams(r) for r in replies]
    pairs = list(itertools.combinations(sets, 2))
    return 100 * statistics.mean(jaccard(a, b) for a, b in pairs) if pairs else 100.0


def repeat_pct(reply: str, earlier: str) -> float:
    """Share of the reply's word-quadruples that already appear in the earlier narration, 0-100."""
    mine = grams(reply, 4)
    return 100 * len(mine & grams(earlier, 4)) / len(mine) if mine else 0.0


def bad_format(reply: str, script_format: bool) -> bool:
    text = (reply or "").strip()
    if not text:
        return True
    if not script_format:
        return False
    lines = [ln for ln in text.splitlines() if ln.strip() and not ln.strip().startswith(("[LOCATION:", "[["))]
    if not lines:
        return True
    return any(not _LINE_OK.match(ln.strip()) for ln in lines)


def load_turns(path: Path, want: int, model: str | None) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except ValueError:
            continue
        msgs = r.get("messages") or []
        # narrator turns: a long system prompt and a user turn; skip short internal helper calls
        if sum(len(m.get("content", "")) for m in msgs) < 3000:
            continue
        if model and r.get("model") != model:
            continue
        if "DECISION:" in (r.get("response") or "") or (msgs[0].get("content", "")).startswith("You play the people"):
            continue        # the scene-prose chooser and the NPC-dialogue writer are other jobs, not the narrator
        rows.append(r)
    if len(rows) <= want:
        return rows
    step = len(rows) / want
    return [rows[int(i * step)] for i in range(want)]


def earlier_narration(messages: list[dict]) -> str:
    """The assistant turns already in the prompt: what a repeat would copy."""
    return "\n".join(m["content"] for m in messages if m.get("role") == "assistant")


def ask(client: httpx.Client, base: str, model: str, messages: list[dict], options: dict, think) -> str:
    payload = {"model": model, "messages": messages, "stream": False, "options": options}
    if think is not None:
        payload["think"] = think
    r = client.post(f"{base}/api/chat", json=payload)
    r.raise_for_status()
    return r.json()["message"]["content"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", default=str(FULL_LOG))
    ap.add_argument("--turns", type=int, default=12, help="how many logged narrator prompts to replay")
    ap.add_argument("--reps", type=int, default=5, help="replays of each prompt per setting")
    ap.add_argument("--presets", default="baseline,t0.3,t0.2,t0.3-rp,t0.2-rp-topk")
    ap.add_argument("--list-presets", action="store_true")
    ap.add_argument("--model", default=None, help="only prompts logged for this model (default: all)")
    ap.add_argument("--forbid", default="", help="regex a reply must NOT contain (e.g. 'thin air|stands nearby')")
    ap.add_argument("--no-script-format", action="store_true", help="do not check the `> / Name: / YOU:` format")
    ap.add_argument("--label", default=time.strftime("%Y%m%d-%H%M%S"))
    args = ap.parse_args()

    if args.list_presets:
        for k, v in PRESETS.items():
            print(f"{k:14} {v or '(what the game sends today)'}")
        return
    log = Path(args.log)
    if not log.exists():
        sys.exit(f"{log} not found. Set ollama.log_full_prompts: true in config.yaml, restart the game, play a few "
                 "turns, then run this again.")
    turns = load_turns(log, args.turns, args.model)
    if not turns:
        sys.exit("No narrator prompts in the log yet. Play a few turns with ollama.log_full_prompts on.")

    from app.config import get_config
    cfg = get_config().ollama
    base = cfg.base_url.rstrip("/")
    forbid = re.compile(args.forbid, re.I) if args.forbid else None
    script_format = not args.no_script_format
    names = [n.strip() for n in args.presets.split(",") if n.strip()]
    for n in names:
        if n not in PRESETS:
            sys.exit(f"unknown preset {n!r}; --list-presets shows them")

    print(f"{len(turns)} prompts x {args.reps} replays x {len(names)} settings = "
          f"{len(turns) * args.reps * len(names)} model calls\n")
    results: dict[str, list[dict]] = {n: [] for n in names}
    with httpx.Client(timeout=cfg.timeout * 3) as client:
        for ti, turn in enumerate(turns):
            msgs = turn["messages"]
            earlier = earlier_narration(msgs)
            base_opts = dict(turn.get("options") or {})
            base_opts.setdefault("num_ctx", cfg.num_ctx)
            for name in names:
                opts = {**base_opts, **PRESETS[name]}
                replies = []
                for rep in range(args.reps):
                    o = dict(opts)
                    if name.endswith("-seed") or "seed" in o:
                        o["seed"] = o.get("seed", 7)        # a fixed seed gives the same reply every replay
                    try:
                        replies.append(ask(client, base, turn["model"], msgs, o, cfg.think))
                    except Exception as exc:                # noqa: BLE001 - report and keep going
                        print(f"  call failed ({name}, turn {ti}): {exc}")
                if not replies:
                    continue
                results[name].append({
                    "turn": ti,
                    "same": same_pct(replies),
                    "repeat": statistics.mean(repeat_pct(r, earlier) for r in replies),
                    "badfmt": sum(bad_format(r, script_format) for r in replies),
                    "forbid": sum(bool(forbid and forbid.search(r)) for r in replies),
                    "words": statistics.mean(len(words(r)) for r in replies),
                    "replies": len(replies),
                    "sample": replies[0][:400],
                })
            print(f"  prompt {ti + 1}/{len(turns)} done")

    print(f"\n{'setting':16}{'same%':>8}{'repeat%':>9}{'badfmt':>8}{'forbid':>8}{'words':>7}")
    summary = {}
    for name in names:
        rs = results[name]
        if not rs:
            continue
        n_rep = sum(r["replies"] for r in rs)
        row = {
            "same": statistics.mean(r["same"] for r in rs),
            "repeat": statistics.mean(r["repeat"] for r in rs),
            "badfmt": 100 * sum(r["badfmt"] for r in rs) / n_rep,
            "forbid": 100 * sum(r["forbid"] for r in rs) / n_rep,
            "words": statistics.mean(r["words"] for r in rs),
        }
        summary[name] = row
        print(f"{name:16}{row['same']:8.0f}{row['repeat']:9.0f}{row['badfmt']:7.0f}%{row['forbid']:7.0f}%{row['words']:7.0f}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{args.label}.json"
    out.write_text(json.dumps({"summary": summary, "detail": results, "args": vars(args)}, indent=1), encoding="utf-8")
    print(f"\nwritten: {out}")


if __name__ == "__main__":
    main()
