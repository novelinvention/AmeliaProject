#!/usr/bin/env python3
"""Measure how well the importer's `book_dialogue` matches a hand-authored one, and replay a saved model run.

    python tools/book_dialogue_eval.py compare REFERENCE.yaml CANDIDATE.yaml --source BOOK.txt
        per talk step: do the two sets of lines come from the same pages, how many reference lines are recovered

    python tools/book_dialogue_eval.py replay CAMPAIGN_DIR --source BOOK.txt --answers ANSWERS.json
        strip the campaign's book_dialogue in memory, rebuild it from the model's SAVED answers (no model call), and
        compare with the original -- for tuning the filters and the story-order retry rules without a 36-minute run

Report only; nothing is written to the campaign.
"""
from __future__ import annotations

import argparse
import copy
import re
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import book_dialogue as bd  # noqa: E402
import chapter_deaths as cd  # noqa: E402


def _lines(block: str) -> list[str]:
    return [l.split(": ", 1)[1] for l in str(block or "").splitlines() if not l.startswith("Note:") and ": " in l]


def _load_book(path: Path) -> str:
    text = path.read_text(encoding="utf-8")
    return re.sub(r"=+ \[PAGE (\d+)\] =+", r"[PAGE \1]", text)


def compare(reference: dict, candidate: dict, book_text: str) -> dict:
    pages = cd.pages_of(book_text)

    def pg(line: str) -> set[int]:
        return {n for n, t in pages.items() if bd.line_is_in(line, t)}

    def shingles(t: str) -> set:
        return set(bd._shingles(bd._norm_words(t)))

    rows = []
    for qr, qc in zip(reference.get("quests") or [], candidate.get("quests") or []):
        for sr, sc in zip(qr.get("stages") or [], qc.get("stages") or []):
            if not str(sr.get("book_dialogue") or "").strip():
                continue
            ref, cand = _lines(sr["book_dialogue"]), _lines(sc.get("book_dialogue"))
            rp = set().union(*[pg(x) for x in ref]) if ref else set()
            cp = set().union(*[pg(x) for x in cand]) if cand else set()
            cset = set().union(*[shingles(x) for x in cand]) if cand else set()
            hit = sum(1 for x in ref if shingles(x) and len(shingles(x) & cset) / len(shingles(x)) >= 0.8)
            rows.append({"quest": qr.get("name"), "ref_lines": len(ref), "cand_lines": len(cand), "recovered": hit,
                         "same_pages": bool(rp & cp), "written": bool(cand)})
    n = len(rows)
    return {"steps": n, "written": sum(r["written"] for r in rows), "same_pages": sum(r["same_pages"] for r in rows),
            "ref_lines": sum(r["ref_lines"] for r in rows), "recovered": sum(r["recovered"] for r in rows), "rows": rows}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compare")
    c.add_argument("reference")
    c.add_argument("candidate")
    c.add_argument("--source", required=True)
    r = sub.add_parser("replay")
    r.add_argument("campaign_dir")
    r.add_argument("--source", required=True)
    r.add_argument("--answers", required=True)
    args = ap.parse_args(argv)
    book = _load_book(Path(args.source))
    if args.cmd == "compare":
        res = compare(yaml.safe_load(open(args.reference, encoding="utf-8")), yaml.safe_load(open(args.candidate, encoding="utf-8")), book)
    else:
        ref = yaml.safe_load(open(Path(args.campaign_dir) / "campaign.yaml", encoding="utf-8"))
        cand = copy.deepcopy(ref)
        for q in cand.get("quests") or []:
            for st in q.get("stages") or []:
                st.pop("book_dialogue", None)
        rep = bd.run_book_dialogue(cand, book, [], lambda calls: iter(()), saved_answers=bd.load_answers(Path(args.answers)))
        print(f"written {rep.written}; needs review {len(rep.needs_review)}")
        for line in rep.needs_review:
            print("  -", line)
        res = compare(ref, cand, book)
    print(f"steps {res['steps']}: written {res['written']}, same pages as reference {res['same_pages']}, "
          f"reference lines recovered {res['recovered']}/{res['ref_lines']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
