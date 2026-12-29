"""Turn a book (PDF or plain text) into the page-marked text an import works from.

    python tools/book_to_text.py to_import/book.pdf my_campaign
    python tools/book_to_text.py to_import/book.pdf my_campaign --start-page 9 --end-page 240

Writes campaigns/my_campaign/_claude_import/fulltext.txt, with "[PAGE N]" before every page so quotes can be cited.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def read_pages(path: Path) -> list[str]:
    if path.suffix.lower() != ".pdf":
        text = path.read_text("utf-8", errors="replace")
        if "\f" in text:
            return text.split("\f")
        return [text[i:i + 3000] for i in range(0, len(text), 3000)]
    try:
        import pymupdf
        with pymupdf.open(path) as doc:
            return [page.get_text() for page in doc]
    except ImportError:
        import pdfplumber
        with pdfplumber.open(path) as doc:
            return [page.extract_text() or "" for page in doc.pages]


def marked(pages: list[str], start: int = 1, end: int | None = None) -> str:
    end = min(end or len(pages), len(pages))
    return "".join(f"\n\n========== [PAGE {n}] ==========\n\n{pages[n - 1]}" for n in range(max(start, 1), end + 1))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("book", type=Path)
    ap.add_argument("name", help="campaign folder name under campaigns/")
    ap.add_argument("--start-page", type=int, default=1)
    ap.add_argument("--end-page", type=int, default=None)
    args = ap.parse_args()
    if not args.book.is_file():
        print(f"No such file: {args.book}")
        return 1
    pages = read_pages(args.book)
    words = sum(len(p.split()) for p in pages)
    if words < 500:
        print("Almost no text came out. A scanned book (pictures of pages) needs OCR first.")
        return 1
    out = ROOT / "campaigns" / args.name / "_claude_import" / "fulltext.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(marked(pages, args.start_page, args.end_page), "utf-8")
    print(f"{len(pages)} pages, about {words:,} words -> {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
