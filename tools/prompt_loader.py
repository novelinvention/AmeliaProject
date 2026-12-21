"""Loads LLM prompt text from the top-level `prompts/` directory, for the
standalone CLI tools in this folder (import_adventure.py, playtest.py,
companion.py).

This is a deliberate near-duplicate of app/llm/prompt_loader.py, not an
import of it -- these tools stay standalone (no `app.*` imports) so they
can run without the FastAPI server's dependencies, config, or DB
connections. Both loaders point at the same shared `prompts/` directory,
so there is still exactly one place prompt text lives; only the small
(~60 line) reading/parsing code is duplicated. Keep the two in sync if
the file format itself ever changes -- see prompts/README.md for what
that format is (comments, sections, placeholders).
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

# Repository root is two levels up from this file (tools/prompt_loader.py).
PROMPTS_DIR = Path(__file__).resolve().parent.parent / "prompts"

# Exactly one '#' then whitespace/EOL is a comment; '##'/'###' etc. is
# real content (some prompts show the model literal markdown-style
# headers it must reproduce) -- see app/llm/prompt_loader.py's own
# comment for the full explanation.
_COMMENT_RE = re.compile(r"^#(?:\s|$)")
_SECTION_MARKER_RE = re.compile(r"^#\s*SECTION:\s*(.+?)\s*$")


def _parse(text: str) -> dict[str, str]:
    """See app/llm/prompt_loader.py's _parse for the full explanation of
    this format and the leading/trailing-blank-line rules."""
    sections: dict[str, list[str]] = {"": []}
    current = ""
    for raw_line in text.splitlines(keepends=True):
        stripped = raw_line.strip()
        if _COMMENT_RE.match(stripped):
            m = _SECTION_MARKER_RE.match(stripped)
            if m:
                current = m.group(1)
                sections.setdefault(current, [])
            continue
        sections[current].append(raw_line)

    result: dict[str, str] = {}
    for name, lines in sections.items():
        content = "".join(lines).lstrip("\n")
        if name == "":
            if content.endswith("\n"):
                content = content.rstrip("\n") + "\n"
        else:
            content = content.rstrip("\n")
        result[name] = content
    return result


@lru_cache(maxsize=None)
def _load_file(prompts_dir: Path, relative_path: str) -> dict[str, str]:
    path = prompts_dir / relative_path
    text = path.read_text(encoding="utf-8")
    return _parse(text)


def load_prompt(relative_path: str, section: str | None = None) -> str:
    """Return the prompt text at `relative_path` (relative to prompts/),
    with human-only comments stripped. Pass `section` for a multi-section
    file; omit it for an ordinary single-prompt file. `{placeholder}`
    tokens are returned as-is -- call `.format(...)` on the result."""
    sections = _load_file(PROMPTS_DIR, relative_path)
    key = section or ""
    if key not in sections:
        available = ", ".join(repr(k) for k in sections if k) or "(none)"
        raise KeyError(
            f"No section {key!r} in prompts/{relative_path} "
            f"(available named sections: {available})"
        )
    return sections[key]
