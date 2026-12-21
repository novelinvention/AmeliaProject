"""Loads LLM prompt text from the top-level `prompts/` directory.

Every prompt this application sends to a model lives in a plain-text file
under `prompts/`, not as a Python string literal -- see `prompts/README.md`
for the full file format, the comment syntax, and why this split exists.

Quick summary of the file format:
  - A line is a comment (invisible to the LLM, human documentation only)
    if it starts with EXACTLY ONE '#' followed by whitespace or nothing --
    a `##`/`###`/etc. markdown-style heading is real content, not a
    comment (several prompts show the model a literal `## LOCATION:`
    block format it must reproduce; this rule is what lets that survive).
  - `# SECTION: <name>` is a special comment that starts a named section;
    everything until the next such marker (or end of file) belongs to it.
  - A file with no `# SECTION:` markers is a single implicit prompt,
    fetched with `load_prompt(path)` (no `section` argument).
  - `{placeholder}` tokens are left untouched here -- callers still do
    `.format(**kwargs)` on the returned text exactly as they did when
    prompts were Python string constants, so existing call sites barely
    change.
"""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

# Repository root is three levels up from this file (app/llm/prompt_loader.py).
PROMPTS_DIR = Path(__file__).resolve().parent.parent.parent / "prompts"

# Matches a genuine comment line: exactly one '#' then whitespace or EOL.
# Deliberately does NOT match '##', '###', etc. -- confirmed necessary
# while migrating the importer's chunk-extraction prompts, which show the
# model literal "## LOCATION: Full Display Name" style headers as content
# it must reproduce exactly; those must never be stripped as comments.
_COMMENT_RE = re.compile(r"^#(?:\s|$)")
_SECTION_MARKER_RE = re.compile(r"^#\s*SECTION:\s*(.+?)\s*$")


def _parse(text: str) -> dict[str, str]:
    """Split raw file text into {section_name: content}, comments removed.

    Content before the first `# SECTION:` marker (or the whole file, if
    there is no marker at all) is stored under the empty-string key --
    that's what a plain `load_prompt(path)` call with no `section`
    fetches. Leading blank lines (an artifact of the blank line typically
    left between a header comment block and the real content) are always
    trimmed entirely. Trailing blank lines are handled differently
    depending on how the content is meant to be used:
      - The empty-string / whole-file section is a complete, standalone
        prompt in its own right (an old-style system-prompt constant, in
        the pre-file-split code) -- trailing blank lines collapse to at
        most one trailing newline, matching what a Python triple-quoted
        string literal's own last line always produced.
      - A NAMED section is a fragment some Python function assembles
        into a bigger prompt alongside other fragments, inserting its
        own blank-line separators between them (see e.g.
        app/llm/prompts.py:narrator_user_turn) -- trailing blank lines
        are stripped completely, since the caller decides spacing
        between pieces, not the fragment itself. Confirmed while
        migrating narrator_user_turn: collapsing to one newline here
        instead produced a doubled blank line after every section header.
    Blank lines in the middle of a section (paragraph breaks) are always
    kept as-is either way.
    """
    sections: dict[str, list[str]] = {"": []}
    current = ""
    for raw_line in text.splitlines(keepends=True):
        stripped = raw_line.strip()
        if _COMMENT_RE.match(stripped):
            m = _SECTION_MARKER_RE.match(stripped)
            if m:
                current = m.group(1)
                sections.setdefault(current, [])
            # Every comment line -- section marker or plain comment -- is
            # documentation only and never appears in the parsed output.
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
    # `prompts_dir` is part of the cache key (not just read from the
    # module-level PROMPTS_DIR global inside this function) so tests can
    # monkeypatch PROMPTS_DIR to a temp directory without colliding with
    # whatever the real prompts/ directory already cached for the same
    # relative_path.
    path = prompts_dir / relative_path
    text = path.read_text(encoding="utf-8")
    return _parse(text)


def load_prompt(relative_path: str, section: str | None = None) -> str:
    """Return the prompt text at `relative_path` (relative to prompts/),
    with human-only comments stripped.

    Pass `section` to pull one named block out of a multi-section file
    (see e.g. prompts/narrator_user_turn_sections.txt); omit it for an
    ordinary single-prompt file. Placeholders like `{campaign_name}` are
    returned as-is -- call `.format(...)` on the result the same way
    calling code already does.
    """
    sections = _load_file(PROMPTS_DIR, relative_path)
    key = section or ""
    if key not in sections:
        available = ", ".join(repr(k) for k in sections if k) or "(none)"
        raise KeyError(
            f"No section {key!r} in prompts/{relative_path} "
            f"(available named sections: {available})"
        )
    return sections[key]
