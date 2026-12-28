"""Deterministic checks for narrated dialog: who speaks, and whether the text reads as the game intends.

Each check exists because that failure really happened in play (see DIALOG_LOOP.md). They run on the FINAL player-facing
narration (after app.agents.narrator.clean_narration_text), together with who was present, what the player did, and what
the speaker splitter (the thing that picks the TTS voice) decided. No model is involved, so a run is fast and repeatable.

    findings = check_dialog(action, text, present=[...], player_names=[...])
    # -> [Finding(kind, detail, snippet), ...]

Kinds (the first word of a finding):
  label-prefix        two or more lines that open with 'Name said, "..."': the script's own format leaking through
  name-for-you        'Hunter Beck say, ...' (a base-form verb after an NPC's name): "You" was replaced by a name
  wrong-speaker       the line goes to someone other than the subject of the sentence just before it, or than its tag
  absent-speaker      a line is voiced as someone who is not in the scene
  speaks-own-name     a speaker's line opens by addressing that same speaker by name
  addressed-silent    the player addressed one NPC by name and that NPC never speaks
  group-reply-thin    the player addressed the whole room and at most one person answered
  missing-verb        a line that is a name and then a quote, no verb ('Name "..."')
  run-on-quote        several 'Name says.' lines swallowed inside one pair of quotes
  script-out-of-order the book's lines are not in the book's order
  unbalanced-quotes   an odd number of quotation marks (a quote cut or left open)
  trailing-echo       a later paragraph only repeats the player's own words
  scene-recap         a short remark answered by a recap of the room naming several people
  npc-says-player     a line the player typed (or nearly) is voiced as an NPC
"""
from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.agents.narrator import _GROUP_WORDS, is_brief_remark  # noqa: E402
from app.core.dialogue_split import split_dialogue  # noqa: E402


#: Findings the game's text cleanup can cause or cure ("text") fail a replay audit. Findings only the model's own writing can
#: cause ("model": a person who should answer stays silent) are reported separately: a code change cannot fix them.
MODEL_KINDS = {"addressed-silent", "group-reply-thin"}


@dataclass
class Finding:
    kind: str
    detail: str
    snippet: str = ""

    @property
    def severity(self) -> str:
        return "model" if self.kind in MODEL_KINDS else "text"

    def __str__(self) -> str:
        return f"{self.kind}: {self.detail}"


_VERB = r"(?:said|says|replied|replies|asked|asks|stated|states|answered|answers|confirmed|confirms|added|adds)"
_TAG_VERB = r"(?:said|says|replied|replies|asked|asks|stated|states|answered|answers)"     # a tag right after a quote
_LABEL_LINE = re.compile(rf"^[ \t]*[A-Z][\w'’.-]*(?: [A-Z][\w'’.-]*){{0,3}} {_VERB}[,:]? [\"“]", re.M)
_TAG_VERB_COMMA = r"(?:said|says|replied|replies|asked|asks|stated|states|answered|answers|finishes|finished|continues|continued|whispers|whispered|adds|added|murmurs|murmured)"
_BASE_VERBS = ("say", "ask", "reply", "answer", "recognize", "look", "watch", "turn", "walk", "nod", "smile", "step", "move",
               "take", "hold", "press", "command", "order", "state", "add", "tell", "address", "gesture", "lean", "stand")
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")
_ADDRESS_VERB = re.compile(r"\b(?:talk(?:ing)? to|tell|ask|speak(?:ing)? to|say to|thank|greet|call|question|order|command)\s+"
                           r"(?:mr\.?|mrs\.?|ms\.?|dr\.?|captain|lieutenant|sir|miss)?\s*", re.I)
_TITLE = r"(?:mr\.?|mrs\.?|ms\.?|dr\.?|captain|lieutenant|sir|miss)?\s*"


def _alike(a: str, b: str) -> float:
    """Word-level likeness 0..1 ("Hello, Captain. What's the situation?" vs "Hello, what's the situation?" is close)."""
    from difflib import SequenceMatcher
    wa, wb = re.findall(r"[a-z0-9']+", a.lower()), re.findall(r"[a-z0-9']+", b.lower())
    return SequenceMatcher(None, wa, wb).ratio() if wa and wb else 0.0


def _first_name(n: str) -> str:
    """The first name, or "" for a descriptor-named NPC ("the old tinker": matched by its full name only)."""
    first = n.split()[0].lower()
    return "" if first in ("the", "a", "an") else first


def _starts_with_name(sentence: str, names: list[str]) -> str | None:
    """The NPC whose name (or first name) a sentence opens with ('Hunter Beck, standing near...', 'Kelilmir shifted...')."""
    head = sentence.lstrip(" \"“”'").lstrip()
    low = head.lower()
    best = None
    for n in names:
        fn = _first_name(n)
        if low.startswith(n.lower()) or (fn and re.match(rf"{re.escape(fn)}\b", low)):
            if best is None or len(n) > len(best):
                best = n
    return best


def _addressed(action: str, names: list[str]) -> list[str]:
    """NPCs the player's words are aimed at by name: 'Kelilmir, SITREP?', 'Talk to Teo about...', 'tell Paul ...'."""
    out = []
    for n in names:
        alias = rf"(?:{re.escape(n)}|{re.escape(_first_name(n))})"
        if re.match(rf"^\W*{_TITLE}{alias}\b\s*[,:!?]", action, re.I) or re.search(
                rf"{_ADDRESS_VERB.pattern}{alias}\b", action, re.I):
            out.append(n)
    return out


def check_dialog(action: str, text: str, present: list[str], player_names: list[str] | tuple = (), *,
                 script_speakers: list[str] | tuple = (), brief: bool | None = None, script: str = "") -> list[Finding]:
    """All the findings for one reply. `present` are the NPCs in the scene; `script_speakers` the people a book script
    gave lines to this turn (their replies are the book's, so some checks leave them alone)."""
    out: list[Finding] = []
    text = text or ""
    present = list(present or [])
    pnames = [p for p in (player_names or []) if p]
    snippet = lambda i, w=110: text[max(0, i - 20): i + w].replace("\n", " | ")

    # -- the script's "Name said:" format leaking ---------------------------------------------------------------------
    labels = _LABEL_LINE.findall(text)
    if len(labels) >= 2:
        out.append(Finding("label-prefix", f"{len(labels)} lines open with 'Name said, \"...\"'", labels[0].strip()))

    # -- "You" replaced by a name -----------------------------------------------------------------------------------
    for n in present:
        if re.search(r"(?i)\b(?:guards?|soldiers?|crowd|villagers?|townsfolk|crew|men|women|children|priests?|patrol|patrons|sailors|"
                     r"guests|servants|people|others|group|pair|twins)\b", n):
            continue                                                  # a group name takes a plural verb ("the Town Guard stand")
        m = re.search(rf"(?<!and )(?<!, )(?<!or )(?<!watch )(?<!watches )(?<!watched )(?<!see )(?<!saw )(?<!hear )(?<!heard )"
                      rf"(?<!let )(?<!lets )(?<!make )(?<!makes )(?<!made )(?<!help )(?<!helps )(?<!notice )(?<!noticed )"
                      rf"\b{re.escape(n)} (?:{'|'.join(_BASE_VERBS)})\b(?!s)", text)
        if m:
            out.append(Finding("name-for-you", f"'{m.group(0)}' reads as 'You ...' with the name put in", snippet(m.start())))
            break

    # -- a name followed straight by a quote, with no verb ------------------------------------------------------------
    for n in present:
        m = re.search(rf"(?m)^[ \t]*{re.escape(n)}[ \t]+[\"“]", text)
        if m:
            out.append(Finding("missing-verb", f"'{n}' is followed straight by a quote with no verb", snippet(m.start())))
            break

    # -- a whole conversation inside one pair of quotes ---------------------------------------------------------------
    for qm in re.finditer(r'[“"]([^”"]{200,})[”"]', text):
        if len(re.findall(r"\b(?:says|said)\.\s", qm.group(1))) >= 2:
            out.append(Finding("run-on-quote", "several speakers' lines are inside one pair of quotation marks", qm.group(1)[:90]))
            break

    # -- the book's lines out of the book's order --------------------------------------------------------------------
    if script:
        from app.agents.narrator import _SCRIPT_LINE_RE
        plain = lambda t: re.sub(r"[^a-z0-9]+", " ", (t or "").lower()).strip()
        body, last, last_line = plain(text), -1, ""
        for m in _SCRIPT_LINE_RE.finditer(script):
            key = plain(m.group("q"))
            if len(key.split()) < 3 or key not in body:
                continue
            at = body.find(key, last + 1)          # a line the book repeats ("Yes, Captain, but—") is found again further on
            if at == -1:
                out.append(Finding("script-out-of-order", "a book line comes before one the book puts earlier", m.group("q")[:70]))
                break
            last = at

    # -- unbalanced quotes ---------------------------------------------------------------------------------------------
    straight = text.count('"')
    if straight % 2 == 1:
        out.append(Finding("unbalanced-quotes", f"{straight} straight quotation marks", text[-90:].replace("\n", " | ")))

    # -- trailing echo of the player's own words ------------------------------------------------------------------------
    a = re.sub(r"[^a-z0-9 ]+", " ", (action or "").lower()).split()
    if len(a) >= 2:
        for i, para in enumerate(text.split("\n\n")):
            if i == 0:
                continue
            p = re.sub(r"[^a-z0-9 ]+", " ", re.sub(r"\s+(?:you|[A-Z][a-z]+ [A-Z][a-z]+)\s+(?:say|said|ask|asked)\W*$", "", para.strip()).lower()).split()
            if p and p == a:
                out.append(Finding("trailing-echo", "a later paragraph only repeats the player's own words", para[:90]))
                break

    # -- a short remark answered with a recap of the room ----------------------------------------------------------------
    first = text.split("\n\n")[0] if text else ""
    is_brief = is_brief_remark(action, present) if brief is None else brief
    if is_brief and len(text.split("\n\n")) >= 2 and '"' not in first and \
            sum(1 for n in present if n.lower() in first.lower() or _first_name(n) in first.lower()) >= 2:
        out.append(Finding("scene-recap", "a short remark was answered with a recap of the room", first[:100]))

    # -- who speaks each line -----------------------------------------------------------------------------------------------
    if present:
        genders = {n: "unknown" for n in present}
        try:
            segs = split_dialogue(text, present, genders, present=present, protagonist=(pnames[0] if pnames else None))
        except Exception:
            segs = []
        speakers: list[str] = []
        for s in segs:
            if s.role != "speaker" or not s.speaker:
                continue
            speakers.append(s.speaker)
            line = s.text.strip()
            para_start = text.rfind("\n", 0, s.start) + 1                    # the line (paragraph) the quote is in
            lead = re.sub(r'[“"][^”"]*[”"]', " . ", text[para_start:s.start]).strip(' "“')   # earlier quotes are not narration
            lead_sentence = (_SENT_SPLIT.split(lead.strip()) or [""])[-1] if lead.strip() else ""
            subject = _starts_with_name(lead_sentence, present) if lead_sentence else None
            tb = re.search(rf"((?:[A-Z][\w'’.-]*)(?: [A-Z][\w'’.-]*){{0,2}}) {_TAG_VERB}[,:]?\s*$", lead)
            if tb:                                                      # 'Teo continues, Vararvin Wenanric says, "' -> Sam
                subject = next((n for n in present if n.lower() == tb.group(1).lower() or _first_name(n) == tb.group(1).split()[0].lower()), subject)
            after = text[s.end:s.end + 90].split("\n")[0]                        # a tag only counts on the same line
            tv = _TAG_VERB_COMMA if line.endswith(",") else _TAG_VERB       # '"...Gil," Sandra finishes' is a tag; '"..." Sandra adds, "' is not
            tag = re.match(rf"[\"”]?\s*,?\s*((?:[A-Z][\w'’.-]*)(?: (?:of the )?[A-Z][\w'’.-]*){{0,3}}) {tv}\b(?![,:]?\s*[\"“])", after)
            said_by = tag.group(1).lower() if tag else ""
            tagged = next((n for n in present if n.lower() == said_by), None)
            if said_by and not tagged:          # by first name only when that picks out one person ("Mr." does not)
                alike = [n for n in present if _first_name(n) == said_by.split()[0]]
                tagged = alike[0] if len(alike) == 1 else None
            expected = tagged or subject
            if expected and expected != s.speaker and not (lead_sentence.lower().startswith("you") and not tagged):
                out.append(Finding("wrong-speaker", f"voiced as {s.speaker}, but the text points to {expected}",
                                   text[max(0, s.start - 90):s.end + 30].replace("\n", " | ")))
            if s.speaker not in present and s.speaker not in pnames:
                out.append(Finding("absent-speaker", f"{s.speaker} is voiced but is not in the scene", line[:80]))
            if re.match(rf"\W*{re.escape(_first_name(s.speaker))}\s*[,:!?]", line, re.I):
                out.append(Finding("speaks-own-name", f"{s.speaker}'s line opens by addressing {s.speaker}", line[:80]))
            if action and len(action.split()) >= 3 and _alike(line, action) >= 0.75:
                out.append(Finding("npc-says-player", f"the player's own line is voiced as {s.speaker}", line[:80]))

        # -- an addressed NPC who never answers ---------------------------------------------------------------------------
        addressed = [n for n in _addressed(action or "", present) if n not in script_speakers]
        asks = "?" in (action or "") or re.search(r"(?i)\b(?:talk|ask|tell me|can you|could you|report|status|sitrep|what|how|why|who)\b", action or "")
        if len(addressed) == 1 and addressed[0] not in speakers and not script_speakers and asks:
            out.append(Finding("addressed-silent", f"the player addressed {addressed[0]} and they never speak", text[:100]))
        if _GROUP_WORDS.search(action or "") and len(present) >= 4 and len(set(speakers)) <= 1:
            out.append(Finding("group-reply-thin", f"the player addressed everyone; {len(set(speakers))} of {len(present)} answered",
                               text[:100]))
    return out
