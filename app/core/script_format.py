"""Narration as a labelled script: the model says WHO speaks, the engine writes the prose.

Free prose with quotes in it left the game guessing who said each line (app/core/dialogue_split.py's heuristics), and the
small narrator model kept inventing new shapes for speech ("Name says:", tags after the line, no quotes at all) that each
needed another repair. With `narration.script_format` on, the model is asked for one labelled line per beat instead:

    > Hunter Beck looks up from his tablet.          narration (what is seen and done)
    Hunter Beck: Captain, the asteroid is confirmed.   a person present speaking, their exact words
    YOU: Thank you, Beck.                             the player's character (only lines the book script gives them)

render_script_reply turns that into the text the player reads, and into a {quote -> speaker} map for the voices, so the
speaker of every line is known from the model's own label rather than guessed. Formatting is decided here, in one place:
a narration beat and the line it leads into share a paragraph, a person's consecutive lines are one quote, and the speaker
is named only when the text has not already made it clear.

A reply with no labels at all (pre-written prose, a deterministic fallback, a model that ignored the format) is returned
unchanged and the old path handles it.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.core.dialogue_split import _match_speaker, _norm_quote

#: The pre-written-prose control block (DECISION / REASON / PROSE:) is parsed later by the narrator; it passes through.
_CONTROL = re.compile(r"^\s*(?:DECISION|REASON)\s*:|^\s*PROSE\s*:?\s*$", re.I)
_NARRATION = re.compile(r"^\s*>\s?(?P<t>.*)$")
_LABEL = re.compile(
    r"^\s*[*_]*(?P<who>[A-Za-z][\w'’.\- ]{0,48}?)[*_]*(?:\s*\([^)]*\))?"
    r"(?:\s+(?:says|said|asks|asked|replies|replied))?\s*:\s*(?P<words>\S.*)$")
_PLAYER_WORDS = {"you", "player", "the player"}
#: What a "speech" line says when it is really the model describing silence ("The Emissary says nothing.", "She remains silent.").
_SILENCE = re.compile(
    r"\b(?:says?|said|replies|answers?)\s+(?:nothing|no\s+words?|not\s+a\s+word)\b"
    r"|\b(?:remains?|stays?|falls?|is|stood|stands?|keeps?)\s+(?:silent|quiet|mute|silence)\b"
    r"|\b(?:does\s*n[o']t|doesn't|did\s*n[o']t|didn't)\s+(?:answer|reply|respond|speak|say)\b"
    r"|\b(?:offers?|makes?|gives?)\s+no\s+(?:reply|answer|response|sound|words?)\b", re.I)
_QUOTED = re.compile(r'[“"]([^“”"]+)[”"]')
_PRESENT = re.compile(r"\b(?:is|are|looks|nods|turns|stands|glances|shifts|says|smiles|leans|steps|watches|adjusts|frowns)\b", re.I)
_PAST = re.compile(r"\b(?:was|were|looked|nodded|turned|stood|glanced|shifted|said|smiled|leaned|stepped|watched|adjusted|frowned)\b", re.I)


@dataclass
class Beat:
    kind: str                 # "narration" | "speech" | "control"
    text: str
    speaker: str | None = None   # roster name, or "player"
    book: int | None = None      # which of the book's lines this is, when it is one


@dataclass
class Rendered:
    text: str
    forced: dict[str, str] = field(default_factory=dict)   # normalised quote -> speaker ("player" for the player's lines)
    is_script: bool = False
    lines: list[tuple[str, str]] = field(default_factory=list)   # (speaker, words) for every NPC line, in order (the player's own lines left out)
    repeated: list[str] = field(default_factory=list)   # who said a sentence again, which was taken out


def _plain(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


def _spoken_words(words: str) -> str:
    """The words of a speech line: the quoted part when the model quoted it ('"Hello," he says.'), else the line itself."""
    words = words.strip()
    quoted = _QUOTED.findall(words)
    if quoted and words[:1] in "\"“":
        words = " ".join(q.strip() for q in quoted)
    return words.strip().strip("\"“”").strip().replace('"', "'")


def _nickname(who: str, names: list[str]) -> str | None:
    """"Ratty" is the Water Rat: a pet form of one word of one present name."""
    hits = [n for n in names for w in n.lower().split()
            if len(w) > 2 and who.lower() in (w + "y", w + "ie", w + w[-1] + "y", w + w[-1] + "ie")]
    return hits[0] if len(set(hits)) == 1 else None


def parse_script(text: str, present_names: list[str], player_names: tuple | list = (),
                 book_player_lines: list[str] | None = None) -> list[Beat]:
    """The reply as beats. A label naming no one present is narration (the model's "Time:" or "Name: YOU" lines). The
    player's character speaks only lines the book script gives them; any other YOU line (usually the player's own words
    echoed back) is dropped."""
    names = [n for n in present_names or [] if n]
    pn = {p.lower() for p in player_names or () if p}
    allowed = [_plain(x) for x in (book_player_lines or []) if x]
    beats: list[Beat] = []
    if names:        # "…his eyes clouded with worry. Water Rat: Well, …": a label run on after narration starts its own line
        labels = "|".join(re.escape(n) for n in sorted(names, key=len, reverse=True))
        text = re.sub(rf"(?<=[.!?])[ \t]+(?=(?:{labels}):\s)", "\n", text or "")
    for raw in (text or "").splitlines():
        line = raw.strip()
        if not line:
            continue
        m = _NARRATION.match(line)
        if m:                                           # "> " marks narration, but the model also puts it before other lines
            line = m.group("t").strip()
            if not line:
                continue
        if _CONTROL.match(line):
            beats.append(Beat("control", line))
            continue
        if re.match(r"(?i)^hidden\b", line):            # the format note about hidden [[tags]], copied back
            continue
        if re.fullmatch(r"[*_]*[A-Za-z][\w'’.\- ]{0,48}[*_]*\s*:\s*", line) and not _CONTROL.match(line):
            continue                                       # a label with nothing after it ("YOU:"): the model stopped there
        # "Name: Stan Bass: Consider it done." -- the format's placeholder label kept in front of the real one
        line = re.sub(r"(?i)^(?:name|speaker|character|label)\s*:\s*(?=[A-Za-z][^:\n]{0,48}:)", "", line)
        marked = bool(_NARRATION.match(raw.strip()))
        lm = _LABEL.match(line)
        if lm:
            who = lm.group("who").strip()
            words = _spoken_words(lm.group("words"))
            if who.lower() in ("narrator", "narration"):
                beats.append(Beat("narration", lm.group("words").strip()))
                continue
            if who.lower() in ("name", "speaker", "label", "character"):
                continue                                  # the format's own placeholder copied back
            if who.lower() in _PLAYER_WORDS or who.lower() in pn:
                if re.fullmatch(r"[(\[][^)\]]*[)\]]\.?", words or ""):
                    continue                              # "YOU: (What you say)" -- the format's placeholder copied back
                if words and any(a and (a == _plain(words) or a in _plain(words)) for a in allowed):
                    beats.append(Beat("speech", words, "player"))
                elif re.search(r"\byou(?:r)?\b", lm.group("words"), re.I) and not lm.group("words").strip().startswith(('"', "“")):
                    # "YOU: Trying the readout, you find the interface glitching": a description of the player, not speech
                    beats.append(Beat("narration", lm.group("words").strip()))
                continue
            speaker = (_match_speaker(who, names) or _nickname(who, names)) if names else None
            if speaker and re.fullmatch(r"[(\[][^)\]]*[)\]]\.?", words or ""):
                continue                                  # "Yasmin: (Silence)" -- nothing said
            if speaker and words and len(words.split()) <= 10 and _SILENCE.search(words):
                own = {speaker, re.sub(r"^(?:the|mr\.|mrs\.|dr\.)\s+", "", speaker, flags=re.I)}
                if re.match(r"(?:" + "|".join(re.escape(x) for x in own if x) + r"|he|she|it|they)\b", words, re.I):
                    beats.append(Beat("narration", words))        # "The Emissary says nothing." is stage business, not words
                    continue
            if speaker and words:
                beats.append(Beat("speech", words, speaker))
                continue
            # "Sailor 1: What are you drawing?", "Flintlock Pistol: You look around": a label for no one who is here.
            # The label never reaches the player; what follows it stays only when it reads as description.
            if not speaker and not marked and re.fullmatch(r"[A-Z][\w'’.\-]*(?: (?:[A-Z][\w'’.\-]*|\d+)){1,3}", who):
                told = lm.group("words").strip()
                if re.match(r"(?:You|The|A|An|He|She|They|It)\b", told):
                    beats.append(Beat("narration", told))
                continue
        if re.fullmatch(r"\((.+)\)", line):
            line = line[1:-1].strip()                    # "(The viewscreen shows the ship correcting its drift.)"
        beats.append(Beat("narration", line))
    # "Marco Vela: Gil" then "Marco Vela: Captain, the approach..." -- a bare form of address split onto its own line
    joined: list[Beat] = []
    for b in beats:
        prev = joined[-1] if joined else None
        if (prev and prev.kind == "speech" and b.kind == "speech" and prev.speaker == b.speaker
                and len(prev.text.split()) <= 2 and prev.text[-1:] not in ".?!…—-"):
            prev.text = prev.text.rstrip(",") + ", " + b.text
            continue
        joined.append(b)
    return joined


def _present_tense(beats: list[Beat]) -> bool:
    narr = " ".join(b.text for b in beats if b.kind == "narration")
    return len(_PRESENT.findall(narr)) >= len(_PAST.findall(narr))


def _named_in(speaker: str, context: str, player_names: tuple | list = ()) -> bool:
    """Whether the sentence leading into a line already shows who speaks: it opens with that person ("Hunter Beck looks
    up.", "Beck's face reddens.", "You lean in." for the player). A sentence that only mentions them ("You turn to
    Marco.", "Teo stands nearby.") does not: the line is then named."""
    sentences = [x for x in re.split(r"(?<=[.!?…])\s+", (context or "").strip()) if x]
    if not sentences:
        return False
    head = re.sub(r"^[^A-Za-z]+", "", sentences[-1])
    if speaker == "player":
        firsts = ["You"] + [p.split()[0] for p in player_names or () if p]
    else:
        firsts = [w for w in speaker.split() if len(w) > 2 and w.lower() not in ("the", "mr.", "mrs.", "dr.")]
    return any(re.match(rf"{re.escape(w)}\b", head) for w in firsts)


#: A spoken line longer than this is always attributed to its speaker unless it carries on the same person's line.
LONG_LINE_WORDS = 14


def _quote(words: str, speaker: str | None, tag: bool, present: bool) -> str:
    words = words[:1].upper() + words[1:]
    if not tag:
        return f'"{words}."' if words.rstrip()[-1:].isalnum() else f'"{words}"'
    asked = words.rstrip().endswith("?")
    if speaker == "player":
        verb = ("ask" if asked else "say")
        who = "you"
    else:
        verb = ("asks" if asked else "says") if present else ("asked" if asked else "said")
        who = speaker
    if who and who.startswith("The "):
        who = "the " + who[4:]                        # "…," the Landlady says.
    body = words.rstrip()
    if body.endswith("...") or body.endswith(".."):
        pass
    elif body.endswith("."):
        body = body[:-1] + ","
    elif body[-1:] not in "?!—…-,":
        body = body + ","
    return f'"{body}" {who} {verb}.'


def render_beats(beats: list[Beat], player_names: tuple | list = ()) -> Rendered:
    present = _present_tense(beats)
    speakers = {b.speaker for b in beats if b.kind == "speech"}
    many = len(speakers) > 2          # with three or more people talking, a change of speaker is named; two can alternate
    paras: list[dict] = []          # {"narr": [..], "speaker": s|None, "words": [..], "control": str|None}
    pending: list[str] = []
    introduced: set[str] = set()
    last_speaker: str | None = None
    history: list[str] = []
    forced: dict[str, str] = {}
    clashing: set[str] = set()      # a quote two different people say ("Morning."): the map is keyed by the words, so it cannot tell them apart
    said: list[tuple[str, str]] = []

    def force(key: str, speaker: str | None) -> None:
        if key and speaker:
            if forced.get(key, speaker) != speaker:
                clashing.add(key)
            forced[key] = speaker
    for b in beats:
        if b.kind == "control":
            if pending:                                    # narration written before the control block stays apart from it
                paras.append({"narr": pending, "speaker": None, "words": [], "tag": False})
                pending = []
            paras.append({"control": b.text})
            continue
        if b.kind == "narration":
            pending.append(b.text)
            continue
        force(_norm_quote(b.text), b.speaker)
        if b.speaker and b.speaker != "player" and b.text.strip():
            said.append((b.speaker, b.text.strip()))
        prev = paras[-1] if paras else None
        if not pending and prev and prev.get("speaker") == b.speaker and not prev.get("control") \
                and len(" ".join(prev["words"] + [b.text])) <= 240:
            prev["words"].append(b.text)                 # the same person goes on talking: one quote, while it stays short
            continue
        context = " ".join(pending)
        # Named when the text has not made it clear: their first line, or (three or more people talking) a turn that
        # breaks the back-and-forth. A going-on of the same person, or the reply in an A-B-A-B exchange, needs no name.
        same = b.speaker == last_speaker
        alternation = (len(history) >= 2 and history[-2] == b.speaker
                       and (len(history) < 3 or history[-3] == history[-1]))     # a steady A-B-A-B, not a third voice

        # a narration beat about something else, between the lines, breaks the back-and-forth: the new line is named
        tag = not _named_in(b.speaker, context, player_names) and (
            b.speaker not in introduced or (not same and (many or context.strip()) and not (alternation and not context.strip()))
            # a long line is named even in a steady back-and-forth: the reader cannot tell who says it from the rhythm alone
            or (not same and len(b.text.split()) > LONG_LINE_WORDS)
            # the same person speaks again after narration that is about someone else ("MICA shifts slightly."): without a name
            # the line reads as that other person's
            or (same and context.strip()))
        paras.append({"narr": pending, "speaker": b.speaker, "words": [b.text], "tag": tag})
        pending = []
        introduced.add(b.speaker)
        last_speaker = b.speaker
        history.append(b.speaker)
    if pending:
        paras.append({"narr": pending, "speaker": None, "words": [], "tag": False})
    out: list[str] = []
    for p in paras:
        if p.get("control"):
            out.append(p["control"])
            continue
        # each narration line is its own sentence: one the model left open would run into the next, or into the speech
        narr = " ".join(x + "." if x[-1].isalnum() else x for x in (x.strip() for x in p["narr"]) if x)
        if len(p["words"]) > 1 and p["speaker"]:
            force(_norm_quote(" ".join(p["words"])), p["speaker"])     # the joined quote the voices will see
        # one quote made of several lines: each but the last closes its own sentence ("the great Oz. Well, …")
        words = [w + "." if i < len(p["words"]) - 1 and w.rstrip()[-1:].isalnum() else w
                 for i, w in enumerate(p["words"])]
        quote = _quote(" ".join(words), p["speaker"], p["tag"], present) if words else ""
        out.append((narr + " " + quote).strip())
    # the control block stays as separate lines at the top, exactly as the narrator's parser expects it
    text = ""
    for chunk in out:
        if not chunk:
            continue
        if text:
            # control lines stay together, one per line; anything else is its own paragraph, never glued to them
            text += "\n" if _CONTROL.match(chunk) and _CONTROL.match(text.splitlines()[-1]) else "\n\n"
        text += chunk
    return Rendered(text=text, forced={k: v for k, v in forced.items() if v and k not in clashing},
                    is_script=True, lines=said)


def _book_lines(book_script: str, present_names: list[str], player_names) -> list[tuple[str, str]]:
    from app.agents.narrator import _SCRIPT_LINE_RE
    pn = {p.lower() for p in player_names or () if p}
    book = []
    for m in _SCRIPT_LINE_RE.finditer(book_script or ""):
        who = m.group("who").strip()
        spk = "player" if (m.group("pc") or who.lower() in pn) else _match_speaker(who, list(present_names or []))
        if spk:
            book.append((spk, m.group("q").strip()))
    return book


def _close(a: str, b: str) -> float:
    """How alike two lines are, by words (0..1). "Captain, you have the bridge. I'll be in my cabin..." against the book's
    "Teo, you have the bridge. I'll be in my cabin..." is close: one word of address differs."""
    from difflib import SequenceMatcher
    wa, wb = _plain(a).split(), _plain(b).split()
    if not wa or not wb:
        return 0.0
    return SequenceMatcher(None, wa, wb).ratio()


def _correct_book_lines(beats: list[Beat], book: list[tuple[str, str]]) -> list[Beat]:
    """A line the model wrote that is (nearly) one of the book's lines is the book's line: the book's speaker, the book's
    exact words. The model once gave the captain's own line ("Teo, you have the bridge...") to Teo, slightly reworded, so Teo
    seemed to repeat what the player said. A book line written twice is kept once."""
    used: set[int] = set()
    out: list[Beat] = []
    for b in beats:
        if b.kind != "speech" or not book:
            out.append(b)
            continue
        best, score = None, 0.0
        for i, (_spk, line) in enumerate(book):
            if len(_plain(line).split()) < 4:
                continue
            sc = _close(b.text, line)
            if sc > score:
                best, score = i, sc
        if best is not None and score >= 0.75:
            if best in used:
                continue                                   # the same book line again
            used.add(best)
            out.append(Beat("speech", book[best][1], book[best][0], book=best))
            continue
        out.append(b)
    # The book's lines in the book's order: they keep the places the model gave them, but fill those places in order.
    slots = [i for i, b in enumerate(out) if b.book is not None]
    ordered = sorted((out[i] for i in slots), key=lambda b: b.book)
    for i, b in zip(slots, ordered):
        out[i] = b
    return out


_FILLER = frozenset("the and but for with are was were been its this that you your our his her their them not yes has had "
                    "will would can could should from then there here just now all out about into over than too very".split())


def _content_words(text: str) -> set[str]:
    return {w for w in _plain(text).split() if len(w) > 2 and w not in _FILLER}


def _drop_book_restatements(beats: list[Beat], book: list[tuple[str, str]]) -> list[Beat]:
    """Someone who has just said their book line answers once. The model often delivers the book line and then writes a second
    answer to the same question in its own words ("Captain, the asteroid is confirmed. You are cleared..." then "The contract
    is cleared, Captain. All systems are nominal."), so the player hears the same news twice. A later line by that speaker that
    says mostly what their book line says (3+ shared content words, and most of the shorter line's) goes."""
    said = {(b.speaker, b.book) for b in beats if b.kind == "speech" and b.book is not None}
    lines = [book[i] for _spk, i in said if i is not None and i < len(book)]
    if not lines:
        return beats
    out = []
    for b in beats:
        if b.kind == "speech" and b.book is None and b.speaker != "player":
            mine = _content_words(b.text)
            if any(spk == b.speaker and len(_content_words(line) & mine) >= 3
                   and len(_content_words(line) & mine) / max(1, min(len(_content_words(line)), len(mine))) >= 0.6
                   for spk, line in lines):
                continue
        out.append(b)
    return out


def _fill_book_lines(beats: list[Beat], book_script: str, present_names: list[str], player_names) -> list[Beat]:
    """A book line the model skipped goes back in, right after the book line before it, with the book's own speaker."""
    book = _book_lines(book_script, present_names, player_names)
    beats = _drop_book_restatements(_correct_book_lines(beats, book), book)
    have = [_plain(b.text) for b in beats if b.kind == "speech"]
    out = list(beats)
    last_at = -1
    for spk, line in book:
        key = _plain(line)
        hit = next((i for i, b in enumerate(out) if i > last_at and b.kind == "speech" and key and key in _plain(b.text)), None)
        if hit is not None:
            last_at = hit
            continue
        if key and not any(key in h for h in have):
            at = last_at + 1 if last_at >= 0 else next((i for i, b in enumerate(out) if b.kind == "speech"), len(out))
            out.insert(at, Beat("speech", line, spk))
            last_at = at
    return out


_SAID = r"(?:says|said|asks|asked|replies|replied|adds|added)"


def _drop_sentences_about(text: str, names: list[str]) -> str:
    """Remove sentences, outside quotation marks, that begin with one of `names` (or its first name) as their subject."""
    alts = "|".join(re.escape(x) for n in names for x in {n, n.split()[0]} if x)
    if not alts:
        return text
    subject = re.compile(rf"^\W*(?:the\s+)?(?:{alts})\b[^\"“”]*$", re.I)
    out = []
    for chunk in re.split(r'("[^"]*"|“[^”]*”)', text):
        if chunk.startswith(('"', "“")):
            out.append(chunk)
            continue
        parts = re.split(r"(?<=[.!?])(\s+)", chunk)
        out.append("".join(x for i, x in enumerate(parts) if i % 2 or not subject.match(x)))
    return re.sub(r"[ \t]{2,}", " ", "".join(out)).strip() if "".join(out).strip() != text.strip() else text


def _only_these(beats: list[Beat], only: set, present_names: list[str], narration: bool = False) -> tuple[list[Beat], bool]:
    """Remove lines from people not spoken to: labelled lines (with the sentence leading into one), and quotes written
    into the narration that name one of them. A quote that names nobody stays: there is no telling whose it is.

    `narration`: also drop narration sentences (outside quotation marks) whose subject is one of them ("The Emissary shifts its
    form, its attention on you."): a person the player did not speak to gets no stage business either."""
    others = [n for n in present_names or [] if n and n not in only]
    patterns = []
    for name in others:
        who = f"(?:{re.escape(name)}|{re.escape(name.split()[0])})"
        patterns.append(rf'["“][^"“”]*["”]\s*{who}\s+{_SAID}\b[^.!?"“”]*[.!?]?')
        patterns.append(rf'\b{who}\b[^.!?"“”]{{0,80}}?\b{_SAID}\b\s*[,:]?\s*["“][^"“”]*["”]')
    out: list[Beat] = []
    removed = False
    for b in beats:
        if b.kind == "speech" and b.speaker != "player" and b.speaker not in only:
            removed = True
            if out and out[-1].kind == "narration" and _named_in(b.speaker, out[-1].text):
                out.pop()
            continue
        if b.kind == "narration":
            text = b.text
            for p in patterns:
                text = re.sub(p, "", text)
            if narration and others:
                text = _drop_sentences_about(text, others)
            if text != b.text:
                removed = True
                if not text.strip():
                    continue
                b = Beat("narration", text.strip())
        out.append(b)
    return out, removed


def looks_like_script(beats: list[Beat]) -> bool:
    return any(b.kind == "speech" for b in beats)


def _drop_player_echo(beats: list[Beat], player_action: str) -> list[Beat]:
    """The player's own words given back: copied as a narration line ("Mr. Bell? Can we overtake the asteroid?"), or put in
    someone else's mouth ("Abbott Wilder: Hello, Captain. What's the situation?" after the player asked exactly that). Neither
    is anyone's reply, so both go."""
    act = _plain(player_action)
    if len(act.split()) < 3:
        return beats
    return [b for b in beats if not (b.kind in ("narration", "speech") and b.speaker != "player"
                                     and _close(b.text, player_action) >= (0.85 if b.kind == "narration" else 0.75))]


# A title's full stop ends no sentence: split at "Mr. A?" and a repeated line was only half removed, leaving "A?".
_SENTENCES = re.compile(r"(?<=[.!?])(?<!\bMr\.)(?<!\bMrs\.)(?<!\bMs\.)(?<!\bDr\.)(?<!\bSt\.)(?<!\bLt\.)(?<!\bSgt\.)\s+")
_SMALL_WORDS = frozenset("a an the is are was were and in on at to of now it its".split())


def _words_of(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower().replace("\u2019", "'"))


def _drop_said_again(beats: list[Beat], player_action: str) -> tuple[list[Beat], bool]:
    """Two ways a reply says a thing twice: the player's own line opens with the sentence they just typed (a book line that
    starts the same way), and narration that only restates what someone has just said aloud."""
    typed = {tuple(_words_of(s)) for s in _SENTENCES.split((player_action or "").strip().strip('"'))}
    typed = {t for t in typed if len(t) >= 4}
    out: list[Beat] = []
    spoken: list[str] = []          # words said aloud so far in this reply
    changed = False
    for b in beats:
        if b.kind == "control":
            out.append(b)
            continue
        kept = []
        for sentence in _SENTENCES.split(b.text):
            words = _words_of(sentence)
            if b.kind == "speech" and b.speaker == "player" and tuple(words) in typed:
                changed = True
                continue
            if b.kind == "narration" and len(words) >= 5 and spoken and not re.search(r'["\u201c]', sentence):
                heard = f" {' '.join(spoken)} "
                content = [w for w in words if w not in _SMALL_WORDS]
                run = any(f" {' '.join(words[i:i + 4])} " in heard for i in range(len(words) - 3))
                if run and content and sum(w in spoken for w in content) >= 0.8 * len(content):
                    changed = True
                    continue
            kept.append(sentence)
        if b.kind == "speech":
            spoken += _words_of(b.text)
        if kept:
            text = " ".join(kept)
            out.append(b if text == " ".join(_SENTENCES.split(b.text)) else Beat(b.kind, text, b.speaker, b.book))
    return out, changed


#: A reply's opening sentence that only shows the player turning to the person and waiting ("You look at The Emissary, waiting for
#: its response regarding the knocking."). It adds nothing: the player just did that.
_FILLER_OPENING = re.compile(
    r"^\s*You\s+(?:(?:turn|look|glance|face|direct|shift|lean)\b[^.!?]{0,80}?\b(?:to|at|toward|towards)\b[^.!?]{0,60}?"
    r"|(?:wait|pause|listen|watch)\b[^.!?]{0,60}?)"
    r"(?:,?\s*(?:waiting|awaiting|expecting|listening|watching|hoping|asking|addressing|requesting|appealing|speaking|calling)\b[^.!?]*|\s+for\s+(?:its|his|her|their|an?|the)\s+(?:response|reply|answer)\b[^.!?]*)[.!?]\s*",
    re.I)


def _drop_filler_opening(beats: list[Beat]) -> list[Beat]:
    """Take the 'you turn and wait' sentence off the start of a reply that goes on to say something."""
    if len(beats) < 2 or beats[0].kind != "narration":
        return beats
    m = _FILLER_OPENING.match(beats[0].text)
    if not m:
        return beats
    rest = beats[0].text[m.end():].strip()
    return ([Beat("narration", rest)] if rest else []) + beats[1:]


def _drop_said(beats: list[Beat], said: dict) -> tuple[list[Beat], list[str]]:
    """Take out sentences a person has said before, earlier in the game or earlier in this reply (app/core/said_lines.py)."""
    from app.core.said_lines import plain, sentences, without_said
    seen = {who: set(keys) for who, keys in (said or {}).items()}
    out: list[Beat] = []
    repeated: list[str] = []
    for b in beats:
        if b.kind == "speech" and b.speaker != "player" and b.book is None:
            mine = seen.setdefault(b.speaker, set())
            words = without_said(b.text, mine)
            mine.update(plain(s) for s in sentences(words))
            if words != b.text and plain(words) != plain(b.text):
                repeated.append(b.speaker)
                if not words:
                    continue
                b = Beat("speech", words, b.speaker)
        out.append(b)
    return out, repeated


def render_script_reply(text: str, present_names: list[str], player_names: tuple | list = (), book_script: str = "",
                        player_action: str = "", only: set | None = None, said: dict | None = None,
                        strict_only: bool = False, max_speakers: int | None = None, remote: list | None = None) -> Rendered:
    """`only`: the people the player spoke to. Lines from anyone else are removed (None: everyone may speak). On a turn that plays
    the book's own lines the limit is ignored (the book decides who speaks) unless `strict_only`, which the two lowest stops of the
    improvisation slider set: then `only` already holds the book's own speakers, and nobody else adds lines.

    The player-facing text and the voice map for a reply written in the script format. Unchanged (is_script False)
    when the reply has no speech lines in the format (prose, or a reply with nobody speaking that the model wrote as
    plain lines: those still get their '> ' marks removed)."""
    from app.agents.narrator import _SCRIPT_LINE_RE
    book_player = [m.group("q") for m in _SCRIPT_LINE_RE.finditer(book_script or "")
                   if m.group("pc") or m.group("who").strip().lower() in {p.lower() for p in player_names or () if p}]
    beats = parse_script(text, present_names, player_names, book_player)
    if player_action:
        beats = _drop_player_echo(beats, player_action)
    beats = _drop_filler_opening(beats)
    removed = False
    if only is not None and (not book_script or strict_only):
        beats, removed = _only_these(beats, only, present_names, narration=strict_only)
    if looks_like_script(beats) and book_script:
        beats = _fill_book_lines(beats, book_script, present_names, player_names)
    beats, said_again = _drop_said_again(beats, player_action)
    removed = removed or said_again
    from app.core import stage_checks
    beats, staged = stage_checks.clean_narration(beats, list(remote or []))
    capped = False
    if max_speakers and not book_script and only is None and not stage_checks.startling(
            narration=" ".join(b.text for b in beats if b.kind == "narration")):
        beats, capped = stage_checks.cap_speakers(beats, max_speakers)
    removed = removed or staged or capped
    repeated: list[str] = []
    if said is not None:
        beats, repeated = _drop_said(beats, said)
    if removed or repeated:                               # never fall back to the raw text: it still holds the lines
        rendered = render_beats(beats, player_names)
        rendered.repeated = repeated
        return rendered
    if looks_like_script(beats):
        return render_beats(beats, player_names)
    if any(_NARRATION.match(l) for l in (text or "").splitlines()):
        return Rendered(text=render_beats(beats, player_names).text, forced={}, is_script=True)
    return Rendered(text=text or "")
