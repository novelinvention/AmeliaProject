"""Cast Guide -- the import stage that makes a campaign's characters know
each other.

Why this exists
---------------
Phase 1's playtest failed on fun, not on bugs: a player who knew the book
series found that the characters "were essentially strangers." The engine
already had a place to put that knowledge (an NPC's `known_relationships`,
surfaced by app/agents/npc_agent.py whenever both people are in a scene),
but nothing in the importer ever filled it from the book. The extraction
prompts ask for a one-line personality per NPC and never ask how anyone
relates to anyone. Even the hand-authored gold campaigns carried almost
none (a modern-thriller campaign: 3 relationships across 34 NPCs; its lead's live-in
partner had no entry at all).

This stage fills that gap from the source text itself, after the cast is
final (so it works identically for the chunked and deterministic-hybrid
extraction paths, and for a --from-extracts rebuild):

  1. Deterministic, no LLM: split the page-marked source into short
     passages that keep their page number; build every cast member's
     surface forms (full name, distinctive first/last name, role label);
     index which passages mention whom; attribute quoted dialogue to
     speakers from speech tags.
  2. Deterministic: choose the pairs worth describing (every NPC the
     protagonist deals with, plus NPC pairs who share several passages)
     and assemble an evidence pack per pair -- the passages that show them
     together, favouring ones that talk about shared history, capped to a
     fixed size so a small local model always has the whole pack in view.
  3. One bounded LLM call per pair: read ONLY these numbered passages and
     say how each sees the other, whether they knew each other before the
     story, what they call each other, and what changes later (citing the
     passage number where it changes).
  4. Deterministic validation of every answer: any capitalized word that
     appears in neither the evidence nor the cast list is treated as
     invented and its sentence is removed; a form of address must appear
     inside a line of quoted dialogue in the evidence; passage numbers must
     be real; page citations and chapter gates are computed from the
     passages, never taken from the model; a "knew each other before" claim
     is overruled when the first passage showing them together reads as a
     first meeting.
  5. One bounded LLM call per major NPC ("dossier"): background (who they
     were before the story), voice (how they talk, from their own
     attributed lines) and personality if the extraction left it empty,
     validated the same way.
  6. A report (`_extracts/cast_guide_report.md`) listing what was written,
     what was dropped and why, NPCs still without any relationship, and
     frequently-named people who never made it into the cast.

Everything here is pure Python and has no dependency on
tools/import_adventure.py. The caller injects the LLM transport
(`llm_calls`), so tests can run the whole stage with a fake model and the
importer can reuse its own concurrent, load-balanced dispatch.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prompt_loader import load_prompt  # noqa: E402

_RELATIONSHIP_PROMPT = load_prompt("importer/cast_relationship.txt")
_DOSSIER_PROMPT = load_prompt("importer/cast_dossier.txt")

# A caller-supplied transport: given [(prompt, kwargs), ...] it yields
# (index, raw_text_or_None, exception_or_None) for every item, in any
# order. import_adventure.py adapts its _concurrent_ollama_calls to this.
LLMCalls = Callable[[list[tuple[str, dict]]], Iterable[tuple[int, "str | None", "Exception | None"]]]

# ---------------------------------------------------------------------------
# Tunables (all overridable per call)
# ---------------------------------------------------------------------------

DEFAULT_EVIDENCE_CHARS = 5_000
DEFAULT_MAX_PROTAGONIST_PAIRS = 30
DEFAULT_MAX_PAIRS = 40
DEFAULT_MAX_DOSSIERS = 30
# Two NPCs need to share at least this many passages before their pair is
# worth an LLM call. One shared passage is usually a passing mention.
MIN_SHARED_PASSAGES = 2
# An NPC needs at least this many passages before a dossier call is worth
# it -- below that there is nothing to read that extraction didn't already.
MIN_DOSSIER_PASSAGES = 3

_PASSAGE_TARGET_CHARS = 700
_PASSAGE_MAX_CHARS = 1_200

STANDINGS = (
    "family", "partner", "friend", "mentor", "protege", "ally", "colleague",
    "superior", "subordinate", "rival", "enemy", "acquaintance", "stranger",
)
_STANDING_SYNONYMS = {
    "spouse": "partner", "wife": "partner", "husband": "partner", "lover": "partner",
    "girlfriend": "partner", "boyfriend": "partner", "fiance": "partner",
    "fiancee": "partner", "romantic": "partner",
    "parent": "family", "child": "family", "daughter": "family", "son": "family",
    "father": "family", "mother": "family", "brother": "family", "sister": "family",
    "sibling": "family", "relative": "family", "stepdaughter": "family",
    "stepfather": "family", "uncle": "family", "aunt": "family", "cousin": "family",
    "boss": "superior", "employer": "superior", "commander": "superior",
    "leader": "superior", "master": "superior", "patron": "superior",
    "employee": "subordinate", "servant": "subordinate", "agent": "subordinate",
    "hireling": "subordinate", "student": "protege", "apprentice": "protege",
    "pupil": "protege", "recruit": "protege", "teacher": "mentor",
    "coworker": "colleague", "co-worker": "colleague", "teammate": "colleague",
    "comrade": "ally", "friendly": "friend", "best friend": "friend",
    "foe": "enemy", "antagonist": "enemy", "adversary": "enemy", "opponent": "rival",
    "none": "stranger", "unknown": "stranger", "neutral": "acquaintance",
}

# Words that, in a passage, suggest it says something about two people's
# shared past or standing -- the passages most worth a small model's
# limited attention. Lowercase, matched on word boundaries.
_HISTORY_CUES = (
    "years", "ago", "used to", "remember", "remembered", "first met", "old friend",
    "known him", "known her", "knew him", "knew her", "grew up", "childhood",
    "recruited", "trained", "taught", "raised", "married", "wife", "husband",
    "daughter", "son", "mother", "father", "brother", "sister", "uncle", "aunt",
    "cousin", "niece", "nephew", "fiancé", "fiance", "lover", "girlfriend",
    "boyfriend", "partner", "friend", "friends", "mentor", "boss", "owed", "debt",
    "saved", "betrayed", "hated", "loved", "trusted", "trust", "together",
    "since", "back when", "once again", "always", "family",
)
_HISTORY_CUE_RE = re.compile(
    r"\b(?:" + "|".join(re.escape(c) for c in sorted(_HISTORY_CUES, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)
# Wording that marks two people meeting for the first time. Used to
# overrule a model's "they knew each other before" claim, never to invent
# one.
_FIRST_MEETING_RE = re.compile(
    r"\b(?:introduc\w*|never met|who are you|my name is|i am called|"
    r"pleased to meet|nice to meet|haven['’]t met|don['’]t know you|do i know you)\b",
    re.IGNORECASE,
)
# A speaker introducing themselves by name at the start of a line of
# dialogue ("I am Corvin, castellan of Harrow") -- case-sensitive on the
# name, so "I am tired" never counts.
_SELF_INTRO_RE = re.compile(r"[“\"]\s*(?:I am|I['’]m|They call me|Call me|The name['’]s)\s+[A-Z][a-z]")
# The narration saying outright that people go back a long way ("All the
# faces were familiar... All were old friends", a modern-thriller campaign p. 84).
# Narrow on purpose: it only ever flips "just met" to "knew each other".
_FAMILIAR_RE = re.compile(
    r"\b(?:old (?:friends?|comrades?|colleagues?|acquaintances?|partners?)|"
    r"faces were familiar|familiar faces?|"
    r"(?:had |have )?known (?:him|her|them|each other|one another) (?:for|since|all (?:his|her|their))|"
    r"(?:years|decades) of (?:friendship|service|working together)|"
    r"worked (?:together|with (?:him|her|them)) for (?:years|decades|a long time))\b",
    re.IGNORECASE,
)

_SPEECH_VERBS = (
    "said", "says", "asked", "asks", "replied", "answered", "whispered", "shouted",
    "muttered", "murmured", "growled", "snapped", "rasped", "hissed", "called",
    "added", "continued", "grunted", "laughed", "sighed", "cried", "yelled",
    "barked", "demanded", "insisted", "admitted", "explained", "repeated",
    "interrupted", "declared", "began", "went on", "told", "warned", "agreed",
    "offered", "suggested", "whispers", "shouts", "mutters", "snarled", "drawled",
)
_SPEECH_VERB_ALT = "|".join(re.escape(v) for v in sorted(_SPEECH_VERBS, key=len, reverse=True))
_QUOTE_SPAN_RE = re.compile(r"“([^”]{2,600})”|\"([^\"\n]{2,600})\"")

# Honorifics and titles stripped from a name before its distinctive
# forms are built ("King Ivardra" -> "Ivardra").
_TITLE_WORDS = {
    "the", "a", "an", "king", "queen", "prince", "princess", "lord", "lady", "sir",
    "dame", "castellan", "captain", "commander", "general", "colonel", "major",
    "lieutenant", "sergeant", "corporal", "private", "agent", "director", "deputy",
    "president", "vice", "senator", "governor", "mayor", "dr", "dr.", "doctor",
    "mr", "mr.", "mrs", "mrs.", "ms", "ms.", "miss", "master", "mistress", "father",
    "brother", "sister", "saint", "st", "st.", "chief", "officer", "detective",
    "professor", "judge", "baron", "baroness", "count", "countess", "duke",
    "duchess", "earl", "emperor", "empress", "sheriff", "admiral", "madam",
    "majesty", "highness", "excellency", "lordship", "ladyship", "grace", "sire",
}
# Head nouns that make a name a role label rather than a person's name:
# "Harrow Town Guard" is a guard (match "town guard", never "Harrow"), while
# "Ulensa Ivusa" is a person whose surname happens to be a common word.
_ROLE_NOUNS = {
    "man", "men", "woman", "women", "boy", "girl", "child", "kid", "lad", "lass",
    "guard", "guards", "guardsman", "soldier", "soldiers", "officer", "sentry", "watchman",
    "innkeeper", "barkeep", "bartender", "tavernkeeper", "landlord", "landlady", "host",
    "merchant", "trader", "shopkeeper", "vendor", "peddler", "smith", "blacksmith",
    "miller", "farmer", "peasant", "fisherman", "ferryman", "boatman", "sailor",
    "priest", "priestess", "monk", "nun", "cleric", "healer", "physician", "surgeon",
    "servant", "maid", "butler", "steward", "page", "squire", "knight", "noble",
    "courtier", "herald", "messenger", "courier", "driver", "pilot", "captain",
    "sergeant", "commander", "agent", "analyst", "operative", "technician", "clerk",
    "doctor", "nurse", "scientist", "engineer", "mechanic", "hacker", "reporter",
    "thug", "thugs", "bandit", "bandits", "brigand", "robber", "thief", "assassin",
    "killer", "hunter", "mercenary", "henchman", "bodyguard", "stranger", "traveler",
    "traveller", "wanderer", "beggar", "drunk", "old-timer", "elder", "chief", "leader",
    "villager", "villagers", "townsman", "townsfolk", "citizen", "witness", "prisoner",
    "captive", "hostage", "creature", "beast", "monster", "wraith", "wolf", "dragon",
    "ghost", "spirit", "witch", "wizard", "sorcerer", "sorceress", "mage", "hermit",
    "patrol", "crew", "gang", "mob", "crowd", "bystander", "passenger", "stewardess",
    "attendant", "receptionist", "secretary", "aide", "assistant", "president",
}

# Titles that, stripped from a name ("King Ivardra"), give a speech-tag
# form for that person alone ("...," said the king) -- used only for
# dialogue attribution, and only when exactly one cast member carries it.
_SPEAKER_TITLES = {
    "king", "queen", "prince", "princess", "lord", "lady", "castellan", "captain",
    "commander", "general", "colonel", "major", "lieutenant", "sergeant", "director",
    "president", "senator", "governor", "mayor", "doctor", "professor", "judge",
    "baron", "baroness", "count", "countess", "duke", "duchess", "emperor", "empress",
    "sheriff", "admiral", "chief", "detective",
}
# Capitalized words that are never a name on their own. Closed-class words
# only (pronouns, determiners, conjunctions, discourse words, calendar
# words); content words are handled by the "appears in the evidence" rule.
_GENERIC_CAPS = {
    "i", "i'm", "i'd", "i'll", "i've", "a", "an", "the", "he", "she", "it", "they",
    "we", "you", "his", "her", "its", "their", "our", "your", "my", "me", "him",
    "them", "us", "this", "that", "these", "those", "there", "here", "then", "now",
    "and", "but", "or", "nor", "so", "yet", "for", "if", "when", "while", "after",
    "before", "since", "because", "although", "though", "as", "at", "by", "in",
    "on", "of", "to", "with", "from", "into", "onto", "over", "under", "both",
    "each", "every", "all", "some", "any", "no", "not", "one", "two", "three",
    "four", "five", "six", "seven", "eight", "nine", "ten", "first", "second",
    "third", "last", "later", "earlier", "once", "still", "even", "also", "only",
    "yes", "no", "oh", "ah", "well", "who", "what", "where", "why", "how", "which",
    "whom", "whose", "do", "does", "did", "is", "are", "was", "were", "be", "been",
    "has", "have", "had", "will", "would", "can", "could", "should", "may",
    "might", "must", "shall", "let", "unlike", "like", "throughout", "during",
    "despite", "instead", "together", "neither", "either", "other", "another",
    "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december", "christmas", "god",
}

# Ordinary words a model reaches for when describing how someone talks or
# behaves. A capitalized one opening a sentence ("Blunt and profane.") is
# not a name; the book's own lowercase vocabulary covers most of these, and
# this list covers the rest for a book that never happens to use them.
_DESCRIPTIVE_WORDS = set("""
terse clipped curt laconic brusque blunt gruff dry wry sardonic sarcastic ironic
formal informal polite courteous stiff measured calm cool cold warm gentle soft
quiet loud booming shrill nasal hoarse husky rasping gravelly smooth silky
deliberate careful precise exact fussy pedantic plain simple crude coarse vulgar
profane foul colorful colourful florid flowery ornate eloquent articulate verbose
wordy rambling chatty talkative taciturn reticent guarded evasive cagey secretive
direct frank candid honest earnest sincere blunt tactless diplomatic smooth
flattering obsequious servile deferential respectful insolent rude arrogant proud
haughty imperious commanding authoritative bossy domineering timid shy nervous
anxious fearful frightened terrified stammering hesitant halting uncertain
confident assured cocky brash bold brave reckless impulsive hot-tempered
quick-tempered irritable testy prickly short-tempered patient impatient weary
tired cynical jaded bitter resentful sullen morose gloomy grim dour stern severe
harsh cruel ruthless cold-blooded callous cunning sly shrewd clever wily crafty
calculating manipulative scheming ambitious greedy vain pompous loyal devoted
faithful dutiful protective fierce stubborn obstinate pragmatic practical
competent capable efficient professional disciplined methodical meticulous
cheerful jovial jolly genial affable friendly kind kindly generous warm-hearted
humorous witty playful teasing mocking scornful contemptuous dismissive
condescending patronizing sneering bored detached aloof distant reserved
private lonely grieving sad melancholy wistful dreamy idealistic naive innocent
young old elderly aging drunk sober pious devout superstitious rational skeptical
sceptical suspicious wary watchful alert tense strained urgent hurried breathless
slow fast rapid staccato short long lyrical poetic musical archaic courtly
military soldierly clinical technical academic scholarly bureaucratic official
folksy rustic provincial streetwise tough hard soft-spoken well-spoken plainspoken
outspoken foul-mouthed mild-mannered even-tempered level-headed mercurial moody
volatile unpredictable erratic intense passionate emotional stoic impassive
unflappable composed collected restrained controlled hesitates rarely often never
speaks talks uses calls addresses swears curses jokes mutters drops favors
favours prefers avoids refers answers asks orders commands questions teases
runs serves owns leads works rules keeps holds manages lives heads oversees
guards protects hunts trades sells teaches trains advises reports handles
fights hides fears wants loves hates trusts distrusts resents admires obeys
follows knows hires pays owes employs raised born married widowed orphaned
retired former formerly currently once
views regards sees considers treats respects admires despises tolerates suspects
doubts relies depends values pities mocks taunts threatens blames envies needs
likes dislikes defers answers reports assists helps aids warns saves rescues
recruits recruited meets met first initially eventually ultimately gradually
increasingly grudgingly reluctantly openly secretly privately publicly deeply
clearly genuinely especially mostly largely mainly partly fully completely
immediately quickly briefly soon afterward afterwards subsequently previously
originally meanwhile whereas relationship relations partner ally enemy rival
friend friends colleague colleagues superior subordinate boss mentor protege
protégé employer employee acquaintance stranger strangers
""".split())

# An adverb built on an adjective ("Initially", "Grudgingly", "Reluctantly")
# is an ordinary word in any position, whether or not the book happens to
# use it: no name has this shape.
_ADVERB_RE = re.compile(
    r"^[a-z]{3,}(?:al|ful|ous|ive|ent|ant|ic|less|ing|ed|ate|ible|able|ish|ary|ward)ly$"
)

# ---------------------------------------------------------------------------
# Source text -> passages
# ---------------------------------------------------------------------------

_PAGE_LINE_RE = re.compile(r"^\[PAGE (\d+)\]\s*$")
_TERMINAL_END_RE = re.compile(r"[.!?:”\"’'…)\]]\s*$")
_OPEN_QUOTE_START_RE = re.compile(r"^\s*[“\"‘]")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?”\"])\s+(?=[“\"A-Z])")


@dataclass(frozen=True)
class Passage:
    """A short, contiguous run of source text with the page it starts on.
    `idx` is its position in reading order (0-based). `narration` is the
    same text with quoted speech blanked out -- tracked across the whole
    paragraph, since a long speech often runs past a passage boundary."""
    idx: int
    page: int | None
    text: str
    narration: str = field(default="", compare=False)


def _quoted_segments(passage: Passage) -> list[str]:
    """The passage's quoted speech, one string per stretch -- read off the
    narration mask, so a speech still open at the passage's end counts."""
    if not passage.narration or len(passage.narration) != len(passage.text):
        return [(m.group(1) or m.group(2) or "").strip() for m in _QUOTE_SPAN_RE.finditer(passage.text)]
    chars = [t if (n == " " and t != "\n") else "\n" for t, n in zip(passage.text, passage.narration)]
    return [seg.strip(" “”\"") for seg in "".join(chars).split("\n") if seg.strip(" “”\"")]


def _mask_quotes(text: str, inside: bool = False) -> tuple[str, bool]:
    """`text` with every character inside double quotes (the marks too)
    replaced by a space, and whether a quote is still open at the end."""
    out: list[str] = []
    for ch in text:
        if ch == "“":
            inside = True
            out.append(" ")
        elif ch == "”":
            inside = False
            out.append(" ")
        elif ch == '"':
            inside = not inside
            out.append(" ")
        else:
            out.append(" " if inside and ch != "\n" else ch)
    return "".join(out), inside


def _paragraphs_from_lines(lines: list[tuple[str, int | None]]) -> list[tuple[str, int | None]]:
    """Rebuild paragraphs from hard-wrapped PDF lines.

    pdfplumber (the importer's PDF reader) returns one text line per
    printed line, with no blank line between paragraphs, so paragraph
    breaks have to be inferred: a new paragraph starts after a blank line,
    after a noticeably short line that ends a sentence, or at a line that
    opens with a quote mark when the line before ended a sentence (the
    usual shape of alternating dialogue). A paragraph keeps the page of
    its first line. Blank-line-separated plain text passes through the
    same rule unchanged.
    """
    lengths = sorted(len(t) for t, _ in lines if t.strip())
    typical = lengths[int(len(lengths) * 0.75)] if lengths else 80
    short_cutoff = max(20, int(typical * 0.8))

    paragraphs: list[tuple[str, int | None]] = []
    buf: list[str] = []
    buf_page: int | None = None
    prev = ""

    def flush() -> None:
        nonlocal buf, buf_page
        if buf:
            text = " ".join(buf)
            text = re.sub(r"(\w)- (\w)", r"\1\2", text)  # re-join a word hyphenated across lines
            text = re.sub(r"\s+", " ", text).strip()
            if text:
                paragraphs.append((text, buf_page))
        buf, buf_page = [], None

    for raw, page in lines:
        line = raw.strip()
        if not line:
            flush()
            prev = ""
            continue
        breaks = False
        if prev:
            ended = bool(_TERMINAL_END_RE.search(prev))
            if ended and len(prev) < short_cutoff:
                breaks = True
            elif ended and _OPEN_QUOTE_START_RE.match(line):
                breaks = True
        if breaks:
            flush()
        if not buf:
            buf_page = page
        buf.append(line)
        prev = line
    flush()
    return paragraphs


def _split_long(text: str, max_chars: int, target_chars: int = _PASSAGE_TARGET_CHARS) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    pieces: list[str] = []
    cur = ""
    for sent in _SENTENCE_SPLIT_RE.split(text):
        if cur and len(cur) + 1 + len(sent) > target_chars:
            pieces.append(cur)
            cur = sent
        else:
            cur = f"{cur} {sent}".strip()
        while len(cur) > max_chars:  # a "sentence" with no terminal punctuation
            pieces.append(cur[:max_chars])
            cur = cur[max_chars:]
    if cur:
        pieces.append(cur)
    return pieces


def split_passages(source_text: str, target_chars: int = _PASSAGE_TARGET_CHARS,
                   max_chars: int = _PASSAGE_MAX_CHARS) -> list[Passage]:
    """Split page-marked source text (`[PAGE N]` marker lines, as written by
    the importer's own loaders) into ~`target_chars` passages in reading
    order. Short paragraphs are grouped; an oversized paragraph is split at
    sentence boundaries so no passage exceeds `max_chars`."""
    lines: list[tuple[str, int | None]] = []
    page: int | None = None
    for raw in (source_text or "").splitlines():
        m = _PAGE_LINE_RE.match(raw.strip())
        if m:
            page = int(m.group(1))
            continue
        lines.append((raw, page))

    passages: list[Passage] = []
    cur_text = cur_narr = ""
    cur_page: int | None = None
    inside = False
    for para, para_page in _paragraphs_from_lines(lines):
        # A quote never stays open into the next paragraph -- a speech that
        # does continue opens the new paragraph with its own mark -- except
        # into a "paragraph" that opens in lowercase: that is the same one,
        # cut by a page break ("...The king, of" / "course, would be...").
        if not para.lstrip()[:1].islower():
            inside = False
        for piece in _split_long(para, max_chars, target_chars):
            narr, inside = _mask_quotes(piece, inside)
            if cur_text and len(cur_text) + 1 + len(piece) > target_chars:
                passages.append(Passage(len(passages), cur_page, cur_text, cur_narr))
                cur_text, cur_narr, cur_page = "", "", None
            if not cur_text:
                cur_page = para_page
                cur_text, cur_narr = piece, narr
            else:
                cur_text, cur_narr = f"{cur_text}\n{piece}", f"{cur_narr}\n{narr}"
    if cur_text:
        passages.append(Passage(len(passages), cur_page, cur_text, cur_narr))
    return passages


# ---------------------------------------------------------------------------
# Cast and surface forms
# ---------------------------------------------------------------------------

@dataclass
class CastMember:
    """One person in the campaign, with every surface form the source uses
    for them. `proper_forms` match case-sensitively as whole words ("Reed",
    "Sam Reed"); `role_forms` are lowercase common-noun labels matched
    case-insensitively ("innkeeper", "pockmarked man")."""
    name: str
    npc: dict | None
    is_protagonist: bool = False
    proper_forms: list[str] = field(default_factory=list)
    role_forms: list[str] = field(default_factory=list)
    speaker_forms: list[str] = field(default_factory=list)
    _pattern: re.Pattern | None = field(default=None, repr=False)
    _role_pattern: re.Pattern | None = field(default=None, repr=False)

    def compile(self) -> None:
        if self.proper_forms:
            alt = "|".join(re.escape(f) for f in sorted(set(self.proper_forms), key=len, reverse=True))
            self._pattern = re.compile(rf"(?<![\w’'-])(?:{alt})(?![\w-])")
        if self.role_forms:
            alt = "|".join(re.escape(f) for f in sorted(set(self.role_forms), key=len, reverse=True))
            self._role_pattern = re.compile(rf"\b(?:{alt})s?\b", re.IGNORECASE)

    def mentioned_in(self, text: str) -> bool:
        return bool(
            (self._pattern and self._pattern.search(text))
            or (self._role_pattern and self._role_pattern.search(text))
        )

    def speaker_alternation(self) -> str:
        """Regex alternation matching this member as the subject of a speech
        tag: a proper form, or "the <role form>"."""
        alts = [re.escape(f) for f in sorted(set(self.proper_forms), key=len, reverse=True)]
        labels = set(self.role_forms) | set(self.speaker_forms)
        alts += [r"[Tt]he " + re.escape(f) for f in sorted(labels, key=len, reverse=True)]
        return "|".join(alts)


def _appears_lowercase(word: str, plain_text: str) -> bool:
    """True if `word` also occurs in lowercase somewhere in the source --
    the signal that a capitalized token is an ordinary word that happened
    to open a sentence ("Rose" vs "rose"), not a name. A real proper noun
    essentially never appears in lowercase in running prose."""
    low = word.lower()
    if low == word:
        return True
    return re.search(rf"(?<![\w’'-]){re.escape(low)}(?![\w-])", plain_text) is not None


def _name_core_tokens(name: str) -> tuple[list[str], list[str]]:
    """(core name tokens, stripped leading title words)."""
    name = re.sub(r"\s*\(.*?\)\s*", " ", name)
    name = name.split(",")[0]
    name = re.split(r"\s+(?:of|from|the)\s+", name, maxsplit=1)[0] if " " in name.strip() else name
    tokens = [t for t in re.split(r"\s+", name.strip()) if t]
    titles: list[str] = []
    while tokens and tokens[0].lower().strip(".") in _TITLE_WORDS:
        titles.append(tokens[0].lower().strip("."))
        tokens = tokens[1:]
    return tokens, titles


def build_cast(campaign: dict, passages: list[Passage]) -> list[CastMember]:
    """Every NPC in the campaign as a CastMember, plus the protagonist.

    A protagonist-alias record (tools/import_adventure.py's
    consolidate_protagonist_aliases marks the protagonist's pre-reveal
    names with `is_protagonist_alias`) contributes its forms to the
    protagonist rather than becoming a separate person. A single-word form
    shared by two cast members (the Jones family's surname) is dropped from
    both -- it can't tell them apart -- while each member's full name still
    matches.
    """
    plain = "\n".join(p.text for p in passages)
    protagonist = str(campaign.get("protagonist_name") or "").strip()
    members: list[CastMember] = []
    by_name: dict[str, CastMember] = {}
    alias_records: list[dict] = []

    for npc in campaign.get("npcs") or []:
        name = str(npc.get("name") or "").strip()
        if not name:
            continue
        if npc.get("is_protagonist_alias"):
            alias_records.append(npc)
            continue
        if name in by_name:
            continue
        member = CastMember(name=name, npc=npc, is_protagonist=(name == protagonist))
        members.append(member)
        by_name[name] = member

    if protagonist and protagonist not in by_name:
        member = CastMember(name=protagonist, npc=None, is_protagonist=True)
        members.append(member)
        by_name[protagonist] = member

    def add_forms(member: CastMember, raw_name: str) -> None:
        tokens, titles = _name_core_tokens(raw_name)
        member.speaker_forms.extend(t for t in titles if t in _SPEAKER_TITLES)
        if not tokens:
            return
        proper = [t for t in tokens if t[:1].isupper() and not _appears_lowercase(t, plain)]
        head = tokens[-1]
        head_is_role = head.lower().strip(".") in _ROLE_NOUNS
        led_by_article = raw_name.strip().lower().startswith(("the ", "a ", "an "))
        if proper and not head_is_role and not led_by_article:
            core = " ".join(tokens)
            member.proper_forms.append(core)
            stripped_full = raw_name.strip()
            if stripped_full != core and stripped_full[:1].isupper() and not stripped_full.lower().startswith("the "):
                member.proper_forms.append(stripped_full)
            for tok in proper:
                if len(tok) >= 3:
                    member.proper_forms.append(tok)
        else:
            # Role label: the longest trailing run of common words ("the
            # pockmarked man" -> "pockmarked man", "Harrow Town Guard" ->
            # "town guard").
            trailing: list[str] = []
            for tok in reversed(tokens):
                if _appears_lowercase(tok, plain) or tok.lower() == tok:
                    trailing.insert(0, tok.lower())
                else:
                    break
            if trailing:
                member.role_forms.append(" ".join(trailing))

    for member in members:
        add_forms(member, member.name)
        for alias in (member.npc or {}).get("aliases") or []:
            add_forms(member, str(alias))
    prot_member = by_name.get(protagonist)
    if prot_member:
        for rec in alias_records:
            add_forms(prot_member, str(rec.get("name") or ""))

    # Drop single-word forms and speaker titles that more than one member
    # claims -- they can't tell those people apart.
    owners: dict[str, set[str]] = {}
    title_owners: dict[str, set[str]] = {}
    for member in members:
        for form in member.proper_forms:
            if " " not in form:
                owners.setdefault(form, set()).add(member.name)
        for title in member.speaker_forms:
            title_owners.setdefault(title, set()).add(member.name)
    shared = {form for form, names in owners.items() if len(names) > 1}
    shared_titles = {t for t, names in title_owners.items() if len(names) > 1}
    role_labels = {f for m in members for f in m.role_forms}
    for member in members:
        member.proper_forms = [f for f in dict.fromkeys(member.proper_forms) if f not in shared]
        member.role_forms = list(dict.fromkeys(member.role_forms))
        member.speaker_forms = [
            t for t in dict.fromkeys(member.speaker_forms)
            if t not in shared_titles and t not in role_labels
        ]
        member.compile()
    return members


# ---------------------------------------------------------------------------
# Mention index and dialogue attribution
# ---------------------------------------------------------------------------

@dataclass
class CastIndex:
    passages: list[Passage]
    cast: list[CastMember]
    mentions: dict[str, list[int]]           # member name -> passage idxs, reading order
    by_passage: list[set[str]]               # passage idx -> member names
    spoken: dict[str, list[tuple[int, str]]]  # member name -> [(passage idx, line)]
    plain_text: str
    lower_vocab: set[str] = field(default_factory=set)  # words the book uses in lowercase

    @property
    def protagonist(self) -> CastMember | None:
        return next((m for m in self.cast if m.is_protagonist), None)

    def speaks_in(self, name: str, passage: Passage) -> bool:
        return any(i == passage.idx for i, _line in self.spoken.get(name, []))

    def on_stage(self, name: str, passage: Passage) -> bool:
        """Present in the scene, not just talked about: named in the
        narration (outside quoted speech), speaking a line, or spoken TO
        by name ("Ulorric, Lord Segelen, stay and give him...")."""
        member = self.member(name)
        if member is None:
            return False
        if member.mentioned_in(passage.narration or passage.text) or self.speaks_in(name, passage):
            return True
        forms = sorted(set(member.proper_forms), key=len, reverse=True)
        if not forms:
            return False
        vocative = re.compile(
            rf"(?:^|[.!?;:—–]\s+|,\s*)(?:{'|'.join(re.escape(f) for f in forms)})\s*(?:[,!?.;:—–]|$)")
        return any(vocative.search(span) for span in _quoted_segments(passage))

    def face_to_face(self, a: str, b: str, passage: Passage) -> bool:
        """The stricter test, for when no one has said where two people
        meet: both named in one sentence of narration ("Alden ... saw the
        misshapen figure of the wraith"), or one speaking while the other
        is on stage. Being named in the same room's narration is not
        enough (the wraith's fangs, described from the miller's scars)."""
        ma, mb = self.member(a), self.member(b)
        if ma is None or mb is None:
            return False
        if self.speaks_in(a, passage) and self.on_stage(b, passage):
            return True
        if self.speaks_in(b, passage) and self.on_stage(a, passage):
            return True
        narration = passage.narration or passage.text
        return any(ma.mentioned_in(sent) and mb.mentioned_in(sent)
                   for sent in re.split(r"(?<=[.!?])\s+|\n", narration))

    def member(self, name: str) -> CastMember | None:
        return next((m for m in self.cast if m.name == name), None)


def attribute_dialogue(passage: Passage, cast: list[CastMember]) -> list[tuple[str, str]]:
    """(speaker name, line) for every quoted line in `passage` whose speech
    tag names exactly one cast member right next to the quote: `"...,"
    said Corvin`, `"..." Corvin said`, or `Corvin said, "..."`. A line
    whose tag is a pronoun, or names nobody in the cast, is skipped rather
    than guessed."""
    text = passage.text
    out: list[tuple[str, str]] = []
    for m in _QUOTE_SPAN_RE.finditer(text):
        line = (m.group(1) or m.group(2) or "").strip()
        if len(line) < 2:
            continue
        # A speech tag belongs to the paragraph its quote is in -- never
        # read "Tomas laughed." opening the NEXT paragraph as a tag.
        after = text[m.end(): m.end() + 70].split("\n", 1)[0]
        before = text[max(0, m.start() - 70): m.start()].rsplit("\n", 1)[-1]
        speakers: set[str] = set()
        for member in cast:
            alt = member.speaker_alternation()
            if not alt:
                continue
            if (re.match(rf"^[\s,]*(?:{_SPEECH_VERB_ALT})\s+(?:{alt})\b", after)
                    or re.match(rf"^[\s,]*(?:{alt})\s+(?:{_SPEECH_VERB_ALT})\b", after)
                    or re.search(rf"\b(?:{alt})\s+(?:{_SPEECH_VERB_ALT})[\s,:]*$", before)):
                speakers.add(member.name)
        if len(speakers) == 1:
            out.append((speakers.pop(), line))
    return out


def build_index(campaign: dict, source_text: str,
                passage_chars: int = _PASSAGE_TARGET_CHARS) -> CastIndex:
    passages = split_passages(source_text, passage_chars, max(passage_chars * 12 // 7, passage_chars + 100))
    cast = build_cast(campaign, passages)
    mentions: dict[str, list[int]] = {m.name: [] for m in cast}
    by_passage: list[set[str]] = []
    spoken: dict[str, list[tuple[int, str]]] = {m.name: [] for m in cast}
    for p in passages:
        here = {m.name for m in cast if m.mentioned_in(p.text)}
        by_passage.append(here)
        for name in here:
            mentions[name].append(p.idx)
        for speaker, line in attribute_dialogue(p, cast):
            spoken[speaker].append((p.idx, line))
    plain = "\n".join(p.text for p in passages)
    return CastIndex(
        passages=passages, cast=cast, mentions=mentions, by_passage=by_passage,
        spoken=spoken, plain_text=plain,
        lower_vocab=_lower_words(plain) | (_campaign_vocab(campaign) - _name_words(cast)),
    )


def _name_words(cast: list[CastMember]) -> set[str]:
    return {w.lower() for m in cast for form in m.proper_forms for w in re.findall(r"[\w’'-]+", form)}


def _lower_words(text: str) -> set[str]:
    return set(re.findall(r"(?<![\w’'-])[a-z][a-z’'-]+(?!\w)", text))


def _campaign_vocab(campaign: dict) -> set[str]:
    """Words the campaign's own prose uses in lowercase. The same rule as
    the book's: a name is never written in lowercase in running prose, so
    these are ordinary words -- and a short story's few pages alone don't
    know "initially" or "views". Only prose counts: a string with no space
    is an id or a label, and machine tokens ("npc_conversation:corvin",
    "halordra_kitchen") yield nothing. The caller also removes cast names."""
    words: set[str] = set()

    def walk(obj: Any) -> None:
        if isinstance(obj, str):
            if " " in obj.strip():
                words.update(re.findall(r"(?<![\w’'\-:/.])[a-z][a-z’'-]+(?![\w:/])", obj))
        elif isinstance(obj, dict):
            for value in obj.values():
                walk(value)
        elif isinstance(obj, list):
            for value in obj:
                walk(value)

    walk(campaign)
    return words


# ---------------------------------------------------------------------------
# Pair selection and evidence packs
# ---------------------------------------------------------------------------

@dataclass
class PairCandidate:
    a: str                 # the NPC whose view is described first
    b: str
    shared: list[int]      # passages mentioning both
    near: int              # passages where one appears right next to a passage with the other
    score: float
    is_protagonist_pair: bool = False


def select_pairs(
    index: CastIndex,
    max_protagonist_pairs: int = DEFAULT_MAX_PROTAGONIST_PAIRS,
    max_pairs: int = DEFAULT_MAX_PAIRS,
    min_shared: int = MIN_SHARED_PASSAGES,
) -> list[PairCandidate]:
    """Protagonist pairs first (every NPC with at least two passages, most-
    mentioned first), then NPC-NPC pairs that share at least `min_shared`
    passages, strongest first.

    A protagonist pair doesn't require the protagonist to be NAMED in the
    same passage: story-mode sources follow the protagonist, so nearly
    every scene an NPC appears in is a scene with them, while their name
    is often replaced by "he" for pages at a time.
    """
    prot = index.protagonist
    pairs: list[PairCandidate] = []
    if prot:
        prot_set = set(index.mentions.get(prot.name, []))
        cands = []
        for m in index.cast:
            if m.is_protagonist:
                continue
            idxs = index.mentions.get(m.name, [])
            if len(idxs) < 2:
                continue
            shared = [i for i in idxs if i in prot_set]
            cands.append(PairCandidate(
                a=m.name, b=prot.name, shared=shared, near=len(idxs),
                score=len(idxs) + 2 * len(shared), is_protagonist_pair=True,
            ))
        cands.sort(key=lambda c: (-c.score, c.a))
        pairs.extend(cands[:max_protagonist_pairs])

    others = [m for m in index.cast if not m.is_protagonist]
    cands = []
    for i, m1 in enumerate(others):
        s1 = set(index.mentions.get(m1.name, []))
        if not s1:
            continue
        for m2 in others[i + 1:]:
            s2 = set(index.mentions.get(m2.name, []))
            shared = sorted(s1 & s2)
            if len(shared) < min_shared:
                continue
            near = sum(1 for x in s1 if (x - 1) in s2 or (x + 1) in s2)
            cands.append(PairCandidate(
                a=m1.name, b=m2.name, shared=shared, near=near,
                score=3 * len(shared) + 0.5 * near,
            ))
    cands.sort(key=lambda c: (-c.score, c.a, c.b))
    pairs.extend(cands[:max_pairs])
    return pairs


def _passage_priority(p: Passage) -> int:
    score = 0
    if _HISTORY_CUE_RE.search(p.text):
        score += 3
    if "“" in p.text or '"' in p.text:
        score += 2
    return score


def build_evidence(
    index: CastIndex, candidates: list[int], budget_chars: int = DEFAULT_EVIDENCE_CHARS,
    always_first: int = 2, must_include: Iterable[int] = (), prefer: Iterable[int] = (),
) -> list[Passage]:
    """Pick passages from `candidates` (passage idxs) that fit in
    `budget_chars`: first `must_include` (for a protagonist pair, the
    first passages naming both and the first where they are face to face),
    then the first `always_first` candidates, then the rest -- those in
    `prefer` first (for a protagonist pair, passages naming both), then by
    priority (shared-history wording, dialogue). Returned in reading order."""
    preferred = set(prefer)
    ordered = sorted(dict.fromkeys(list(candidates) + list(must_include)))
    if not ordered:
        return []
    chosen: list[int] = []
    used = 0

    def take(i: int) -> bool:
        nonlocal used
        size = len(index.passages[i].text) + 16
        if i in chosen or used + size > budget_chars:
            return False
        chosen.append(i)
        used += size
        return True

    for i in list(must_include) + ordered[:always_first]:
        take(i)
    rest = sorted(ordered[always_first:],
                  key=lambda i: (i not in preferred, -_passage_priority(index.passages[i]), i))
    for i in rest:
        take(i)
    return [index.passages[i] for i in sorted(chosen)]


def render_passages(passages: list[Passage]) -> tuple[str, dict[int, Passage]]:
    numbered: dict[int, Passage] = {}
    lines = []
    for n, p in enumerate(passages, 1):
        numbered[n] = p
        where = f"p. {p.page}" if p.page is not None else f"passage {p.idx + 1}"
        lines.append(f"[{n}] ({where}) {p.text}")
    return "\n\n".join(lines), numbered


def _cite(passages: Iterable[Passage]) -> str:
    pages = sorted({p.page for p in passages if p.page is not None})
    if pages:
        return ", ".join(f"p. {pg}" for pg in pages[:6])
    idxs = sorted({p.idx + 1 for p in passages})
    return ", ".join(f"passage {i}" for i in idxs[:6])


# ---------------------------------------------------------------------------
# Chapter gating
# ---------------------------------------------------------------------------

def build_chapter_resolver(
    chapter_ranges: list[dict] | None,
    final_chapters: list[str] | None,
    renames: dict[str, str] | None = None,
) -> Callable[[int | None], str | None]:
    """page -> the campaign's own chapter title for that page, or None.

    `chapter_ranges` are the importer's detect_chapters output
    ([{title, start_page, ...}]) saved at extraction time; the campaign's
    final `chapters` list may have retitled some of them
    (synthesize_chapter_titles records old -> new in `renames`) or dropped
    some. A page whose detected chapter didn't survive falls back to the
    nearest earlier one that did -- never to a later one, which could
    unlock something early.
    """
    final = [str(c) for c in (final_chapters or [])]
    if not chapter_ranges or not final:
        return lambda page: None
    renames = renames or {}
    by_norm = {_norm_title(t): t for t in final}
    ranges = sorted(
        (r for r in chapter_ranges if isinstance(r, dict) and r.get("start_page") is not None),
        key=lambda r: int(r["start_page"]),
    )

    def resolve(page: int | None) -> str | None:
        if page is None:
            return None
        pos = -1
        for i, r in enumerate(ranges):
            if int(r["start_page"]) <= page:
                pos = i
            else:
                break
        while pos >= 0:
            title = str(ranges[pos].get("title") or "")
            title = renames.get(title, title)
            hit = by_norm.get(_norm_title(title))
            if hit:
                return hit
            pos -= 1
        return None

    return resolve


_NUMBER_WORDS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
    "fifteen sixteen seventeen eighteen nineteen".split())}
_TENS_WORDS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
               "seventy": 70, "eighty": 80, "ninety": 90}
_ROMAN = {"i": 1, "v": 5, "x": 10, "l": 50, "c": 100}
_PAGE_MARK_RE = re.compile(r"\[PAGE (\d+)\]")
_CHAPTER_WORD_RE = re.compile(r"^(?:chapter|CHAPTER|Chapter)\s+([0-9]{1,3}|[IVXLCivxlc]{1,7}|[A-Za-z]+(?:-[A-Za-z]+)?)\b")
_ROMAN_LINE_RE = re.compile(r"^([IVXLC]{1,7})\.?$")
_SPECIAL_HEADING_RE = re.compile(r"^(PROLOGUE|PRELUDE|EPILOGUE|INTERLUDE|Prologue|Prelude|Epilogue|Interlude)\b")


def _heading_number(token: str) -> int | None:
    t = token.lower()
    if t.isdigit():
        return int(t)
    if t in _NUMBER_WORDS:
        return _NUMBER_WORDS[t]
    if t in _TENS_WORDS:
        return _TENS_WORDS[t]
    if "-" in t:
        tens, _, ones = t.partition("-")
        if tens in _TENS_WORDS and ones in _NUMBER_WORDS and 0 < _NUMBER_WORDS[ones] < 10:
            return _TENS_WORDS[tens] + _NUMBER_WORDS[ones]
        return None
    if re.fullmatch(r"[ivxlc]+", t):
        total = 0
        for i, ch in enumerate(t):
            v = _ROMAN[ch]
            nxt = _ROMAN[t[i + 1]] if i + 1 < len(t) else 0
            total += -v if v < nxt else v
        return total if total > 0 else None
    return None


def detect_chapter_headings(source_text: str) -> list[dict]:
    """The book's own chapter headings, read deterministically from the
    page-marked text: "CHAPTER 13" / "Chapter Thirteen" lines, or a roman
    numeral alone on a line ("VII", the Hunter's sections). Of each style
    only the longest run numbered one after another counts, so a stray "I"
    or "V" inside a chapter is ignored. Returns [{title, start_page}] in
    book order ("Chapter 13", "VII"), or [] when there is no clear run."""
    runs: dict[str, list[list[tuple[int, int, str]]]] = {"chapter": [], "roman": []}
    page = None
    for raw in (source_text or "").split("\n"):
        mark = _PAGE_MARK_RE.search(raw)
        if mark:
            page = int(mark.group(1))
            continue
        line = raw.strip()
        if page is None or not line or len(line) > 60:
            continue
        style, number = None, None
        m = _CHAPTER_WORD_RE.match(line)
        if m:
            style, number = "chapter", _heading_number(m.group(1))
        else:
            m = _ROMAN_LINE_RE.match(line)
            if m:
                style, number = "roman", _heading_number(m.group(1))
        if style is None or number is None:
            continue
        label = line if style == "roman" else f"Chapter {number}"
        for run in runs[style]:
            if run[-1][0] + 1 == number and run[-1][1] <= page:
                run.append((number, page, label))
                break
        else:
            runs[style].append([(number, page, label)])
    best: list[tuple[int, int, str]] = []
    for style_runs in runs.values():
        for run in style_runs:
            if len(run) > len(best):
                best = run
    if len(best) < 2:
        return []
    return [{"title": label, "start_page": page} for _n, page, label in best]


def detect_special_headings(source_text: str) -> list[dict]:
    """PROLOGUE / PRELUDE / EPILOGUE / INTERLUDE lines, [{title, start_page}]."""
    out: list[dict] = []
    page = None
    for raw in (source_text or "").split("\n"):
        mark = _PAGE_MARK_RE.search(raw)
        if mark:
            page = int(mark.group(1))
            continue
        line = raw.strip()
        if page is not None and len(line) <= 40 and _SPECIAL_HEADING_RE.match(line):
            out.append({"title": line.split()[0].title(), "start_page": page})
    return out


def heading_chapter_ranges(source_text: str, final_chapters: list[str]) -> list[dict]:
    """Chapter start pages for a campaign whose chapter titles are its own
    (a hand-authored gold campaign names "The Castellan's Tale" what the
    book calls "II"): when the book's numbered headings -- alone, or with
    its prologue/epilogue -- are exactly as many as the campaign's
    chapters, they are the same chapters in the same order. Returns ranges
    titled with the campaign's own names, or [] when the counts differ."""
    final = [str(c) for c in final_chapters or []]
    numbered = detect_chapter_headings(source_text)
    if not final or not numbered:
        return []
    candidates = [numbered]
    specials = detect_special_headings(source_text)
    if specials:
        candidates.append(sorted(numbered + specials, key=lambda h: h["start_page"]))
        first, last = numbered[0]["start_page"], numbered[-1]["start_page"]
        candidates.append(sorted(numbered + [h for h in specials if h["start_page"] < first],
                                 key=lambda h: h["start_page"]))
        candidates.append(sorted(numbered + [h for h in specials if h["start_page"] > last],
                                 key=lambda h: h["start_page"]))
    for heads in candidates:
        if len(heads) == len(final):
            return [{"title": title, "start_page": h["start_page"], "book_heading": h["title"]}
                    for title, h in zip(final, heads)]
    return []


def choose_chapter_resolver(
    chapter_ranges: list[dict] | None,
    final_chapters: list[str] | None,
    renames: dict[str, str] | None = None,
    source_text: str = "",
) -> tuple[Callable[[int | None], str | None], str]:
    """The page -> chapter resolver to gate relationships with, and a
    one-line account of where it came from for the report.

    Detected chapter titles (what an automated import's chapters are named
    after) are used when they name most of the campaign's chapters. A
    hand-authored campaign names its own chapters, so otherwise the book's
    numbered headings are matched to the chapters in order (Cast Guide
    validation 2026-09-26: 0 of 172 relationships got a chapter gate
    because "VII" never matched "The Sarcophagus"). Pages before the first
    heading belong to the first chapter."""
    final = [str(c) for c in final_chapters or []]
    if not final:
        return (lambda page: None), "the campaign has no chapters -- nothing is chapter-gated"
    title_resolver = build_chapter_resolver(chapter_ranges, final, renames)
    renames = renames or {}
    by_norm = {_norm_title(t) for t in final}
    matched = {
        _norm_title(renames.get(str(r.get("title") or ""), str(r.get("title") or "")))
        for r in chapter_ranges or [] if isinstance(r, dict)
    } & by_norm
    if chapter_ranges and len(matched) * 2 >= len(final):
        return title_resolver, (f"chapter pages from the import's chapter detection "
                                f"({len(matched)} of {len(final)} chapters matched by title)")
    ranges = heading_chapter_ranges(source_text, final)
    if ranges:
        base = build_chapter_resolver(ranges, final)
        first_start = int(ranges[0]["start_page"])

        def resolve(page: int | None) -> str | None:
            if page is None:
                return None
            return final[0] if page < first_start else base(page)

        return resolve, (f"chapter pages from the book's {len(ranges)} chapter headings, "
                         f"matched to the campaign's {len(final)} chapters in order "
                         f"(\"{ranges[0]['book_heading']}\" = \"{final[0]}\", "
                         f"\"{ranges[-1]['book_heading']}\" = \"{final[-1]}\")")
    heads = detect_chapter_headings(source_text)
    why = (f"the book has {len(heads)} numbered chapter headings but the campaign has "
           f"{len(final)} chapters" if heads else "no chapter titles or numbered headings matched")
    if chapter_ranges and matched:
        return title_resolver, (f"only {len(matched)} of {len(final)} chapters matched by title; {why} "
                                "-- most relationships won't be chapter-gated")
    return title_resolver, (f"{why} -- relationships won't be chapter-gated. Write "
                            "_extracts/_chapter_ranges.json ([{\"title\": <campaign chapter>, "
                            "\"start_page\": N}, ...]) and re-run to gate them")


def _norm_title(title: str) -> str:
    """"CHAPTER 3: Kill the Goat" and "Kill the Goat" compare equal; so do
    differences of case and punctuation."""
    t = str(title or "").lower()
    t = re.sub(r"^\s*(?:chapter|part|book)\s+[\w]+\s*[:.\-–—]\s*", "", t)
    return re.sub(r"[^a-z0-9]+", " ", t).strip()


# ---------------------------------------------------------------------------
# Validation of model output
# ---------------------------------------------------------------------------

_CAP_WORD_RE = re.compile(r"\b[A-Z][\w’'-]*")


def parse_json_lenient(raw: str | None) -> Any:
    if not raw or not raw.strip():
        return None
    cleaned = re.sub(r"```(?:json)?\s*", "", raw)
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", cleaned).strip()
    for candidate in (cleaned,):
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass
    m = re.search(r"\{[\s\S]*\}", cleaned)
    if m:
        block = m.group()
        for text in (block, re.sub(r",\s*([}\]])", r"\1", block)):
            try:
                return json.loads(text)
            except json.JSONDecodeError:
                continue
    return None


def _inflection_known(low: str, vocab: set[str] | frozenset[str]) -> bool:
    """"Trained" is ordinary if the book uses "train" or "trains"."""
    for suffix, repl in (("ied", "y"), ("ies", "y"), ("ing", ""), ("ing", "e"), ("ed", ""),
                         ("ed", "e"), ("es", ""), ("s", ""), ("ly", ""), ("er", ""), ("est", "")):
        if low.endswith(suffix) and len(low) - len(suffix) >= 3:
            stem = low[: -len(suffix)] + repl
            if stem in vocab or stem in _DESCRIPTIVE_WORDS or any(
                    stem + e in vocab for e in ("s", "ed", "ing", "er")):
                return True
    return False


def ungrounded_words(text: str, evidence_lower: str, known_lower: set[str],
                     vocab: set[str] | frozenset[str] = frozenset()) -> list[str]:
    """Capitalized words in `text` that look like a name or term the model
    brought in from somewhere other than the passages it was given -- the
    exact failure this project has fought since its first import
    ("Yennefer", "Kaer Morhen", "Rivia" before the book says it).

    A capitalized word is grounded when it appears in the evidence (any
    case), is part of a known campaign name, is a closed-class word, or is
    an ordinary word -- one the book itself uses in lowercase (`vocab`) or
    a common descriptive word. That last rule is what lets "Blunt and
    profane." open a sentence: a real proper noun essentially never
    appears in lowercase in running prose, so an invented name still
    fails every test."""
    bad: list[str] = []
    for m in _CAP_WORD_RE.finditer(text or ""):
        word = m.group().rstrip("’'")
        base = re.sub(r"[’']s$", "", word)
        low = base.lower()
        if len(low) < 2 or low in _GENERIC_CAPS:
            continue
        if (low in vocab or low in _DESCRIPTIVE_WORDS or _ADVERB_RE.match(low)
                or _inflection_known(low, vocab)):
            continue
        if re.search(rf"(?<![\w-]){re.escape(low)}(?![\w-])", evidence_lower):
            continue
        if any(low == k or low in k.split() for k in known_lower):
            continue
        bad.append(base)
    return bad


def grounded_text(text: str, evidence_lower: str, known_lower: set[str],
                  max_chars: int = 400,
                  vocab: set[str] | frozenset[str] = frozenset()) -> tuple[str, list[str]]:
    """Keep only the sentences of `text` whose capitalized words are all
    grounded; returns (kept text, dropped words)."""
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    if not text:
        return "", []
    kept: list[str] = []
    dropped: list[str] = []
    for sent in re.split(r"(?<=[.!?])\s+", text):
        bad = ungrounded_words(sent, evidence_lower, known_lower, vocab)
        if bad:
            dropped.extend(bad)
            continue
        if sum(len(s) + 1 for s in kept) + len(sent) > max_chars:
            break
        kept.append(sent)
    return " ".join(kept).strip(), dropped


def _normalize_standing(value: Any) -> str:
    s = str(value or "").strip().lower()
    s = re.split(r"[,/;(]| and | or ", s)[0].strip()
    if s in STANDINGS:
        return s
    if s in _STANDING_SYNONYMS:
        return _STANDING_SYNONYMS[s]
    for word in s.split():
        if word in STANDINGS:
            return word
        if word in _STANDING_SYNONYMS:
            return _STANDING_SYNONYMS[word]
    return ""


def _quoted_spans_lower(passages: Iterable[Passage]) -> list[str]:
    spans = []
    for p in passages:
        for m in _QUOTE_SPAN_RE.finditer(p.text):
            spans.append((m.group(1) or m.group(2) or "").lower())
    return spans


# Words that open or punctuate a line of dialogue without addressing
# anyone ("Well, ...", "Yes, ..."). Never a form of address on their own.
_NOT_AN_ADDRESS = _GENERIC_CAPS | {
    "yes", "no", "well", "oh", "ah", "hey", "look", "listen", "leave", "wait", "stop",
    "please", "thanks", "thank", "sorry", "okay", "ok", "right", "fine", "good", "sure",
    "nothing", "enough", "careful", "quiet", "silence", "come", "go", "get", "hello",
    "goodbye", "damn", "hell", "christ", "jesus", "god", "indeed", "certainly", "perhaps",
}


# Common words that ARE forms of address: titles, kinship, endearments.
# A common word outside this list ("Beer," -- a one-word line of dialogue
# has exactly a vocative's shape) only counts if the book uses it to
# address someone more than once (Corvin's recurring "..., hunter.").
_ADDRESS_TERMS = _TITLE_WORDS | _SPEAKER_TITLES | _ROLE_NOUNS | {
    "sir", "ma'am", "ma’am", "mister", "missus", "boss", "kid", "son", "boy", "girl",
    "lad", "lass", "dear", "darling", "honey", "sweetheart", "love", "friend", "buddy",
    "pal", "mate", "mom", "dad", "mum", "papa", "mama", "grandpa", "grandma", "doc",
    "milord", "milady", "your", "old", "young", "gracious", "noble", "sweet", "partner",
    "comrade", "colleague", "master", "teacher", "cousin", "nephew", "niece",
}


# The word between "you" and a form of address in "..., you Valish
# charlatan!" / "you scheming hunter" / "you filthy bastard": a
# describing word, never a verb ("you killed Alden." addresses no one).
_YOU_ADJECTIVE = r"[a-z’'-]+(?:ing|y|ish|ous|ful|less|ian|ean|id|ble|al)"
_MAX_ADDRESS_TERMS = 3


def _valid_address(value: Any, passages: list[Passage], self_member: CastMember | None,
                   other_member: CastMember | None = None,
                   index: "CastIndex | None" = None) -> str:
    """What someone calls another person is something the book shows in
    dialogue, or it isn't known. The model often lists several forms
    ("hunter, Valish charlatan, louse"); each is checked on its own and
    the ones the book shows are kept (up to three), so one unsupported
    term no longer costs the rest. See _valid_address_term for the test."""
    raw = re.sub(r"\s+", " ", str(value or "")).strip()
    if not raw:
        return ""
    kept: list[str] = []
    for term in re.split(r"\s*(?:[,;/]|\bor\b)\s*", raw):
        addr = _valid_address_term(term, passages, self_member, other_member, index)
        if addr and addr.lower() not in {k.lower() for k in kept}:
            kept.append(addr)
    return ", ".join(kept[:_MAX_ADDRESS_TERMS])


def _valid_address_term(value: Any, passages: list[Passage], self_member: CastMember | None,
                        other_member: CastMember | None = None,
                        index: "CastIndex | None" = None) -> str:
    """One form of address survives only if it is short, isn't a filler
    word ("Well", "Yes"), isn't the speaker's own name or a third cast
    member's name (a direction or pairing mix-up), and appears in a
    vocative position inside a quoted line of the evidence -- opening the
    line ("Kid, you look terrible"), set off by punctuation within it
    ("..., hunter." / "Yes, Your Grace?"), or after "you" ("...,
    you Valish charlatan!") -- in a line not attributed to some other
    speaker. A common word must also be a known address term, be used
    that way twice, follow "you"/"my"/"dear"/"old", or name what the
    addressee is."""
    addr = re.sub(r"\s+", " ", str(value or "")).strip().strip("\"“”'‘’.,!?")
    if not addr or len(addr) > 30 or len(addr.split()) > 4:
        return ""
    low = addr.lower()
    if low in _NOT_AN_ADDRESS:
        return ""
    if self_member and any(addr == f for f in self_member.proper_forms):
        return ""
    cast = index.cast if index else []
    for member in cast:
        if member is self_member or member is other_member:
            continue
        if any(addr == f for f in member.proper_forms):
            return ""
    speaker_of: dict[str, str] = {}
    if index:
        for speaker, lines in index.spoken.items():
            for _i, line in lines:
                speaker_of[line.strip().lower()] = speaker
    vocative = re.compile(
        rf"(?:^|[,;:!?.—–]\s*)(?P<lead>you\s+(?:{_YOU_ADJECTIVE}\s+)?|(?:my|dear|old)\s+)?"
        rf"{re.escape(low)}\s*(?:[,.!?;:—–]|$)"
    )
    hits = strong = 0
    for span in _quoted_spans_lower(passages):
        span = span.strip()
        speaker = speaker_of.get(span)
        if speaker and self_member and speaker != self_member.name:
            continue
        for m in vocative.finditer(span):
            hits += 1
            if m.group("lead"):
                strong += 1
    if not hits:
        return ""
    words = [w for w in re.split(r"[\s-]+", low) if w]
    vocab = index.lower_vocab if index else set()
    is_common = all(w in vocab for w in words)
    if is_common and hits < 2 and not strong and not any(w in _ADDRESS_TERMS for w in words):
        # A common word may still name what the addressee IS ("hunter"
        # for a hunter) -- checked against their own profile text.
        npc = (other_member.npc if other_member else None) or {}
        profile = " ".join(str(npc.get(k) or "") for k in ("role", "personality", "appearance")).lower()
        if not any(re.search(rf"\b{re.escape(w)}\b", profile) for w in words):
            return ""
    return addr


# ---------------------------------------------------------------------------
# Relationship calls
# ---------------------------------------------------------------------------

@dataclass
class Drop:
    kind: str
    subject: str
    reason: str


@dataclass
class CastGuideReport:
    passages: int = 0
    cast_size: int = 0
    pairs_examined: int = 0
    pairs_unrelated: int = 0
    relationships_written: int = 0
    relationships_enriched: int = 0
    dossiers_examined: int = 0
    histories_written: int = 0
    voices_written: int = 0
    personalities_written: int = 0
    physical_descriptions_written: int = 0
    attires_written: int = 0
    llm_failures: int = 0
    drops: list[Drop] = field(default_factory=list)
    mentions: dict[str, int] = field(default_factory=dict)
    spoken_lines: dict[str, int] = field(default_factory=dict)
    no_relationships: list[str] = field(default_factory=list)
    knows_protagonist: list[str] = field(default_factory=list)
    meets_protagonist: list[str] = field(default_factory=list)
    missing_cast: list[dict] = field(default_factory=list)
    protagonist: str = ""
    chapter_mapping: str = ""
    # Every model answer, raw, keyed by who it was about -- no prompt, so
    # no book text. Saved beside the extracts so a later code change can be
    # checked against real answers without the model (see replay_calls).
    answers: list[dict] = field(default_factory=list)


def _known_names(campaign: dict, index: CastIndex) -> set[str]:
    names: set[str] = set()
    for m in index.cast:
        names.add(m.name.lower())
        names.update(f.lower() for f in m.proper_forms)
    for loc in campaign.get("locations") or []:
        for key in ("name", "id"):
            if loc.get(key):
                names.add(str(loc[key]).lower().replace("_", " "))
    for ch in campaign.get("chapters") or []:
        names.add(str(ch).lower())
    for key in ("name", "setting"):
        if campaign.get(key):
            names.add(str(campaign[key]).lower())
    # A word the campaign's own glossary explains (a world, a people, a river) is
    # a coined term the author has already dealt with, not a missing character.
    for entry in campaign.get("glossary") or []:
        for term in (entry.get("terms") or []) if isinstance(entry, dict) else []:
            if str(term).strip():
                names.add(str(term).strip().lower())
    return names


def relationship_prompt(pair: PairCandidate, passages_text: str) -> str:
    note = ""
    if pair.is_protagonist_pair:
        note = (f"{pair.b} is the book's main character. The passages often refer to "
                f"{pair.b} by a description or as \"he\"/\"she\" instead of by name.")
    return _RELATIONSHIP_PROMPT.format(a=pair.a, b=pair.b, passages=passages_text, note=note)


def interpret_relationship(
    data: Any,
    pair: PairCandidate,
    numbered: dict[int, Passage],
    index: CastIndex,
    known_lower: set[str],
    chapter_of: Callable[[int | None], str | None],
    chapters: list[str],
    report: CastGuideReport,
) -> tuple[dict | None, dict | None]:
    """Turn one model answer into (entry for a's known_relationships, entry
    for b's), each None when nothing grounded survives."""
    subject = f"{pair.a} <-> {pair.b}"
    if not isinstance(data, dict):
        report.drops.append(Drop("relationship", subject, "unparseable answer"))
        return None, None
    if data.get("related") is False:
        report.pairs_unrelated += 1
        return None, None

    passages = list(numbered.values())
    evidence_lower = "\n".join(p.text for p in passages).lower()

    used: list[Passage] = []
    for n in data.get("passages_used") or []:
        try:
            n = int(n)
        except (TypeError, ValueError):
            continue
        if n in numbered:
            used.append(numbered[n])
    if not used:
        used = passages[:3]
    source = _cite(used)

    # "Together" = the first passages naming both. For a protagonist pair
    # the pack also opens with the NPC's own first appearances, where a
    # self-introduction ("I am Corvin, castellan of Harrow") usually is --
    # both are checked, since this only ever flips a claim to "first met
    # here", never the other way.
    shared = set(pair.shared)
    together = [p for p in passages if p.idx in shared] or passages
    first_together = together[0] if together else None
    known_before = data.get("known_before") is True
    early_passages = list(dict.fromkeys(together[:2] + passages[:2]))
    meeting = next((p for p in early_passages
                    if _FIRST_MEETING_RE.search(p.text) or _SELF_INTRO_RE.search(p.text)), None)
    if known_before and meeting is not None:
        known_before = False
        report.drops.append(Drop(
            "relationship", subject,
            f"'knew each other before' overruled: an early passage together "
            f"({_cite([meeting])}) reads as a first meeting",
        ))
    elif not known_before and meeting is None:
        familiar = next((p for p in together[:2] if _FAMILIAR_RE.search(p.text)), None)
        if familiar is not None:
            known_before = True
            report.drops.append(Drop(
                "relationship", subject,
                f"'just met' overruled: the first passage together ({_cite([familiar])}) "
                "says they go back a long way",
            ))

    vocab = index.lower_vocab
    history, bad_h = grounded_text(_strip_meta(data.get("history", ""))[0], evidence_lower,
                                   known_lower, 300, vocab)
    if bad_h:
        report.drops.append(Drop("relationship", subject,
                                 f"history sentence(s) dropped, ungrounded: {', '.join(sorted(set(bad_h)))}"))

    # A relationship that forms in the story unlocks in the chapter where
    # they first meet in person. Naming both in one passage is not meeting
    # (Corvin talks about the king to Alden long before the audience):
    # both must be on stage -- named in the narration or speaking. The
    # model's own "first_met" passage wins when it passes that test;
    # otherwise the first passage in the book where both are on stage. A
    # pair never on stage together gets no gate (validation round 2: the
    # fallback to "first named together" gated Ivardra, the wraith and
    # Alden at Corvin's tale about them, a chapter or more early).
    since_chapter = None
    if not known_before:
        met = None
        try:
            met = numbered.get(int(data.get("first_met") or 0))
        except (TypeError, ValueError):
            met = None
        # The protagonist is the point of view and often unnamed in their
        # own scenes ("How, hunter?"), so only the other one must be shown
        # on stage in the model's passage.
        must_be_on_stage = [n for n in (pair.a, pair.b)
                            if not (index.member(n) and index.member(n).is_protagonist)]
        if met is not None and not all(index.on_stage(n, met) for n in must_be_on_stage):
            met = None
        if met is None:
            met = next((index.passages[i] for i in sorted(pair.shared)
                        if index.face_to_face(pair.a, pair.b, index.passages[i])), None)
        if met is not None:
            since_chapter = chapter_of(met.page)

    later: list[dict] = []
    # A later change must unlock strictly after the chapter the two are
    # first seen together in -- also for a pair who knew each other before
    # the story, whose own entry has no since_chapter gate.
    first_chapter = since_chapter or (chapter_of(first_together.page) if first_together is not None else None)
    start_pos = chapters.index(first_chapter) if first_chapter in chapters else -1
    for change in (data.get("changes") or [])[:5]:
        if not isinstance(change, dict):
            continue
        try:
            n = int(change.get("passage"))
        except (TypeError, ValueError):
            continue
        p = numbered.get(n)
        if p is None:
            continue
        ch = chapter_of(p.page)
        if not ch or ch not in chapters or chapters.index(ch) <= start_pos:
            continue
        text, bad_c = grounded_text(change.get("change", ""), evidence_lower, known_lower, 240, vocab)
        if bad_c:
            report.drops.append(Drop("relationship", subject,
                                     f"later change dropped, ungrounded: {', '.join(sorted(set(bad_c)))}"))
        if text:
            later.append({"since_chapter": ch, "description": text, "source": _cite([p])})
    later = later[:3]

    def one_side(side: Any, self_name: str, other_name: str) -> dict | None:
        if not isinstance(side, dict):
            return None
        raw_view, meta = _strip_meta(side.get("view", ""))
        meta_only = meta and not raw_view
        if meta_only and not history:
            # The model's own answer is "these passages don't show it":
            # that is not a relationship, and no summary should stand in.
            report.drops.append(Drop("relationship", f"{self_name} -> {other_name}",
                                     "view only says the passages don't show one"))
            return None
        view, bad_v = grounded_text(raw_view, evidence_lower, known_lower, 320, vocab)
        if bad_v:
            report.drops.append(Drop("relationship", f"{self_name} -> {other_name}",
                                     f"view sentence(s) dropped, ungrounded: {', '.join(sorted(set(bad_v)))}"))
        standing = _normalize_standing(side.get("standing"))
        if meta_only:
            # No view of their own on the page (Wenotor never appears), but the
            # tie itself is real: the shared history says what it is.
            description = history
            standing = ""
        elif view:
            description = view
            if history and known_before:
                description = f"{view} Shared history: {history}"
        else:
            # Losing the words must not lose the pair: that the two are
            # tied, and how, is most of what the narrator needs. (Hunter
            # validation 2026-09-26: one ungrounded word deleted Corvin
            # and Alden's whole relationship.)
            description = _plain_summary(standing, known_before, history)
            if not description:
                return None
            report.drops.append(Drop("relationship", f"{self_name} -> {other_name}",
                                     "view replaced by a plain summary"))
        entry: dict[str, Any] = {
            "npc": other_name,
            "description": description,
            "source": source,
        }
        if standing:
            entry["standing"] = standing
        raw_addr = side.get("calls")
        addr = _valid_address(raw_addr, passages, index.member(self_name),
                              index.member(other_name), index)
        if addr:
            entry["address_as"] = addr
        kept_terms = {t.lower() for t in addr.split(", ")} if addr else set()
        unshown = [t for t in re.split(r"\s*(?:[,;/]|\bor\b)\s*", str(raw_addr or "").strip())
                   if t.strip("\"“”'‘’.,!? ") and t.strip("\"“”'‘’.,!? ").lower() not in kept_terms]
        if unshown:
            report.drops.append(Drop("relationship", f"{self_name} -> {other_name}",
                                     f"form of address {', '.join(unshown)!r} not shown addressing "
                                     "anyone in the quoted lines"))
        entry["known_before_story"] = known_before
        if since_chapter:
            entry["since_chapter"] = since_chapter
        if later:
            entry["later"] = [dict(x) for x in later]
        return entry

    return one_side(data.get("a_to_b"), pair.a, pair.b), one_side(data.get("b_to_a"), pair.b, pair.a)


# A sentence about the evidence rather than the people ("The passages do
# not show Ivardra interacting with Ulorric.") -- useless, often wrong, to a
# narrator who never sees the passages.
_META_RE = re.compile(
    r"\b(?:the|these|this|those|given|provided|cited)\s+(?:passages?|excerpts?|text|extracts?)\b"
    r"|\bin the (?:passages?|text|excerpts?)\b|\bnot (?:shown|described|depicted|mentioned) in\b"
    r"|\b(?:is|are|was|were) (?:not|never) (?:shown|depicted|described)\b"
    r"|\bno (?:direct )?(?:interaction|dialogue|contact|exchange)s?\b[^.!?]*\b(?:shown|depicted|described)\b",
    re.IGNORECASE,
)


def _strip_meta(text: Any) -> tuple[str, bool]:
    """(`text` without sentences that talk about the passages, whether any
    were removed)."""
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    if not text:
        return "", False
    sents = re.split(r"(?<=[.!?])\s+", text)
    kept = [x for x in sents if not _META_RE.search(x)]
    return " ".join(kept).strip(), len(kept) < len(sents)


_PLAIN_STANDING = {
    "family": "Family.", "partner": "Partners.", "friend": "A friend.", "ally": "An ally.",
    "colleague": "A colleague.", "rival": "A rival.", "enemy": "An enemy.",
    "acquaintance": "An acquaintance.", "stranger": "A stranger.",
}


def _plain_summary(standing: str, known_before: bool, history: str) -> str:
    """A description built only from checked facts, for when every
    sentence the model wrote was dropped. Standings whose direction the
    model's one word can't carry (superior, mentor...) say nothing."""
    parts = [_PLAIN_STANDING.get(standing, "")]
    if history:
        parts.append(history)
    elif not known_before and any(parts):
        parts.append("They meet during the story.")
    return " ".join(p for p in parts if p).strip()


def merge_relationship(npc: dict, entry: dict) -> str:
    """Add `entry` to npc['known_relationships'] without ever overwriting a
    hand-authored or researched claim: if one already names the same
    person, only missing fields are filled in. Returns 'written',
    'enriched' or 'unchanged'."""
    rels = npc.setdefault("known_relationships", [])
    for existing in rels:
        if isinstance(existing, dict) and existing.get("npc") == entry["npc"]:
            added = False
            # Never a since_chapter gate: that would HIDE an authored fact
            # until mid-book on the strength of a model's judgment.
            for key in ("standing", "address_as", "known_before_story", "later"):
                if key in entry and key not in existing:
                    existing[key] = entry[key]
                    added = True
            return "enriched" if added else "unchanged"
    rels.append(entry)
    return "written"


# ---------------------------------------------------------------------------
# Dossier calls
# ---------------------------------------------------------------------------

def select_dossiers(index: CastIndex, max_dossiers: int = DEFAULT_MAX_DOSSIERS) -> list[CastMember]:
    cands = [
        m for m in index.cast
        if not m.is_protagonist and m.npc is not None
        and len(index.mentions.get(m.name, [])) >= MIN_DOSSIER_PASSAGES
    ]
    cands.sort(key=lambda m: (-len(index.mentions.get(m.name, [])), m.name))
    return cands[:max_dossiers]


def _spoken_lines_for(member: CastMember, index: CastIndex, limit: int = 12) -> list[str]:
    lines = [line for _, line in index.spoken.get(member.name, [])]
    for q in (member.npc or {}).get("notable_quotes") or []:
        text = str((q or {}).get("text") or "").strip().strip("\"“”")
        if text:
            lines.append(text)
    out: list[str] = []
    seen: set[str] = set()
    for line in lines:
        key = line.lower()[:80]
        if key in seen:
            continue
        seen.add(key)
        out.append(line if len(line) <= 220 else line[:217] + "...")
        if len(out) >= limit:
            break
    return out


def dossier_prompt(member: CastMember, passages_text: str, spoken: list[str]) -> str:
    if spoken:
        spoken_block = "\n".join(f"- “{line}”" for line in spoken)
    else:
        spoken_block = "(none found)"
    return _DOSSIER_PROMPT.format(name=member.name, passages=passages_text, spoken_lines=spoken_block)


def _is_thin(value: Any) -> bool:
    if isinstance(value, dict):
        value = " ".join(str(v) for v in value.values() if v)
    return len(str(value or "").strip()) < 25


def interpret_dossier(
    data: Any, member: CastMember, numbered: dict[int, Passage], spoken: list[str],
    known_lower: set[str], report: CastGuideReport,
    vocab: set[str] | frozenset[str] = frozenset(),
) -> dict[str, Any]:
    if not isinstance(data, dict):
        report.drops.append(Drop("dossier", member.name, "unparseable answer"))
        return {}
    evidence = "\n".join(p.text for p in numbered.values()) + "\n" + "\n".join(spoken)
    evidence_lower = evidence.lower()
    out: dict[str, Any] = {}
    for key, limit in (
        ("background", 500), ("voice", 300), ("personality", 300),
        ("physical_description", 300),
    ):
        text, bad = grounded_text(_strip_meta(data.get(key, ""))[0], evidence_lower, known_lower, limit, vocab)
        if bad:
            report.drops.append(Drop("dossier", member.name,
                                     f"{key} sentence(s) dropped, ungrounded: {', '.join(sorted(set(bad)))}"))
        if text:
            out[key] = text
    if len(spoken) < 2:
        out.pop("voice", None)

    # Attire is validated differently from the plain-text fields above: a
    # costume note is only useful to the scene-art importer if it's
    # anchored to a real passage (so a chapter/page can be derived from
    # it), so an unresolvable or missing citation drops the whole claim
    # rather than keeping an ungrounded-but-plausible-sounding sentence.
    attire_text, attire_bad = grounded_text(
        _strip_meta(data.get("attire_description", ""))[0], evidence_lower, known_lower, 200, vocab)
    if attire_bad:
        report.drops.append(Drop("dossier", member.name,
                                 f"attire sentence(s) dropped, ungrounded: {', '.join(sorted(set(attire_bad)))}"))
    if attire_text:
        try:
            passage_no = int(data.get("attire_passage") or 0)
        except (TypeError, ValueError):
            passage_no = 0
        if passage_no in numbered:
            out["attire_description"] = attire_text
            out["attire_passage"] = passage_no
        else:
            report.drops.append(Drop("dossier", member.name,
                                     f"attire claim dropped, no real passage cited: {attire_text!r}"))
    return out


# ---------------------------------------------------------------------------
# Coverage: frequently named people who never made it into the cast
# ---------------------------------------------------------------------------

_NAME_CANDIDATE_RE = re.compile(r"(?<![\w’'-])([A-Z][a-z’'-]{2,}(?:\s+[A-Z][a-z’'-]{2,}){0,2})(?![\w-])")


# Words that repeat in a Project Gutenberg text (licence, markup) and are never
# a missing character.
_BOILERPLATE_NAMES = {
    "illustration", "illustrations", "archive foundation", "foundation",
    "project gutenberg", "gutenberg", "ebook", "contents", "transcriber",
}


def find_missing_cast(index: CastIndex, campaign: dict, min_count: int = 4, limit: int = 15) -> list[dict]:
    """Capitalized names the source uses repeatedly that match no cast
    member, location or chapter -- the candidates a reader would notice
    missing (a bake-off import lost Princess Wenotor this way). A report, not
    an automatic fix: whether someone is a character, a place, or an
    organization needs a person's eye. Each distinct name is judged once,
    so this stays fast on a full-length novel."""
    plain = index.plain_text
    known = [k for k in _known_names(campaign, index) if len(k) >= 3]
    counts: Counter = Counter()
    first_page: dict[str, int | None] = {}
    for p in index.passages:
        for m in _NAME_CANDIDATE_RE.finditer(p.text):
            phrase = m.group(1)
            counts[phrase] += 1
            first_page.setdefault(phrase, p.page)

    kept: dict[str, int] = {}
    kept_first: dict[str, int | None] = {}
    for phrase, n in counts.items():
        if "’" in phrase or "'" in phrase:
            continue  # a contraction ("I’m") or a possessive fragment, not a name
        tokens = [t for t in phrase.split()
                  if t.lower() not in _GENERIC_CAPS and t.lower() not in _TITLE_WORDS]
        if not tokens:
            continue
        name = " ".join(tokens)
        if any(t.lower() in index.lower_vocab for t in tokens):
            continue  # an ordinary word that opened a sentence, not a name
        low = name.lower()
        if low in _BOILERPLATE_NAMES:
            continue  # e-book front matter / markup, not a character
        if any(low == k or low in k.split() or k in low for k in known):
            continue
        if any(m2.mentioned_in(name) for m2 in index.cast):
            continue
        kept[name] = kept.get(name, 0) + n
        if kept_first.get(name) is None:
            kept_first[name] = first_page.get(phrase)

    subjects: set[str] = set()
    name_pat = r"([A-Z][a-z’'-]{2,}(?:\s+[A-Z][a-z’'-]{2,}){0,2})"
    for m in re.finditer(rf"\b(?:{_SPEECH_VERB_ALT})\s+{name_pat}", plain):
        subjects.add(m.group(1))
    for m in re.finditer(rf"{name_pat}\s+(?:{_SPEECH_VERB_ALT})\b", plain):
        subjects.add(m.group(1))
    rows = [
        {"name": k, "mentions": v, "first_page": kept_first.get(k), "speaks": k in subjects}
        for k, v in kept.items()
        if v >= min_count or (k in subjects and v >= 2)
    ]
    rows.sort(key=lambda r: (not r["speaks"], -r["mentions"], r["name"]))
    return rows[:limit]


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

_LLM_OPTS = {"expect_json": True, "temperature": 0.2}


_ANSWER_KEY = "_cast_guide_answer_key"


def _evidence_hash(passages: Iterable[Passage]) -> str:
    return hashlib.sha1("\x00".join(p.text for p in passages).encode("utf-8")).hexdigest()[:16]


def _answer_key(kind: str, a: str, b: str, numbered: dict[int, Passage]) -> dict:
    # `evidence` pins which passages the answer's numbers refer to (and
    # `evidence_hash` that they still hold the same text -- a hash, so no
    # book text is saved). A replay re-reads exactly those passages.
    ev = [p for _n, p in sorted(numbered.items())]
    return {"kind": kind, "a": a, "b": b, "evidence": [p.idx for p in ev],
            "evidence_hash": _evidence_hash(ev)}


def _saved_evidence(rec: dict | None, index: CastIndex) -> list[Passage] | None:
    """The passages a saved answer was given, if they can be re-read
    exactly: every index still exists and, when recorded, the text hash
    still matches. None means use the current selection (and a replay then
    reports the answer as given different evidence)."""
    if not rec or not isinstance(rec.get("evidence"), list):
        return None
    try:
        ev = [index.passages[int(i)] for i in rec["evidence"]]
    except (IndexError, TypeError, ValueError):
        return None
    if rec.get("evidence_hash") and rec["evidence_hash"] != _evidence_hash(ev):
        return None
    return ev


def _strip_keys(calls: list[tuple[str, dict]], saved: list[dict] | None) -> list[tuple[str, dict]]:
    """The model never sees the bookkeeping key; a replay needs it."""
    if saved is not None:
        return calls
    return [(prompt, {k: v for k, v in opts.items() if k != _ANSWER_KEY}) for prompt, opts in calls]


def _replay_calls(saved: list[dict]) -> LLMCalls:
    by_key = {(str(r.get("kind")), str(r.get("a")), str(r.get("b") or "")): r
              for r in saved if isinstance(r, dict)}

    def calls(batch: list[tuple[str, dict]]):
        for i, (_prompt, opts) in enumerate(batch):
            key = opts.get(_ANSWER_KEY) or {}
            rec = by_key.get((key.get("kind"), key.get("a"), key.get("b") or ""))
            if rec is None or rec.get("raw") is None:
                yield i, None, LookupError("no saved answer")
            elif rec.get("evidence") and (rec["evidence"] != key.get("evidence")
                                          or rec.get("evidence_hash", key.get("evidence_hash"))
                                          != key.get("evidence_hash")):
                yield i, None, LookupError("saved answer was given different evidence")
            else:
                yield i, str(rec["raw"]), None

    return calls


def load_answers(path: "str | Path") -> list[dict]:
    out: list[dict] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            out.append(json.loads(line))
    return out


def save_answers(report: CastGuideReport, path: "str | Path") -> None:
    Path(path).write_text("".join(json.dumps(a, ensure_ascii=False) + "\n" for a in report.answers),
                          encoding="utf-8")


def run_cast_guide(
    campaign: dict,
    source_text: str,
    *,
    llm_calls: LLMCalls,
    saved_answers: list[dict] | None = None,
    chapter_ranges: list[dict] | None = None,
    chapter_renames: dict[str, str] | None = None,
    max_protagonist_pairs: int = DEFAULT_MAX_PROTAGONIST_PAIRS,
    max_pairs: int = DEFAULT_MAX_PAIRS,
    max_dossiers: int = DEFAULT_MAX_DOSSIERS,
    evidence_chars: int = DEFAULT_EVIDENCE_CHARS,
    passage_chars: int = _PASSAGE_TARGET_CHARS,
    log: Callable[[str], None] = lambda msg: None,
) -> CastGuideReport:
    """Mutates `campaign` in place (NPC `known_relationships`, `history`,
    `voice`, and an empty `personality`) and returns a report. Never
    raises on a model failure: a failed or unparseable call is counted and
    skipped, the same fail-open rule every other enrichment pass follows.

    With `saved_answers` (a previous run's report.answers) the model is not
    called at all: each pair and dossier gets its saved answer, or counts as
    a failed call if there is none."""
    report = CastGuideReport()
    if saved_answers is not None:
        llm_calls = _replay_calls(saved_answers)
    index = build_index(campaign, source_text, passage_chars)
    report.passages = len(index.passages)
    report.cast_size = len(index.cast)
    report.mentions = {m.name: len(index.mentions.get(m.name, [])) for m in index.cast}
    report.spoken_lines = {m.name: len(index.spoken.get(m.name, [])) for m in index.cast}
    prot = index.protagonist
    report.protagonist = prot.name if prot else ""
    if not index.passages or not index.cast:
        log("no source passages or no cast -- nothing to do")
        return report

    chapters = [str(c) for c in campaign.get("chapters") or []]
    chapter_of, report.chapter_mapping = choose_chapter_resolver(
        chapter_ranges, chapters, chapter_renames, source_text)
    log(report.chapter_mapping)
    known_lower = _known_names(campaign, index)
    npc_by_name = {str(n.get("name")): n for n in campaign.get("npcs") or [] if n.get("name")}

    # ── Relationships ────────────────────────────────────────────────
    pairs = select_pairs(index, max_protagonist_pairs, max_pairs)
    report.pairs_examined = len(pairs)
    log(f"{len(pairs)} character pair(s) to describe "
        f"({sum(1 for p in pairs if p.is_protagonist_pair)} with the protagonist)")
    pair_numbered: list[dict[int, Passage]] = []
    calls: list[tuple[str, dict]] = []
    saved_by_key = {(str(r.get("kind")), str(r.get("a")), str(r.get("b") or "")): r
                     for r in saved_answers or [] if isinstance(r, dict)}
    for pair in pairs:
        pool = index.mentions.get(pair.a, []) if pair.is_protagonist_pair else pair.shared
        # For a protagonist pair the pool is every passage the NPC is in.
        # Kept whatever the budget: the first passages naming BOTH (the
        # "have they met before?" evidence) and the first where they are
        # face to face; then passages naming both come before the NPC's
        # scenes without the protagonist. (Validation round 2: Sonya's
        # evidence was her early chapters, so the model answered that the
        # passages never show her with Reed -- whose kitchen she cooks in.)
        must: list[int] = []
        prefer: list[int] = []
        if pair.is_protagonist_pair:
            met = [i for i in pair.shared if index.face_to_face(pair.a, pair.b, index.passages[i])][:2]
            must = list(dict.fromkeys(pair.shared[:2] + met))
            prefer = pair.shared
        evidence = _saved_evidence(saved_by_key.get(("relationship", pair.a, pair.b)), index)
        if evidence is None:
            evidence = build_evidence(index, pool, evidence_chars, must_include=must, prefer=prefer)
        text, numbered = render_passages(evidence)
        pair_numbered.append(numbered)
        calls.append((relationship_prompt(pair, text),
                      {**_LLM_OPTS, _ANSWER_KEY: _answer_key("relationship", pair.a, pair.b, numbered)}))

    for i, raw, exc in llm_calls(_strip_keys(calls, saved_answers)):
        pair = pairs[i]
        report.answers.append({**calls[i][1][_ANSWER_KEY], "raw": raw})
        if exc is not None or raw is None:
            report.llm_failures += 1
            report.drops.append(Drop("relationship", f"{pair.a} <-> {pair.b}", f"model call failed: {exc}"))
            continue
        entry_a, entry_b = interpret_relationship(
            parse_json_lenient(raw), pair, pair_numbered[i], index, known_lower,
            chapter_of, chapters, report,
        )
        for owner, entry in ((pair.a, entry_a), (pair.b, entry_b)):
            if not entry or owner not in npc_by_name:
                continue
            outcome = merge_relationship(npc_by_name[owner], entry)
            if outcome == "written":
                report.relationships_written += 1
            elif outcome == "enriched":
                report.relationships_enriched += 1
        if pair.is_protagonist_pair and entry_a:
            if entry_a.get("known_before_story"):
                report.knows_protagonist.append(pair.a)
            else:
                report.meets_protagonist.append(pair.a)

    # ── Dossiers ─────────────────────────────────────────────────────
    members = select_dossiers(index, max_dossiers)
    report.dossiers_examined = len(members)
    log(f"{len(members)} character dossier(s) to write")
    dossier_numbered: list[dict[int, Passage]] = []
    dossier_spoken: list[list[str]] = []
    calls = []
    for member in members:
        pool = index.mentions.get(member.name, [])
        spoken_idxs = [i for i, _ in index.spoken.get(member.name, [])]
        pool = sorted(set(pool) | set(spoken_idxs))
        evidence = build_evidence(index, pool, evidence_chars)
        text, numbered = render_passages(evidence)
        spoken = _spoken_lines_for(member, index)
        saved_ev = _saved_evidence(saved_by_key.get(("dossier", member.name, "")), index)
        if saved_ev is not None:
            text, numbered = render_passages(saved_ev)
        dossier_numbered.append(numbered)
        dossier_spoken.append(spoken)
        calls.append((dossier_prompt(member, text, spoken),
                      {**_LLM_OPTS, _ANSWER_KEY: _answer_key("dossier", member.name, "", numbered)}))

    for i, raw, exc in llm_calls(_strip_keys(calls, saved_answers)):
        member = members[i]
        report.answers.append({**calls[i][1][_ANSWER_KEY], "raw": raw})
        if exc is not None or raw is None:
            report.llm_failures += 1
            report.drops.append(Drop("dossier", member.name, f"model call failed: {exc}"))
            continue
        fields = interpret_dossier(parse_json_lenient(raw), member, dossier_numbered[i],
                                   dossier_spoken[i], known_lower, report, index.lower_vocab)
        npc = member.npc
        if npc is None:
            continue
        if fields.get("background") and not str(npc.get("history") or "").strip():
            npc["history"] = fields["background"]
            report.histories_written += 1
        if fields.get("voice") and not str(npc.get("voice") or "").strip():
            npc["voice"] = fields["voice"]
            report.voices_written += 1
        if fields.get("personality") and _is_thin(npc.get("personality")):
            npc["personality"] = fields["personality"]
            report.personalities_written += 1
        if fields.get("physical_description") and not str(npc.get("physical_description") or "").strip():
            npc["physical_description"] = fields["physical_description"]
            report.physical_descriptions_written += 1
        if fields.get("attire_description") and not (npc.get("attire_by_context") or []):
            passage = dossier_numbered[i].get(fields["attire_passage"])
            entry = {"description": fields["attire_description"], "source": _cite([passage]) if passage else ""}
            chapter = chapter_of(passage.page) if passage else None
            if chapter:
                entry["chapter"] = chapter
            npc["attire_by_context"] = [entry]
            report.attires_written += 1

    # ── Coverage ─────────────────────────────────────────────────────
    report.no_relationships = sorted(
        m.name for m in index.cast
        if not m.is_protagonist and m.npc is not None and not (m.npc.get("known_relationships") or [])
        and len(index.mentions.get(m.name, [])) >= 2
    )
    report.missing_cast = find_missing_cast(index, campaign)
    return report


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

def render_report(report: CastGuideReport, campaign: dict) -> str:
    out = ["# Cast Guide report", ""]
    out.append(
        f"{report.passages} source passages, {report.cast_size} cast members"
        + (f", protagonist **{report.protagonist}**" if report.protagonist else "") + "."
    )
    out.append("")
    out.append("## Written")
    out.append("")
    out.append(f"- Relationships: {report.relationships_written} new, "
               f"{report.relationships_enriched} existing entries enriched "
               f"({report.pairs_examined} pairs examined, {report.pairs_unrelated} judged unrelated)")
    out.append(f"- Backgrounds: {report.histories_written}, voices: {report.voices_written}, "
               f"personalities filled: {report.personalities_written} "
               f"({report.dossiers_examined} dossiers examined)")
    out.append(f"- Physical descriptions: {report.physical_descriptions_written}, "
               f"attire notes: {report.attires_written} (for the scene-art importer)")
    if report.llm_failures:
        out.append(f"- Model calls that failed: {report.llm_failures}")
    if report.chapter_mapping:
        out.append(f"- Chapter gates: {report.chapter_mapping}")
    out.append("")
    if report.protagonist:
        out.append(f"## Who already knows {report.protagonist}")
        out.append("")
        out.append("Knew them before the story: " + (", ".join(report.knows_protagonist) or "nobody"))
        out.append("")
        out.append("Meet them during the story: " + (", ".join(report.meets_protagonist) or "nobody"))
        out.append("")
    out.append("## Cast")
    out.append("")
    out.append("| NPC | passages | spoken lines | relationships | background | voice |")
    out.append("|---|---|---|---|---|---|")
    for npc in campaign.get("npcs") or []:
        name = str(npc.get("name") or "")
        if not name or npc.get("is_protagonist_alias"):
            continue
        rels = len(npc.get("known_relationships") or [])
        out.append(
            f"| {name} | {report.mentions.get(name, 0)} | {report.spoken_lines.get(name, 0)} | {rels} | "
            f"{'yes' if str(npc.get('history') or '').strip() else '-'} | "
            f"{'yes' if str(npc.get('voice') or '').strip() else '-'} |"
        )
    out.append("")
    out.append("## Needs your eye")
    out.append("")
    if report.no_relationships:
        out.append("NPCs who appear in the text but have no relationship to anyone:")
        out.append("")
        for name in report.no_relationships:
            out.append(f"- {name}")
        out.append("")
    if report.missing_cast:
        out.append("Names the source uses repeatedly that match no cast member, location or chapter "
                   "(a missing character, or a place/organization -- check):")
        out.append("")
        for row in report.missing_cast:
            page = f", first on p. {row['first_page']}" if row.get("first_page") is not None else ""
            speaks = ", speaks" if row.get("speaks") else ""
            out.append(f"- {row['name']} ({row['mentions']} mentions{page}{speaks})")
        out.append("")
    if not report.no_relationships and not report.missing_cast:
        out.append("Nothing flagged.")
        out.append("")
    if report.drops:
        out.append("## Dropped or corrected")
        out.append("")
        for d in report.drops[:200]:
            out.append(f"- {d.kind} · {d.subject}: {d.reason}")
        if len(report.drops) > 200:
            out.append(f"- ... and {len(report.drops) - 200} more")
        out.append("")
    return "\n".join(out)
