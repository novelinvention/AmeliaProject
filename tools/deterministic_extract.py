"""Deterministic, LLM-free extraction primitives -- Phase 0 of
EXTRACTION_REARCHITECTURE_PLAN.md.

Every function here is pure text-in, structured-data-out, with zero model
calls. This exists because every local model tested against real book text
for story-mode extraction (mistral:7b through granite4.1:8b) hallucinated
the same way: inventing real-world franchise facts, and fragmenting one
character/location into multiple names across chunks. That's not a model
choice problem -- it's a task-shape problem, since "read this whole chunk
and freely decide what exists" requires actively suppressing a strong
pretrained prior, which is exactly what small models are worst at.

The fix this module is the first piece of: stop asking a model to
*discover* structure (which entities exist, what they're named) and only
ask it to *phrase* structure that's already been found here, deterministically.
A regex or an NER pass can only ever report a span that's *actually present*
in the source text -- it cannot invent "Alden of Vale" the way a
generative model can, because it never generates anything. What it CAN do
wrong is misclassify a real span's type (tag a place as a person) or miss a
real entity entirely (a name too unusual for a general-purpose NER model
trained on real-world news/wiki text) -- see each function's own docstring
for its specific, honestly-documented failure mode. Nothing here is wired
into the real import pipeline yet (that's Phase 3 onward); this is a
standalone, independently testable substrate.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

# ---------------------------------------------------------------------------
# Chapter detection
# ---------------------------------------------------------------------------

# Matches "Chapter One", "Part II", "Book 3", "Section IV" -- high-confidence,
# since real chapter headings almost always use one of these keywords.
_CHAPTER_KEYWORD_RE = re.compile(
    r"^(Chapter|Part|Book|Section)\s+([IVXLCDM]+|\d+|[A-Za-z]+)\s*[:.]?\s*(.*)$",
    re.IGNORECASE,
)
# A bare Roman numeral alone on its own line -- the convention this
# project's own real source ("The Hunter") actually uses (confirmed real:
# chunk boundaries "I" through "VIII" appear exactly this way, no "Chapter"
# keyword anywhere). Restricted to valid Roman-numeral construction, not
# just "any run of IVXLCDM letters", to cut down on false positives from
# ordinary short words, though single letters like "I" are unavoidably
# ambiguous with the pronoun on its own line -- a real, known limitation,
# not silently ignored.
_ROMAN_NUMERAL_RE = re.compile(
    r"^M{0,4}(CM|CD|D?C{0,3})(XC|XL|L?X{0,3})(IX|IV|V?I{0,3})$"
)
_ROMAN_NUMERAL_CHARS = set("IVXLCDM")


def detect_chapters(text: str) -> list[dict[str, Any]]:
    """Detect chapter/part/book boundaries via regex over bare marker
    lines. Returns a list of {"title": str, "offset": int} in reading
    order, `offset` being the character position the marker LINE starts
    at (not the content after it).

    Known limitation: a bare single-letter Roman numeral ("I", "V") on its
    own line is indistinguishable from the pronoun "I" or the letter "V"
    appearing alone for some other typographic reason -- this accepts that
    ambiguity because it's the exact convention the project's own real
    source material uses, not a hypothetical edge case.
    """
    chapters: list[dict[str, Any]] = []
    offset = 0
    for line in text.split("\n"):
        stripped = line.strip()
        if stripped:
            m = _CHAPTER_KEYWORD_RE.match(stripped)
            if m:
                chapters.append({"title": stripped, "offset": offset})
            elif (
                stripped
                and all(c in _ROMAN_NUMERAL_CHARS for c in stripped.upper())
                and _ROMAN_NUMERAL_RE.match(stripped.upper())
            ):
                chapters.append({"title": stripped, "offset": offset})
        offset += len(line) + 1  # +1 for the newline split() consumed
    return chapters


# ---------------------------------------------------------------------------
# Quote extraction
# ---------------------------------------------------------------------------

# Straight and curly double quotes both -- real PDF-extracted book text
# overwhelmingly uses curly ("smart") quotes, while plain .txt/.md sources
# typically use straight ones. Single-quoted dialogue (used in some UK-style
# printing) is deliberately NOT matched here -- too easily confused with
# ordinary apostrophes/possessives to do safely with a simple regex.
_QUOTE_RE = re.compile(r'"([^"]+)"|“([^”]+)”')


def extract_quotes(text: str) -> list[dict[str, Any]]:
    """Every double-quoted span in `text`, in reading order. Returns
    {"text": str, "start": int, "end": int} per match -- `text` is always
    a literal substring of the source (this can never fabricate a quote,
    unlike a generative extraction pass), `start`/`end` bound the WHOLE
    matched span including the quote marks themselves, for callers that
    need to look at what comes immediately before/after (see
    attribute_quote below).
    """
    quotes: list[dict[str, Any]] = []
    for m in _QUOTE_RE.finditer(text):
        quoted = m.group(1) if m.group(1) is not None else m.group(2)
        quotes.append({"text": quoted, "start": m.start(), "end": m.end()})
    return quotes


# ---------------------------------------------------------------------------
# Quote attribution
# ---------------------------------------------------------------------------

_SPEECH_VERBS = (
    "said|asked|replied|shouted|whispered|muttered|cried|answered|"
    "yelled|growled|snapped|murmured|called|demanded|repeated|continued"
)
# "...," said X  /  "...," X said
#
# The speech-verb alternation is wrapped in a SCOPED inline case-
# insensitivity flag (?i:...) rather than compiling the whole pattern
# with re.IGNORECASE -- confirmed real and needed: re.IGNORECASE on the
# whole pattern also neutralizes the [A-Z] in the name-capturing group,
# so "he said," matched just as well as "Alden said," did, and a
# fallback-free EXPLICIT tag match silently attributed a real quote to
# the bare pronoun "he". [A-Z] must keep meaning "an actual capital
# letter" for this to be any signal at all that the captured word looks
# like a proper name.
_TAG_AFTER_RE = re.compile(
    rf"^[,]?\s*(?i:{_SPEECH_VERBS})\s+([A-Z][a-zA-Z'\-]*)|^[,]?\s*([A-Z][a-zA-Z'\-]*)\s+(?i:{_SPEECH_VERBS})\b"
)
# X said, "..."
_TAG_BEFORE_RE = re.compile(
    rf"([A-Z][a-zA-Z'\-]*)\s+(?i:{_SPEECH_VERBS})[,]?\s*$"
)
_TAG_LOOKAROUND_CHARS = 40

# A sentence that explicitly says a named character did NOT speak --
# confirmed real in this project's own source text as the exact cause of
# a real misattribution: "Alden smiled, but didn't comment." sits closer
# to a later quote than the actual speaker's own name does, so fallback
# signal #3 below (nearest preceding PERSON) picked Alden as the
# "speaker" of a line he was, per the very same sentence, explicitly NOT
# saying. This list isn't exhaustive -- it's the handful of phrasings
# this book's own narration actually uses for a character staying quiet
# -- but excluding a candidate the text itself just told us didn't speak
# is strictly safer than the alternative of trusting proximity alone.
_SILENCE_MARKERS = (
    r"was silent|remained silent|kept silent|said nothing|"
    r"made no reply|didn'?t comment|did not comment|held (?:his|her|their) tongue"
)
_SILENCE_AFTER_RE = re.compile(_SILENCE_MARKERS, re.IGNORECASE)
_SENTENCE_END_RE = re.compile(r"[.!?]")


def _mention_marked_silent(entity: dict[str, Any], text: str) -> bool:
    """True if the sentence containing/immediately following `entity`'s
    mention explicitly says that person did not speak (see
    _SILENCE_MARKERS above) -- checked from the end of the entity's own
    span to the next sentence terminator, so it covers both "Alden was
    silent." and "Alden smiled, but didn't comment." without also
    reaching into an unrelated later sentence.
    """
    end = entity["end"]
    m = _SENTENCE_END_RE.search(text, end)
    sentence_end = m.end() if m else len(text)
    return bool(_SILENCE_AFTER_RE.search(text[end:sentence_end]))


def _mention_inside_a_quote(entity: dict[str, Any], quotes: list[dict[str, Any]]) -> bool:
    """True if `entity`'s span falls inside some OTHER quote's span --
    i.e. the name was spoken (addressed, or merely mentioned) by a
    character, rather than appearing in narration. Confirmed real and
    needed: "I'm sorry, Alden, if you have..." is Corvin directly
    addressing Alden from within Corvin's own extended quote -- "Alden"
    there is nearer to a later, unrelated quote than the real speaker's
    own name is, and isn't caught by the silence-marker check above since
    nothing nearby says Alden himself was silent. A name mentioned
    inside someone else's dialogue is not evidence that name is about to
    speak next.
    """
    return any(q["start"] <= entity["start"] < q["end"] for q in quotes)


_RHETORICAL_QUESTION_LOOKAHEAD_CHARS = 5


def mention_is_rhetorical_identity_question(
    entity: dict[str, Any], text: str, quotes: list[dict[str, Any]]
) -> bool:
    """True if `entity`'s mention sits inside quoted dialogue AND is
    immediately followed (skipping only whitespace) by a '?' -- the shape
    of a mocking identity taunt ("Play at being a Knowing One? A
    Magician?"), not a physical place. Confirmed real and needed: spaCy
    tags "Magician" GPE here purely because it's a capitalized noun in
    that position, and with nothing else in the whole book to ground it
    as a place, it went on to get a fully-described, entirely fabricated
    location writeup in a real generated module -- the LLM summarization
    step, given only "Play at being a Knowing One? A Magician?" as
    evidence, wrote back "A place where one can play at being a Knowing
    One or a Magician." rather than recognizing there's no place here at
    all. A location never answers a "what are you playing at being?"
    question -- only a role/identity does.
    """
    if not _mention_inside_a_quote(entity, quotes):
        return False
    after = text[entity["end"]:entity["end"] + _RHETORICAL_QUESTION_LOOKAHEAD_CHARS]
    return after.lstrip().startswith("?")


def attribute_quote(
    quote: dict[str, Any],
    text: str,
    entities: list[dict[str, Any]] | None = None,
    quotes: list[dict[str, Any]] | None = None,
) -> str | None:
    """Attribute a quote (as returned by extract_quotes) to a speaker.

    Tries, in order:
    1. A dialogue tag immediately after the quote ("...," said X / "...," X said).
    2. A dialogue tag immediately before the quote (X said, "...").
    3. The nearest PERSON entity (from `entities`, e.g. detect_named_entities's
       output) whose span starts before the quote, isn't itself marked as
       silent (see _mention_marked_silent), and -- when `quotes` (the full
       list from extract_quotes) is supplied -- isn't itself a mention
       inside a DIFFERENT quote (see _mention_inside_a_quote) -- a much
       weaker signal (correct only when the nearest named character is
       actually the speaker, which is common but not guaranteed in a
       multi-character scene), used only when no explicit tag exists.

    Returns None rather than guessing further -- an unattributed quote is a
    correct, honest result; a wrong attribution silently baked into
    downstream data is not.
    """
    after = text[quote["end"]:quote["end"] + _TAG_LOOKAROUND_CHARS]
    m = _TAG_AFTER_RE.match(after)
    if m:
        return m.group(1) or m.group(2)

    before = text[max(0, quote["start"] - _TAG_LOOKAROUND_CHARS):quote["start"]]
    m = _TAG_BEFORE_RE.search(before)
    if m:
        return m.group(1)

    if entities:
        candidates = [
            e for e in entities
            if e.get("type") == "PERSON"
            and e["start"] < quote["start"]
            and not _mention_marked_silent(e, text)
            and not (quotes and _mention_inside_a_quote(e, quotes))
        ]
        if candidates:
            return max(candidates, key=lambda e: e["start"])["text"]

    return None


# ---------------------------------------------------------------------------
# Named entity detection (spaCy NER)
# ---------------------------------------------------------------------------

_NLP = None  # lazily loaded, module-level cache -- loading en_core_web_sm
             # per call would be needlessly slow for repeated use.


def _get_nlp():
    global _NLP
    if _NLP is None:
        import spacy  # deferred import -- Phase 0 is meant to be usable
                       # without spaCy installed for callers that only need
                       # detect_chapters/extract_quotes/flag_* below.
        _NLP = spacy.load("en_core_web_sm")
    return _NLP


# A location never speaks, moves, or acts -- it is grammatically always
# either a destination or a source, never an agent. So a name spaCy
# tagged PERSON that NEVER once appears as a grammatical subject
# (nsubj/nsubjpass/csubj) anywhere in the whole text, but DOES appear at
# least once as the object of a verb or preposition (pobj/dobj -- "came
# FROM X", "arrived AT X", "in front of X"), is confidently a
# misclassified location, not a person under-sampled by chance. Confirmed
# real against this project's own source book: "Harrow", "Harrow Gate",
# and "Narakort Inn" are tagged PERSON by spaCy's small model but never
# once act as a subject across 25+ pages (14, 1, and 1 mentions
# respectively, all pobj/dobj) -- while real named characters ("Alden",
# 65 mentions; "Corvin", 36; "Selarzel", 5) are each a subject at least
# once. Tested against every PERSON-tagged span in the real chapter: this
# reclassifies exactly the 3 real location mistags and zero real people
# (checked in particular against a spurious, unrelated GPE mistag
# elsewhere on "Corvin" -- none of HIS PERSON-tagged mentions happen to
# sit at a locative object position, so this rule correctly leaves him
# alone despite that stray tag). Zero model calls -- spaCy's own
# dependency parse, already computed as part of the same `nlp(text)`
# call this function already makes.
#
# Deliberately requires "ever an object" too, not just "never a
# subject" alone -- a real but very sparsely-mentioned person who simply
# never happened to land in a parsed subject/object position at all
# would otherwise get reclassified on no positive evidence, only an
# absence of it. Honest residual limitation: a genuinely minor named
# person mentioned ONLY as an object across an entire book (never once
# acting or speaking) would still be wrongly reclassified -- rare for a
# character worth naming at all, but a real, accepted tradeoff, not a
# guarantee.
_SUBJECT_DEPS = {"nsubj", "nsubjpass", "csubj"}
_OBJECT_DEPS = {"pobj", "dobj"}

# A name directly ADDRESSED inside quoted dialogue ("Go get the men,
# Treska!") is a vocative -- only a person can be spoken to by name.
# Confirmed real and needed: spaCy's small parser doesn't just mistag
# "Treska" here, it MISPARSES the whole construction, treating the
# vocative as an appositive of "the men" (dep_="appos", head="men")
# rather than recognizing direct address at all -- the subject/object
# check above never even has a chance to run, since it only looks at a
# PERSON-tagged span's own dependency role, and this one was never
# tagged PERSON to begin with (spaCy tagged it GPE).
#
# Deliberately END-of-quote only, not start-of-quote: tested against
# every real quote in this project's own source text, "start of quote,
# capitalized word, comma" produced a real false positive ("Yes, sir,"
# matched "Yes" -- just an ordinary capitalized filler word opening the
# line, not a name), while the end-of-quote shape had zero false
# positives across all 26 real quotes and caught the one real target
# case. Also gated on the matched name being independently recognized as
# SOME entity by spaCy elsewhere (see detect_named_entities below) --
# this regex only ever RECLASSIFIES an entity spaCy already found, never
# invents one from scratch.
_VOCATIVE_END_RE = re.compile(r",\s+([A-Z][a-zA-Z]+)[.!?]?$")


def _vocative_addressed_names(text: str) -> set[str]:
    """Names found in vocative (directly-addressed) position at the end
    of a quoted line of dialogue -- see _VOCATIVE_END_RE above."""
    names: set[str] = set()
    for quote in extract_quotes(text):
        m = _VOCATIVE_END_RE.search(quote["text"])
        if m:
            names.add(m.group(1))
    return names


# Same title-word vocabulary as _TITLE_OF_LIST_RE below, shared so a name
# gets the identical "is this a royal/noble title" judgment whichever
# direction it's being used in (extracting territories out of a title, or
# confirming a name IS a person because a title follows it).
_TITLE_WORDS = (
    r"King|Queen|Duke|Duchess|Lord|Lady|Count|Countess|Baron|Baroness|"
    r"Emperor|Empress|Prince|Princess"
)
_TITLE_PREFIX_RE = re.compile(rf"^(?:{_TITLE_WORDS})\s+(.+)$")


def strip_royal_title_prefix(name: str) -> str | None:
    """Strips a leading royal/noble title word ("King Vizimir" ->
    "Vizimir"), or returns None if `name` doesn't start with one. For a
    caller checking whether a candidate LOCATION name is actually an
    already-known PERSON wearing a title -- a DIFFERENT construction from
    find_title_or_kinship_person_names above (title glued directly onto
    the name, no comma, vs. "Name, Title of..."). Confirmed real: spaCy
    tagged "King Vizimir" as its own separate, wrongly-typed entity span
    in this project's own source book, distinct from the many correctly-
    PERSON-tagged bare "Vizimir" mentions elsewhere in the same text --
    the existing person/location cross-contamination guard
    (tools/entity_extract.py's discover_entities) only ever compared
    EXACT names, so "king vizimir" != "vizimir" let it slip through.
    """
    m = _TITLE_PREFIX_RE.match(name)
    return m.group(1) if m else None

# "Ivardra, King of Temeria..." -- a name immediately followed by a comma
# and a royal/noble title is strong, deterministic evidence the name is a
# PERSON, independent of whatever spaCy's own NER tagged it as. Confirmed
# real and severe against this project's own source book: "Ivardra" is
# tagged ORG 36 times and GPE once across the whole text -- PERSON zero
# times -- despite this exact construction appearing in it (see
# PHRASING_LOOP_LOG.md's round 1 for where this was first diagnosed, and
# PROOFREAD_LOOP_LOG.md for where a fuller text finally made it fixable).
_NAME_BEFORE_TITLE_RE = re.compile(
    rf"\b([A-Z][\w'-]*(?:\s+[A-Z][\w'-]*)*),\s+(?:{_TITLE_WORDS})\b"
)

# "his daughter, Dalka" / "her son, X" -- a name introduced through a
# kinship relation is the same kind of strong, deterministic PERSON
# signal, for a character who's never given a title at all. Confirmed
# real: "Dalka" is introduced via "his daughter, Dalka, to marry Ivardra"
# and, like Ivardra, is never tagged PERSON by spaCy either.
_KINSHIP_WORDS = r"daughter|son|brother|sister|father|mother|wife|husband|sibling|child"
_NAME_AFTER_KINSHIP_RE = re.compile(
    rf"\b(?:his|her|their)\s+(?:{_KINSHIP_WORDS}),?\s+([A-Z][\w'-]*)\b"
)

# "Medell, his father" -- the mirror image of _NAME_AFTER_KINSHIP_RE: the
# name comes FIRST, with the kinship relation trailing as an appositive,
# rather than the kinship term introducing the name. Confirmed real and
# needed: "During the reign of old Medell, his father, when our gracious
# king..." is Medell's ONLY mention in the whole book -- spaCy tags him
# GPE/LOC (never once PERSON), and neither existing pattern matches this
# word order, so he was still misclassified as a location even after
# rounds 1-2 of this project's own proofread loop.
_NAME_BEFORE_KINSHIP_RE = re.compile(
    rf"\b([A-Z][\w'-]*(?:\s+[A-Z][\w'-]*)*),\s+(?:his|her|their)\s+(?:{_KINSHIP_WORDS})\b"
)

# Ordinary words that are capitalized for grammatical reasons (sentence-
# initial position, or the pronoun "I", always capitalized regardless of
# position) rather than because they're a proper name. Confirmed real and
# necessary: without this, _NAME_BEFORE_TITLE_RE matched "But I" as a
# "name" in "...as their savior and true monarch. But I, Lord Ulorric, do
# not..." -- "But" is sentence-initial, "I" is a capitalized pronoun, and
# together they just happen to sit right before ", Lord" the same way a
# real name would. Deliberately short and conservative, same convention
# as this module's other common-word exclusion lists.
_COMMON_LEAD_WORDS = {
    "but", "no", "yes", "and", "so", "the", "a", "an", "i", "he", "she",
    "it", "they", "we", "you", "this", "that", "these", "those", "his",
    "her", "their", "your", "my", "our", "not", "if", "as", "when",
    "while", "then", "now", "here", "there",
}


def _is_plausible_name(candidate: str) -> bool:
    """Rejects a regex-captured "name" where ANY word is ordinary
    grammatical capitalization rather than part of a real proper name --
    see _COMMON_LEAD_WORDS' own comment for the confirmed real false
    positive this guards against.
    """
    return all(word.lower() not in _COMMON_LEAD_WORDS for word in candidate.split())


def find_title_or_kinship_person_names(text: str) -> set[str]:
    """Names with strong, deterministic evidence of being a PERSON that
    spaCy's small NER model may still mistag as something else -- see
    _NAME_BEFORE_TITLE_RE/_NAME_AFTER_KINSHIP_RE/_NAME_BEFORE_KINSHIP_RE's
    own comments for the three confirmed-real patterns this catches. A
    caller (detect_named_entities) uses this to reclassify an ALREADY-
    DETECTED entity span to PERSON, the same way _vocative_addressed_names
    already does for names directly addressed in dialogue -- this never
    invents a new entity from a bare regex match with no independent NER
    evidence behind it.
    """
    names: set[str] = set()
    for m in _NAME_BEFORE_TITLE_RE.finditer(text):
        candidate = m.group(1)
        if _is_plausible_name(candidate):
            names.add(candidate)
    for m in _NAME_AFTER_KINSHIP_RE.finditer(text):
        candidate = m.group(1)
        if _is_plausible_name(candidate):
            names.add(candidate)
    for m in _NAME_BEFORE_KINSHIP_RE.finditer(text):
        candidate = m.group(1)
        if _is_plausible_name(candidate):
            names.add(candidate)
    return names


# A genuine proper noun never contains a question mark, exclamation
# mark, quote mark, or dash -- these indicate spaCy's span crossed a
# sentence or quoted-dialogue boundary rather than capturing one real
# name. Confirmed real against this project's own source book: spaCy
# tagged "fool?—he" (a rhetorical question interrupted by an
# em-dash) and a dialogue-interrupted span around "Selarzel smiled" as
# single "location" entities.
_GARBLED_ENTITY_PUNCTUATION_RE = re.compile(r'[?!"‘’“”—–]')


def _looks_like_garbled_entity_span(text: str) -> bool:
    return bool(_GARBLED_ENTITY_PUNCTUATION_RE.search(text))


def _has_lowercase_occurrence_elsewhere(word: str, text: str) -> bool:
    """True if `word` also appears with a lowercase first letter, as a
    whole word, anywhere else in `text`. A real proper noun essentially
    never does -- English capitalization keeps a name capitalized
    everywhere -- while an ordinary common noun that only got
    capitalized here because it opened a sentence or a one-word
    dialogue exclamation/question usually does. Confirmed real against
    this project's own source book: "magic"/"rest"/"dusk"/"rumor"/
    "spells"/"wraiths" (all common English words spaCy mistagged as
    entities here) each have a lowercase occurrence elsewhere; none of
    several confirmed-real single-word entities checked (Alden, Harrow,
    Corvin, Ivardra, Wenotor, Redania, Medell, Dalka) ever do. Not
    perfect -- a common word that HAPPENS to only ever appear
    capitalized in this particular text (confirmed real: "Majesty",
    "Crocodile") still slips through -- an honest, accepted residual
    limitation short of an actual dictionary-word lookup.
    """
    if not word:
        return False
    pattern = re.escape(word[0].lower() + word[1:])
    return bool(re.search(rf"(?<![A-Za-z]){pattern}(?![A-Za-z])", text))


def detect_named_entities(text: str) -> list[dict[str, Any]]:
    """PERSON/GPE/LOC/ORG spans via spaCy's small English model.

    Honest limitation, confirmed against this project's own real source
    material ("The Hunter"): general-purpose NER trained on
    real-world news/Wikipedia text frequently mislabels fantasy names --
    "King Ivardra" came back ORG, and a handful of real place names came
    back PERSON. The PERSON-mistag case is corrected here using each
    name's own grammatical usage across the whole text (see
    _SUBJECT_DEPS/_OBJECT_DEPS above), and a name spaCy tags as anything
    else but that's directly ADDRESSED by name inside quoted dialogue is
    corrected to PERSON (see _vocative_addressed_names above), and a name
    that's immediately followed by a royal/noble title ("Ivardra, King
    of...") or introduced through a kinship relation ("his daughter,
    Dalka") is ALSO corrected to PERSON (see
    find_title_or_kinship_person_names above) -- confirmed real and
    necessary: "Ivardra" itself is tagged ORG 36 times and GPE once
    across this project's own source book, PERSON zero times, despite
    that exact "Ivardra, King of..." construction appearing in the text;
    grammatical usage and vocative-addressing alone never catch this
    case. Two further, honestly-partial filters drop a span entirely rather than
    reclassify it: one for garbled punctuation crossing a sentence/quote
    boundary (_looks_like_garbled_entity_span), one for an ordinary
    common noun spaCy capitalization-mistagged as a proper noun
    (_has_lowercase_occurrence_elsewhere) -- callers should still treat
    the returned `text` as reliable (it is always a literal substring of
    the source -- this can never invent a name, unlike a generative
    pass) and the `type` label as a well-evidenced hint, not a
    certainty; the ORG case and any mistag none of these checks catch
    remain open, honestly-documented limitations. Requires
    `spacy` and the `en_core_web_sm` model to be installed; raises
    ImportError/OSError if not, rather than failing silently -- callers
    that can't guarantee the dependency is present should catch and
    degrade gracefully.
    """
    nlp = _get_nlp()
    doc = nlp(text)

    ever_subject: set[str] = set()
    ever_object: set[str] = set()
    for ent in doc.ents:
        if ent.label_ != "PERSON":
            continue
        dep = ent.root.dep_
        if dep in _SUBJECT_DEPS:
            ever_subject.add(ent.text)
        elif dep in _OBJECT_DEPS:
            ever_object.add(ent.text)
    reclassify_as_location = ever_object - ever_subject

    # Only trust a vocative/title/kinship regex match for a name spaCy
    # already recognized as SOME entity elsewhere -- this reclassifies an
    # existing entity, it never invents a brand new one from a bare
    # regex guess (a stray capitalized word at a quote's end that isn't
    # actually a name has no independent entity evidence to lean on).
    all_entity_texts = {ent.text for ent in doc.ents}
    vocative_names = _vocative_addressed_names(text) & all_entity_texts
    title_or_kinship_names = find_title_or_kinship_person_names(text) & all_entity_texts

    results = []
    for ent in doc.ents:
        if ent.label_ not in ("PERSON", "GPE", "LOC", "ORG"):
            continue
        if _looks_like_garbled_entity_span(ent.text):
            continue
        if _has_lowercase_occurrence_elsewhere(ent.text, text):
            continue
        if ent.text in vocative_names or ent.text in title_or_kinship_names:
            label = "PERSON"
        elif ent.label_ == "PERSON" and ent.text in reclassify_as_location:
            label = "GPE"
        else:
            label = ent.label_
        results.append({"text": ent.text, "type": label, "start": ent.start_char, "end": ent.end_char})
    return results


# A same-length, single-character-substitution difference between two
# PERSON names is the exact signature of a PDF text-extraction/OCR
# artifact, not two different characters. Confirmed real against this
# project's own source book: the actual pypdf-extracted text genuinely
# contains BOTH "Selarzel" (6 occurrences) and "Segelen" (1), and both
# "Corvin" (40) and "Velerod" (1) -- not model hallucinations (every
# name here is spaCy's own literal span, never generated) and not a
# display artifact (confirmed via raw byte inspection of the written
# campaign.yaml) -- the extracted text really does contain both
# spellings, and without this, the minority spelling becomes its own
# separate, wrongly-duplicated NPC. Deliberately kept OUT of
# detect_named_entities itself (unlike the type-reclassification checks
# above) -- rewriting a span's own `text` field there would break this
# whole module's central guarantee that a reported span is always a
# literal substring of the source at its own reported offset. Instead
# this returns an alias MAP for a caller (EntityLedger, via its own
# alias_proper_name method) to apply the same way every other merge
# mechanism in this project works -- canonical-name resolution, never
# silently rewritten raw detection data.
_MIN_TYPO_MERGE_NAME_LENGTH = 5


def find_person_spelling_variant_aliases(person_entities: list[dict[str, Any]]) -> dict[str, str]:
    """{minority_spelling: majority_spelling} for PERSON entities whose
    text differs by exactly one character at the same position (same
    length) from a more-frequently-occurring PERSON name in the same
    list. Deliberately narrow to avoid reintroducing the real
    over-merging bug this project already hit once, in the OTHER
    direction (an old fuzzy word-overlap NPC-dedup pass wrongly merged
    "Ulorric" and "Selarzel," two genuinely different characters, because
    it compared whole words/substrings, not individual characters):
    requires the SAME length, EXACTLY one differing character position,
    and a minimum length of 5 -- a short name is far more likely to have
    a genuinely different name just one letter off by coincidence, while
    two 5+ character names differing by exactly one position essentially
    only happens for a real typo/OCR variant of the identical name. Only
    ever maps TOWARD whichever spelling is MORE frequent (ties broken
    alphabetically, for determinism) -- never invents a third spelling.
    """
    counts = Counter(e["text"] for e in person_entities if e["type"] == "PERSON")
    if len(counts) < 2:
        return {}
    distinct_names = sorted(counts, key=lambda n: (-counts[n], n))
    canonical_for: dict[str, str] = {}
    for name in distinct_names:
        if name in canonical_for:
            continue
        canonical_for[name] = name
        if len(name) < _MIN_TYPO_MERGE_NAME_LENGTH:
            continue
        for other in distinct_names:
            if other in canonical_for or len(other) != len(name):
                continue
            if sum(1 for a, b in zip(name, other) if a != b) == 1:
                canonical_for[other] = name
    return {k: v for k, v in canonical_for.items() if k != v}


# ---------------------------------------------------------------------------
# Death / deadline candidate flagging
# ---------------------------------------------------------------------------

_DEATH_KEYWORDS = (
    "died", "dead", "death", "killed", "slain", "murdered", "perished", "dying",
)


def flag_death_candidates(text: str, entity_name: str) -> list[str]:
    """Sentences that mention `entity_name` in proximity to a death-related
    keyword -- a CANDIDATE signal for a narrative death, not a certainty
    (e.g. "nearly died" or "feared him dead" would still match; a caller
    treating this as a bounded classification input, per
    EXTRACTION_REARCHITECTURE_PLAN.md Phase 4's pattern, should ask a
    narrow yes/no question against each candidate sentence rather than
    trusting the keyword match alone).
    """
    if not entity_name.strip():
        return []
    sentences = re.split(r"(?<=[.!?])\s+", text)
    name_lower = entity_name.lower()
    return [
        s.strip() for s in sentences
        if name_lower in s.lower() and any(kw in s.lower() for kw in _DEATH_KEYWORDS)
    ]


# Reuses the exact pattern already proven in tools/import_adventure.py's
# _scan_chunk_signals (not imported directly, to keep this module
# standalone/dependency-free from the rest of the importer) -- prose
# almost always spells out small numbers ("three days", not "3 days"), so
# this must match number WORDS, not just digits.
_DEADLINE_RE = re.compile(
    r"\b(?:\d+|a|one|two|three|four|five|six|seven|eight|nine|ten|"
    r"eleven|twelve|several|few|many|couple|dozen)\s+"
    r"(day|days|week|weeks|hour|hours|minute|minutes|month|months)\b",
    re.IGNORECASE,
)


def flag_event_candidates(text: str) -> list[dict[str, Any]]:
    """Sentences containing an explicit day/week/hour/month count -- a
    candidate for a QUEST/EVENT deadline, not a confirmed one. Returns
    {"sentence": str, "match": str} per hit, `match` being the exact
    "N unit" phrase found, so a downstream bounded LLM call can be asked
    "is this sentence describing a real in-fiction deadline?" against a
    small, pre-identified span instead of the whole chunk.
    """
    sentences = re.split(r"(?<=[.!?])\s+", text)
    candidates: list[dict[str, Any]] = []
    for s in sentences:
        m = _DEADLINE_RE.search(s)
        if m:
            candidates.append({"sentence": s.strip(), "match": m.group(0)})
    return candidates


# ---------------------------------------------------------------------------
# LORE / ENCOUNTER candidate flagging -- Phase 4 of
# EXTRACTION_REARCHITECTURE_PLAN.md
# ---------------------------------------------------------------------------

# Backstory/worldbuilding-reveal vocabulary. Same honest-limitation spirit
# as this module's other curated lists: under-matches on unusual phrasing
# rather than over-matching.
_LORE_KEYWORDS = {
    "secret", "secretly", "revealed", "revelation", "years ago", "long ago",
    "history", "legend", "curse", "cursed", "prophecy", "betrayed", "betrayal",
    "origin", "truth", "hidden", "discovered", "ancient", "forgotten",
    "rumor", "rumored", "whispered",
}

# Violence/threat vocabulary for ENCOUNTER candidate flagging. Deliberately
# NOT the same list as app/core/npc_stat_tiers.py's _THREAT_KEYWORDS (that
# one scores narrative danger for stat assignment; this one is a coarse
# pre-filter for "does this passage even mention violence at all" -- the
# actual high bar -- SUSTAINED threat, not an animal hunt / play-fight /
# single blow / chase / argument / rumored threat, per
# story_chunk_extract.txt's own extensive exclusion list -- is
# deliberately NOT applied here. This is only a cheap filter to avoid an
# LLM call on the overwhelming majority of non-violent passages; the
# downstream bounded classification call (tools/entity_extract.py's
# classify_encounter_candidate) is what actually enforces the real bar.
#
# Entries are STEMS, not whole words, so a substring check (`kw in
# s_lower`) also catches ordinary inflections ("attack" catches attacked/
# attacking/attacker) without listing every form -- explicit irregular
# forms ("fought", "struck", "bled") are listed separately since they
# don't share a stem with their base verb. Confirmed real and severe: the
# first version of this list (whole words like "attacked", "struck",
# "screamed") caught ZERO candidates against this project's own actual
# tavern-brawl chunk text -- the real prose uses "strike" (not "struck"),
# "slashed" (not in the list at all), "scream" (not "screamed"),
# "writhing"/"convulsing" (not anticipated), "grabbing"/"knocked" -- none
# of which the original narrow list matched. A synthetic test sentence
# written to include the "right" keywords passed while the real book
# text silently produced nothing, which is exactly the kind of gap this
# project's testing discipline exists to catch before it ships.
_ENCOUNTER_KEYWORDS = {
    "attack", "fight", "fought", "strike", "struck", "charg", "lunge",
    "wound", "bleed", "bled", "blood", "scream", "monster", "beast",
    "kill", "slash", "stab", "grab", "knock", "punch", "shove", "chok",
    "convuls", "writh", "dagger", "blade", "sword", "gasp",
}


def _split_sentences_with_offsets(text: str) -> list[tuple[str, int]]:
    r"""Same sentence splitting used throughout this module
    (`re.split(r"(?<=[.!?])\s+", text)`), but also returns each sentence's
    starting character offset in `text` -- needed by callers (Phase 5's
    event clustering) that need to know WHERE in the whole book a flagged
    passage occurs, not just its text. Re-locates each already-split
    sentence via a forward-scanning `.find()` (monotonically advancing,
    so it can't accidentally match an earlier occurrence) rather than a
    different splitting regex, guaranteeing identical boundaries to every
    other sentence-splitting call in this module.
    """
    sentences = re.split(r"(?<=[.!?])\s+", text)
    result: list[tuple[str, int]] = []
    search_from = 0
    for s in sentences:
        idx = text.find(s, search_from)
        if idx == -1:
            idx = search_from
        result.append((s, idx))
        search_from = idx + len(s)
    return result


def _flag_grouped_candidates(text: str, keywords: set[str]) -> list[dict[str, Any]]:
    """Shared grouping logic for flag_lore_candidates/
    flag_encounter_candidates: sentences within 2 of each other that both
    match `keywords` are merged into ONE passage (with a sentence of
    context on each side) rather than reported as separate, overlapping
    candidates -- a multi-sentence backstory reveal or a sustained fight
    description needs to be judged as one whole span, not fragments.
    Each candidate also carries its own starting character `offset` in
    `text`, for callers that need chronological position (Phase 5).
    """
    sentences_with_offsets = _split_sentences_with_offsets(text)
    sentences = [s for s, _ in sentences_with_offsets]
    hit_indices = [i for i, s in enumerate(sentences) if any(kw in s.lower() for kw in keywords)]
    if not hit_indices:
        return []

    groups: list[list[int]] = [[hit_indices[0]]]
    for idx in hit_indices[1:]:
        if idx - groups[-1][-1] <= 2:
            groups[-1].append(idx)
        else:
            groups.append([idx])

    candidates: list[dict[str, Any]] = []
    for group in groups:
        lo = max(0, group[0] - 1)
        hi = min(len(sentences), group[-1] + 2)
        candidates.append({
            "passage": " ".join(sentences[lo:hi]),
            "offset": sentences_with_offsets[lo][1],
        })
    return candidates


def flag_lore_candidates(text: str) -> list[dict[str, Any]]:
    """Passages containing backstory/worldbuilding-reveal language -- a
    CANDIDATE signal for a LORE entry, not a confirmed one. Returns
    {"passage": str} per candidate, nearby hits merged into one passage
    with surrounding context (see _flag_grouped_candidates)."""
    return _flag_grouped_candidates(text, _LORE_KEYWORDS)


def flag_encounter_candidates(text: str) -> list[dict[str, Any]]:
    """Passages containing violence/threat language -- a CANDIDATE signal
    for an ENCOUNTER, not a confirmed one (see module-level comment on
    _ENCOUNTER_KEYWORDS for why the real "sustained threat" bar is
    deliberately NOT applied here). Returns {"passage": str} per
    candidate, nearby hits merged (see _flag_grouped_candidates)."""
    return _flag_grouped_candidates(text, _ENCOUNTER_KEYWORDS)


# ---------------------------------------------------------------------------
# Entity naming continuity -- Phase 1 of EXTRACTION_REARCHITECTURE_PLAN.md
# ---------------------------------------------------------------------------

# Common generic nouns fiction uses to refer to a not-yet-named character
# ("the stranger", "a traveler", "the outsider"). Deliberately a curated
# list, not an attempt at general noun-phrase classification -- a
# book-specific term will NOT be caught unless added here -- an honest,
# stated limitation, not a silent gap: extend the list per-book if a
# specific term matters. "valish" is included below not as a generic
# English noun but as a confirmed real example of exactly this: it's the
# demonym "The Hunter" uses for its still-unnamed protagonist
# ("the Valish"), and without it in this list the ledger would NOT fold
# that reference into the same placeholder as "the stranger"/"the
# outsider" -- reproducing, not fixing, the real fragmentation bug this
# phase exists to close.
_GENERIC_UNNAMED_PERSON_NOUNS = {
    "stranger", "man", "woman", "outsider", "traveler", "traveller", "figure",
    "newcomer", "visitor", "rider", "soldier", "boy", "girl", "hunter",
    "knight", "warrior", "wanderer", "youth", "elder", "guard", "priest",
    "merchant", "monk", "beggar", "thief", "assassin", "sailor", "farmer",
    "innkeeper", "captain", "guest", "valish",
    # "thug"/"bandit"/"attacker" added after a real, confirmed gap: a
    # delivered campaign (campaigns/example_campaign) recorded
    # an encounter's generic attacker(s) as "bandits"/"a thug" and a
    # separately-tracked "Pockmarked Man" NPC as if they were different
    # people, when the source material meant them as the same person --
    # these nouns weren't even recognized as generic references at all
    # before this, so EntityLedger.merge's apposition mechanism (see
    # below) had nothing to work with for exactly the case it exists to
    # fix.
    "thug", "bandit", "attacker",
}
# Plural-tolerant noun alternation, shared by all three regexes below --
# "one of the thugs"/"the guards" (plural, group membership) is the
# natural English phrasing for exactly the apposition case
# find_apposition_merges/EntityLedger.merge exists for (confirmed real:
# the motivating campaign bug described a group as "2 bandits and a
# thug"), so plain singular-only matching would miss it. Regular nouns
# get an optional trailing "s"; "man"/"woman" pluralize irregularly
# ("men"/"women") and are listed explicitly. _singularize_noun (below)
# normalizes a matched plural back to its singular form wherever the
# noun is used as a lookup/dict key afterward.
_PLURAL_TOLERANT_NOUN_ALTERNATION = "|".join(
    sorted(n + "s?" for n in _GENERIC_UNNAMED_PERSON_NOUNS if n not in ("man", "woman"))
    + ["men", "man", "women", "woman"]
)


def _singularize_noun(word: str) -> str:
    """Normalize a matched (possibly plural) generic noun back to its
    singular form, for use as a lookup/dict key. "men"/"women" (the only
    irregular plurals in _GENERIC_UNNAMED_PERSON_NOUNS) are mapped
    explicitly; every other noun in the list has a regular "-s" plural,
    safe to strip blindly since none of the singular forms themselves
    end in "s"."""
    word = word.lower()
    if word == "men":
        return "man"
    if word == "women":
        return "woman"
    if word.endswith("s") and word[:-1] in _GENERIC_UNNAMED_PERSON_NOUNS:
        return word[:-1]
    return word


_GENERIC_REFERENCE_RE = re.compile(
    r"^(?:the|a|an)\s+(?:[a-z]+\s+){0,2}(" +
    _PLURAL_TOLERANT_NOUN_ALTERNATION + r")$",
    re.IGNORECASE,
)
# Same noun list, unanchored, for SCANNING free text (find_generic_
# unnamed_references below) rather than classifying an already-isolated
# candidate phrase (_is_generic_unnamed_reference above) -- two different
# jobs the anchored ^...$ form can't do both of at once.
_GENERIC_REFERENCE_SCAN_RE = re.compile(
    r"\b(?:the|a|an)\s+(?:[a-z]+\s+){0,2}(?:" +
    _PLURAL_TOLERANT_NOUN_ALTERNATION + r")\b",
    re.IGNORECASE,
)


def _is_generic_unnamed_reference(phrase: str) -> bool:
    """True for a descriptive reference like "the stranger" or "a
    pockmarked traveler" -- False for anything that looks like an actual
    proper name (e.g. "Alden", "Corvin"). Deliberately conservative:
    only recognizes the noun-list above, so it will under-match on
    unusual book-specific terms rather than over-match and risk treating
    a real name as generic.
    """
    return bool(_GENERIC_REFERENCE_RE.match(phrase.strip()))


def find_generic_unnamed_references(text: str) -> list[dict[str, Any]]:
    """Every occurrence of a generic unnamed-person reference ("the
    stranger", "a traveler", ...) anywhere in `text`, in reading order.
    Returns {"phrase": str, "offset": int} per match.

    This is the free-text-scanning counterpart to
    _is_generic_unnamed_reference's single-phrase classification --
    needed because Phase 1 only classified a phrase already handed to it
    (e.g. by an NPC-name field an LLM produced); Phase 3's per-entity
    extraction needs to find where these references occur in raw prose
    with nothing handed to it yet.

    Skips ALL-CAPS lines (a title/heading, not prose) before scanning --
    confirmed real and severe against this project's own source material:
    "THE HUNTER" is this book's own title heading, sitting on its own
    line before the narrative even starts, and "hunter" is one of the
    generic-unnamed-person nouns. Being the very first match in the whole
    text, it became the sole pending placeholder that literally every
    later DISTINCT unnamed character in the opening scene (the innkeeper,
    the pockmarked man, a second man, a woman) then got incorrectly
    folded into -- a title heading isn't a character reference at all,
    let alone the SAME one as five different people.
    """
    hits: list[dict[str, Any]] = []
    offset = 0
    for line in text.split("\n"):
        stripped = line.strip()
        is_all_caps_heading = bool(stripped) and stripped == stripped.upper() and any(c.isalpha() for c in stripped)
        if not is_all_caps_heading:
            for m in _GENERIC_REFERENCE_SCAN_RE.finditer(line):
                hits.append({"phrase": m.group(0), "offset": offset + m.start()})
        offset += len(line) + 1  # +1 for the newline split() consumed
    return hits


# Explicit self-identification patterns -- the ONLY way an entity's
# placeholder is ever promoted to a real name (see EntityLedger.promote
# below). Deliberately narrow: prose that merely NAMES a character in
# passing ("Alden walked in") is not a self-identification and must not
# promote anything -- that's exactly the premature-naming failure this
# phase exists to prevent (a model "helpfully" supplying a name from
# pretrained knowledge). Only the text's own explicit act of naming
# counts.
_NAME_RE = r"[A-Z][a-zA-Z'\-]*(?:\s[A-Z][a-zA-Z'\-]*){0,2}"
_SELF_ID_PATTERNS = [
    # Scoped (?i:...) case-insensitivity on the KEYWORD portion only --
    # a plain re.IGNORECASE flag on the whole pattern would also make the
    # name-capture group's [A-Z] match lowercase letters, silently
    # defeating the entire point of requiring capitalization to look like
    # a real proper noun (confirmed real: an earlier version of this list
    # did exactly that and matched "known as Alden in these" as the
    # "name").
    re.compile(rf"(?i:my name is) ({_NAME_RE})"),
    re.compile(rf"(?i:call me) ({_NAME_RE})"),
    re.compile(rf"\bI(?:'m| am) ({_NAME_RE})\b"),
    re.compile(rf"(?i:(?:his|her|their) name was) ({_NAME_RE})"),
    re.compile(rf"({_NAME_RE}), (?i:(?:as )?(?:they|people) called (?:him|her|them))"),
    re.compile(rf"(?i:known as) ({_NAME_RE})"),
]


def detect_self_identification(text: str) -> list[dict[str, Any]]:
    """Real names the source text itself explicitly states via a
    recognizable self-ID/naming pattern ("My name is X", "X, they called
    him", "known as X", ...). Returns {"name": str, "offset": int} per
    match, in reading order.

    This is the ONLY legitimate source of a real proper name in this
    module -- deliberately narrower than "any capitalized word," since
    the whole point is to never promote a placeholder to a name the text
    didn't actually state as such.
    """
    hits: list[dict[str, Any]] = []
    for pattern in _SELF_ID_PATTERNS:
        for m in pattern.finditer(text):
            hits.append({"name": m.group(1), "offset": m.start()})
    hits.sort(key=lambda h: h["offset"])
    return hits


def self_id_dialogue_tag_name(
    self_id_offset: int, quotes: list[dict[str, Any]], text: str
) -> str | None:
    """If `self_id_offset` (a detect_self_identification hit's own offset)
    falls inside a quoted span, and that quote has an explicit
    third-person dialogue tag ("said X" / "X said") immediately before or
    after it, returns the tagged name -- otherwise None. Reuses the same
    tag patterns attribute_quote does (_TAG_AFTER_RE/_TAG_BEFORE_RE), but
    for a different purpose: EntityLedger.promote's own docstring assumes
    a self-ID "almost always immediately follows a reference to the
    person doing the identifying," which is exactly wrong when a
    DIFFERENT character was the most recently mentioned one -- confirmed
    real against this project's own source text: "The stranger sat down.
    He no longer carried his sword... 'I am Corvin, castellan of Harrow,'
    said Corvin" promoted the STRANGER's own placeholder to "Corvin",
    silently merging two distinct characters into one entity, because
    "the stranger"/"He" were the most recently touched slot when the
    self-ID fired. A same-name dialogue tag on the self-ID's own quote is
    strong, explicit textual confirmation of exactly WHO is speaking --
    when it's present, discover_entities skips the blind last-touched
    promotion instead of trusting it (see that function's own self_id
    handling).

    _TAG_AFTER_RE/_TAG_BEFORE_RE apply re.IGNORECASE to their WHOLE
    pattern (tolerated in attribute_quote's own use, which never compares
    the result against a required-capitalized name) -- their `[A-Z]`
    capture group therefore also matches a bare lowercase pronoun ("he
    said"), which is never a real name. Confirmed real: caught by this
    function's own test suite. Guarded here (not by tightening the
    shared regexes, which attribute_quote elsewhere doesn't need or want
    changed) by requiring the captured text's own first character to
    actually BE uppercase in the source, not just regex-permitted to be.
    """
    enclosing = next((q for q in quotes if q["start"] <= self_id_offset < q["end"]), None)
    if enclosing is None:
        return None
    after = text[enclosing["end"]:enclosing["end"] + _TAG_LOOKAROUND_CHARS]
    m = _TAG_AFTER_RE.match(after)
    if m:
        name = m.group(1) or m.group(2)
        return name if name and name[0].isupper() else None
    before = text[max(0, enclosing["start"] - _TAG_LOOKAROUND_CHARS):enclosing["start"]]
    m = _TAG_BEFORE_RE.search(before)
    if m:
        name = m.group(1)
        return name if name and name[0].isupper() else None
    return None


## ---------------------------------------------------------------------------
## Multi-slot entity tracking -- fixes a real, confirmed failure found in
## EXTRACTION_REARCHITECTURE_PLAN.md Phase 6's end-to-end validation: the
## original single-pending-slot EntityLedger (below `_VISITOR_SYNONYMS`)
## collapsed SIX distinct real characters (the protagonist, the
## innkeeper, the pockmarked man, several guards, a bystander woman) into
## ONE placeholder against this project's own real tavern-brawl text,
## because it had no way to tell "a new alias for the same not-yet-named
## person" apart from "a different unnamed person entirely".
## ---------------------------------------------------------------------------

# Nouns describing an unfamiliar, newly-arrived person -- these all
# describe the SAME underlying narrative role regardless of which
# specific word the text uses at any given point, so they share ONE
# pending slot. This is what lets "the stranger" -> "the outsider" -> "the
# Valish" all resolve to the same not-yet-named protagonist (the original
# Phase 1 fix), while an established LOCAL ROLE noun ("innkeeper",
# "guard") gets its own separate slot instead of being swept into this
# one just because both happen to be unnamed at the same time.
_VISITOR_SYNONYMS = {
    "stranger", "outsider", "traveler", "traveller", "newcomer", "visitor",
    "figure", "wanderer", "rider", "valish", "hunter",
}
# "guest" deliberately excluded, despite describing someone
# unfamiliar-ish -- confirmed real against actual book text that it
# over-merges: "the few other guests" (a plural reference to ordinary
# OTHER tavern patrons, not the protagonist) was incorrectly folded into
# the protagonist's own visitor slot with "guest" included here. Unlike
# "stranger"/"outsider", "guest" doesn't specifically imply "someone
# whose identity is unknown" -- it just means "someone patronizing this
# place," which applies to any number of different unnamed people at
# once, not one recurring individual.
_MALE_GENERIC_NOUNS = {"man", "boy"}
_FEMALE_GENERIC_NOUNS = {"woman", "girl"}
_VISITOR_SLOT_KEY = "__visitor__"

# Same noun list as _GENERIC_REFERENCE_RE, but with the filler-word span
# CAPTURED (group 1) instead of discarded -- needed to tell "the man"
# (bare, could be the recurring visitor) apart from "the pockmarked man"
# (modified, almost certainly someone else): _is_generic_unnamed_reference
# only needed to know YES/NO; slot-keying needs to know WHICH modifier, if
# any, came before the head noun.
_GENERIC_REFERENCE_DETAIL_RE = re.compile(
    r"^(?:the|a|an)\s+((?:[a-z]+\s+){0,2})(" +
    _PLURAL_TOLERANT_NOUN_ALTERNATION + r")$",
    re.IGNORECASE,
)

# Words that ENUMERATE members of an implied group ("the second guard",
# "the other two guards", "the few other guests") rather than
# individuating one distinct person the way a real descriptive trait
# ("pockmarked") does -- confirmed real against Phase 6's own
# recall/precision review: "second guard"/"third guard"/"other two guard"
# each kept their own slot instead of collapsing to the single "guard"
# role already tracked, and "few other guest" stayed separate from "the
# guest" for the same reason. Stripped from a role noun's modifier before
# keying (see _slot_key_and_gender below) -- deliberately NOT stripped
# from the bare-gender-noun branch above ("the second man" specifically
# means a second, DISTINCT individual, not a fungible member of a class
# the way "the second guard" usually is; collapsing it into the shared
# visitor slot would reintroduce the exact over-merging bug this whole
# module's redesign fixed -- see the module's own header comment).
_ORDINAL_QUANTIFIER_WORDS = {
    "first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth",
    "other", "others", "another", "few", "several", "some", "many",
    "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
    "dozen", "couple", "handful", "score",
}

# Words that mean the scan's 0-2-word lookback (_GENERIC_REFERENCE_SCAN_RE /
# _GENERIC_REFERENCE_DETAIL_RE) caught something that ISN'T a description of
# one distinct person at all -- confirmed real against this project's own
# source text (an example book), reported by the user watching a live import:
# comparing these against a real descriptor like "the old man" is a category
# error, not a same-person/different-person judgment call.
#   - "kind"/"sort"/"type": "the kind of man who followed an order to kill a
#     civilian ship" is a hypothetical CATEGORY of person the narration is
#     musing about, not a character in the scene.
#   - "moment"/"while"/"time": an adverbial opener the lookback swallowed
#     along with an unrelated "the man"/"the woman" later in the same
#     sentence ("After a moment the man said...") -- worse, that "the man"
#     is usually anaphoric to someone already named a few words earlier
#     (Fred, here), not a fresh unnamed character at all.
#   - "behavior"/"habit": an abstract generalization about people in
#     general ("a behavior some men carried at the genetic level"), not one
#     person's trait.
# Checked against every word in the (already quantifier-stripped) modifier,
# not just the first -- "a behavior some men" strips no leading quantifier
# (its first word is "behavior", not a quantifier), so a first-word-only
# check would miss it.
_NON_DESCRIPTIVE_MODIFIER_WORDS = {
    "kind", "sort", "type", "moment", "while", "time", "behavior", "habit",
}


def _strip_ordinal_quantifier_modifier(modifier: str) -> str:
    """Strip LEADING ordinal/quantifier words from a modifier, keeping any
    real descriptive words that follow -- "another wounded" -> "wounded"
    (the quantifier "another" is stripped, the genuine trait "wounded"
    survives), "other two" -> "" (nothing but quantifiers)."""
    words = modifier.split()
    while words and words[0] in _ORDINAL_QUANTIFIER_WORDS:
        words.pop(0)
    return " ".join(words)


def _slot_key_and_gender(phrase: str, visitor_gender: str | None) -> tuple[str, str | None] | None:
    """Which EntityLedger pending slot `phrase` belongs to, and the
    gender it implies (None for role nouns, which carry no gender
    signal). None if `phrase` isn't a recognized generic reference.

    `visitor_gender` is the CURRENT visitor slot's own already-established
    gender, if any -- needed to decide whether a bare, unmodified
    man/woman/boy/girl continues that slot (matching gender, or no gender
    established yet -- this is what lets this book's own literal opening
    words, "the man came from the north", correctly seed the protagonist's
    visitor slot even though "man" itself is not in _VISITOR_SYNONYMS) or
    starts its own distinct slot (a gender conflict -- e.g. a later "a
    woman" when the visitor slot was already established as male).

    Every noun OTHER than the visitor-synonym / bare-gender-noun cases
    (an occupational/local role: innkeeper, guard, soldier, ...) always
    gets its own dedicated (modifier, noun) slot, regardless of modifier
    -- these describe an established local role, not "someone whose
    identity is unknown", so there is no principled reason to ever merge
    two of them together, or merge one into the visitor slot, without an
    explicit textual signal (see find_apposition_merges/EntityLedger.merge
    below) that the story has tied them to the same person. A leading
    ordinal/quantifier word in that modifier ("second", "the other two")
    is stripped first (see _strip_ordinal_quantifier_modifier) -- these
    enumerate members of an implied group, not a real distinguishing
    trait, so "the second guard"/"the third guard"/bare "the guard(s)"
    all collapse to one shared "guard" slot instead of fragmenting.
    """
    m = _GENERIC_REFERENCE_DETAIL_RE.match(phrase.strip())
    if not m:
        return None
    modifier = m.group(1).strip().lower()
    head_noun = _singularize_noun(m.group(2))

    if head_noun in _VISITOR_SYNONYMS:
        return _VISITOR_SLOT_KEY, None

    if head_noun in _MALE_GENERIC_NOUNS or head_noun in _FEMALE_GENERIC_NOUNS:
        gender = "male" if head_noun in _MALE_GENERIC_NOUNS else "female"
        if not modifier and visitor_gender in (None, gender):
            return _VISITOR_SLOT_KEY, gender
        return f"{modifier} {head_noun}".strip(), gender

    modifier = _strip_ordinal_quantifier_modifier(modifier)
    return f"{modifier} {head_noun}".strip(), None


def _is_bare_generic_gender_phrase(phrase: str) -> bool:
    """True for an UNMODIFIED gender noun phrase ("the man", "a woman") --
    exactly the case _slot_key_and_gender lets continue the shared visitor
    slot. Used by discover_entities (tools/entity_extract.py) to prefer a
    more distinctive surface form (a curated visitor synonym, or any
    modified phrase) as an entity's own displayed name over this bare,
    uninformative one, when both were recorded for the same entity --
    confirmed real: this book's own literal opening words ("the man came
    from the north") make "the man" the first-seen phrase for the
    protagonist, which reads far worse as an NPC's name than "the
    stranger" once that synonym is ALSO among its recorded surface forms.
    """
    m = _GENERIC_REFERENCE_DETAIL_RE.match(phrase.strip())
    if not m:
        return False
    modifier = m.group(1).strip()
    head_noun = _singularize_noun(m.group(2))
    return not modifier and head_noun in (_MALE_GENERIC_NOUNS | _FEMALE_GENERIC_NOUNS)


# Nouns with no genuine occupational/narrative function of their own --
# purely demographic ("man"/"woman"/"boy"/"girl") or purely relational to
# a place ("guest" -- someone patronizing it, not doing anything there;
# already excluded from _VISITOR_SYNONYMS for the same reason, see that
# set's own comment). Used by _is_suppressible_vague_reference below to
# decide whether a still-unpromoted generic reference is worth a full
# NPC at all -- deliberately does NOT include real occupational/role
# nouns (guard, innkeeper, thug, soldier, ...), which represent actual
# narrative function (a guard arrests someone, an innkeeper refuses a
# room) regardless of whether the story ever gives them a further
# individuating trait.
_SUPPRESSIBLE_VAGUE_NOUNS = _MALE_GENERIC_NOUNS | _FEMALE_GENERIC_NOUNS | {"guest"}


def _is_suppressible_vague_reference(phrase: str) -> bool:
    """True if `phrase` is a generic reference with no genuine
    individuating trait and no real narrative function of its own --
    e.g. "a woman" glimpsed once, "the second man", "a few other
    guests" (ordinal/quantifier words don't count as individuating, see
    _strip_ordinal_quantifier_modifier). Confirmed real and needed: Phase
    6's own recall/precision review found these becoming full,
    stat-blocked NPCs with fabricated personality/goals/secrets fields
    for what the source text depicts as anonymous background presence,
    not a distinct character.

    Deliberately narrow: a real occupational/role noun (guard,
    innkeeper, ...) is NEVER suppressed by this check regardless of
    modifier, since it names an actual narrative function, not just a
    demographic. A phrase that was ever PROMOTED to a real name never
    reaches this check in the first place (a real name doesn't match the
    generic-reference pattern at all), so a genuinely important
    character is never at risk here -- only an unpromoted placeholder
    that stayed vague for the whole book.
    """
    m = _GENERIC_REFERENCE_DETAIL_RE.match(phrase.strip())
    if not m:
        return False
    modifier = _strip_ordinal_quantifier_modifier(m.group(1).strip().lower())
    head_noun = _singularize_noun(m.group(2))
    return not modifier and head_noun in _SUPPRESSIBLE_VAGUE_NOUNS


# Explicit "these two descriptions are the same person" signal -- the
# ONLY mechanism this module uses to MERGE two previously-separate
# pending slots back together. Confirmed necessary, not hypothetical: a
# real delivered campaign (campaigns/example_campaign) had
# exactly this failure in the OTHER direction from the split bug above --
# an encounter's generic "creatures" list named unnamed attackers as
# bandits/a thug, while a SEPARATE "Pockmarked Man" NPC was recorded
# independently, when the source material actually meant them as the same
# person. Splitting perfectly (the fix above) does nothing to prevent
# this; it can make it WORSE if every role-noun mention becomes its own
# permanent slot with no way back. This only merges on an EXPLICIT
# appositive construction the text itself uses to restate an identity
# ("the pockmarked man, one of the thugs" / "the thug, the pockmarked
# man") -- deliberately NOT a proximity/recency guess, which would just
# reintroduce the original over-merging bug through the back door.
# Without an explicit signal like this, two differently-described
# entities stay separate: an honest, accepted residual limitation.
_APPOSITIVE_CONNECTOR_RE = r",\s*(?:who (?:was|is)\s+|one of\s+)?"
_APPOSITION_RE = re.compile(
    rf"({_GENERIC_REFERENCE_SCAN_RE.pattern}){_APPOSITIVE_CONNECTOR_RE}({_GENERIC_REFERENCE_SCAN_RE.pattern})",
    re.IGNORECASE,
)


def find_apposition_merges(text: str) -> list[tuple[str, str]]:
    """Pairs of generic references the text explicitly ties to the same
    entity via an appositive construction, in reading order. Each pair is
    (first phrase, second phrase) exactly as matched -- pass straight to
    EntityLedger.merge.
    """
    return [(m.group(1), m.group(2)) for m in _APPOSITION_RE.finditer(text)]


# A "King of X, Y and Z"-style construction enumerates territories/domains
# as a bare coordinated list with no independent descriptive content of
# their own -- a bounded per-entity phrasing call asked to summarize one
# of them has nothing real to draw on. Confirmed real: entity_extract.py's
# summarize_entity, given ONLY "Yes, it's true. It's signed by Ivardra,
# King of Temeria, Pontar and Mahaka" as evidence for "Temeria", fabricated
# "A royal domain in a fantasy realm... marking an important site or
# border" -- fluent, plausible, and entirely invented, none of it stated
# in the evidence. The title word list below is deliberately short and
# common (real fantasy/historical fiction vocabulary), matching this
# project's existing "conservative, biased toward under- not
# over-suppressing" convention elsewhere in this module.
_TITLE_OF_LIST_RE = re.compile(
    rf"\b(?:{_TITLE_WORDS})\s+of\s+"
    r"(?P<items>[A-Z][\w'-]*(?:\s+[A-Z][\w'-]*)*"
    r"(?:\s*,\s*[A-Z][\w'-]*(?:\s+[A-Z][\w'-]*)*)*"
    r"\s*,?\s*and\s+[A-Z][\w'-]*(?:\s+[A-Z][\w'-]*)*)"
)


def find_title_list_territory_names(text: str) -> set[str]:
    """Bare territory/domain names enumerated in a royal- or noble-title
    construction ("King of Temeria, Pontar and Mahaka" -> {"Temeria",
    "Pontar", "Mahaka"}) -- see _TITLE_OF_LIST_RE's own comment for why
    these need to be excludable from becoming their own LOCATION/NPC
    candidate. Deliberately returns ONLY the enumerated items after "of",
    never the ruler's own name or the title word itself -- a caller
    (discover_entities) is expected to also require the name have no
    OTHER real mention in the text before actually suppressing it, so a
    name that's independently a genuine, described location elsewhere
    is never dropped just for incidentally also appearing in a title
    once.
    """
    names: set[str] = set()
    for m in _TITLE_OF_LIST_RE.finditer(text):
        items = re.split(r"\s*,\s*|\s+and\s+", m.group("items"))
        names.update(item.strip() for item in items if item.strip())
    return names


# ---------------------------------------------------------------------------
# Descriptor-synonym merging -- a SECOND, narrower merge mechanism than
# find_apposition_merges above, for the case where the text never
# explicitly ties two descriptions together, but two different modifiers
# on the SAME head noun ("the pocked man" / "the pockmarked man") are
# themselves near-synonyms describing one underlying trait. Confirmed
# real against EXTRACTION_REARCHITECTURE_PLAN.md Phase 6's own
# re-validation: gemma4:e2b and ibm/granite4.1:8b both independently
# phrased the same pockmarked character as "the pocked man" in one bounded
# call and "the pockmarked man" in another, fragmenting one person into
# two NPCs though neither call fabricated anything.
#
# Two tiers, matching the project's existing zero-LLM/bounded-LLM split:
#   1. find_prefix_synonym_merges (below) -- fully deterministic, zero
#      model calls, safe to always run. Confirmed via testing that a
#      generic fuzzy-string-similarity score (difflib.SequenceMatcher's
#      ratio) is NOT safe here: "old"/"bold" and "old"/"cold" score HIGHER
#      (0.86) than the real "pocked"/"pockmarked" match (0.75), because
#      "old" happens to sit at the END of "bold"/"cold" -- a coincidence,
#      not a shared root. Requiring the shared characters to be a true
#      PREFIX (both words start with it) avoids that false-positive class
#      entirely, since English descriptive roots sit at the front of a
#      word and inflections/derivations ("-ed", "-marked") are suffixes.
#   2. find_ambiguous_descriptor_pairs (below) -- flags same-head-noun
#      pairs the prefix check can't confidently decide (e.g. "disfigured"
#      vs "pockmarked" -- true synonyms with no shared root at all), for a
#      bounded LLM judgment call elsewhere (entity_extract.py's
#      classify_descriptor_synonym) rather than guessed here. Kept out of
#      this module on purpose -- this module makes zero model calls, full
#      stop, per its own header docstring.
# ---------------------------------------------------------------------------

# Fixed-size mechanical bucket over character offset, used ONLY as a
# lightweight "roughly where in the book" citation for
# find_ambiguous_descriptor_pairs/classify_descriptor_synonym (and for
# discover_entities' mention_chunks tracking) -- deliberately NOT the same
# thing as import_adventure.chunk_text's paragraph-aware LLM-call chunks
# (which don't exist at all on this whole-book, never-chunked extraction
# path). Pure arithmetic on an offset already being tracked -- no PDF
# page-break metadata needed, so it works the same regardless of whether
# the source was a PDF, .txt, .md, or a fetched web page.
_CITATION_CHUNK_SIZE = 3_500


def _chunk_index_for_offset(offset: int, chunk_size: int = _CITATION_CHUNK_SIZE) -> int:
    return offset // chunk_size


_PREFIX_MATCH_MIN_LEN = 4
_PREFIX_MATCH_MIN_RATIO = 0.6


def _shared_root_modifier_match(a: str, b: str) -> bool:
    """True if two single-word modifiers very likely share the same
    descriptive root (see module comment above for why this is a shared
    PREFIX check, not a general similarity score)."""
    prefix_len = 0
    for ca, cb in zip(a, b):
        if ca != cb:
            break
        prefix_len += 1
    if prefix_len < _PREFIX_MATCH_MIN_LEN:
        return False
    return prefix_len / min(len(a), len(b)) >= _PREFIX_MATCH_MIN_RATIO


def _modified_generic_phrases_by_head_noun(text: str) -> dict[str, list[tuple[str, str, int]]]:
    """{head_noun: [(modifier, phrase, offset), ...]} for every DISTINCT
    generic reference in `text` that has a non-empty modifier and isn't a
    visitor synonym (those never key by modifier at all -- see
    _slot_key_and_gender, which checks _VISITOR_SYNONYMS before looking at
    the modifier). This is the shared candidate pool for both
    find_prefix_synonym_merges and find_ambiguous_descriptor_pairs.
    First-seen order; each distinct phrase (case-insensitive) counted once,
    keeping its FIRST occurrence's offset (used only as a coarse "roughly
    where in the book" citation, not a promise of every occurrence).
    """
    seen_phrases: set[str] = set()
    by_noun: dict[str, list[tuple[str, str, int]]] = {}
    for ref in find_generic_unnamed_references(text):
        phrase = ref["phrase"]
        dedup_key = phrase.strip().lower()
        if dedup_key in seen_phrases:
            continue
        seen_phrases.add(dedup_key)
        m = _GENERIC_REFERENCE_DETAIL_RE.match(phrase.strip())
        if not m:
            continue
        modifier = _strip_ordinal_quantifier_modifier(m.group(1).strip().lower())
        head_noun = _singularize_noun(m.group(2))
        if not modifier or head_noun in _VISITOR_SYNONYMS:
            continue
        if set(modifier.split()) & _NON_DESCRIPTIVE_MODIFIER_WORDS:
            continue
        by_noun.setdefault(head_noun, []).append((modifier, phrase, ref["offset"]))
    return by_noun


def find_prefix_synonym_merges(text: str) -> list[tuple[str, str]]:
    """Pairs of generic-reference phrases describing the same head noun
    whose modifiers share enough of a common root prefix to very likely
    describe the same trait (e.g. "the pocked man" / "the pockmarked
    man") -- deterministic, zero model calls. Pass straight to
    EntityLedger.merge, same as find_apposition_merges.
    """
    pairs: list[tuple[str, str]] = []
    for entries in _modified_generic_phrases_by_head_noun(text).values():
        for i in range(len(entries)):
            mod_i, phrase_i, _off_i = entries[i]
            for mod_j, phrase_j, _off_j in entries[i + 1:]:
                if _shared_root_modifier_match(mod_i, mod_j):
                    pairs.append((phrase_i, phrase_j))
    return pairs


def find_ambiguous_descriptor_pairs(text: str) -> list[tuple[str, str, str, str, str, int, int]]:
    """Pairs of generic-reference phrases sharing a head noun, with
    different, non-empty modifiers that DON'T share enough of a root
    prefix to auto-merge (find_prefix_synonym_merges) but might still
    describe the same trait in genuinely different words (e.g.
    "disfigured" vs "pockmarked") -- a real judgment call, deliberately
    NOT guessed here (this module makes zero model calls). Returns
    (phrase_a, phrase_b, head_noun, modifier_a, modifier_b, chunk_a,
    chunk_b) tuples -- chunk_a/chunk_b are each phrase's
    _chunk_index_for_offset, given to the caller as extra context (roughly
    how far apart in the book the two descriptions appeared) for a bounded
    LLM classifier (entity_extract.classify_descriptor_synonym) to weigh
    however it judges appropriate; merge only on a "yes".
    """
    pairs: list[tuple[str, str, str, str, str, int, int]] = []
    for head_noun, entries in _modified_generic_phrases_by_head_noun(text).items():
        for i in range(len(entries)):
            mod_i, phrase_i, off_i = entries[i]
            for mod_j, phrase_j, off_j in entries[i + 1:]:
                if mod_i == mod_j or _shared_root_modifier_match(mod_i, mod_j):
                    continue
                pairs.append((
                    phrase_i, phrase_j, head_noun, mod_i, mod_j,
                    _chunk_index_for_offset(off_i), _chunk_index_for_offset(off_j),
                ))
    return pairs


class EntityLedger:
    """Tracks not-yet-named characters' identities across an entire book,
    fixing the exact documented failure: Granite named the protagonist
    "Alden of Vale" in chunk 1 (the text never states it there), then
    fragmented him into three different names across three chunks ("The
    Stranger (Alden of Vale)" -> "Valish (Outsider)" -> "The Valish").

    An entity with no confirmed real name keeps a STABLE PLACEHOLDER --
    the first descriptive noun phrase the text itself used (e.g. "the
    stranger") -- across every subsequent generic reference sharing its
    slot (see _slot_key_and_gender), and is only ever promoted to a real
    name via detect_self_identification's output (the text's own explicit
    act of naming), never inferred or guessed.

    Deliberately NOT general coreference resolution (a genuinely hard NLP
    problem, not attempted here) -- multiple pending slots are tracked
    (one per distinguishing noun/modifier, per _slot_key_and_gender, plus
    one shared slot for "unfamiliar visitor" synonyms), which is a real
    improvement over the original single-slot design but still not
    perfect: two entities described with genuinely different, unrelated
    nouns and NO explicit apposition tying them together (see merge,
    find_apposition_merges) will incorrectly stay separate forever, same
    as two entities using the same noun with no distinguishing modifier
    will incorrectly stay merged. Both are honest, accepted residual
    limitations of a heuristic, not full understanding. One instance is
    meant to be carried across the WHOLE book (all chunks), not reset
    per-chunk.
    """

    def __init__(self) -> None:
        self._pending: dict[str, dict[str, Any]] = {}  # slot key -> {"placeholder", "gender"}
        self._key_aliases: dict[str, str] = {}  # merged-away key -> surviving key
        self._last_touched_key: str | None = None
        self._promoted: dict[str, str] = {}  # placeholder -> real name

    def _resolve_key(self, key: str) -> str:
        seen = set()
        while key in self._key_aliases and key not in seen:
            seen.add(key)
            key = self._key_aliases[key]
        return key

    def _visitor_gender(self) -> str | None:
        slot = self._pending.get(self._resolve_key(_VISITOR_SLOT_KEY))
        return slot.get("gender") if slot else None

    def resolve_reference(self, phrase: str) -> str:
        """Given a new reference to a character as the source text itself
        phrases it (e.g. "the stranger", "a traveler", or an actual proper
        name like "Alden"), return the name that should be recorded for
        this mention right now.

        A phrase that isn't a recognized generic reference (i.e. looks
        like an actual proper name) is returned unchanged -- this
        function only intervenes for the not-yet-named case.
        """
        if not _is_generic_unnamed_reference(phrase):
            return self._promoted.get(phrase, phrase)

        result = _slot_key_and_gender(phrase, self._visitor_gender())
        if result is None:
            return self._promoted.get(phrase, phrase)
        raw_key, gender = result
        key = self._resolve_key(raw_key)

        slot = self._pending.get(key)
        if slot is None:
            slot = {"placeholder": phrase, "gender": gender}
            self._pending[key] = slot
        elif slot.get("gender") is None and gender is not None:
            slot["gender"] = gender
        self._last_touched_key = key

        placeholder = slot["placeholder"]
        if placeholder in self._promoted:
            # Already promoted since it was first set -- a later generic
            # reference to the same (now-named) entity should use the
            # real name, not resurrect the old placeholder.
            return self._promoted[placeholder]
        return placeholder

    def promote(self, real_name: str) -> str | None:
        """Record that the MOST RECENTLY touched pending entity has just
        been given a real name by the source text itself (per
        detect_self_identification) -- the natural default when
        processing mentions/self-IDs in text order (see
        tools/entity_extract.py's discover_entities), since a
        self-identification almost always immediately follows a
        reference to the person doing the identifying. Returns the
        placeholder that was promoted, so a caller can retroactively
        relabel earlier recorded mentions -- or None if nothing has been
        touched yet.
        """
        key = self._last_touched_key
        if key is None:
            return None
        key = self._resolve_key(key)
        slot = self._pending.get(key)
        if slot is None:
            return None
        old = slot["placeholder"]
        self._promoted[old] = real_name
        return old

    def merge(self, phrase_a: str, phrase_b: str) -> None:
        """Explicitly tie two DIFFERENT pending slots together as the
        SAME underlying entity, when the text itself signals this (see
        find_apposition_merges) -- e.g. "the pockmarked man, one of the
        thugs" reveals that a role-noun-described attacker and a
        separately-tracked descriptive entity are actually one person.
        Safe to call before either slot has been created yet (a
        whole-text pre-pass, run before any real mentions are processed)
        -- the alias still takes effect once mentions for either phrase
        come in later.
        """
        visitor_gender = self._visitor_gender()
        result_a = _slot_key_and_gender(phrase_a, visitor_gender)
        result_b = _slot_key_and_gender(phrase_b, visitor_gender)
        if result_a is None or result_b is None:
            return
        key_a = self._resolve_key(result_a[0])
        key_b = self._resolve_key(result_b[0])
        if key_a == key_b:
            return

        slot_b = self._pending.pop(key_b, None)
        if slot_b is not None:
            slot_a = self._pending.get(key_a)
            if slot_a is None:
                self._pending[key_a] = slot_b
            elif slot_a.get("gender") is None:
                slot_a["gender"] = slot_b.get("gender")
        self._key_aliases[key_b] = key_a

    def canonical_name_for(self, phrase: str) -> str:
        """The name that should actually be used for `phrase` right now --
        its promoted real name if one has been recorded, otherwise the
        phrase/placeholder itself, unchanged.
        """
        return self._promoted.get(phrase, phrase)

    def alias_proper_name(self, from_name: str, to_name: str) -> None:
        """Permanently resolve `from_name` (a real proper name, e.g. a
        PDF-extraction spelling-variant typo like "Velerod") to
        `to_name` (e.g. "Corvin") for every future resolve_reference
        call -- see find_person_spelling_variant_aliases. Reuses the same
        placeholder->real-name map self-ID promotion writes to, since the
        lookup behavior needed is identical (resolve_reference already
        checks `self._promoted` for any phrase that isn't a generic
        reference); safe to call before any real mention of `from_name`
        has been processed, same as merge() and promote().
        """
        self._promoted[from_name] = to_name
