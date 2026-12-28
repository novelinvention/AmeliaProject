"""Split a passage of narration into ordered speech segments, so each
quoted line can be spoken in a character's own voice.

Output preserves exact character offsets into the ORIGINAL text, so the
client's audio-paced text reveal can map playback time to cursor position
piecewise across voice changes.

Deliberately conservative: a quote with no confident speaker attribution
stays with the narrator. A wrong voice on a line is jarring; the narrator
reading it is not.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

# A run inside matching double quotes -- curly (“ ”) or straight (" ").
# The 3000-char cap is a sanity bound (this project's narration is never
# anywhere close to that long overall -- app/core/tts.py's max_chars caps
# a whole turn at 4000), NOT a realistic ceiling to size against: it used
# to be 600, and this narration model routinely writes a single,
# unbroken NPC monologue well past that (confirmed live: a real
# attributed line measured exactly 606 chars). A quote that exceeds the
# cap doesn't get attributed differently -- the regex fails to match it
# as a quote AT ALL, so the whole passage, quote marks included, falls
# through as narration and gets read in the narrator's voice instead of
# the speaking NPC's. That silent, total failure mode is why this cap
# needs generous headroom rather than a tight one.
_QUOTE_RE = re.compile(
    r"“(?P<a>[^“”]{1,3000}?)”"
    r'|"(?P<b>[^"\n]{1,3000}?)"'
    # A model copying a curly-quoted book line often opens it with a straight mark and leaves the curly close (or the
    # reverse): `"Have the sheriff contact me.”` Left unmatched, such a line is silently read in the narrator's voice.
    r'|"(?P<c>[^"“”\n]{1,3000}?)”'
    r'|“(?P<d>[^"“”\n]{1,3000}?)"'
)


def _quote_inner(m: "re.Match[str]") -> tuple[int, int]:
    """(start, end) of the spoken words of a _QUOTE_RE match, without its quotation marks."""
    for g in ("a", "b", "c", "d"):
        if m.group(g) is not None:
            return m.start(g), m.end(g)
    return m.start(), m.end()

# Verbs that attribute a quote to a speaker.
_SAY = (
    r"say|says|said|ask|asks|asked|repl(?:y|ies|ied)|answer|answers|answered|"
    r"mutter|mutters|muttered|growl|growls|growled|whisper|whispers|whispered|"
    r"shout|shouts|shouted|call|calls|called|add|adds|added|hiss|hisses|hissed|"
    r"snarl|snarls|snarled|bark|barks|barked|murmur|murmurs|murmured|"
    r"exclaim|exclaims|exclaimed|roar|roars|roared|snap|snaps|snapped|"
    r"declare|declares|declared|continue|continues|continued|begin|begins|began|"
    r"offer|offers|offered|warn|warns|warned|explain|explains|explained|"
    r"demand|demands|demanded|grumble|grumbles|grumbled|sigh|sighs|sighed|"
    r"rasp|rasps|rasped|drawl|drawls|drawled|stammer|stammers|stammered|"
    r"state|states|stated|note|notes|noted|press|presses|pressed|"
    r"insist|insists|insisted|spit|spits|spat|breathe|breathes|breathed|"
    r"chuckle|chuckles|chuckled|laugh|laughs|laughed|sneer|sneers|sneered|"
    r"grunt|grunts|grunted|mumble|mumbles|mumbled|croak|croaks|croaked|"
    r"retort|retorts|retorted|huff|huffs|huffed|snort|snorts|snorted|"
    r"pipe|pipes|piped|wheeze|wheezes|wheezed|scoff|scoffs|scoffed|"
    r"interject|interjects|interjected|interrupt|interrupts|interrupted|"
    r"observe|observes|observed|remark|remarks|remarked|reply|replies|replied|"
    r"confirm|confirms|confirmed|respond|responds|responded|acknowledge|acknowledges|acknowledged|"
    r"agree|agrees|agreed|announce|announces|announced|report|reports|reported|suggest|suggests|suggested|"
    r"order|orders|ordered|comment|comments|commented|conclude|concludes|concluded|urge|urges|urged"
)
# A proper name: 1-3 capitalised words, allowing apostrophes/hyphens.
_NAME = r"[A-Z][\w’'-]*(?:\s+(?:of\s+)?[A-Z][\w’'-]*){0,3}"

# "<Name> said," / "<Name>, turning, says:" just before the quote.
_BEFORE_RE = re.compile(rf"({_NAME})\b[^“”\"]{{0,40}}?\b(?:{_SAY})\b[^“”\"]{{0,20}}$")
# ", said <Name>" / ", <Name> said" just after the quote.
_AFTER_SVO = re.compile(rf"^[\s,.;:—–-]{{0,4}}(?:{_SAY})\s+({_NAME})\b")
_AFTER_SOV = re.compile(rf"^[\s,.;:—–-]{{0,4}}({_NAME})\s+[^“”\"]{{0,20}}?(?:{_SAY})\b")
# A pronoun dialogue tag right after the quote -- "he asks", "she said".
_AFTER_PRONOUN = re.compile(
    rf"^[\s,.;:—–-]{{0,4}}(he|she|they)\s+[^“”\"]{{0,15}}?(?:{_SAY})\b", re.IGNORECASE)
# The sentence immediately before the quote whose subject -- its very
# first token -- is a roster NPC (name or `appearance` descriptor), with
# no competing name and no "X and Y" compound. That subject is the
# speaker: 'Selarmon sets down the blade he was polishing. "Once these
# things mattered ..."' / 'The old tinker sighs, a sound heavy with old
# memories. "There is no need for names ..."' -- both were read by the
# narrator before this. No verb whitelist: the position (sentence-initial,
# sole subject, immediately before the quote) carries it.
# Excludes a comma too, not just [.!?] -- without it, "Dana states,
# her voice low and steady." false-matched as a "Dana and steady"-
# shaped compound subject, because the char class could freely skip
# PAST the dialogue tag's own comma to reach the unrelated "and" in the
# predicate that follows it ("low and steady", a plain adjective pair,
# not a second person). A comma always ends the subject clause in this
# prose, so excluding it keeps the scan inside the actual subject.
_COMPOUND_SUBJECT = re.compile(r"^\s*\S[^.!?,]{0,40}?\s+and\s+\S", re.IGNORECASE)
_LEAD_HEAD = re.compile(
    r"^\s*([Tt]he\s+|[Aa]n?\s+)?([A-Za-z][\w'’-]*(?:\s+[A-Za-z][\w'’-]*){0,6})")
# A short introductory clause before the REAL subject ("Across the
# table, Marilrek Cardenas taps a pen..." / "Beside him, Dana Reyes
# nods."), for when _LEAD_HEAD's sentence-initial match misses the
# subject entirely because something else leads the sentence. One
# comma only, so a genuine multi-clause dialogue tag ("," NAME said,")
# -- already handled by _adjacent_speaker before this ever runs -- isn't
# what's being matched here.
_LEAD_AFTER_INTRO = re.compile(
    r"^[^,\"“”]{1,40},\s*([A-Z][\w'’-]*(?:\s+[A-Z][\w'’-]*){0,2})\b")


def _sentence_before(before: str) -> str:
    """The sentence that runs right up to a boundary (e.g. a quote) at the
    end of `before` -- shared by every "what does the lead-in sentence
    say" check so they all look at exactly the same span.

    Splits after `[.!?]` (optionally followed by one closing quote mark),
    AND after a bare closing quote mark on its own -- a preceding quote
    fragment that ends on a comma rather than terminal punctuation
    ('"We have chatter," Dana states, her voice low and steady.') is
    still its own unit; without the second alternative, its closing `"`
    was invisible to this split and the PRIOR quote's own opening `"`
    ended up folded into what should have been a clean, quote-free
    lead-in sentence for the NEXT quote -- which every caller of this
    function immediately rejects for containing a stray `"`. Confirmed
    real, live: exactly that shape resolved a whole continuing paragraph
    of Dana's own monologue to Marilrek Cardenas instead, because the
    correct lead-in got thrown out and a worse, contradicting fallback
    (the sentence introducing Marilrek's own NEXT line) won by default."""
    frag = [f for f in re.split(r'(?<=[.!?])["\'”’]?\s+|(?<=["”])\s+', before.strip())
           if f.strip()]
    return (frag[-1] if frag else before).strip()


def _sentence_after(after: str) -> str:
    """The first sentence of `after` -- e.g. right after a quote."""
    a = after.lstrip(" ,.;:—–-\"'”’\n\t")
    return re.split(r"(?<=[.!?])\s", a, maxsplit=1)[0].strip()


_BARE_PRONOUN_LEAD = re.compile(
    r"^(?:when|as|once|then)\s+(he|she|they)\b|^(he|she|they)\b", re.IGNORECASE)

# "X remains/stays/keeps/sits silent/quiet/still", "X says nothing", "X
# doesn't speak/say anything" -- the one class of lead-in sentence whose
# whole point is that its subject is NOT about to speak.
_STAYS_SILENT = re.compile(
    r"\b(?:remains?|stays?|keeps?|sits?|goes?)\s+(?:\w+\s+){0,2}?"
    r"(?:silent|quiet|still|mute)\b"
    r"|\bsays?\s+nothing\b"
    r"|\bdoesn'?t\s+(?:speak|say\s+a(?:nything|\s+word))\b",
    re.IGNORECASE,
)


def _bare_pronoun_subject(sent: str) -> str | None:
    """'She tapped a finger...' -> 'she'. Deliberately no verb whitelist:
    a sentence's own grammatical subject is signal enough by itself --
    real prose leads into dialogue with far more action verbs (tapped,
    met, exhaled, drummed, watched...) than any curated list can track,
    and requiring one left most pronoun-led beats unattributed. Confirmed
    live: a whole paragraph of dialogue read in the narrator's voice
    because its lead-in was "She tapped a finger..." -- "tapped" was not
    one of the ~25 verbs _LEAD_PRONOUN_ACTION used to require.

    Also matches the pronoun as the subject of a leading "When/As/Once/
    Then <pronoun> ..." temporal clause ("When he finally speaks, his
    voice is a low, dangerous growl.") -- not the main clause's own
    grammatical subject, but an unambiguous, common idiom for "this is
    the person about to say the next line." Confirmed live: this exact
    shape, immediately following an earlier sentence establishing the
    same person as having been silent up to now, went unattributed
    because the pronoun isn't the sentence's first word."""
    if not sent or '"' in sent or "“" in sent:
        return None
    m = _BARE_PRONOUN_LEAD.match(sent)
    if not m:
        return None
    return (m.group(1) or m.group(2)).lower()


#: "<Name>'s voice / tone / words ..." leading into a quote: speech belongs to the owner of the voice.
_POSSESSIVE_VOICE = re.compile(
    rf"^\s*({_NAME})[’']s\s+(?:\w+\s+){{0,2}}?(?:voice|tone|words|reply|answer|response|whisper|growl|laugh|shout|"
    rf"eyes?|gaze|face|jaw|lips?|mouth|brow|expression|hands?|shoulders?|posture|smile|frown)\b")


#: A clause right after a quote: 'Ulemir sighs, ...' -- (name + verb). Only a real speech tag verb makes it the quote's tag.
_AFTER_REACTION_TAG = re.compile(rf'^[",”\s]{{0,3}}(?:{_NAME}|the\s+[a-z ]+?)\s+(?:\w+ly\s+)?((?:{_SAY}))\b', re.IGNORECASE)
_STRICT_TAG_VERB = (r"said|says|asked|asks|repl(?:y|ies|ied)|answer|answers|answered|states?|stated|whispers?|whispered|"
                    r"adds?|added|continues?|continued|declares?|declared|explains?|explained|announces?|announced")


def _lead_sentence_subject(before: str, npc_names, aliases):
    """Speaker implied by the subject of the sentence that runs right into
    the quote -- returns a roster name or None. Conservative: the sentence
    must OPEN with the NPC token (a proper name, or a `the <descriptor>`
    phrase), name no other roster member, and not be an "X and Y ..."
    compound subject."""
    sent = _sentence_before(before)
    if not sent or '"' in sent or "“" in sent:
        return None
    # "Mara's eyes flash with hope and fear." owns its subject: the "and" is in the predicate, not "X and Y ...".
    if _COMPOUND_SUBJECT.match(sent) and not _POSSESSIVE_VOICE.match(sent):
        return None
    # An explicit "stays quiet" beat is the opposite signal from every
    # other verb this function deliberately has no whitelist for -- it
    # says the subject is NOT about to speak, so the quote that follows
    # is someone else's (usually the still-ongoing speaker from before
    # this reaction shot). Confirmed real, live: "Scott Hayes remains
    # silent, his expression unreadable." immediately preceding Dana
    # resuming her own monologue attributed her next line to Scott.
    if _STAYS_SILENT.search(sent):
        return None
    s = None
    # "Brolis's voice is sharp, edged with fear. "..."" -- the owner of a speaking voice is the one speaking.
    pv = _POSSESSIVE_VOICE.match(sent)
    if pv:
        s = _match_speaker(pv.group(1), npc_names, aliases)
    m = None if s else _LEAD_HEAD.match(sent)
    if m:
        article = (m.group(1) or "").strip()
        words = m.group(2).split()
        if article:                          # "the old tinker ..." -- a descriptor
            for k in range(len(words), 0, -1):
                if any(w[:1].isupper() for w in words[:k]):
                    continue                 # a descriptor phrase is all lower-case
                s = _match_speaker(f"{article} {' '.join(words[:k])}", npc_names, aliases)
                if s:
                    break
            for k in range(min(len(words), 3), 0, -1):   # "The Tin Woodman steps forward" is that character's name
                if s or not article[:1].isupper() or not all(w[:1].isupper() for w in words[:k]):   # "the ..." ends a tag
                    continue
                s = _match_speaker(f"{article} {' '.join(words[:k])}", npc_names, aliases)
        else:                                # a bare proper name, all words Capitalised
            for k in range(min(len(words), 3), 0, -1):
                if not all(w[:1].isupper() for w in words[:k]):
                    continue
                s = _match_speaker(" ".join(words[:k]), npc_names, aliases)
                if s:
                    break
    if not s:
        # The real subject isn't the sentence's first token -- a short
        # introductory phrase leads into it instead ("Across the table,
        # Marilrek Cardenas taps a pen against a schematic, his movements
        # precise and impatient."). Confirmed real, live: this exact
        # shape, with no comma-led dialogue tag anywhere nearby to catch
        # it first, meant the real lead-in went unrecognized and a
        # DIFFERENT, later speaker's own lead-in (matched by
        # _trailing_sentence_subject on the far side of this same quote)
        # won by default, reading Marilrek's line in the wrong voice.
        m2 = _LEAD_AFTER_INTRO.match(sent)
        if m2:
            s = _match_speaker(m2.group(1), npc_names, aliases)
    if not s:
        return None
    others = [n for n in _find_roster_mentions(sent, npc_names, aliases) if n != s]
    if others:
        # "Dara steps forward, his gaze fixed on Mira." -- someone named only as the object of a preposition
        # is looked at, not speaking: the sentence's own subject still is.
        stripped = sent
        for other in others:
            for tok in {other, other.split()[0]}:
                stripped = re.sub(rf"\b(?:on|at|toward|towards|to|with|beside|beyond|past|from|for|around)\s+{re.escape(tok)}\b", " ", stripped)
        if any(n != s for n in _find_roster_mentions(stripped, npc_names, aliases)):
            return None
    return s


def _trailing_sentence_subject(after: str, npc_names, aliases):
    """Mirror of the above for the OTHER idiom -- the quote comes first and
    the sentence right after it opens with the speaker doing something that
    is not a say-verb: '"...," Selarmon does not make it a question.' /
    '"..." The old tinker spreads his hands.' Only a proper name or a
    `the <descriptor>` head, no competing roster name.

    Requires the sentence to start in the SAME paragraph as the quote --
    a blank line first means a scene/beat change, and the idiom this
    function exists for is a same-paragraph reaction. A new paragraph
    naming someone right after a quote is instead almost always that
    person's own entrance/introduction, about to speak NEXT, not a
    description of whoever just finished. Confirmed live (NPC-to-NPC, not
    just the player-line case _a_second_player_fragment_... below already
    guards): '"...total."\\n\\nMarcus Halezel, who has been silently
    watching ...' attributed Ruth Okafor's own line to Marcus purely
    because his name led the next paragraph -- and the same mechanism then
    flipped Marcus's own second line to Irene right after, from her
    introduction leading the paragraph following that."""
    lead_ws = after[:len(after) - len(after.lstrip(" \t\n"))]
    if lead_ws.count("\n") >= 2:
        return None
    sent = _sentence_after(after)
    if not sent or '"' in sent or "“" in sent or _COMPOUND_SUBJECT.match(sent):
        return None
    return _lead_sentence_subject(sent, npc_names, aliases)
# Impersonal "say" that is NOT a dialogue tag -- "it is said", "they say"
# meaning rumour, "some say". Must not trigger speaker resolution.
_IMPERSONAL_SAY = re.compile(
    r"\b(?:it\s+is\s+said|it'?s\s+said|they\s+say|some\s+say|as\s+the\s+"
    r"saying\s+goes|legend\s+says?|rumou?r\s+says?)\b", re.IGNORECASE)
# Any say-verb near the quote at all (so a bare "…!" with no tag stays narrator).
_TAG_NEARBY = re.compile(rf"\b(?:{_SAY})\b")
# A second-person dialogue tag -- "you say", "you state", "you tell her",
# "you reply, meeting her gaze" -- means the PROTAGONIST is speaking, not
# any roster NPC. Confirmed live: "'Cape Town,' you state, meeting her
# gaze, ..." was read in Dana's voice because the only thing adjacent
# to the quote was a say-verb and she was the nearest named character
# upstream. A player line must fall to the narrator voice, never an NPC's.
#: What follows a closing quote when it is nothing but that quote's own tag: `" Tam said, holding out his tablet.`
_TRAILING_TAG_ONLY = re.compile(
    rf"^\s*(?:{_NAME}|he|she|they)\s+(?:\w+ly\s+)?(?:{_SAY})\b[^.!?\n]*[.!?]?\s*$", re.IGNORECASE)
_PLAYER_ACTION_LEAD = re.compile(r"^\s*You\s+(?:\w+ly\s+)?(\w+)\b")
#: Second-person lead-ins after which the quote is someone ELSE's reply, not the player's.
_NOT_PLAYER_SPEECH_VERBS = frozenset({
    "see", "saw", "hear", "heard", "notice", "noticed", "watch", "watched", "feel", "felt", "sense", "sensed",
    "spot", "spotted", "glance", "glanced", "look", "looked", "find", "found", "realize", "realized", "know", "knew",
    "can", "could", "are", "were", "turn", "turned", "approach", "approached", "move", "moved", "walk", "walked",
    "step", "stepped", "enter", "entered", "arrive", "arrived", "wait", "waited", "listen", "listened", "stand",
    "stood", "meet", "met", "face", "faced", "catch", "caught", "wonder", "wondered", "ask", "asked", "greet",
    "greeted", "call", "called", "wake", "woke", "open", "opened", "knock", "knocked", "ring", "rang",
})
_PLAYER_TAG = re.compile(
    rf"\byou\s+(?:\w+ly\s+)?(?:{_SAY}|tell|tells|told)\b", re.IGNORECASE)
#: The quote's own tag when the player says it: a lower-case "you" straight after the closing mark continues the
#: quote's sentence, whatever the verb -- '"Is the sheriff bringing a locksmith?" you inquire.' / '...," you
#: instruct.' Confirmed live (an example book): both lines went to the Tavawyn Loramir because "inquire" and
#: "instruct" were not in _SAY. No verb list here to outgrow.
_TRAILING_YOU_TAG = re.compile(r"^[ \t]*,?[ \t]*you\s+(?:\w+ly\s+)?([a-z]+)\b")
#: A sentence led by "You" that runs straight into the quote (ends on a comma or colon) makes the quote its
#: object: 'You turn to Garensa Rosorka and ask, "Jay, are we sure...?"' (an example novel, confirmed live).
_YOU_LEAD_INTO_QUOTE = re.compile(r"^You\s+(?:\w+ly\s+)?([a-z]+)\b[^\"“”]*[,:]$")
#: ...unless that sentence hands the line to someone else: 'You turn to Jay, who says, "..."'.
_OTHER_SAYS = re.compile(rf"\b(?:who|he|she|they|(?!You\b)[A-Z][\w’'-]*)\s+(?:\w+ly\s+)?(?:{_SAY})\b")
#: "you <verb>" next to a quote where the player only perceives someone else's words: '"Halt!" you hear the guard
#: shout' / 'You hear Brolis shout, "..."'.
_NOT_PLAYER_TAG_VERBS = frozenset({
    "hear", "heard", "overhear", "overheard", "see", "saw", "watch", "watched", "notice", "noticed", "catch",
    "caught", "spot", "spotted", "read", "listen", "listened", "are", "were", "have", "had", "can", "could", "will",
    "would", "might", "must", "should", "and",
})
_NAME_TOKEN = re.compile(_NAME)

_HONORIFICS = re.compile(
    r"\b(?:the|a|an|old|young|lord|lady|sir|dame|master|mistress|king|queen|"
    r"prince|princess|duke|duchess|count|countess|baron|baroness|captain|"
    r"sergeant|castellan|father|mother|brother|sister|saint|dr|doctor)\b",
    re.IGNORECASE,
)
_HAS_ALNUM = re.compile(r"[A-Za-z0-9]")
_HAS_LETTER = re.compile(r"[^\W\d_]")


def _norm_name(s: str) -> str:
    s = _HONORIFICS.sub(" ", (s or "").lower())
    return re.sub(r"[^a-z0-9 ]+", " ", s).strip()


@dataclass
class Segment:
    start: int          # char offset into the original text
    end: int
    text: str           # the exact slice text[start:end]
    role: str           # "narration" | "speaker"
    speaker: str | None  # canonical NPC name when role == "speaker"
    pronoun: str | None = None  # "he"/"she"/"they" from the dialogue tag, if any


_LEAD_ARTICLE = re.compile(r"^(?:the|a|an)\s+", re.IGNORECASE)


def _role_phrase(npc_name: str) -> str:
    """"Zanildra Brolen" -> "innkeeper"; "Pockmarked Man" -> "pockmarked man"."""
    return _LEAD_ARTICLE.sub("", (npc_name or "").strip()).lower()


# Sentence-initial / conjunction words a quote often starts with -- never
# a speaker, however they were captured.
_NOT_A_NAME = frozenset(
    "this that these those it he she they there here then thus so and but or "
    "if when where while after before yet still now well no yes oh ah your my "
    "his her our their its you i we".split()
)


_TITLE_WORDS = frozenset(
    "king queen prince princess duke duchess count countess baron baroness "
    "lord lady castellan captain sergeant miller innkeeper trader smith priest "
    "priestess bishop abbot abbess magnate steward soldier guard".split())


def _title_map(npc_names: list[str]) -> dict[str, str]:
    """A title/role word -> the one NPC it uniquely identifies. Lets "the
    king" resolve to "King Ivardra" when he is the only royal in the cast."""
    out: dict[str, list[str]] = {}
    for n in npc_names:
        for w in re.findall(r"[a-z]+", n.lower()):
            if w in _TITLE_WORDS:
                out.setdefault(w, []).append(n)
    return {w: v[0] for w, v in out.items() if len(v) == 1}


def _quote_addresses(quote_text: str, speaker_name: str | None, title_map: dict[str, str]) -> bool:
    """True if `quote_text` vocatively addresses `speaker_name` by their
    own name or by a title word (e.g. "Captain") that `title_map` resolves
    uniquely to them -- a quote can't be both spoken BY someone and
    addressed TO them, so this is a strong signal the quote belongs to
    whoever is talking TO that person, not a continuation of their own
    last line. Confirmed live: '"What is it, Jim? Give me the details."'
    (McDowell) followed immediately -- across a bare blank-line gap with
    no name or verb in it at all -- by '"It\\'s a distress signal,
    Captain. ..."' (Ward, replying) got attributed to McDowell too,
    because an empty gap with no OTHER name in it was read as "nobody
    else could plausibly be about to speak". The second quote plainly
    addresses McDowell as "Captain", which he would never call himself."""
    if not speaker_name or not quote_text:
        return False
    for tok in re.findall(r"[A-Za-z']+", speaker_name):
        if len(tok) > 2 and re.search(rf"\b{re.escape(tok)}\b", quote_text, re.IGNORECASE):
            return True
    for title, mapped in title_map.items():
        if mapped == speaker_name and re.search(rf"\b{re.escape(title)}\b", quote_text, re.IGNORECASE):
            return True
    return False


def _opens_with_vocative(quote_text: str, name: str) -> bool:
    """The quote opens by calling someone by their name ("Marelis Rosumir, you are now in my custody."), however much of
    the name it uses."""
    toks = [re.escape(w) for w in name.split() if len(w) > 2]
    if not toks:
        return False
    alt = "|".join(toks)
    return bool(re.match(rf"^\s*(?:(?:{alt})\s+)*(?:{alt})\s*[,:!?]", quote_text, re.IGNORECASE))


def _opens_by_addressing(quote_text: str, speaker: str) -> bool:
    """The quote calls `speaker` by name, so it cannot be `speaker`'s own line: it opens with the name ("Naomi, it
    could take time...") or closes on it ("You heard the man, Paul.")."""
    return any(len(w) > 2 and (
        re.match(rf"^\s*{re.escape(w)}\s*[,:]", quote_text, re.IGNORECASE)
        or re.search(rf",\s*(?:\w+\s+)?{re.escape(w)}\s*[.!?\u2026]", quote_text, re.IGNORECASE))
        for w in speaker.split())


def _match_speaker(raw: str, npc_names: list[str],
                   aliases: dict[str, str] | None = None) -> str | None:
    """Resolve a captured name/descriptor to a REAL roster NPC. Anything
    that isn't a known NPC returns None -- an un-rostered speaker is read
    by the narrator, which is always safe.

    `aliases` ({phrase -> canonical name}) resolves an NPC referred to by
    their `appearance` ("the old tinker" -> "Selarmon") -- used while the
    party has not yet learned the name (app/world/npc_identity.py)."""
    if not raw:
        return None
    if raw.strip().lower() in _NOT_A_NAME:
        return None
    want = _norm_name(raw)
    lc = _LEAD_ARTICLE.sub("", raw.strip().lower())
    if aliases:
        for key in (raw.strip().lower(), lc):
            if key in aliases:
                return aliases[key]
    by_norm = {_norm_name(n): n for n in npc_names}
    by_role = {_role_phrase(n): n for n in npc_names if _role_phrase(n)}
    if want and want in by_norm:
        return by_norm[want]
    if lc in by_role:                       # "the innkeeper" -> "Zanildra Brolen"
        return by_role[lc]
    titles = _title_map(npc_names)
    for w in re.findall(r"[a-z]+", lc):     # "the king" -> "King Ivardra"
        if w in titles:
            return titles[w]
    if want:
        last = want.split()[-1]             # "Corvin" -> "Castellan Corvin"
        for norm, real in by_norm.items():
            if last and len(last) > 2 and last in norm.split():
                return real
    if want and " " not in want and len(want) >= 3:
        # a short form of a first name ("Dom" for Dominic Nevazel) -- only when exactly one person fits
        fits = [real for norm, real in by_norm.items()
                if norm.split() and norm.split()[0].startswith(want) and len(norm.split()[0]) > len(want)]
        if len(fits) == 1:
            return fits[0]
    return None


def _find_roster_mentions(window: str, npc_names: list[str],
                          aliases: dict[str, str] | None = None) -> list[str]:
    """Every roster NPC named or role-referenced in `window`, in order of
    last appearance (most recent last), de-duplicated."""
    role_phrases = {_role_phrase(n): n for n in npc_names if _role_phrase(n)}
    hits: list[tuple[int, str]] = []
    for m in _NAME_TOKEN.finditer(window):
        r = _match_speaker(m.group(0), npc_names, aliases)
        if r:
            hits.append((m.start(), r))
    for phrase, real in role_phrases.items():
        for m in re.finditer(r"\b(?:the\s+)?" + re.escape(phrase) + r"\b", window, re.I):
            hits.append((m.start(), real))
    # appearance descriptors -- "the old tinker paused" names Selarmon.
    # Require TWO OR MORE content words ("old tinker", "young woman",
    # "wild old man") -- a lone content word is exactly the kind of common
    # English word ("quiet", "wild", "tinker") that shows up in unrelated
    # prose and would hijack this free-text scan, and appearance_aliases
    # pads every one of those with "the "/"a "/"an " to make it look like
    # a two-word phrase, so counting raw words isn't enough: strip the
    # article first and count what's left. Confirmed live: a scene's bare
    # "She taps a finger..., the sound sharp in the quiet." resolved to
    # Duchess (appearance "the quiet young woman") -- the alias "the
    # quiet" matched the narration's own unrelated "the quiet" (silence),
    # nothing to do with her. A single content word is still fine where
    # it's matched directly against an already-isolated dialogue tag
    # (_match_speaker via _adjacent_speaker / _lead_sentence_subject);
    # it's only this broad scan over arbitrary narration that needs the
    # extra specificity.
    for phrase, real in (aliases or {}).items():
        if " " not in _LEAD_ARTICLE.sub("", phrase):
            continue
        for m in re.finditer(r"\b" + re.escape(phrase) + r"\b", window, re.I):
            hits.append((m.start(), real))
    hits.sort()
    ordered: list[str] = []
    for _, name in hits:
        if name in ordered:
            ordered.remove(name)
        ordered.append(name)
    return ordered


def find_narration_name_mentions(
    segs: list[Segment], npc_names: list[str],
    npc_aliases: dict[str, str] | None,
    voice_of,
) -> list[dict]:
    """{char_start, char_end, voice} for every roster NPC named within a
    NARRATION-role segment (never inside quoted speech) -- lets the
    client color a character's NAME to match their voice everywhere
    they're mentioned, not just where they speak, the same way a reader
    already associates a color with a character from their dialogue.

    `voice_of(canonical_name)` is a read-only lookup of that NPC's
    already-established voice (None if they haven't been cast yet) --
    a passing mention never triggers a brand-new voice pick on its own;
    it only highlights names for characters the player has already
    heard speak (this turn or an earlier one)."""
    out: list[dict] = []
    for seg in segs:
        if seg.role != "narration":
            continue
        for m in _NAME_TOKEN.finditer(seg.text):
            real = _match_speaker(m.group(0), npc_names, npc_aliases)
            if not real:
                continue
            voice = voice_of(real)
            if not voice:
                continue
            out.append({
                "char_start": seg.start + m.start(),
                "char_end": seg.start + m.end(),
                "voice": voice,
            })
    return out


def _norm_quote(s: str) -> str:
    # matching only -- drop all punctuation so the model's returned quote
    # ("Anything for you, Hunter?") lines up with the passage's.
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", s or "")).strip().lower()


def _fuzzy_forced_key(qn: str, forced: dict) -> str | None:
    """Match a passage quote to the model's returned quote key even when
    the model trimmed/repunctuated it. Exact first, then a solid prefix
    or substring overlap."""
    if not qn or not forced:
        return None
    if qn in forced:
        return qn
    # A passage quote matched INSIDE a longer key needs a few words of its own: a one-word "Sawyer." must not
    # take the speaker of "Sergeant Sawyer, until he gets here..." just because the word occurs in it.
    long_q = len(qn.split()) >= 3
    for k in forced:
        if not k:
            continue
        if len(k) >= 8 and len(k.split()) >= 3 and (qn.startswith(k) or k in qn or (long_q and (k.startswith(qn) or qn in k))):
            return k
    return None


#: One spoken line of a quest stage's `book_dialogue`: 'Tavawyn Loramir says: “Good evening, Venator.”' (hand
#: import) or 'Kelulen Rosarka: "We have achieved synchronization speed," Paul said.' (tools/book_dialogue.py).
_BOOK_LINE = re.compile(r"^\s*(?P<who>[^:\n]{1,80}?)(?:\s+says)?:\s*(?P<said>.+)$", re.MULTILINE)
_PLAYER_MARK = re.compile(r"\(the player[’']s character\)", re.IGNORECASE)


def known_line_speakers(book_dialogue: str = "", protagonist: str | None = None,
                        quotes: list[tuple[str, str]] | None = None) -> dict[str, str]:
    """{quoted line -> speaker} for lines whose speaker the engine already knows: a quest stage's `book_dialogue`
    (one 'Name says: “...”' per line; the protagonist's lines carry '(the player’s character)' or the
    protagonist's own name) plus any (speaker, line) `quotes`, e.g. the notable quotes offered this turn. These
    are the book's own lines with the book's own speakers, so when the narration reuses one, its voice is known
    rather than guessed from whatever tag the model wrapped it in ("you inquire", "the officer adds"). Shaped
    for split_dialogue's `forced`; the player's lines map to "player". Left out: lines under five letters ("No.",
    "Yes.") and any line given to two different speakers; a line under three words only matches exactly."""
    pairs: list[tuple[str, str]] = []
    prot = _norm_name(protagonist or "")
    for m in _BOOK_LINE.finditer(book_dialogue or ""):
        who = m.group("who").strip()
        if who.lower().startswith("note"):
            continue
        if _PLAYER_MARK.search(who) or (prot and _norm_name(who) == prot):
            who = "player"
        pairs += [(who, m.group("said")[slice(*_quote_inner(q))]) for q in _QUOTE_RE.finditer(m.group("said"))]
    pairs += list(quotes or [])
    out: dict[str, str] = {}
    clash: set[str] = set()
    for who, line in pairs:
        key = _norm_quote(line)
        if not who or len(key) < 5:
            continue
        if key in out and out[key] != who:
            clash.add(key)
        out[key] = who
    for key in clash:
        out.pop(key, None)
    return out


#: The narration model itself places one of these immediately before the
#: opening quote mark of a line it is writing FOR a specific cast member
#: (see prompts/narrator_system.txt's speaker-marker instruction) --
#: "⟦Dana Reyes⟧\"We have chatter,\"...". Rare, paired Unicode
#: brackets that never occur in ordinary English prose, so stripping is
#: unambiguous; chosen the same way PAUSE_MARK (app/core/tts.py) is a
#: control character no real narration would ever contain.
SPEAKER_MARK_OPEN = "⟦"
SPEAKER_MARK_CLOSE = "⟧"
_SPEAKER_MARKER_RE = re.compile(
    rf"{SPEAKER_MARK_OPEN}([^{SPEAKER_MARK_OPEN}{SPEAKER_MARK_CLOSE}]{{1,80}}){SPEAKER_MARK_CLOSE}")
_MARKER_GAP = re.compile(r"[ \t]{0,3}")
_PAIRED_SPEAKER_MARK_RE = re.compile(
    rf"{SPEAKER_MARK_OPEN}[^{SPEAKER_MARK_OPEN}{SPEAKER_MARK_CLOSE}]{{0,120}}{SPEAKER_MARK_CLOSE}")
_ANY_SPEAKER_MARK_CHAR = re.compile(f"[{SPEAKER_MARK_OPEN}{SPEAKER_MARK_CLOSE}]")


def strip_speaker_markers(text: str) -> str:
    """Remove every ⟦NAME⟧ marker, name included -- the simplest possible
    fallback for when extract_speaker_markers itself can't run (any
    exception). Builds no forced map -- only ever reached once that's
    already lost to whatever failed. A well-formed marker is removed as
    a whole unit (bracket characters AND the name between them); a
    marker a cut-off generation left unclosed has no closing bracket to
    anchor on, so only its own stray bracket character is removed as a
    last resort, rather than risk eating real narration by guessing how
    far the "name" was meant to extend. Either way, no bracket
    character can reach the player, on or off voice narration alike --
    the one outcome this whole feature must never produce."""
    return _ANY_SPEAKER_MARK_CHAR.sub("", _PAIRED_SPEAKER_MARK_RE.sub("", text))


def extract_speaker_markers(
    text: str, npc_names: list[str], aliases: dict[str, str] | None = None,
) -> tuple[str, dict[str, str]]:
    """Strip every ⟦NAME⟧ marker from `text` and return (clean_text,
    forced) -- `forced` is exactly the shape split_dialogue's own
    `forced` parameter expects ({quoted text -> canonical roster name}),
    built from the ACTUAL quote that follows each marker in this same
    response, not a separate re-reading of it. This is what makes the
    marker approach strictly additive and safe: a marker that's missing,
    malformed, or attached to an unresolvable name is simply stripped
    with no entry added, and split_dialogue's existing heuristics apply
    to that quote exactly as they do today -- this can only ever improve
    on the heuristic-only baseline, never regress it.

    Markers are ALWAYS removed regardless of whether they resolve to
    anything, so the player (and every downstream consumer: history,
    TTS, logs) never sees the raw bracket text. A run of 2+ spaces is
    also collapsed to one afterward -- the model often writes a space on
    BOTH sides of a marker ("wall. ⟦NAME⟧ \"Quote\""), and removing just
    the marker itself would otherwise leave both behind as a visible
    double space."""
    forced: dict[str, str] = {}
    out: list[str] = []
    cursor = 0
    for m in _SPEAKER_MARKER_RE.finditer(text):
        out.append(text[cursor:m.start()])
        name_raw = m.group(1).strip()
        cursor = m.end()
        gap = _MARKER_GAP.match(text, cursor)
        probe = gap.end() if gap else cursor
        qm = _QUOTE_RE.match(text, probe)
        if qm:
            real = _match_speaker(name_raw, npc_names, aliases)
            inner = text[slice(*_quote_inner(qm))]
            if real and inner:
                forced[_norm_quote(inner)] = real
    out.append(text[cursor:])
    clean = re.sub(r"[ \t]{2,}", " ", "".join(out))
    return clean, forced


def has_say_verb_for_other(gap: str, speaker: str) -> bool:
    """True when the gap has a say-verb tag naming someone OTHER than `speaker` ("Kelulen Rosarka confirms")."""
    for m in re.finditer(rf"({_NAME})\s+(?:\w+ly\s+)?(?:{_SAY})\b", gap):
        who = m.group(1).strip()
        if who and not (_norm_name(who) in _norm_name(speaker) or _norm_name(speaker) in _norm_name(who)):
            return True
    return False


def _colon_clause_speaker(before: str, npc_names, aliases) -> str | None:
    """`... while Dom gruffly corrected Abbott: "No, you're not."` -- a quote introduced by a colon belongs to the
    subject of the LAST clause before it (Dom), not to the sentence's first-named person (Sandra)."""
    # speech text turns "Abbott:" into "Abbott, <pause mark>" before it gets here (app/core/tts.py clean_for_speech);
    # note str.rstrip() would eat the pause mark, so look for it first
    tail = re.sub(r",\s*\x1e\s*$", ":", before)
    tail = tail.rstrip()
    if not tail.endswith(":"):
        return None
    sent = re.split(r"(?<=[.!?])\s+", tail)[-1].rstrip(":")
    clause = re.split(r"\b(?:while|as|and|but|when|then|before|after)\b|[,;]", sent)[-1].strip()
    m = re.match(rf"({_NAME})\b", clause)
    return _match_speaker(m.group(1), npc_names, aliases) if m else None


_WRITTEN_BEFORE = re.compile(
    r"\b(?:wrote|writes|written|write|typed|types|type|spelled|spells|spell|labell?ed|labell?ing|reads?|called|named|"
    r"marked|scrawled|printed|etched|carved|titled|dubbed|the word|the words|the name|the phrase|the sign|the label)\b"
    r"[^\"“”]{0,30}$", re.IGNORECASE)


_PRONOUN_REPLY = re.compile(r'^["”\s,]*(?:he|she|they)\s+(?:repl(?:ies|ied|y)|answer(?:s|ed)?)\b')


def split_dialogue(text: str, npc_names: list[str] | None = None,
                   npc_genders: dict[str, str] | None = None,
                   forced: dict[str, str] | None = None,
                   npc_aliases: dict[str, str] | None = None,
                   present: list[str] | None = None,
                   protagonist: str | None = None) -> list[Segment]:
    """Ordered segments covering the whole text with no gaps or overlaps.

    `protagonist` (the player character's name, story mode) gives the player's own lines a voice of their own:
    a line the passage marks as the player's ("you ask", "You respond,", a book line) comes back as a speaker
    segment for that name instead of narration. Never part of `npc_names`, so no tag or pronoun can resolve to
    them by accident -- only the explicit player signals do.

    `npc_genders` (name -> "male"/"female"/"unknown") lets a bare "he
    said" / "she replied" tag be resolved to the most recently active
    roster character whose gender matches -- the common prose pattern
    where the name is a sentence or two upstream.

    `present` (names of NPCs physically in the scene) is the last resort
    for a bare "he says" that names nobody: if exactly one present NPC has
    that gender, the line is theirs.

    `npc_aliases` ({phrase -> canonical name}) resolves a quote whose tag
    names the NPC by their `appearance` ("the old tinker said") rather
    than by name -- what the narration does while the party has not yet
    learned the name (app/world/npc_identity.py).

    `forced` (normalised-quote-text -> speaker name, or "narrator") is an
    authoritative override -- used when the narration model itself tells
    us who speaks each line (see speaker_llm.llm_attribute_speakers). It
    beats every heuristic below.
    """
    npc_names = npc_names or []
    npc_genders = npc_genders or {}
    present = present or []
    npc_aliases = {k.strip().lower(): v for k, v in (npc_aliases or {}).items()}
    forced = {_norm_quote(k): v for k, v in (forced or {}).items()}
    title_map = _title_map(npc_names)
    quotes: list[tuple[int, int, int, int]] = []  # (q_start, inner_start, inner_end, q_end)
    for m in _QUOTE_RE.finditer(text):
        i_s, i_e = _quote_inner(m)
        quotes.append((m.start(), i_s, i_e, m.end()))

    if not quotes:
        return [Segment(0, len(text), text, "narration", None)]

    # Does the passage show the player speaking at all -- a "you ask" tag, a "You respond," lead-in? Then it is an
    # exchange, and untagged lines in separate paragraphs trade turns (see `alt_player` below).
    player_in_passage = False
    for _qs, _is, _ie, _qe in quotes:
        _after_p = text[_qe:_qe + 70].split("\n\n", 1)[0]
        _lead_p = text[max(0, _qs - 140):_qs].rsplit("\n\n", 1)[-1]
        _ty = _TRAILING_YOU_TAG.match(_after_p)
        _lp = _PLAYER_ACTION_LEAD.match(_sentence_before(_lead_p)) if _lead_p.strip() else None
        if (_PLAYER_TAG.search(_lead_p[-45:]) or _PLAYER_TAG.search(_after_p[:45])
                or (_ty is not None and _ty.group(1) not in _NOT_PLAYER_TAG_VERBS)
                or (_lp is not None and _lp.group(1).lower() not in _NOT_PLAYER_SPEECH_VERBS)):
            player_in_passage = True
            break
    protagonist_norm = _norm_name(protagonist or "")

    # A connective clause between two quote fragments of ONE line:
    # `," he says, "` / `," she added, "` / `,” Corvin went on, “` /
    # `," Varisa says, her voice soft as dry leaves, "`. The trailing span
    # allows a descriptive beat, INCLUDING one that completes its own
    # sentence with a full stop before the next quote picks the same
    # speaker's line back up -- `," Dana begins, her voice dropping to
    # a low, gravelly tone that carries the weight of impending disaster.
    # "It stops being..."` is a single continuous utterance, not a
    # narrator-then-someone-else handoff. Confirmed real, live: this used
    # to hard-reject any trailing period (on the theory that a full stop
    # always starts a new sentence/new speaker) plus cap the whole clause
    # at 60 chars -- but this narration model routinely writes a full,
    # period-terminated action-beat sentence between two fragments of the
    # SAME character's speech, and every single one of those was silently
    # dumped into the narrator's own voice instead of the NPC's. A
    # same-speaker continuation across a completed action-beat sentence is
    # still distinguished from a genuine handoff to someone else by the
    # gap_mentions check just below (a DIFFERENT named roster NPC in the
    # gap still hands off, exactly as before) -- this only widens what
    # counts as "just a connective beat" in the first place.
    _FRAGMENT_JOIN = re.compile(
        rf'^["“”\s,.;:—–-]*(?:he|she|they|[A-Z][\w’\'-]+)?\s*[^"“”]{{0,30}}?'
        rf'\b(?:{_SAY})\b[^"“”]{{0,120}}["“”\s,.:;—–-]*$'
    )

    # A name/role token that can carry a dialogue tag -- a capitalised name
    # (1-2 words), "the <noun>", or a pronoun. Never spans a sentence.
    # A capitalised name (1-2 words), a descriptor phrase ("the old tinker",
    # "the red-haired young woman" -- up to four lowercase words after
    # "the"/"a"/"an", so an `appearance` tag resolves), or a pronoun.
    _TAGNAME = (
        r"(?:(?:Mr|Mrs|Ms|Dr)\.\s+[A-Z][\w’'-]+(?:\s+[A-Z][\w’'-]+)?"          # "Mr. Badger": the title's dot ends no sentence
        r"|(?:[Tt]he)\s+[A-Z][\w’'-]+(?:\s+of\s+the(?:\s+[A-Z][\w’'-]+){1,2}|(?:\s+[A-Z][\w’'-]+){0,2})"   # "The King of the Winged Monkeys"
        r"|(?:the|a|an)\s+[a-z][a-z'-]+(?:\s+[a-z][a-z'-]+){0,3}"
        r"|[A-Z][\w’'-]+(?:\s+[A-Z][\w’'-]+)?|he|she|they)"
    )

    def _adjacent_speaker(before: str, after: str,
                          same_beat_after: bool, ends_sentence: bool = False) -> tuple[str | None, str | None]:
        """Only a DIRECT, adjacent attribution counts -- a roster NPC (or
        their role, "the innkeeper") right beside the quote with a say
        verb, no sentence boundary in between. Returns (speaker, pronoun).

        `same_beat_after` is whether `after` starts in the SAME paragraph
        as the quote (no blank line in between) -- a trailing tag ("...,"
        NAME said. / "...!" NAME snaps back.) is only a genuine
        attribution for THIS quote when it continues the same beat.
        Across a real paragraph break, "NAME verb-of-speech" almost
        always introduces a NEW sentence about someone else -- usually
        that very person's own UPCOMING line, not a trailing attribution
        for the line that just finished. Confirmed real, live: '"...for
        a major disruption."\\n\\nJordi Cardenas interjects, his tone
        clipped. "We have nothing concrete..."' attributed Charlie
        Wicker's own just-finished line to Marilrek, because the tag
        introducing MARILREK's next line looked identical in shape to a
        real trailing tag -- clean_for_speech now preserves the blank
        line between them (see its own docstring) so this can tell the
        two shapes apart instead of only ever seeing one bare "\\n"."""
        pronoun = None
        # "... <Name> [adverb] said," at the very end of `before`
        mb = re.search(
            rf"(?<![.!?]\s)\b({_TAGNAME})\s+(?:\w+ly\s+)?(?:{_SAY})\b[,\s]{{0,3}}$",
            before[-55:])
        if mb:
            s = _match_speaker(mb.group(1), npc_names, npc_aliases)
            if s:
                return s, None
        # ', said <Name>.' / ', <Name> said,' right after -- one clause only
        if same_beat_after:
            ma = re.match(
                rf'^[",”\s]{{0,3}}(?:(?:{_SAY})\s+({_TAGNAME})|({_TAGNAME})\s+(?:\w+ly\s+)?(?:{_SAY}))'
                rf'\b(?![^.!?“”"]*(?<!\ba )(?<!\blow )(?<!\bsoft )(?<!\bdry )(?<!\bharsh )(?<!\bhis )(?<!\bher )\b(?:{_SAY})\b)',
                after)
            # `"...the Ranch." Paul confirmed instantly, "Copy."` -- when this quote finished its sentence and the
            # clause after it runs straight into another quote, that clause introduces the NEXT line.
            if ma and ends_sentence and re.match(r'[^.!?“”"]{0,60}[,:]\s*["“]', after[ma.start():]):
                ma = None
            if ma:
                cand = (ma.group(1) or ma.group(2) or "").strip()
                if re.fullmatch(r"(?i)he|she|they", cand):
                    pronoun = cand.lower()
                else:
                    s = _match_speaker(cand, npc_names, npc_aliases)
                    if s:
                        return s, None
        # bare pronoun tag right after ("he asks", "she said") -- same
        # same-beat-only reasoning as the named `ma` case above.
        if same_beat_after:
            mp = _AFTER_PRONOUN.match(after)
            if mp:
                pronoun = mp.group(1).lower()
        return None, pronoun

    raw: list[Segment] = []
    cursor = 0
    speaker_pronoun: dict[str, str] = {}   # remembered across the passage
    last_speaker: str | None = None        # for fragmented-quote continuation
    last_was_player_line = False           # ditto, for a player line split across quote fragments
    last_q_end = 0
    prev_npc_line = False                  # the quote just before this one went to a (non-player) speaker
    last_i_e = 0                           # where the previous quote's spoken words ended
    for q_start, i_s, i_e, q_end in quotes:
        alt_player = False
        before = text[max(0, q_start - 140):q_start]
        after = text[q_end:q_end + 70]

        # A player line broken into multiple quote fragments by a
        # mid-sentence tag ('"The grid," you state flatly, letting the
        # weight of your authority settle between you and him. "Stop
        # talking...') only has that "you say"-shaped tag adjacent to the
        # FIRST fragment -- a later fragment's own before/after windows
        # (45 chars) can miss it entirely once the tag clause itself runs
        # long, and _FRAGMENT_JOIN (built for a short NPC "he says,"
        # clause) is too tight to match a longer one either. Confirmed
        # live: the second fragment of the player's own line, ending in a
        # vocative "...Garilnis?", got attributed to Garilnis because the very
        # NEXT sentence -- Garilnis reacting, not speaking -- opens with his
        # name: exactly the idiom _trailing_sentence_subject exists to
        # catch, just aimed at the wrong quote. Directly searching the
        # whole gap for a player tag (bounded and paragraph-safe, so it
        # can't reach back across an unrelated break) inherits player-line
        # status from the immediately preceding fragment instead, so that
        # fallback never runs for it at all.
        gap = text[last_q_end:q_start]
        continues_player_line = bool(
            last_was_player_line and 0 < len(gap) <= 150
            and "\n\n" not in gap and _PLAYER_TAG.search(gap)
        )

        after_lead_ws = after[:len(after) - len(after.lstrip(" \t\n"))]
        same_beat_after = after_lead_ws.count("\n") < 2
        speaker, pronoun = _adjacent_speaker(before, after, same_beat_after, text[i_e - 1:i_e] in ".!?…")
        # '... Aurelio lets out a chuckle. "Well, Teo..." Ulemir sighs, ...': the quote ended its sentence and the clause after
        # it is someone ELSE reacting (a non-speech verb), while the sentence before names who is speaking. The lead-in wins.
        if speaker is not None and same_beat_after and text[i_e - 1:i_e] in ".!?…":
            _mv = _AFTER_REACTION_TAG.match(after)
            if _mv and not re.fullmatch(_STRICT_TAG_VERB, _mv.group(1).lower().split()[-1]):
                _lead2 = _lead_sentence_subject(text[max(last_q_end, q_start - 400):q_start][-400:], npc_names, npc_aliases)
                if _lead2 and _lead2 != speaker:
                    speaker = _lead2
        tagged_npc = speaker is not None or pronoun is not None

        # No adjacent tag. Does the sentence right before (or right after)
        # the quote have a subject that tells us who this is -- a name/
        # descriptor (_lead_sentence_subject) or, failing that, a bare
        # he/she/they (_bare_pronoun_subject, no verb required)? Skipped
        # entirely when continuing a player line (see above) -- that
        # fallback must never get a chance to hand a player fragment to
        # whichever NPC the following sentence happens to be about.
        #
        # A bare pronoun immediately BEFORE the quote ("She meets your
        # gaze... She speaks.") is checked before ever looking at what
        # comes AFTER -- it's the strongest, most local signal there is
        # (literally the subject of the action leading straight into this
        # speech), whereas _trailing_sentence_subject has to assume the
        # sentence after the quote is a REACTION to it. Confirmed real,
        # live: that assumption broke when the "after" text was actually
        # introducing a completely different character's OWN next line
        # ("...She meets your gaze, her eyes cold and analytical. "We
        # have the usual noise, Sam...""; immediately followed by
        # "Quenilric Loranvin finally speaks...") -- the trailing heuristic
        # confidently (and wrongly) claimed the quote for Quenilric Loranvin,
        # pre-empting the bare "She" that would have correctly resolved
        # it (by gender) to the actual, unnamed-in-context speaker.
        if pronoun is None and speaker is None and not continues_player_line:
            speaker = _colon_clause_speaker(before, npc_names, npc_aliases)
        if pronoun is None and speaker is None and not continues_player_line:
            # `before` is only 140 characters, so a lead-in sentence longer than that lost its opening name
            # ("Hunter Beck looks up from his tablet, his expression ... betrays him.") and its quote went to the
            # narrator. Look back as far as the previous quote, up to a sentence-or-two's worth.
            _lead_before = text[max(last_q_end, q_start - 400):q_start]
            _closes_prev_quote = bool(last_q_end > 0 and _lead_before and _TRAILING_TAG_ONLY.match(_lead_before))
            _lead = None if _closes_prev_quote else _lead_sentence_subject(_lead_before[-400:], npc_names, npc_aliases)
            if _lead:
                speaker = _lead
            else:
                _lead_pronoun = _bare_pronoun_subject(_sentence_before(_lead_before[-400:]))
                if _lead_pronoun:
                    pronoun = _lead_pronoun
                elif _closes_prev_quote or re.match(r"\s*You\b", _sentence_before(_lead_before[-400:]) or ""):
                    # 'You turn to Kel, your voice urgent. "Kel! ..."': a quote that follows a "You ..." sentence is the
                    # player's own line, not whoever the sentence AFTER it is about.
                    # Everything since the previous quote is that quote's own tag ('Ulensa Ivusa states, her voice low.').
                    # This quote then continues the same speaker's line (handled below), and must NOT go to whoever
                    # the sentence AFTER it happens to be about ("... Dorudra Tavazel leans back").
                    pass
                else:
                    _trail = _trailing_sentence_subject(after[:200], npc_names, npc_aliases)
                    if _trail:
                        speaker = _trail
                    else:
                        pronoun = _bare_pronoun_subject(_sentence_after(after[:200]))

        # A second-person tag adjacent to the quote ("you say", "you tell
        # her") => the protagonist is speaking. Force it to the narrator
        # voice and, crucially, skip every roster-NPC fallback below -- a
        # nearby say-verb + an upstream NPC name must NOT pull the player's
        # own line into that NPC's voice. A fragment continuing a player
        # line counts too, but only when nothing else (a genuine adjacent
        # NPC tag) already claimed this quote.
        #
        # `after` is truncated at the first paragraph break before this
        # check -- confirmed real, live: an NPC's own last line of a turn
        # is routinely followed by a blank line and then the game's own
        # "What do you do next? Do you press Dana for..." prompt, whose
        # "you press"/"you tell" is a real _PLAYER_TAG match that has
        # nothing to do with the quote just before it. Without the cutoff,
        # every NPC line immediately preceding one of those prompts got
        # wrongly forced to the narrator.
        after_same_para = after.split("\n\n", 1)[0]
        # Only the text since the previous quote, and within this paragraph, can tag THIS quote: a "you say" that
        # closed the previous paragraph's line belongs to that line, not to the NPC who answers it.
        before_tag = text[last_q_end:q_start].rsplit("\n\n", 1)[-1][-45:]
        _para_piece = text[last_q_end:q_start].rsplit("\n\n", 1)[-1]
        _lead_sent = _sentence_before(_para_piece) if _para_piece.strip() else ""
        _lead_you = _PLAYER_ACTION_LEAD.match(_lead_sent) if _lead_sent else None
        _you_tail = _TRAILING_YOU_TAG.match(after_same_para)
        _you_into = _YOU_LEAD_INTO_QUOTE.match(_lead_sent) if _lead_sent else None
        player_line = bool(
            _PLAYER_TAG.search(before_tag) or _PLAYER_TAG.search(after_same_para[:45])
            or (continues_player_line and speaker is None and pronoun is None)
            # "You pressed your finger to the sensor. "You're authorized..."" -- the sentence leading into the quote is
            # the player doing something, so the quote is theirs (not the nearby NPC named in it).
            or (_lead_you is not None and _lead_you.group(1).lower() not in _NOT_PLAYER_SPEECH_VERBS)
            # Verb-free, so a tag verb nobody listed still reads as the player's own line (see _TRAILING_YOU_TAG,
            # _YOU_LEAD_INTO_QUOTE). Never over a real NPC tag right beside the quote.
            or (not tagged_npc and _you_tail is not None and _you_tail.group(1) not in _NOT_PLAYER_TAG_VERBS)
            or (not tagged_npc and _you_into is not None and _you_into.group(1) not in _NOT_PLAYER_TAG_VERBS
                and not _OTHER_SAYS.search(_lead_sent))
            # "You look at Herman one last time. "Marelis Rosumir, you are now in my custody."" -- in an exchange with the
            # player, a quote that opens by calling by name the person the player's sentence is about is the player's.
            or (not tagged_npc and _lead_you is not None and not _OTHER_SAYS.search(_lead_sent)
                and any(_opens_with_vocative(text[i_s:i_e], n)
                        for n in _find_roster_mentions(_lead_sent, npc_names, npc_aliases)))
        )
        if player_line:
            speaker = None
            pronoun = None

        # authoritative override from the narration model
        forced_narration = False
        fkey = _fuzzy_forced_key(_norm_quote(text[i_s:i_e]), forced)
        if fkey is not None:
            fv = (forced[fkey] or "").strip()
            if fv.lower() in ("player", "you", "the player") or (protagonist_norm and _norm_name(fv) == protagonist_norm):
                # a line the engine knows is the player's (a book line, or the model's own label)
                speaker = None
                player_line = True
            elif fv and fv.lower() not in ("narrator", "none"):
                s = _match_speaker(fv, npc_names, npc_aliases)
                if s is None and any(_norm_name(fv) == _norm_name(n) for n in npc_names):
                    s = next(n for n in npc_names if _norm_name(n) == _norm_name(fv))
                if s is not None:
                    speaker = s
                    player_line = False
                # an unresolvable name from the model: fall back to the
                # heuristic result, don't force anything
            else:
                speaker = None
                forced_narration = True

        # A "you say"-tagged line is the protagonist's: never an NPC, even
        # if the model's speaker pass guessed one.
        if player_line:
            speaker = None
            forced_narration = True

        # A word or two in quotes after "wrote" / "the word" / "labelled" is something written or named, not
        # spoken: He wrote "China" on the screen. Voicing it alone makes a garbled one-word clip.
        if len(text[i_s:i_e].split()) <= 3 and _WRITTEN_BEFORE.search(before[-60:]):
            speaker = None
            forced_narration = True

        # a continuation fragment of the previous character's line:
        # `"...," he says, "..."` -- the gap text is just a tag clause.
        # BUT NOT when the gap names a DIFFERENT speaker ("...," she says.
        # The tinker chuckles. "...") -- that's a handoff, not a
        # continuation, and the trailing quote is the new person's.
        if speaker is None and not forced_narration:
            gap = text[last_q_end:q_start]
            # A same-paragraph action beat can run long (two sentences of the NPC doing something, then the
            # next line of the same speech): up to ~320 characters when nothing breaks the paragraph.
            # Still handed off by every check below (another name in the gap, a gender change, the quote
            # addressing the speaker).
            if (0 < len(gap) <= (320 if "\n\n" not in gap else 170)
                    and '"' not in gap[1:-1] and '“' not in gap[1:-1]):
                has_say_verb = bool(_FRAGMENT_JOIN.match(gap))
                gap_mentions = _find_roster_mentions(gap, npc_names, npc_aliases)
                # A bare pronoun leading ANY sentence in the gap ("," she
                # says.\n\nHe pauses, letting the silence settle...") can
                # be a HANDOFF to a different, gender-matched present
                # character -- _find_roster_mentions only tracks NAMED
                # mentions, so this signal is invisible to gap_mentions
                # above, and _FRAGMENT_JOIN's widened trailing budget (see
                # its own comment) now happily absorbs a second, unrelated
                # pronoun-led sentence into the same match's filler even
                # when the FIRST sentence is a genuine say-verb tag for
                # the current speaker. Checked across every sentence in
                # the gap, not just its first word, for exactly that
                # reason. A bare pronoun + a contradicting gender is
                # exactly the idiom _bare_pronoun_subject exists to
                # resolve, and it must get the chance to.
                gender_handoff = False
                cur_g = npc_genders.get(last_speaker or "", "unknown")
                for _sent in re.split(r"(?<=[.!?])\s+", gap.strip()):
                    pm = _BARE_PRONOUN_LEAD.match(
                        _sent.lstrip(" \t\n\"'‘’“”,.;:—–-"))
                    if not pm:
                        continue
                    want_g = {"he": "male", "she": "female"}.get(
                        (pm.group(1) or pm.group(2)).lower())
                    if want_g and cur_g not in (want_g, "unknown"):
                        gender_handoff = True
                        break
                # `"Are we in danger?"\n\n"Not if I get to my target quick enough."` -- in an exchange with the player
                # (the passage has "you ask" / "You respond," somewhere), two quotes with nothing between them but a
                # paragraph break are two different speakers: the NPC's line was finished, so the next one is the
                # player's. Without this every untagged reply was read in the NPC's voice. Only after a line that
                # ended its sentence, and never when the quote itself tags or addresses the speaker.
                # (The previous line's own tag -- `" the Tavawyn Loramir replies.` -- may sit in the gap; what counts is that
                # THIS quote opens its own paragraph.)
                if (player_in_passage and prev_npc_line and "\n\n" in gap
                        and not _HAS_LETTER.search(gap.rsplit("\n\n", 1)[-1])
                        and text[max(0, last_i_e - 1):last_i_e] in (".", "!", "?", "…")
                        and not tagged_npc):
                    alt_player = True
                    speaker = None
                    pronoun = None
                elif has_say_verb and len(gap_mentions) == 1 and gap_mentions[0] != last_speaker:
                    # `"...," she says. The tinker chuckles. "..."` -- the
                    # gap hands off to a different named speaker.
                    speaker = gap_mentions[0]
                elif (last_speaker and not gender_handoff and not has_say_verb_for_other(gap, last_speaker)
                      and len({m for m in gap_mentions if m != last_speaker}) == 1
                      and _quote_addresses(text[i_s:i_e], next(m for m in gap_mentions if m != last_speaker), title_map)):
                    # `"...," Teo replies. He looks toward Kelulen Rosarka. "Paul, let's begin..."` -- the line is
                    # spoken TO the other person named in the gap, so it is the same speaker carrying on.
                    speaker = last_speaker
                    pronoun = pronoun or speaker_pronoun.get(last_speaker)
                elif (last_speaker and not gender_handoff
                      and (not gap_mentions or gap_mentions == [last_speaker])
                      and not _quote_addresses(text[i_s:i_e], last_speaker, title_map)):
                    # Nobody but the current speaker (or nobody at all) is
                    # named in the gap, so nobody else could plausibly be
                    # about to speak -- whether or not a recognized
                    # say-verb is present. A say-verb tag clause
                    # ("," he says, ") is the clearest case, but a pure
                    # action beat with no verb at all ("She pauses,
                    # letting the weight of her assessment settle in the
                    # room.") or a bare paragraph break between two
                    # quotes of one long monologue are just as
                    # unambiguous once no OTHER name is in play. Confirmed
                    # real, live: this narration model routinely splits
                    # one character's speech across exactly those two
                    # shapes of gap, and every one of them got dumped
                    # into the narrator's voice because the old rule
                    # required a recognized say-verb in EVERY gap, with
                    # no fallback for "no verb, but also nobody else it
                    # could be."
                    #
                    # The _quote_addresses check guards the one real gap
                    # in that fix: an empty gap is also exactly what a
                    # rapid back-and-forth EXCHANGE looks like (no action
                    # beat at all between two lines), and "nobody else
                    # named in the gap" doesn't distinguish that shape
                    # from a monologue -- but the reply quote ITSELF
                    # often names/titles the previous speaker directly
                    # ("...It's a distress signal, Captain."), which that
                    # speaker would never call themselves. Confirmed
                    # live: McDowell's "What is it, Jim? Give me the
                    # details." followed by Ward's "It's a distress
                    # signal, Captain." across exactly such a gap got both
                    # lines read in McDowell's voice.
                    speaker = last_speaker
                    pronoun = pronoun or speaker_pronoun.get(last_speaker)

        if alt_player:
            player_line = True
            forced_narration = True

        # a bare pronoun tag ("he says", "she grunted") with no name of its
        # own -> the most recently active roster character upstream, of
        # matching gender when the pronoun tells us one.
        _say_nearby = _TAG_NEARBY.search(after[:35]) and not _IMPERSONAL_SAY.search(after[:35])
        if speaker is None and not forced_narration and (pronoun or _say_nearby):
            recent = _find_roster_mentions(text[max(0, q_start - 600):q_start], npc_names, npc_aliases)
            want_g = {"he": "male", "she": "female"}.get(pronoun or "")
            if want_g:
                g_match = [n for n in recent if npc_genders.get(n) == want_g]
                # "He shifted his attention to Kelulen Rosarka. "Paul, let's begin..."" -- the person the line is spoken TO
                # (named in the quote, or as the object of the pronoun's own sentence) is not the "he" who speaks it.
                _pron_sent = _sentence_before(before)
                _not_addressee = [n for n in g_match
                                  if not _quote_addresses(text[i_s:i_e], n, title_map)
                                  and not (_BARE_PRONOUN_LEAD.match(_pron_sent)
                                           and re.search(rf"\b{re.escape(n)}\b", _pron_sent))]
                g_match = _not_addressee or g_match
                if g_match:
                    speaker = g_match[-1]
                elif len(set(recent)) == 1 and npc_genders.get(recent[0], "unknown") == "unknown":
                    speaker = recent[0]
                else:
                    # nobody of this gender named recently -- fall back to
                    # the one character of that gender who is in the scene
                    scene_g = [n for n in present if npc_genders.get(n) == want_g]
                    if len(scene_g) == 1:
                        speaker = scene_g[0]
            elif len(set(recent)) == 1:
                speaker = recent[0]

        # `"Why don't you jump?" asks the Scarecrow. "...," he replies.` -- the one replying to a question is not the one
        # who asked it: the last OTHER character to speak (of the pronoun's gender, where known) answers.
        if (not forced_narration and last_speaker and _PRONOUN_REPLY.match(after)
                and text[:last_i_e].rstrip().endswith("?") and _norm_quote(text[i_s:i_e]) not in (forced or {})):
            want_g = {"he": "male", "she": "female"}.get((pronoun or "").lower())
            other = next((s.speaker for s in reversed(raw)
                          if s.role == "speaker" and s.speaker != last_speaker
                          and npc_genders.get(s.speaker, "unknown") in (want_g or "unknown", "unknown")), None)
            if other:
                speaker = other

        # Self-address veto: a quote attributed to X that ITSELF opens by calling X by name ("Naomi, it could take
        # time...") is a contradiction nobody makes -- a real person doesn't call out their own name. Confirmed
        # real (Expanse playtest, 2026-09-20): Ward's question TO Naomi got Naomi's voice. Falls back to the
        # narrator, the same conservative policy as every other low-confidence case here. Checked per quote,
        # BEFORE neighbours merge: run on a merged segment, it also threw out the next, correctly attributed line
        # of the same speaker -- confirmed live (an example novel): the player's "Jay, are we sure...?" was given to Jay, and
        # vetoing the merged span sent Jay's own answer, "Mech approaching ring three...", to the narrator too.
        if speaker and _opens_by_addressing(text[i_s:i_e], speaker):
            speaker = None
            pronoun = None

        # The player's own line is read by the narrator, never by a character voice: not an NPC's (however
        # close the name before it) and not a voice of its own for the player character either.
        protagonist_line = False

        # narration up to and including the opening quote char
        if i_s > cursor:
            raw.append(Segment(cursor, i_s, text[cursor:i_s], "narration", None))
        # the spoken line (inner text only)
        if speaker and i_e > i_s:
            if pronoun:
                speaker_pronoun[speaker] = pronoun
            raw.append(Segment(i_s, i_e, text[i_s:i_e], "speaker", speaker,
                               pronoun or speaker_pronoun.get(speaker)))
        else:
            # unattributed -> narrator reads it, quotes and all
            raw.append(Segment(cursor if i_s <= cursor else i_s, i_e,
                               text[(cursor if i_s <= cursor else i_s):i_e],
                               "narration", None))
        if speaker and not protagonist_line:
            last_speaker = speaker
        last_was_player_line = player_line
        prev_npc_line = bool(speaker) and not protagonist_line
        last_i_e = i_e
        last_q_end = q_end
        cursor = i_e
    if cursor < len(text):
        raw.append(Segment(cursor, len(text), text[cursor:], "narration", None))

    # merge neighbours with the same voice, drop non-speakable slivers by
    # folding their span into the previous kept segment
    merged: list[Segment] = []
    for seg in raw:
        if merged and merged[-1].role == seg.role and merged[-1].speaker == seg.speaker:
            p = merged[-1]
            merged[-1] = Segment(p.start, seg.end, text[p.start:seg.end], p.role,
                                 p.speaker, p.pronoun or seg.pronoun)
        elif not _HAS_ALNUM.search(seg.text) and merged:
            p = merged[-1]
            merged[-1] = Segment(p.start, seg.end, text[p.start:seg.end], p.role,
                                 p.speaker, p.pronoun)
        else:
            merged.append(seg)
    # back-fill a remembered pronoun onto a speaker's earlier lines too
    for s in merged:
        if s.role == "speaker" and not s.pronoun and s.speaker in speaker_pronoun:
            s.pronoun = speaker_pronoun[s.speaker]

    return [s for s in merged if _HAS_ALNUM.search(s.text)] or [
        Segment(0, len(text), text, "narration", None)
    ]
