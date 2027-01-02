"""Noticing a confused or frustrated player, and helping them.

Children (and plenty of adults) quit quickly when they are not getting answers.
When the player's own words hint at confusion or frustration, the narrator is
asked to look back at what it said last turn, work out what the player is stuck
on, and answer THAT -- warmly, in plain words, naming the real next step -- instead
of carrying on as if nothing were wrong. Story content is never softened; only the
help is added. Developer request, 2026-10-04.

Pure functions only (no I/O), so the same detection runs in the narrator and in
tests / the self-improvement loop.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field

from app.core.text import join_names

#: Wording that says "I don't understand" -- the player is pointing at something unclear.
CONFUSION_RE = re.compile(
    r"confus\w*|don'?t (?:understand|get it|know (?:what|where|who|how|which))|do not understand|"
    r"what do you mean|what does .{1,40} mean|where am i|i'?m (?:lost|stuck|back)\b|how did i|"
    r"makes? no sense|doesn'?t make sense|no idea|not sure (?:what|who|where|which|how)|"
    r"what (?:am i|are we) supposed to do|what (?:do|should|can) (?:i|we) do|what now|now what|"
    r"where (?:am i supposed to|do i|should i|should we|can i|do we) go|which way (?:do|should)|how do i (?:get|find)|"
    r"where(?:'s|\u2019s| is| are| can i find| do i find| did)\b|"
    r"which (?:one|room|way|door)|who (?:is|are) (?:that|this|they|he|she)\b|huh\b|\bwait,? (?:what|where|who|why|how)\b",
    re.IGNORECASE)

#: Wording that says "this isn't helping".
FRUSTRATION_RE = re.compile(
    r"useless|\bstop\b|ignor\w*|vague|stall\w*|not what i asked|dead end|waste|going in circles|"
    r"seriously|ridiculous|\bugh+\b|whatever|annoy\w*|frustrat\w*|answer me|pointless|nothing useful|"
    r"riddle\w*|cryptic|you (?:didn'?t|don'?t|never) (?:answer|tell|help)|already (?:asked|told)|"
    r"come on|just tell me|get to the point|this is (?:dumb|boring|stupid)|i give up|i quit|so annoying|"
    r"help me|please help|why (?:won'?t|can'?t|don'?t) you", re.IGNORECASE)


#: A player giving up on the thing they were trying ("Fine, I'll just go...", "forget it"): they have stopped
#: believing the game will help. Counts as clearly upset even though it contains no complaint word.
RESIGNED_RE = re.compile(
    r"\bfine\b[,.!]|\bwhatever\b|never ?mind|forget (?:it|this)|why bother|no point|"
    r"(?:so|but|okay|ok|well|fine),? (?:i'?ll|i will) just\b|\bguess i'?ll\b|"
    r"if there'?s nothing|there'?s nothing (?:here|to do|useful)|i can'?t (?:take|find|get) (?:anything|items?)|"
    r"i'?m (?:done|out)\b|\bnot working\b", re.IGNORECASE)


#: Cues that on their own mean the player is clearly stuck or upset (level 2).
STRONG_RE = re.compile(
    r"confus\w*|don'?t understand|do not understand|what do you mean|what does .{1,40} mean|where am i|"
    r"i'?m (?:lost|stuck)\b|how did i|no idea|makes? no sense|doesn'?t make sense|what (?:am i|are we) supposed|"
    r"what (?:do|should|can) (?:i|we) do|what now|now what|where (?:am i supposed to|do i|should i|should we) go|"
    r"which way (?:do|should)|useless|not what i asked|riddle\w*|cryptic|nonsense|"
    r"ignor\w*|vague|i give up|i quit|just tell me|answer me|already (?:asked|told)|going in circles|dead end|"
    r"please help|help me|this is (?:dumb|boring|stupid)|so annoying", re.IGNORECASE)


#: Other feelings players type straight into the chat (children rarely keep them to themselves).
SAD_RE = re.compile(
    r"\bsad\b|crying|\bcry\b|nobody (?:likes|cares|helps)|i'?m (?:bad|dumb|stupid|terrible|no good) at|"
    r"i can'?t do (?:it|this)|too hard|\bi suck\b|i hate (?:this|it|myself)|\blonely\b|\balone\b|miss (?:my|home)|"
    r"no one (?:likes|cares)|i'?m (?:a )?failure|not fair", re.IGNORECASE)
FEAR_RE = re.compile(
    r"scared|afraid|creepy|spooky|terrif\w+|i don'?t like (?:this|it|that)|run away|\bhelp!+|nervous|worried", re.IGNORECASE)
BORED_RE = re.compile(
    r"\bbor(?:ed|ing)\b|nothing (?:is )?(?:happen\w*|to do)|this is slow|so slow|are we done|when (?:does|will) (?:it|something)|"
    r"\bmeh\b|same thing again", re.IGNORECASE)
HAPPY_RE = re.compile(
    r"\byay+\b|awesome|\bcool\b|\bwow\b|\blol\b|haha+|love (?:this|it)|i did it|\bwin(?:ning)?\b|so fun|\bfun\b|"
    r"best (?:day|game)|amazing|\bnice\b|thank(?:s| you)", re.IGNORECASE)


@dataclass
class Support:
    level: int = 0                      # 0 = fine, 1 = hint of trouble, 2 = clearly stuck or upset
    cues: list[str] = field(default_factory=list)
    repeated: str = ""                  # the earlier line this one repeats, if it is an "asking again"
    emotion: str = "neutral"          # frustrated | sad | scared | confused | bored | happy | neutral

    @property
    def needs_help(self) -> bool:
        return self.level >= 1


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", (text or "").lower())).strip()


_STOP = frozenset("the a an is are was to of and or i you me my we it in on at for with do does did that this "
                  "what where who how tell please so but just then".split())


def _same_question(a: str, b: str) -> bool:
    """True when two player lines are plausibly the same ask, even reworded or reordered."""
    na, nb = _norm(a), _norm(b)
    if difflib.SequenceMatcher(None, na, nb).ratio() >= 0.62:
        return True
    wa, wb = {w for w in na.split() if w not in _STOP}, {w for w in nb.split() if w not in _STOP}
    if len(wa) < 2 or len(wb) < 2:
        return False
    inter = len(wa & wb)
    return inter / len(wa | wb) >= 0.5 or (inter >= 2 and inter / min(len(wa), len(wb)) >= 0.66)


def detect(action: str, earlier_actions: list[str] | None = None) -> Support:
    """How much help does this message suggest the player needs?"""
    text = action or ""
    cues = [m.group(0).lower() for m in CONFUSION_RE.finditer(text)]
    cues += [m.group(0).lower() for m in FRUSTRATION_RE.finditer(text)]
    resigned = [m.group(0).lower() for m in RESIGNED_RE.finditer(text)]
    cues += resigned
    repeated = ""
    a = _norm(text)
    if len(a.split()) >= 4:
        for prev in (earlier_actions or [])[-3:]:
            if len(_norm(prev).split()) >= 4 and _same_question(text, prev):
                repeated = prev
                break
    shouty = text.count("!") >= 2 or text.count("?") >= 2 or (len(text) > 12 and text.isupper())
    level = 0
    if cues or repeated:
        level = 1
    if len(set(cues)) >= 2 or repeated or (cues and shouty) or STRONG_RE.search(text):
        level = 2
    if resigned:
        level = 2
    sad, fear, bored, happy = (bool(r.search(text)) for r in (SAD_RE, FEAR_RE, BORED_RE, HAPPY_RE))
    if sad or fear or bored:
        level = max(level, 1)
        if sad and re.search(r"i'?m (?:bad|dumb|stupid|terrible|no good) at|i can'?t do|i suck|i hate|nobody|no one", text, re.I):
            level = 2
    frustrated = bool(FRUSTRATION_RE.search(text)) or bool(repeated) or bool(resigned)
    confused = bool(CONFUSION_RE.search(text))
    if frustrated and level >= 1:
        emotion = "frustrated"
    elif sad:
        emotion = "sad"
    elif fear:
        emotion = "scared"
    elif confused:
        emotion = "confused"
    elif bored:
        emotion = "bored"
    elif happy and level == 0:
        emotion = "happy"
    else:
        emotion = "frustrated" if level else "neutral"
    cues += [m.group(0).lower() for r in (SAD_RE, FEAR_RE, BORED_RE) for m in r.finditer(text)]
    return Support(level=level, cues=sorted(set(cues))[:5], repeated=repeated, emotion=emotion)


def ongoing_trouble(action: str, earlier_actions: list[str] | None, window: int = 5, needed: int = 2) -> bool:
    """True when the player has sounded upset or stuck on `needed` of their last `window` messages (this one
    included). One sympathetic reply is fine; the same trouble again means sympathy alone has not worked."""
    recent = list((earlier_actions or [])[-(window - 1):]) + [action or ""]
    hits = 0
    for i, a in enumerate(recent):
        sup = detect(a, recent[:i])
        if sup.level >= 1 and sup.emotion in ("frustrated", "confused", "sad"):
            hits += 1
    return hits >= needed


def _plain_support_context(support: Support, previous_reply: str, objective: str, exits: list[str],
                           npcs_here: list[str], route: str, nudge: str, continue_ready: bool,
                           glossary: list[str] | None, ongoing: bool) -> str:
    """The same real facts, with no talk about feelings: for campaigns whose creator turned narrator check-ins off."""
    if support.emotion == "happy":
        return ""
    lines = [
        "The player seems to be stuck or unsure what to do next. Help them with facts only.",
        "",
        "WHAT YOU SAID LAST TURN (was anything unclear or missing?):",
        (previous_reply or "(nothing yet)").strip()[:900],
        "",
        "THE REAL FACTS YOU CAN HELP WITH:",
        f"  - Their goal right now: {objective or '(none set)'}",
        f"  - Exits from here (separated by semicolons; each name is one place): {'; '.join(exits) or 'none'}",
        f"  - People here: {join_names(npcs_here) or 'nobody'}",
    ]
    if route:
        lines.append(f"  - The real way to the place they asked about: {route}")
    if nudge:
        lines.append(f"  - A plain tip for this place (give it when they are stuck or ask what to do here): {nudge}")
    if continue_ready:
        lines.append("  - The \u25b6 Continue to the next scene button is lit: pressing it moves the story on to the next scene "
                     "(the way onward is NOT one of the exit buttons).")
    if glossary:
        lines += ["", "WHAT THESE STORY WORDS MEAN (explain them simply and truthfully if they are asking):"]
        lines += [f"  - {g}" for g in glossary]
    lines += [
        "",
        "HOW TO ANSWER:",
        "  1. Answer their question or name the next concrete step directly, using the real names above.",
        "  2. Do NOT mention their feelings, do NOT say you understand, sympathise or reassure, and do NOT write a",
        "     \"Narrator:\" check-in. No encouragement lines. Just the answer, in the story's normal voice.",
        "  3. If something they tried did not work, say so and say what to try instead.",
        "  4. Do not repeat your last reply word for word, and do not make up places, people or rules.",
    ]
    if ongoing:
        lines.append("  5. They have asked more than once: put the exact next step in your FIRST sentence.")
    return "\n".join(lines)


def support_context(support: Support, previous_reply: str, objective: str, exits: list[str],
                    npcs_here: list[str], route: str = "", past_notes: list[dict] | None = None,
                    continue_ready: bool = False, nudge: str = "", glossary: list[str] | None = None,
                    ongoing: bool = False, plain: bool = False) -> str:
    """The extra section handed to the narrator when the player's feelings call for it.

    The narrator's standing character (developer brief, 2026-10-04): a kind, supportive, fair grown-up who
    runs the game, whose main goal is to keep the player content -- because without players the game has no
    reason to exist. Players type their feelings straight into the chat; the narrator reads them and answers
    the person, as well as the story."""
    if plain:
        return _plain_support_context(support, previous_reply, objective, exits, npcs_here, route, nudge,
                                      continue_ready, glossary, ongoing)
    feeling = {
        "frustrated": "frustrated or annoyed",
        "confused": "confused",
        "sad": "discouraged or sad",
        "scared": "a bit scared or worried",
        "bored": "bored",
        "happy": "having fun",
    }.get(support.emotion, "a bit unsure")
    lines = [
        f"The player seems {feeling}"
        + (f" (they said things like: {', '.join(support.cues)})" if support.cues else "")
        + (f"; they are asking again: \"{support.repeated[:120]}\"" if support.repeated else "") + ".",
    ]
    if support.emotion == "happy":
        lines += ["They are enjoying themselves: add one warm, brief sentence that shares their fun, then carry on."]
        return "\n".join(lines)
    if ongoing:
        lines += [
            "",
            "THIS IS NOT THE FIRST TIME: they have been upset or stuck for several messages in a row, so kind words alone",
            "have not worked and they may be about to quit. Do NOT just sympathise again. In your FIRST sentence tell them",
            "the one exact thing to do next (use the goal, the nudge and the real names below). If something they tried did",
            "not work, say so plainly and say what to try instead, or that they can simply try it again.",
        ]
    lines += [
        "",
        "WHAT YOU SAID LAST TURN (look it back over -- was anything unclear, missing, wrong or too fancy?):",
        (previous_reply or "(nothing yet)").strip()[:900],
        "",
        "THE REAL FACTS YOU CAN HELP WITH:",
        f"  - Their goal right now: {objective or '(none set)'}",
        f"  - Exits from here (separated by semicolons; each name is one place): {'; '.join(exits) or 'none'}",
        f"  - People here: {join_names(npcs_here) or 'nobody'}",
    ]
    if route:
        lines.append(f"  - The real way to the place they asked about: {route}")
    if nudge:
        lines.append(f"  - A gentle nudge for this place (give it plainly when they are stuck or ask what to do here): {nudge}")
    if continue_ready:
        lines.append("  - The \u25b6 Continue to the next scene button is lit: pressing it moves the story on to the next scene "
                     "(the way onward is NOT one of the exit buttons).")
    if glossary:
        lines += ["", "WHAT THESE STORY WORDS MEAN (explain them simply and truthfully if they are asking):"]
        lines += [f"  - {g}" for g in glossary]
    if past_notes:
        lines += ["", "THINGS THIS PLAYER STRUGGLED WITH EARLIER (they may be coming back -- remember them):"]
        for n in past_notes:
            lines.append(f"  - felt {n.get('emotion', 'unsure')} at {n.get('where', '?')}: they said \"{n.get('said', '')[:110]}\""
                         + (f"; you answered: \"{n.get('replied', '')[:110]}\"" if n.get("replied") else ""))
    lines += [
        "",
        "HOW TO BE THEIR NARRATOR (you are a kind, supportive, fair grown-up who runs this game; your main goal is to",
        "keep the player content and wanting to keep playing -- the story keeps its content exactly as it is):",
        "  1. Notice their feeling and answer the PERSON first, briefly and warmly, never scolding. You may lift their mood:",
        "     encourage them, say something is going well, or make the next step feel doable.",
        "  2. If you speak to the player yourself, put it in its own short paragraph that starts with \"Narrator:\" so it is",
        "     clear it is you (the narrator) and not a character in the story. Keep story characters in the story."
        + ("\n     They are clearly upset, so DO open with a short \"Narrator:\" paragraph (one or two warm sentences)."
           if support.level >= 2 and support.emotion != "confused" else "")
        + ("\n     They are only asking, not upset: do NOT talk about their feelings or say they seem lost. Just answer "
           "clearly in two or three short sentences." if support.emotion == "confused" else ""),
        "     While the player is upset, story characters stay patient with them: nobody snaps at, mocks or shames the",
        "     player or says \"I already told you\". Their personalities are otherwise unchanged.",
        "  3. Find what they are confused or upset about and answer THAT directly in short sentences and plain words.",
        "     If you left out a detail they are pointing at, or said something unclear or wrong, fix it now.",
        "  4. Name the next concrete step using the real names of places, people and things above.",
        "  5. If they asked a question, answer it plainly this time instead of a riddle.",
        "  6. Do not repeat your last reply word for word, and do not make up places, people or rules.",
        "  7. If you are not sure what they mean, ask ONE short clarifying question (as \"Narrator:\") instead of guessing.",
    ]
    return "\n".join(lines)


# -- remembering what a player struggled with ------------------------------------------------------

_CONTENT_STOP = frozenset("the a an is are was to of and or i you me my we it in on at for with do does did that this "
                          "what where who how please so but just then not no yes can't cant dont don't im i'm".split())


def _words(text: str) -> set[str]:
    return {w for w in _norm(text).split() if len(w) > 2 and w not in _CONTENT_STOP}


def make_note(support: Support, action: str, reply: str, where: str, objective: str = "") -> dict:
    """A compact record of one moment the player needed care, to recall if the same trouble resurfaces."""
    return {"emotion": support.emotion, "said": (action or "")[:160], "replied": (reply or "").strip()[:160],
            "where": where, "objective": (objective or "")[:120]}


def merge_notes(existing: list[dict] | None, note: dict, cap: int = 12) -> list[dict]:
    notes = list(existing or [])
    notes.append(note)
    return notes[-cap:]


def relevant_notes(notes: list[dict] | None, action: str, objective: str = "", k: int = 3) -> list[dict]:
    """The earlier struggles that look like this one: shared words with what they say now, the same objective,
    or simply the most recent when nothing overlaps."""
    notes = list(notes or [])
    if not notes:
        return []
    now = _words(action) | _words(objective)
    scored = []
    for idx, n in enumerate(notes):
        overlap = len(now & (_words(n.get("said", "")) | _words(n.get("objective", ""))))
        same_goal = bool(objective) and n.get("objective", "")[:60] == objective[:60]
        scored.append((overlap + (2 if same_goal else 0), idx, n))
    matched = [t for t in scored if t[0] > 0]
    chosen = sorted(matched, key=lambda t: (-t[0], -t[1]))[:k] or [(0, len(notes) - 1, notes[-1])]
    return [n for _, _, n in sorted(chosen, key=lambda t: t[1])]


def narrator_voice(text: str) -> str:
    """Give every paragraph where the narrator speaks to the player the same visible marker, so it can't be
    mistaken for a story character: "Narrator: ..." becomes "🎙️ Narrator: ..."."""
    if not text or "arrator" not in text:
        return text
    return re.sub(r"(?m)^(?:🎙️\s*)?(?:\*{0,2})Narrator(?:\*{0,2})\s*:\s*", "🎙️ Narrator: ", text)


#: One short, always-true line added when the player is clearly stuck or upset.
HINT_NUDGE = "(Not sure what to do next? The 💡 Hint button can tell you.)"


# -- who is the player talking to? -----------------------------------------------------------------
#
# Players can talk to the narrator, not just to the characters (developer, 2026-10-04). "Narrator, can you help
# me?" goes to the narrator. A bare "can you help me?" is ambiguous, so the narrator asks who they mean --
# "Are you asking me (the narrator) or one of the characters in the game?" -- and then answers accordingly.

NARRATOR_RE = re.compile(r"\b(?:narrator|game ?master|dungeon master|dm|gm)\b", re.IGNORECASE)
#: Help / explain requests that name nobody.
HELP_REQUEST_RE = re.compile(
    r"^\W*(?:hey,?\s*|um+,?\s*|please,?\s*)?(?:can|could|would|will) (?:you|someone|anybody|anyone) (?:please )?"
    r"(?:help|tell me|show me|explain)|^\W*help(?: me)?\W*$|^\W*(?:please )?help me\b|\bi need (?:some )?help\b|"
    r"^\W*(?:can|could) i (?:get|have) (?:some )?help", re.IGNORECASE)
_HELP_WORD = re.compile(r"^h+[ae]+l+p+s*$")
_HELP_FILLER = frozenset("""me pls plz please pleas i im i'm need some can could would will you u ya yo someone anyone somebody
anybody a little bit hey hi hello um uh umm oh now right so much really getting want to get with this thing it
here is there are we us my the help helps halp helppp thanks thx ok okay yes yeah""".split())


def is_bare_help(text: str) -> bool:
    """"help", "HELP!!", "help?", "helppp", "halp", "help me", "plz help", "can u help", "i need help" ... any short
    permutation that is only a call for help and names nobody."""
    words = re.findall(r"[a-z']+", (text or "").lower())
    if not words or len(words) > 7:
        return False
    collapsed = [re.sub(r"(.)\1{2,}", r"\1\1", w) for w in words]
    if not any(_HELP_WORD.match(w) for w in collapsed):
        return False
    return all(w in _HELP_FILLER or _HELP_WORD.match(w) for w in collapsed)


#: Replies to the clarifying question that mean "you, narrator".
MEANS_NARRATOR_RE = re.compile(r"^\W*(?:the )?(?:narrator|you|u|dm|game ?master|gm|both|anyone|either|me asking you)\W*$|"
                               r"\b(?:narrator|game ?master)\b|\byou\b", re.IGNORECASE)

CLARIFY_TEXT = ("🎙️ Narrator: Are you asking me (the narrator) or one of the characters in the game?"
                "{names} Just tell me who, and I'll make sure you get an answer.")


def route_question(text: str, npc_names: list[str], pending: str | None = None) -> dict:
    """Decide who a message is for. Returns {"kind": ...}:
       "narrator" -- the player is talking to the narrator ("question" is what they asked),
       "ask"      -- a help request that names nobody: the narrator should ask who they mean,
       "npc"      -- they answered the clarifying question by naming a character ("npc", "question"),
       "normal"   -- carry on as usual."""
    t = text or ""
    low = t.lower()
    named = next((n for n in npc_names if n and (n.lower() in low or n.split()[0].lower() in re.findall(r"[a-z']+", low))), None)
    if pending:
        if named and _only_names(t, named):
            return {"kind": "npc", "npc": named, "question": pending}
        if MEANS_NARRATOR_RE.search(t) and len(t.split()) <= 8:
            return {"kind": "narrator", "question": pending}
        return {"kind": "normal"}                      # moved on to something else
    if NARRATOR_RE.search(t):
        question = re.sub(r"(?i)\b(?:hey|hi|hello|ok|okay|um+)?[, ]*\b(?:narrator|game ?master|dungeon master|dm|gm)\b[,:!? ]*", "", t, count=1).strip()
        return {"kind": "narrator", "question": question or t}
    if (HELP_REQUEST_RE.search(t) or is_bare_help(t)) and not named:
        return {"kind": "ask", "question": t}
    return {"kind": "normal"}


#: Words that may sit beside a name when the player is only saying whom they meant.
_ONLY_WHOM = frozenset("""i i'm im am was mean meant ask asking talk talking speak speaking to the a him her them that
this one character please pls just oh um uh ok okay yes yeah it's its is""".split())


def _only_names(text: str, named: str) -> bool:
    """Is the reply just who they meant ("Rios", "I'm asking Marco")? Anything more ("Rios, who did it?") is a new
    message, and must not be swapped for the question that was waiting."""
    parts = set(re.findall(r"[a-z']+", named.lower()))
    return all(w in parts or w in _ONLY_WHOM for w in re.findall(r"[a-z']+", text.lower()))


def clarify_question(npc_names: list[str]) -> str:
    names = f" (Right now {', '.join(npc_names[:4])} {'is' if len(npc_names) == 1 else 'are'} here.)" if npc_names else ""
    return CLARIFY_TEXT.format(names=names)


def narrator_question_context(question: str, previous_reply: str, objective: str, exits: list[str],
                              npcs_here: list[str], route: str = "", past_notes: list[dict] | None = None,
                              continue_ready: bool = False, nudge: str = "", glossary: list[str] | None = None) -> str:
    """The brief when the player is talking to the narrator directly."""
    lines = [
        "The player is talking to YOU, the narrator -- not to any character in the story:",
        f"  \"{question[:300]}\"",
        "",
        "Answer them yourself, as the narrator, in your own short paragraph that starts with \"Narrator:\". No story",
        "character speaks for you. Be kind, plain and honest: answer the question, explain how the game works if they ask,",
        "and tell them the next step using the real facts below. Keep it to about three short sentences in plain words.",
        "Do not narrate a scene this turn and do not describe the room again.",
        "If you are not sure what they mean, ask ONE short clarifying question instead of guessing.",
        "Never use behind-the-scenes words such as \"game state\", \"the game's data\" or \"the system\": talk only about the story, the places and what to do next.",
        "",
        "WHAT YOU SAID LAST TURN:", (previous_reply or "(nothing yet)").strip()[:600], "",
        "THE REAL FACTS YOU CAN HELP WITH:",
        f"  - Their goal right now: {objective or '(none set)'}",
        f"  - Exits from here (separated by semicolons; each name is one place): {'; '.join(exits) or 'none'}",
        f"  - People here: {join_names(npcs_here) or 'nobody'}",
        "  - The \u1F4A1 Hint button always tells them the next step.",
    ]
    if route:
        lines.append(f"  - The real way to the place they asked about: {route}")
    if nudge:
        lines.append(f"  - A gentle nudge for this place (give it plainly when they are stuck or ask what to do here): {nudge}")
    if continue_ready:
        lines.append("  - The \u25b6 Continue to the next scene button is lit: pressing it moves the story on to the next scene "
                     "(the way onward is NOT one of the exit buttons).")
    if glossary:
        lines += ["", "WHAT THESE STORY WORDS MEAN (explain them simply and truthfully if they are asking):"]
        lines += [f"  - {g}" for g in glossary]
    if past_notes:
        lines += ["", "THINGS THIS PLAYER STRUGGLED WITH EARLIER:"]
        lines += [f"  - {n.get('emotion', 'unsure')}: \"{n.get('said', '')[:100]}\"" for n in past_notes]
    return "\n".join(lines)


def glossary_notes(glossary: list[dict] | None, texts: list[str], limit: int = 4) -> list[str]:
    """Kid-friendly meanings of story words that appear in `texts` (the player's message, the narrator's last reply).

    A campaign may carry a top-level `glossary: [{terms: [...], means: "..."}]`. Players (children especially) ask
    "why are the herons talking?" or object to being called "Son of the River"; the answer is a fact about the story that
    the narrator should state plainly, not invent (found by the self-improvement loop, 2026-10-04)."""
    blob = " ".join(texts or []).lower()
    out: list[str] = []
    for entry in glossary or []:
        terms = [str(t).lower() for t in (entry.get("terms") or []) if t]
        hit = next((t for t in terms if re.search(rf"(?<![a-z]){re.escape(t)}(?![a-z])", blob)), None)
        if hit and entry.get("means"):
            out.append(f"{hit}: {entry['means']}")
        if len(out) >= limit:
            break
    return out
