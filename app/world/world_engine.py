"""WorldEngine — location navigation, movement detection, and quest progression.

All operations are deterministic (no LLM). The engine is attached to app.state
and called by the NarratorAgent after each action.
"""

from __future__ import annotations
import json
import logging
import re
from typing import Any

from app.db.database import get_db
from app.db.repositories.world import LocationRepository, WorldStateRepository
from app.world.chapters import npc_beat_gate_passes

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Movement vocabulary
# ---------------------------------------------------------------------------

# Canonical direction → synonyms
_DIRECTION_ALIASES: dict[str, list[str]] = {
    "north":     ["north", "n", "northern", "northward"],
    "south":     ["south", "s", "southern", "southward"],
    "east":      ["east",  "e", "eastern",  "eastward"],
    "west":      ["west",  "w", "western",  "westward"],
    "up":        ["up", "u", "upward", "upstairs", "ascend", "climb up"],
    "down":      ["down", "d", "downward", "downstairs", "descend", "climb down"],
    "northeast": ["northeast", "ne"],
    "northwest": ["northwest", "nw"],
    "southeast": ["southeast", "se"],
    "southwest": ["southwest", "sw"],
}

# Build alias → canonical mapping
_ALIAS_TO_DIR: dict[str, str] = {}
for _canon, _aliases in _DIRECTION_ALIASES.items():
    for _alias in _aliases:
        _ALIAS_TO_DIR[_alias] = _canon

# Verbs that indicate intentional movement. "approach"/"approaches" is
# deliberately NOT listed here -- confirmed real via a live playtest:
# "I approach Corvin and formally accept the contract" (addressing an NPC
# already in the room, not a request to travel) matched unconditionally
# and got the movement lockdown notice instead of a real conversation
# turn. Unlike "walk"/"run"/"head" etc., which are rarely used to mean
# anything but locomotion, "approach <person>" is idiomatic for engaging
# someone far more often than it means "travel toward". The genuine
# "walk/step/come/approach up to X" travel idiom is still caught by
# _APPROACH_IDIOM_RE below (its own presence there is what makes it safe
# to drop "approach" from this catch-all); an unqualified "I approach the
# door" with no "up to" and no locomotion preposition simply falls through
# to ordinary narration now, matching the same tradeoff the "turn"
# exemption already made -- typed movement never actually relocates the
# character regardless (buttons-only), so under-detecting a genuine
# movement phrase costs nothing, while over-detecting blocks a real
# conversation turn with a notice that doesn't apply to it.
_MOVE_PATTERN = re.compile(
    r"\b(go|goes|move|moves|walk|walks|run|runs|head|heads|travel|travels|"
    r"enter|enters|leave|leaves|exit|exits|proceed|proceeds|venture|ventures|"
    r"step|steps|return|returns|continue|continues|"
    r"flee|flees|fled|fleeing|retreat|retreats|retreating|escape|escapes|"
    r"escaping|withdraw|withdraws|withdrawing|run away|runs away|"
    r"climb|climbs|climbed|cross|crosses|crossed|board|boards|boarded|"
    r"dash|dashes|dashed|sprint|sprints|sprinted|dive|dives|dived|dove|"
    r"swim|swims|swam|wade|wades|waded|sneak|sneaks|sneaked|snuck|"
    r"creep|creeps|crept|trek|treks|trekked|march|marches|marched|"
    r"wander|wanders|wandered|hop|hops|hopped|dart|darts|darted|"
    r"scramble|scrambles|scrambled|crawl|crawls|crawled|leap|leaps|leapt|"
    r"leaped|jump|jumps|jumped|vault|vaults|vaulted|duck|ducks|ducked|"
    r"squeeze|squeezes|squeezed|tiptoe|tiptoes|tiptoed|scale|scales|scaled|"
    r"traverse|traverses|traversed|slip away|slips away|slipped away)\b",
    re.IGNORECASE,
)

# A locomotion preposition governing a place noun ("climb aboard THE boat",
# "dash through THE gate", "wade across THE river") is a much stronger and
# more general movement signal than trying to keep enumerating every
# possible movement verb above -- flagged repeatedly (PHASES.md) as a
# structural gap, not a missing-word one: no verb list ever stays complete
# against creative phrasing. This catches the class instead of the instance.
_LOCOMOTION_PREP_RE = re.compile(
    r"\b(?:into|onto|towards?|across|through|over|aboard|beyond|past|"
    r"along|around|out of|off of|away from|back to|up to|down to)\s+"
    r"(?:the|a|an|that|those|this|these)\b",
    re.IGNORECASE,
)

# Verbs that commonly take the same locomotion-shaped prepositions above
# without any actual movement ("look across the room", "search around the
# cabin", "point toward the door", "watching out of the corner of my eye",
# "turn away from the King") -- a small, bounded exception list of
# perception/gesture verbs, unlike the effectively unbounded list of
# movement verbs it would take to whitelist every real case instead. Each
# verb's -ing form is included too: confirmed real via a live playtest
# where "watching him out of the corner of my eye" matched the
# locomotion-preposition pattern on "out of the" but wasn't recognized as
# a perception verb (only "watch/watches/watched" were listed, not
# "watching"), so it fell through to a movement false positive and got
# the lockdown notice instead of being narrated. "turn"/"turns"/"turned"/
# "turning" confirmed real the same way: "I turn away from the King" (a
# dismissive gesture, not a request to travel) matched "away from" +
# "the". A genuine movement phrase still gets caught regardless -- "I turn
# and walk away" still matches _MOVE_PATTERN's own "walk" elsewhere in
# the sentence.
_NON_MOVEMENT_VERB_NEAR_PREP_RE = re.compile(
    r"\b(look|looks|looked|looking|peer|peers|peered|peering|glance|glances|"
    r"glanced|glancing|stare|stares|stared|staring|gaze|gazes|gazed|gazing|"
    r"watch|watches|watched|watching|listen|listens|listened|listening|"
    r"smell|smells|smelled|smelling|point|points|pointed|pointing|"
    r"reach|reaches|reached|reaching|shout|shouts|shouted|shouting|"
    r"call|calls|called|calling|search|searches|searched|searching|"
    r"examine|examines|examined|examining|inspect|inspects|inspected|"
    r"inspecting|study|studies|studied|studying|check|checks|checked|"
    r"checking|feel|feels|felt|feeling|grope|gropes|groped|groping|"
    r"scan|scans|scanned|scanning|sniff|sniffs|sniffed|sniffing|"
    r"turn|turns|turned|turning)\b",
    re.IGNORECASE,
)


def _has_structural_movement_cue(player_action: str) -> bool:
    """True if a locomotion preposition + place noun appears and nothing
    suggests it's just a perception/investigation action instead. Used
    alongside (not instead of) _MOVE_PATTERN by is_movement_intent -- see
    that regex's own docstring-style comment above for why."""
    if not _LOCOMOTION_PREP_RE.search(player_action):
        return False
    if _MOVE_PATTERN.search(player_action):
        return True
    return not _NON_MOVEMENT_VERB_NEAR_PREP_RE.search(player_action)


_PICKUP_PATTERN = re.compile(
    r"\b(take|takes|took|taken|grab|grabs|grabbed|pick up|picks up|picked up|"
    r"pull|pulls|pulled|retrieve|retrieves|retrieved|pocket|pockets|pocketed|"
    r"collect|collects|collected|steal|steals|stole)\b",
    re.IGNORECASE,
)

# Verbs in _PICKUP_PATTERN other than the "take" family -- none of these
# are idiomatic the way "take" is ("grab a look"/"pull a breath" aren't
# real phrases), so a match on any of these is unambiguously pickup intent
# regardless of what follows.
_NON_TAKE_PICKUP_VERBS = re.compile(
    r"\b(grab|grabs|grabbed|pick up|picks up|picked up|"
    r"pull|pulls|pulled|retrieve|retrieves|retrieved|pocket|pockets|pocketed|"
    r"collect|collects|collected|steal|steals|stole)\b",
    re.IGNORECASE,
)

# "take" alone is idiomatic in a lot of common phrasing that names no
# physical object at all ("take a breath", "take a look", "take my turn")
# -- confirmed live via tools/model_compare.py that "I take a slow breath
# and get my bearings" incorrectly triggered the item-pickup lockdown
# notice instead of normal narration, since is_pickup_intent previously
# matched bare "take" with no idiom awareness. Matches the noun within a
# short gap of the verb (allowing an intervening article/adjective like "a
# slow breath"), same gap-matching style already used in app/world/drop.py.
_TAKE_IDIOM_RE = re.compile(
    r"\b(?:take|takes|took|taken)\b\s+in\b"                 # "take in the view/room/scene"
    # "take him/her/them (alive/down/out/prisoner/...)" -- capturing a
    # person, not pocketing an object. Confirmed live: "shout for Uludra to
    # take him with the van" during the diner firefight got the
    # item-pickup lockdown notice and the encounter never triggered.
    r"|\b(?:take|takes|took|taken)\s+(?:him|her|them|the\s+(?:target|man|"
    r"driver|guard|kid|woman|prisoner|shooter))\b"
    r"|\b(?:take|takes|took|taken)\b.{0,20}?\b(?:breath|break|look|seat|"
    r"moment|nap|turn|lead|control|risk|chance|stand|notes?|aim|action|"
    r"shot|swing|initiative|step|bow|heart|offense|damage|hit|plunge|care|"
    r"rest|peek|glance|easy|stock|surroundings|sight|scene|view|measure|"
    r"account|cover|refuge|shelter|position|aim|point|overwatch|perch|"
    r"vantage|watch|lookout|high\s+ground|the\s+lead|the\s+wheel|the\s+shot|"
    r"the\s+first\s+one|the\s+left|the\s+right|the\s+one|"
    # figurative "take" for accepting a job / agreeing to something --
    # confirmed live: "Corvin, I'll take the wraith contract" got the
    # item-pickup notice and the whole dialogue turn was swallowed (the
    # quest stage {talked_to: Corvin} never advanced).
    r"contract|job|case|commission|assignment|task|offer|deal|bounty|"
    r"work|oath|vow|word|side|sides|blame|credit|charge)\b",
    re.IGNORECASE,
)

# The turn is addressed TO someone or is plainly conversation -- "Corvin,
# I'll take the contract", "tell me / give me / explain ..." -- so a
# "take"/"grab" verb in it is figurative, not an item grab.
_DIALOGUE_CUE_RE = re.compile(
    r"^\s*[\"']?[A-Z][\w'-]+,\s"                            # "Corvin, ..." (addressing)
    r"|\b(?:tell me|tells me|told me|give me|gives me|gave me|let me know|"
    r"explain to me|explain the|ask (?:him|her|them|about)|"
    r"i(?:'ll| will| would| ?d)? (?:accept|agree|take the (?:contract|job|"
    r"case|deal|offer|commission|task))|i accept|i agree)\b",
    re.IGNORECASE,
)


# "walk/step/come/approach up to" someone is idiomatic for approaching
# them to interact, not a request to travel to a new location -- confirmed
# real via a live playtest: "I walk up to the innkeeper and ask about
# Corvin" matched _MOVE_PATTERN on bare "walk" and got intercepted by the
# movement-lockdown notice instead of a real dialogue response. Same
# false-positive shape as _TAKE_IDIOM_RE above -- a common verb doing
# idiomatic double duty that a plain verb-keyword match can't tell apart.
_APPROACH_IDIOM_RE = re.compile(
    r"\b(?:walk|walks|walked|step|steps|stepped|come|comes|came|"
    r"approach|approaches|approached)\b\s+up\s+to\b",
    re.IGNORECASE,
)

# "walk/take/run/talk me (or us/him/her/them) through <something>" is a
# request to be *explained* a plan, not to travel -- confirmed real via a
# live playtest: "Dana, walk me through Garilnis -- who he is, why ISIS
# is flying him..." matched bare "walk" in _MOVE_PATTERN and got the
# movement-lockdown notice instead of a briefing. Same false-positive
# shape as _APPROACH_IDIOM_RE.
_EXPLAIN_IDIOM_RE = re.compile(
    r"\b(?:walk|walks|walked|take|takes|took|run|runs|ran|talk|talks|talked)\b"
    r"\s+(?:me|us|him|her|them)\s+(?:through|over)\b",
    re.IGNORECASE,
)

# "move on the target", "move in on him", "run the lead / run it down /
# run the play / run the trap / run the op" -- tactical/investigative
# idioms, not travel. Confirmed real via a live playtest: "I move on the
# apartment above the store" and "I run the construction-delivery lead
# into the burned farmhouse" both got the movement-lockdown notice.
_TACTICAL_MOVE_IDIOM_RE = re.compile(
    # "move on him / move in on the house" (assault) -- but NOT "move on
    # to / move onto / move on toward" (which is travel)
    r"\b(?:move|moves|moved)\s+(?:in\s+)?on\b(?!\s*(?:to|toward|towards)\b)"
    # "run the lead / run this lead down / run down the lead / run it
    # down / run the play / run the trap / run the op"
    r"|\brun(?:s|ning)?\s+(?:down\s+)?(?:it|them|him|her|this|that|the\b[\w\s'-]{0,40}?)"
    r"\b(?:lead|leads|play|trap|net|op|operation|show|angle|thread|numbers?)\b"
    r"|\brun\s+(?:it|them|him|her|this|that|the\s+[\w-]+)\s+down\b",
    re.IGNORECASE,
)

# "the grid goes down", "if this goes south / sideways / dark / black /
# offline", "here goes", "let it go" -- "go/goes/going/went/gone" in a
# failure or figurative idiom, not locomotion. Confirmed real via a live
# playtest: "if the grid goes down, three hundred million people are in
# the dark" matched "goes" in _MOVE_PATTERN.
_GO_FIGURATIVE_RE = re.compile(
    # clearly figurative complements -- never a place you walk to
    r"\b(?:go|goes|going|went|gone)\s+"
    r"(?:dark|black|offline|off\s?line|cold|dead|quiet|silent|live|hot|loud|"
    r"south|sideways|wrong|bad|nuclear|to\s+hell|to\s+plan|according\s+to\s+plan)\b"
    # "goes/going/went down" -- 3rd-person or the grid/system/lights as
    # subject; a player describing their OWN travel says "I go down", so
    # only the non-"go" forms are safely figurative here
    r"|\b(?:goes|going|went)\s+down\b"
    # "before the vest goes", "when the charge goes" -- a device
    # detonating, not anyone travelling
    r"|\b(?:vest|bomb|charge|device|round|shot|gun|thing|show|op|deal|"
    r"whole\s+thing|balloon)\s+(?:goes|went)\b"
    # "go in as two women", "went in as a buyer" -- adopting a cover, not
    # entering a location
    r"|\b(?:go|goes|going|went|gone)\s+in\s+as\b"
    # "Owen's escape vehicle / route / hatch", "the escape car" -- a
    # noun, not the verb; "escape" is otherwise in the move/flee list
    r"|\bescape\s+(?:vehicle|route|car|van|truck|plan|hatch|pod|craft|ship|"
    r"tunnel|ladder|door|window|artist|kit|bag)\b"
    r"|\bhere\s+goes\b|\blet\s+(?:it|him|her|them)\s+go\b|\blet\s+go\s+of\b"
    # "go" as a conversational/idiomatic word, not travel: "go ahead", "go on
    # (then)", "go for it / his throat / the weapon", "go with that / the plan",
    # "go along with", "go easy", "go over the plan", "go without", and
    # "go (and) ask/talk to/tell/see..." -- engaging someone, which the engine
    # handles as an ordinary turn (same call "approach <person>" got above).
    r"|\b(?:go|goes|going|went|gone)\s+(?:ahead|on\b(?!\s+(?:to|into|up|down|out|over\s+to)\b)|"
    r"for\s+(?:it|that|this|the|his|her|their|its|a)\b|with\s+(?:it|that|this|the|my|your|his|her|their|a)\b|"
    r"along\s+with|easy|first|ahead\s+and|over\s+(?:the|my|your|our|what|how|it|this|that)\b|without\b|"
    r"(?:and\s+)?(?:talk|speak|ask|tell|say|greet|chat|question|thank|hug|persuade|convince|"
    r"apologi[sz]e|bargain|haggle|interrogate)\b)",
    re.IGNORECASE,
)

# The flee/retreat subset of _MOVE_PATTERN -- a mid-fight flee is a real
# mechanic (opportunity attack, CombatManager.resolve_flee) that must
# resolve even when the action also leads with an in-place verb.
_FLEE_VERB_RE = re.compile(
    r"\b(?:flee|flees|fled|fleeing|retreat|retreats|retreating|"
    r"escape|escapes|escaping|withdraw|withdraws|withdrawing|"
    r"run away|runs away|ran away|slip away|slips away|slipped away)\b",
    re.IGNORECASE,
)

# The action LEADS with a real in-place action (drawing a weapon, readying,
# asking, examining, waiting...) -- so an incidental movement verb after a
# clause break ("I draw my sword AND step toward the crypt", "I stop and
# listen, THEN move on") is describing what happens around that action, not
# a travel request. Typed movement never relocates the character anyway
# (buttons-only), so narrating the scene here beats swallowing the whole
# turn in the lockdown notice. Confirmed real via a live playtest:
# "I draw my silver sword and step toward the crypt" and "I stop outside
# the inn... then move on without entering" both got the notice and no
# narration.
_LEADS_WITH_IN_PLACE_ACTION_RE = re.compile(
    r"^\s*(?:i\s+|alden\s+|we\s+|the\s+party\s+|then\s+i\s+)?"
    r"(?:draw|draws|drew|ready|readies|readied|prepare|prepares|prepared|"
    r"raise|raises|raised|lift|lifts|lifted|hold|holds|held|grip|grips|gripped|"
    r"brandish|brandishes|brandished|unsheathe|unsheathes|unsheathed|"
    r"nock|nocks|nocked|load|loads|loaded|aim|aims|aimed|"
    r"cast|casts|light|lights|lit|ignite|ignites|ignited|"
    r"drink|drinks|drank|quaff|quaffs|quaffed|eat|eats|ate|"
    r"read|reads|study|studies|studied|examine|examines|examined|"
    r"inspect|inspects|inspected|search|searches|searched|"
    r"listen|listens|listened|watch|watches|watched|observe|observes|observed|"
    r"wait|waits|waited|stop|stops|stopped|pause|pauses|paused|"
    r"stand|stands|stood|stay|stays|stayed|remain|remains|remained|linger|lingers|lingered|"
    r"hang\s+back|hangs\s+back|hung\s+back|hold\s+position|holds\s+position|held\s+position|"
    r"kneel|kneels|knelt|crouch|crouches|crouched|brace|braces|braced|"
    r"steel|steels|steeled|focus|focuses|focused|concentrate|concentrates|"
    r"whisper|whispers|whispered|mutter|mutters|muttered|say|says|said|"
    r"tell|tells|told|ask|asks|asked|call|calls|called|shout|shouts|shouted|"
    r"pray|prays|prayed|bow|bows|bowed|nod|nods|nodded|gesture|gestures|gestured|"
    r"wave|waves|waved|point|points|pointed|knock|knocks|knocked|"
    r"take\s+in|takes\s+in|took\s+in)\b",
    re.IGNORECASE,
)


# Transitive verbs of physically acting on a person or object at close
# quarters. A movement verb sharing a sentence with one of these is
# tactical ("go over the seat and pin him", "climb onto his gun arm"),
# not a request to travel to a new location.
_PHYSICAL_ACTION_VERB_RE = re.compile(
    r"\b(?:pin|pins|pinned|tackle|tackles|tackled|grab|grabs|grabbed|"
    r"grapple|grapples|grappled|wrestle|wrestles|wrestled|"
    r"wrench|wrenches|wrenched|twist|twists|twisted|"
    r"shove|shoves|shoved|slam|slams|slammed|throw|throws|threw|"
    r"tie|ties|tied|zip-?tie|zip-?ties|zip-?tied|cuff|cuffs|cuffed|bind|binds|bound|"
    r"restrain|restrains|restrained|subdue|subdues|subdued|"
    r"disarm|disarms|disarmed|choke|chokes|choked|strangle|strangles|strangled|"
    r"strike|strikes|struck|punch|punches|punched|kick|kicks|kicked|"
    r"hit|hits|elbow|elbows|elbowed|knee|knees|kneed|headbutt|headbutts|headbutted|"
    r"stab|stabs|stabbed|slash|slashes|slashed|"
    r"seize|seizes|seized|clamp|clamps|clamped|lock(?:s|ed)? (?:up|down|onto)|"
    r"pull(?:s|ed)? (?:him|her|them|the target|the man)|"
    r"force(?:s|d)? the (?:muzzle|barrel|gun|door|lock))\b",
    re.IGNORECASE,
)


_QUESTION_STARTER_RE = re.compile(
    r"^\s*(which|where|what|when|why|how|should|shall|do i|does|can i|"
    r"could i|is there|are there|would)\b",
    re.IGNORECASE,
)


_QUOTE_CLOSE_FOR_OPEN = {
    '"': '"',
    "'": "'",
    "“": "”",  # “ ”
    "‘": "’",  # ‘ ’
}


def is_quoted_speech(player_action: str) -> bool:
    """True if the player's ENTIRE turn is wrapped in a matching pair of
    quote marks -- straight ("...", '...') or smart/curly ("..." '...').
    Typing a line this way is the player explicitly speaking aloud to
    whoever's in the area, not attempting a physical action, no matter
    what verb happens to appear inside the quotes. Confirmed real: 'Are
    any of you willing to go with me on this venture?' matched the bare
    "go" in _MOVE_PATTERN and got the movement-lockdown notice instead of
    an actual line of dialogue -- checked ahead of every intent detector
    below (and imported into theft.py/breakage.py/drop.py/search.py/
    barrier.py for the same reason) so a quoted line always wins."""
    stripped = (player_action or "").strip()
    if len(stripped) < 2:
        return False
    close = _QUOTE_CLOSE_FOR_OPEN.get(stripped[0])
    return close is not None and stripped[-1] == close


def _looks_like_question(player_action: str) -> bool:
    """True if the text is asking something rather than attempting it --
    a trailing '?' or a leading question word/phrase. Used to keep a
    movement/pickup *verb* appearing incidentally in a genuine question
    ("which direction should I travel to find the wraith?") from being
    misread as an attempted action. Confirmed real: that exact phrasing
    matched "travel" in _MOVE_PATTERN and got intercepted by the
    movement-lockdown notice below with no narrator response at all --
    an empty reply to a question the player was owed a real answer to.
    Same false-positive shape, and same fix pattern, as _TAKE_IDIOM_RE
    above."""
    stripped = player_action.strip()
    return stripped.endswith("?") or bool(_QUESTION_STARTER_RE.match(stripped))


def is_movement_intent(player_action: str) -> bool:
    """True if the action text contains a movement/flee verb and isn't
    phrased as a question. Used by the narrator to decide whether an
    active-combat flee attempt needs resolving before the normal
    movement-detection pass runs, and (once that's ruled out) to gate the
    movement-lockdown notice -- typed movement no longer actually
    relocates the character; only the map/exit buttons do. The question
    check also protects the flee decision itself: "should I flee?" is
    asking for advice, not committing to an action with a real mechanical
    cost (an opportunity attack), so it must not be treated as one."""
    if is_quoted_speech(player_action):
        return False
    if _looks_like_question(player_action):
        return False
    # Opens by addressing someone ("President Alexander, here is the worst
    # case: if the grid goes down...") or is plainly conversation -- a
    # movement verb inside a line of dialogue ("the grid goes down", "let
    # it go") is not a travel request. Same decisive check is_pickup_intent
    # already makes; a genuine flee verb still overrides (a mid-fight flee
    # must resolve even if the player narrates it as speech). Confirmed
    # real: that exact capital line matched "goes" and got the
    # movement-lockdown notice, so the president/grid beat never advanced.
    if _DIALOGUE_CUE_RE.search(player_action) and not _FLEE_VERB_RE.search(player_action):
        return False
    # Contains a transitive physical-action verb aimed at a person or
    # object (pin, tackle, grab, wrench, tie, disarm, choke, strike...) --
    # then a movement verb in the same sentence is tactical maneuvering
    # inside a scene ("I go over the seat and pin his gun hand"), not a
    # travel request. Suppress unless a real flee verb is also present.
    # Confirmed real via a live playtest: the plane-takedown alt-approach
    # "I go over the seat and pin the escort's gun hand..." got the
    # movement-lockdown notice and no narration at all.
    if _PHYSICAL_ACTION_VERB_RE.search(player_action) and not _FLEE_VERB_RE.search(player_action):
        return False
    # Leads with a real in-place action -- unless a genuine flee verb also
    # appears (a flee mid-fight is a distinct mechanic that must still
    # resolve, same carve-out the approach idiom below makes).
    if _LEADS_WITH_IN_PLACE_ACTION_RE.match(player_action) and not _FLEE_VERB_RE.search(player_action):
        return False
    for _idiom_re in (_APPROACH_IDIOM_RE, _EXPLAIN_IDIOM_RE, _GO_FIGURATIVE_RE,
                      _TACTICAL_MOVE_IDIOM_RE):
        idiom = _idiom_re.search(player_action)
        if idiom:
            # The idiom's own verb ("walk"/"step"/...) would otherwise
            # match _MOVE_PATTERN itself -- only suppress movement-intent
            # when nothing OUTSIDE that idiomatic phrase also signals real
            # movement (e.g. "I flee and walk up to the exit" is still a
            # flee attempt even though "walk up to" alone wouldn't be).
            remainder = player_action[:idiom.start()] + player_action[idiom.end():]
            if not _MOVE_PATTERN.search(remainder):
                return False
    return bool(_MOVE_PATTERN.search(player_action)) or _has_structural_movement_cue(player_action)


def is_pickup_intent(player_action: str) -> bool:
    """True if the action text contains a pickup verb (take/grab/pull/
    retrieve/pocket/collect/steal), isn't just an idiomatic use of "take"
    naming no physical object, and isn't phrased as a question ("should I
    take the sword?"). Used only to detect and redirect freeform pickup
    phrasing to the Take button -- picking an item up is no longer
    resolved from typed text."""
    if is_quoted_speech(player_action):
        return False
    if _looks_like_question(player_action):
        return False
    if _DIALOGUE_CUE_RE.search(player_action):
        return False
    if _NON_TAKE_PICKUP_VERBS.search(player_action):
        return True
    if not _PICKUP_PATTERN.search(player_action):
        return False
    return not _TAKE_IDIOM_RE.search(player_action)

# Word tokenizer for alias matching. Keeps internal apostrophes attached to
# their word (contractions/possessives) rather than splitting on them — a
# plain \b\w+\b split turns "Calillen's" into "calillen" + "s", and that bare "s"
# collides with the single-letter compass alias for south, silently hijacking
# movement toward an unrelated location.
_WORD_RE = re.compile(r"[a-z]+(?:'[a-z]+)*")


def _tokenize_words(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


async def relocate_traveling_npcs(db: Any, campaign_id: int, new_location_id: str) -> list[str]:
    """Move every NPC flagged `travels_with_player` (app/models/character.py's
    NPCCreate.travels_with_player) to `new_location_id`.

    Called from every real place a character's own `current_location`
    changes -- move_character and the improvised-location path below, plus
    app/agents/narrator.py's chapter-transition `relocate_to` -- so a story
    companion who's meant to stay physically with the protagonist across
    the whole book doesn't get left behind wherever they were first
    introduced. Every other "who's here" check in the codebase (npc_agent.py,
    theft.py, breakage.py, NPCRepository.list_at_location,
    module_document.py) is a plain equality check against the NPC's own
    `location` column, so relocating the row here is enough to keep all of
    them correct with no changes of their own.

    Uses the caller's already-open `db` connection/transaction rather than
    opening its own, so this commits atomically together with the
    character's own move. Returns the names of NPCs actually moved (empty
    if none are flagged, or all already at the destination) for a caller
    that wants to narrate/log it.
    """
    async with db.execute(
        """SELECT id, name, location FROM npcs
           WHERE campaign_id = ? AND travels_with_player = 1 AND is_alive = 1""",
        (campaign_id,),
    ) as cur:
        rows = await cur.fetchall()
    moved: list[str] = []
    for row in rows:
        if row["location"] != new_location_id:
            await db.execute("UPDATE npcs SET location = ? WHERE id = ?", (new_location_id, row["id"]))
            moved.append(row["name"])
    return moved


async def place_scene_npcs_for_location(db: Any, campaign_id: int, new_location_id: str) -> list[str]:
    """Just-in-time NPC placement (story mode).

    An NPC's `scene_locations` (app/models/character.py's
    NPCCreate.scene_locations, built by tools/import_adventure.py's
    _merge_extracts) lists every room the source text gives them a scene
    in. `location` is just their spawn point. When the player walks into
    ANY room in that set, the NPC belongs there -- so pull them there,
    because in the story they ARE there. A revisited hub NPC (Corvin --
    the contract scene in his own chamber, the recovery scene in the
    guardhouse) is then present at BOTH, instead of the importer having to
    guess one and pin them to it.

    The ONLY thing that stops the move is death: a killed NPC (or one
    whose scripted death already fired) stays where they fell. Chapter/
    beat gating is deliberately NOT applied here -- the room's own
    chapter-lock (app/world/chapters.py's location_chapter_lock, enforced
    in app/api/world.py's move endpoint) already decides whether the
    player can be standing here at all; if they can, the NPC is here.

    Same shared-transaction contract as relocate_traveling_npcs (commits
    atomically with the caller's own move). Returns the names actually
    moved (were elsewhere, now here) so the caller can narrate the
    arrival.
    """
    async with db.execute(
        """SELECT id, name, location, scene_locations FROM npcs
           WHERE campaign_id = ? AND is_alive = 1
             AND scene_locations IS NOT NULL AND scene_locations != '' AND scene_locations != '[]'""",
        (campaign_id,),
    ) as cur:
        rows = await cur.fetchall()
    moved: list[str] = []
    for row in rows:
        if row["location"] == new_location_id:
            continue
        try:
            scenes = json.loads(row["scene_locations"] or "[]")
        except (json.JSONDecodeError, TypeError):
            continue
        if new_location_id in scenes:
            await db.execute(
                "UPDATE npcs SET location = ? WHERE id = ?", (new_location_id, row["id"])
            )
            moved.append(row["name"])
    return moved


async def _sweep_dead_combat_temp_npcs(
    db: Any, campaign_id: int, location_id: str, moving_away: int,
) -> None:
    """Delete dead combat-scratch NPC rows (app/combat/manager.py's
    _materialize_monsters -- "thug (2)", "wolf (3)" and the like) from a
    room the party is leaving, so the "In This Room" panel and the npcs
    table don't carry a pile of generic corpses forever. Only sweeps when
    NO other player character remains at that location -- a co-located
    party member might still want to loot the bodies. Living combat-temp
    NPCs (a fled monster) are left alone. Uses the caller's transaction.
    """
    if not location_id:
        return
    async with db.execute(
        "SELECT id FROM player_characters WHERE campaign_id = ? AND current_location = ? "
        "AND id != ? AND (hp > 0)",
        (campaign_id, location_id, moving_away),
    ) as cur:
        if await cur.fetchone():
            return
    async with db.execute(
        "SELECT id FROM npcs WHERE campaign_id = ? AND location = ? "
        "AND is_combat_temp = 1 AND is_alive = 0",
        (campaign_id, location_id),
    ) as cur:
        ids = [row["id"] for row in await cur.fetchall()]
    for nid in ids:
        await db.execute("DELETE FROM items WHERE owner_type = 'npc' AND owner_id = ?", (nid,))
        await db.execute("DELETE FROM npcs WHERE id = ?", (nid,))
    if ids:
        logger.debug("Swept %d dead combat-temp NPC(s) from %s", len(ids), location_id)


async def _queue_scene_npc_arrivals(
    campaign_id: int, location: dict[str, Any] | None, names: list[str]
) -> None:
    """Queue a world event for each NPC just pulled into a scene by
    place_scene_npcs_for_location, so the narrator renders it as the NPC
    ARRIVING (movement the player can perceive) rather than silently
    already standing there. Drained on the next turn by
    app/agents/narrator.py (ReactionEngine.drain_world_events).

    Skipped for an NPC who was already spawned here (never in `names`) --
    only a genuine relocation is narrated. Best-effort: a failure here is
    never worth failing the player's move over.
    """
    if not names:
        return
    where = ((location or {}).get("name") or "").strip()
    where_phrase = f" at {where}" if where else ""
    try:
        from app.world.reactions import ReactionEngine
        engine = ReactionEngine()
        for name in names:
            await engine.queue_world_event(
                campaign_id,
                f"{name} arrives{where_phrase}, entering the scene just as the party does.",
            )
    except Exception as exc:  # pragma: no cover - narration nicety, not core
        logger.warning("scene-NPC arrival narration queue error: %s", exc)


_ARRIVAL_QUOTES_STATE_KEY = "arrival_context_quotes_shown"
_ARRIVAL_MESSAGE_STATE_KEY = "arrival_messages_shown"


_TEMPLATE_ARRIVAL_CACHE: dict[str, tuple[float, dict[str, str]]] = {}


async def _template_arrival_text(db: Any, campaign_id: int, location_id: str) -> str:
    """`on_arrival` read from the campaign's own campaign.yaml (like the About-window extras, so a game created before the
    text was written still shows it). "" if there is none."""
    from pathlib import Path
    import yaml
    from app.config import get_config
    from app.world.scene_art import get_campaign_template_name
    name = await get_campaign_template_name(db, campaign_id)
    if not name:
        return ""
    path = Path(get_config().campaigns_path) / name / "campaign.yaml"
    try:
        mtime = path.stat().st_mtime
        hit = _TEMPLATE_ARRIVAL_CACHE.get(str(path))
        if not hit or hit[0] != mtime:
            data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
            table = {str(l.get("id")): str(l.get("on_arrival")).strip()
                     for l in (data.get("locations") or []) if isinstance(l, dict) and l.get("on_arrival")}
            hit = (mtime, table)
            _TEMPLATE_ARRIVAL_CACHE[str(path)] = hit
        return hit[1].get(location_id, "")
    except (OSError, yaml.YAMLError):
        return ""


async def arrival_message(db: Any, campaign_id: int, location_id: str) -> str:
    """The room's authored `on_arrival` text (campaign.yaml), once per campaign, or "". Shown word for word by the client
    the moment the player walks in; marks the room shown only when it returns text. Never raises."""
    try:
        async with db.execute("SELECT state FROM locations WHERE campaign_id = ? AND location_id = ?",
                              (campaign_id, location_id)) as cur:
            row = await cur.fetchone()
        text = str((json.loads(row["state"] or "{}") if row else {}).get("on_arrival") or "").strip()
        if not text:
            text = await _template_arrival_text(db, campaign_id, location_id)
        if not text:
            return ""
        ws = WorldStateRepository(db)
        raw = await ws.get(campaign_id, _ARRIVAL_MESSAGE_STATE_KEY)
        shown = json.loads(raw) if raw else []
        if location_id in shown:
            return ""
        await ws.set(campaign_id, _ARRIVAL_MESSAGE_STATE_KEY, json.dumps(shown + [location_id]))
        return text
    except Exception:
        return ""

_QUOTE_MARK_CHARS = "\"'“”‘’"


def _strip_outer_quote_marks(text: str) -> str:
    """Drop exactly one matching layer of leading+trailing quote marks
    (straight or curly, single or double) from an authored
    notable_quotes.text, if the whole thing is wrapped in one. Confirmed
    real: the frontend's arrival epigraph (static/js/app.js's
    addArrivalEpigraph) always wraps this text in its own curly quotes
    ("“" + text + "”") to render it as a spoken line -- an
    already-quoted source line (some notable_quotes were extracted/authored
    WITH their own surrounding quote marks) then displays doubled
    ("“"Actual line."”"). app/api/characters.py's NPC-facts prompt
    text already strips a straight quote for the same reason; this covers
    curly marks too and is the one path that reaches the frontend.

    Only strips when BOTH ends are quote-like -- an archaic contraction
    like "'Twas a dark night," has a leading quote-like apostrophe but a
    trailing comma, so it's correctly left alone."""
    t = text.strip()
    if len(t) >= 2 and t[0] in _QUOTE_MARK_CHARS and t[-1] in _QUOTE_MARK_CHARS:
        return t[1:-1].strip()
    return t


async def arrival_context_quotes(
    db: Any, campaign_id: int, location_id: str, *, limit: int = 2
) -> list[dict[str, str]]:
    """Up to `limit` verbatim, cited lines that NPCs currently in this room
    spoke *here* in the source material -- shown to a player embodying the
    story's protagonist as an epigraph the FIRST time they enter the room,
    for scene context (rendered by the frontend above the room; wired in
    app/api/world.py's move handler, gated on character.protagonist_source_name).

    One time per room per campaign (tracked in world_state). Does NOT mark
    the quotes `used`: the arrival glimpse and an NPC actually voicing the
    line in conversation (app/agents/npc_agent.py) are separate beats. It
    DOES skip a line already `used`, so a quote the narrator has already
    delivered isn't echoed back as stale flavour.

    Prefers distinct speakers. Returns [] if the room was already shown,
    nobody here has a line spoken at this location, or on any error the
    caller swallows. Only marks the room shown when something was actually
    surfaced, so a room that gains an eligible quote later (an NPC arrives)
    still gets its one epigraph then.
    """
    ws = WorldStateRepository(db)
    raw = await ws.get(campaign_id, _ARRIVAL_QUOTES_STATE_KEY)
    try:
        shown = json.loads(raw) if raw else []
    except (json.JSONDecodeError, TypeError):
        shown = []
    if location_id in shown:
        return []

    from app.db.repositories.character import NPCRepository
    npcs = await NPCRepository(db).list_at_location(campaign_id, location_id)

    picked: list[dict[str, str]] = []
    seen_speakers: set[str] = set()
    for new_speaker_only in (True, False):
        for npc in npcs:
            if len(picked) >= limit:
                break
            if new_speaker_only and npc.name in seen_speakers:
                continue
            for q in npc.notable_quotes:
                if not (q.location == location_id and q.text and not q.used):
                    continue
                # Confirmed real: comparing RAW q.text against the
                # already-STRIPPED p["text"] let two entries for the same
                # underlying line past this dedup check whenever only one
                # of them was wrapped in its own literal quote marks in
                # the source data ("“Actual line.”" vs "Actual line.") --
                # both got picked and both rendered, showing the exact
                # same quote twice in one arrival epigraph. Strip first,
                # then compare.
                cleaned = _strip_outer_quote_marks(q.text)
                if any(p["text"] == cleaned for p in picked):
                    continue
                picked.append({"npc": npc.name, "text": cleaned, "citation": q.citation})
                seen_speakers.add(npc.name)
                break
        if len(picked) >= limit:
            break

    if picked:
        shown.append(location_id)
        await ws.set(campaign_id, _ARRIVAL_QUOTES_STATE_KEY, json.dumps(shown))
    return picked


# ---------------------------------------------------------------------------
# WorldEngine
# ---------------------------------------------------------------------------

class WorldEngine:
    """Stateless service — all state lives in the DB."""

    # ------------------------------------------------------------------
    # Location navigation
    # ------------------------------------------------------------------

    async def get_location(
        self, campaign_id: int, location_id: str
    ) -> dict[str, Any] | None:
        async with get_db() as db:
            return await LocationRepository(db).get(campaign_id, location_id)

    async def get_connections(
        self, campaign_id: int, location_id: str
    ) -> dict[str, str]:
        async with get_db() as db:
            return await LocationRepository(db).get_connections(campaign_id, location_id)

    # ------------------------------------------------------------------
    # Party movement mode
    # ------------------------------------------------------------------
    # "individual" (default): each character moves independently; nothing
    #   else in the campaign follows.
    # "party": moving one character brings every other conscious character
    #   who was at the SAME location along to the new one automatically.
    # Combat needs no separate handling for this -- CombatManager already
    # gathers combatants by co-location, so whichever mode produced the
    # current arrangement is what a triggered encounter will use.

    async def get_party_mode(self, campaign_id: int) -> str:
        async with get_db() as db:
            mode = await WorldStateRepository(db).get(campaign_id, "party_mode")
        return mode if mode in ("individual", "party") else "individual"

    async def set_party_mode(self, campaign_id: int, mode: str) -> str:
        if mode not in ("individual", "party"):
            raise ValueError(f"Invalid party mode: {mode!r} (must be 'individual' or 'party')")
        async with get_db() as db:
            await WorldStateRepository(db).set(campaign_id, "party_mode", mode)
        return mode

    async def list_locations(self, campaign_id: int) -> list[dict[str, Any]]:
        async with get_db() as db:
            return await LocationRepository(db).list_for_campaign(campaign_id)

    async def peek_destination(
        self,
        campaign_id: int,
        character_id: int,
        direction_or_location_id: str,
    ) -> dict[str, Any] | None:
        """Resolve (without applying) the location a move would land on.

        Split out of move_character so a caller can inspect the
        destination -- e.g. app/api/world.py's chapter-lock check -- before
        deciding whether to allow the move at all. Returns the destination's
        full location dict (including `state`, where a `chapter` tag would
        live), or None if the current character/direction/destination
        doesn't resolve to anything real.
        """
        async with get_db() as db:
            async with db.execute(
                "SELECT current_location FROM player_characters WHERE id = ?",
                (character_id,),
            ) as cur:
                row = await cur.fetchone()
            if not row:
                return None

            current_id = row["current_location"]
            loc_repo   = LocationRepository(db)
            connections = await loc_repo.get_connections(campaign_id, current_id)

            dest_id = _resolve_destination(direction_or_location_id, connections)
            if dest_id is None:
                return None

            return await loc_repo.get(campaign_id, dest_id)

    async def move_character(
        self,
        campaign_id: int,
        character_id: int,
        direction_or_location_id: str,
    ) -> dict[str, Any] | None:
        """Move a character to an adjacent location.

        Accepts either a cardinal direction ("south") or a destination location_id.
        Returns the new location dict, or None if the move is invalid.
        """
        async with get_db() as db:
            loc_repo = LocationRepository(db)
            async with db.execute(
                "SELECT current_location FROM player_characters WHERE id = ?",
                (character_id,),
            ) as cur:
                row = await cur.fetchone()
            if not row:
                return None
            current_id = row["current_location"]

            dest = await self.peek_destination(campaign_id, character_id, direction_or_location_id)
            if not dest:
                return None
            dest_id = dest["location_id"]

            # A connection collapsed by "eliminate vehicle scenes" or "prune
            # sparse locations" at load time carries a short deterministic
            # transit note on the ORIGIN location, keyed by destination id
            # (see app/campaign_loader/loader.py's _collapse_locations) --
            # surfaced here so the player learns real, sometimes
            # substantial, travel happened even though this is otherwise an
            # ordinary single-step move with no narration of its own.
            origin = await loc_repo.get(campaign_id, current_id)
            transit_note = ((origin or {}).get("state") or {}).get("transit_notes", {}).get(dest_id)

            await db.execute(
                "UPDATE player_characters SET current_location = ? WHERE id = ?",
                (dest_id, character_id),
            )
            await loc_repo.mark_visited(campaign_id, dest_id)
            await relocate_traveling_npcs(db, campaign_id, dest_id)
            scene_arrivals = await place_scene_npcs_for_location(db, campaign_id, dest_id)
            await _sweep_dead_combat_temp_npcs(db, campaign_id, current_id, moving_away=character_id)
            await db.commit()

        logger.debug("Character %d moved: %s → %s", character_id, current_id, dest_id)
        await _queue_scene_npc_arrivals(campaign_id, dest, scene_arrivals)
        # An ordinary walk (chapter jumps and restarts write the location directly and never come through here):
        # lets the next narrator turn have friendly people in the room say hello.
        from app.world.greetings import mark_walked_in
        await mark_walked_in(self, campaign_id, character_id, current_id, dest_id,
                             came_along=scene_arrivals)
        if transit_note:
            dest = {**dest, "transit_note": transit_note}
        return dest

    async def apply_party_movement_effects(
        self,
        campaign_id: int,
        mover_id: int,
        mover_name: str,
        old_location: str,
        dest: dict[str, Any],
        direction: str,
        event_bus: Any = None,
    ) -> dict[str, Any]:
        """Run after a single character's move succeeds. In "party" mode,
        brings every other conscious character who was at old_location along
        to the same destination. In "individual" mode, detects a reunion (the
        mover arriving where others already are) so the caller can offer to
        switch modes. Broadcasts player_move for the mover and any followers,
        plus a party_reunited event when applicable. Returns
        {"followers": [...], "reunion": [...]} (both lists of {id, name}).
        """
        mode = await self.get_party_mode(campaign_id)

        # Drop the mover's in-memory chat history now that they've actually
        # left -- shared choke point for both movement paths (explicit
        # move-button click and narrative-detected movement), so this covers
        # both without duplicating the fix at each call site.
        from app.agents.narrator import clear_history_for_character
        clear_history_for_character(mover_id)

        async with get_db() as db:
            async with db.execute(
                "SELECT id, name, current_location, hp FROM player_characters "
                "WHERE campaign_id = ? AND id != ?",
                (campaign_id, mover_id),
            ) as cur:
                others = await cur.fetchall()

        followers: list[dict[str, Any]] = []
        reunion: list[dict[str, Any]] = []

        if mode == "party":
            for o in others:
                if o["current_location"] == old_location and o["hp"] > 0:
                    moved = await self.move_character(campaign_id, o["id"], dest["location_id"])
                    if moved:
                        clear_history_for_character(o["id"])
                        followers.append({"id": o["id"], "name": o["name"]})
                        if event_bus:
                            await event_bus.publish(campaign_id, {
                                "type": "player_move",
                                "character_id": o["id"],
                                "character_name": o["name"],
                                "direction": "",
                                "from_location_id": old_location,
                                "to_location_id": dest["location_id"],
                                "to_location_name": dest.get("name", ""),
                            })
        else:
            for o in others:
                if o["current_location"] == dest["location_id"] and o["hp"] > 0:
                    reunion.append({"id": o["id"], "name": o["name"]})

        if event_bus:
            await event_bus.publish(campaign_id, {
                "type": "player_move",
                "character_id": mover_id,
                "character_name": mover_name,
                "direction": direction,
                "from_location_id": old_location,
                "to_location_id": dest["location_id"],
                "to_location_name": dest.get("name", ""),
            })
            if reunion:
                await event_bus.publish(campaign_id, {
                    "type": "party_reunited",
                    "character_id": mover_id,
                    "character_name": mover_name,
                    "location_id": dest["location_id"],
                    "location_name": dest.get("name", ""),
                    "reunited_with": reunion,
                })

        return {"followers": followers, "reunion": reunion}

    async def detect_and_apply_movement(
        self,
        campaign_id: int,
        character_id: int,
        player_action: str,
        current_location_id: str,
        event_bus: Any = None,
    ) -> dict[str, Any] | None:
        """Parse the player action for movement intent; apply if valid.

        Returns the new location dict if movement happened, else None.
        In "party" mode, also brings along other co-located characters (see
        apply_party_movement_effects); pass event_bus to broadcast that live.
        """
        if not _MOVE_PATTERN.search(player_action):
            return None

        async with get_db() as db:
            connections = await LocationRepository(db).get_connections(
                campaign_id, current_location_id
            )

        if not connections:
            return None

        # Try each direction alias
        action_lower = player_action.lower()
        matched_dir = None
        for word in _tokenize_words(player_action):
            canonical = _ALIAS_TO_DIR.get(word)
            if canonical and canonical in connections:
                matched_dir = canonical
                break

        direction = matched_dir
        target_loc_id = None

        if not matched_dir:
            # Try matching location names / IDs in the action
            async with get_db() as db:
                candidates = await LocationRepository(db).list_for_campaign(campaign_id)
            for loc in candidates:
                loc_id   = loc["location_id"]
                loc_name = loc["name"].lower()
                # Only move if that location is a direct connection
                if loc_id in connections.values():
                    if loc_id.replace("_", " ") in action_lower or loc_name in action_lower:
                        target_loc_id = loc_id
                        direction = loc_id
                        break
            if target_loc_id is None:
                return None

        dest = await self.move_character(
            campaign_id, character_id, matched_dir or target_loc_id
        )
        if not dest:
            return None

        async with get_db() as db:
            async with db.execute(
                "SELECT name FROM player_characters WHERE id = ?", (character_id,)
            ) as cur:
                row = await cur.fetchone()
        mover_name = row["name"] if row else "Unknown"

        await self.apply_party_movement_effects(
            campaign_id, character_id, mover_name,
            current_location_id, dest, direction or "", event_bus,
        )
        return dest

    # ------------------------------------------------------------------
    # Off-graph improvisation (Phase 4)
    # ------------------------------------------------------------------

    _OPPOSITE_DIRS = {
        "north": "south", "south": "north", "east": "west", "west": "east",
        "northeast": "southwest", "southwest": "northeast",
        "northwest": "southeast", "southeast": "northwest",
        "up": "down", "down": "up", "inside": "outside", "outside": "inside",
    }

    async def improvise_location(
        self,
        campaign_id: int,
        character_id: int,
        from_location_id: str,
        direction: str,
        name: str,
        location_type: str,
        description: str,
        move_character: bool = True,
    ) -> dict[str, Any] | None:
        """Create a new improvised location off the defined map. Marked state
        {"improvised": true} for later review.

        Deterministic: connection wired both ways (direction ↔ opposite),
        location persisted. The caller supplies name/type/description
        (typically LLM-generated).

        `move_character` -- when True (the Phase-4 "explore further" use), the
        character is walked into the new room. The improv-world pass
        (app/world/improv.py) passes False: it just adds the room as a new
        exit off the current location for the player to choose to enter.
        """
        loc_id = re.sub(r"[^\w]+", "_", name.strip().lower()).strip("_")[:60] or f"improvised_{direction}"

        async with get_db() as db:
            loc_repo = LocationRepository(db)

            # Ensure unique id
            suffix = 1
            base_id = loc_id
            while await loc_repo.get(campaign_id, loc_id):
                suffix += 1
                loc_id = f"{base_id}_{suffix}"

            back_dir = self._OPPOSITE_DIRS.get(direction, "back")
            await db.execute(
                """INSERT INTO locations
                   (campaign_id, location_id, name, description, location_type,
                    connections, state, is_visited)
                   VALUES (?, ?, ?, ?, ?, ?, ?, 1)""",
                (
                    campaign_id, loc_id, name.strip(), description.strip(),
                    location_type or "wilderness",
                    json.dumps({back_dir: from_location_id}),
                    json.dumps({"improvised": True}),
                ),
            )

            # Wire the forward connection on the origin location
            origin = await loc_repo.get(campaign_id, from_location_id)
            if origin:
                conns = origin.get("connections", {})
                conns[direction] = loc_id
                await db.execute(
                    "UPDATE locations SET connections = ? WHERE campaign_id = ? AND location_id = ?",
                    (json.dumps(conns), campaign_id, from_location_id),
                )

            if move_character:
                await db.execute(
                    "UPDATE player_characters SET current_location = ? WHERE id = ?",
                    (loc_id, character_id),
                )
                await relocate_traveling_npcs(db, campaign_id, loc_id)
            await db.commit()
            created = await loc_repo.get(campaign_id, loc_id)

        logger.info(
            "Improvised location %r (%s of %s) for character %d",
            loc_id, direction, from_location_id, character_id,
        )
        return created

    @staticmethod
    def detect_unmapped_direction(
        player_action: str, connections: dict[str, str]
    ) -> str | None:
        """Return a movement direction the player asked for that has no
        connection — the trigger for improvisation. None if not applicable."""
        if not _MOVE_PATTERN.search(player_action):
            return None
        for word in _tokenize_words(player_action):
            canonical = _ALIAS_TO_DIR.get(word)
            if canonical and canonical not in connections:
                return canonical
        return None

    # ------------------------------------------------------------------
    # Location entry processing — encounters and features (schema v2)
    # ------------------------------------------------------------------

    async def process_location_entry(
        self,
        campaign_id: int,
        character_id: int,
        location: dict[str, Any],
        event_bus: Any = None,
    ) -> dict[str, Any]:
        """Resolve deterministic on-enter effects for a location the character
        just moved into: pending encounters and trap features.

        Returns {"encounter": dict | None, "mechanics": [str, ...]}.
        The caller (narrator) surfaces these next turn and/or starts combat.
        """
        from app.core.dice import parse_roll, ability_modifier
        from app.world.reactions import ReactionEngine

        state = location.get("state") or {}
        report: dict[str, Any] = {"encounter": None, "mechanics": []}
        state_changed = False

        # Fire enter_location reactions (world consequences of arriving here)
        try:
            await ReactionEngine().fire(
                campaign_id, f"enter_location:{location['location_id']}"
            )
        except Exception as exc:
            logger.warning("enter_location reaction error: %s", exc)

        # ── Encounters (on_enter, not yet consumed) ─────────────────────
        beat_order: int | None = None
        if any(e.get("from_order") is not None for e in state.get("encounters", [])):
            from app.world.story_progress import get_current_beat_order
            async with get_db() as db:
                beat_order = await get_current_beat_order(db, campaign_id)
        for enc in state.get("encounters", []):
            # `resolved` as well as `consumed`: a fight begun straight from the Begin Encounter button is won before
            # any narration marked it consumed, and was then staged again (locking the exits on a beaten foe).
            if enc.get("trigger", "on_enter") != "on_enter" or enc.get("consumed") or enc.get("resolved"):
                continue
            # A fight that belongs to a later story beat waits for it (`from_order`, the beat's quest `order`).
            if not npc_beat_gate_passes(enc.get("from_order"), beat_order):
                continue
            creatures = enc.get("creatures", [])
            participant_name = enc.get("npc_participant")
            # app/world/bestiary.py's make_combatant now has a last-resort
            # generic fallback (borrows "bandit" stats) for a ref neither
            # get_monster nor resolve_creature_name can place -- confirmed
            # necessary live: a non-fantasy campaign's own refs ("the_creature",
            # "gunman", "unknown_assailant") have no fantasy-named bestiary
            # entry to even approximately match. That means any non-empty
            # creatures list is now unconditionally resolvable by the time
            # combat actually starts, so this pre-check just needs to agree
            # with that guarantee instead of re-deriving (and, before this
            # fix, mis-deriving) it -- any(c.get("ref") for ...) is exactly
            # "at least one creature spec has a name to fall back to".
            creatures_resolvable = any(c.get("ref") for c in creatures)
            participant_resolvable = False
            if participant_name:
                from app.db.repositories.character import NPCRepository
                async with get_db() as db:
                    participant_resolvable = bool(
                        await NPCRepository(db).get_by_name(campaign_id, participant_name)
                    )
            # An encounter with no resolvable creature AND no resolvable
            # npc_participant (e.g. an extraction artifact like "sorcerer"
            # with no matching bestiary entry/alias, or a story-mode
            # npc_participant name -- see story_chunk_extract.txt -- that
            # doesn't match any NPC actually extracted for this campaign)
            # used to still get selected here and immediately marked
            # consumed -- permanently burning this location's one-
            # encounter-per-visit slot on a fight that can never actually
            # start, silently losing any later, resolvable encounter in the
            # same list forever. Skip straight past it instead so a real
            # one can still fire, here or on a future visit. A resolvable
            # npc_participant is checked just for existence-by-name here,
            # regardless of current is_alive -- app/combat/manager.py's
            # start_from_bestiary revives them for this fight regardless
            # of what the source material's own "fate" ended up being.
            if not creatures_resolvable and not participant_resolvable:
                logger.warning(
                    "Encounter %r at %s has no resolvable creatures (refs=%s, "
                    "npc_participant=%r) -- skipping",
                    enc.get("id"), location.get("location_id"),
                    [c.get("ref") for c in creatures], participant_name,
                )
                continue
            # Deliberately NOT marking `consumed` here (PHASES.md Phase 41).
            # This method runs unconditionally on every arrival, but nothing
            # guarantees the narrator ever actually surfaces this turn's
            # result to the player -- a search-intent shortcut, an item/
            # movement-lockdown notice, or an HTTP error can all return
            # before the "entry events" code in app/agents/narrator.py ever
            # reads it, and a second move before that read overwrites the
            # single pending_entry_{character_id} key entirely. Confirmed
            # live: an encounter selected and marked consumed right here
            # could be lost forever with nothing having actually happened.
            # Marking it consumed is now WorldEngine.mark_encounter_consumed,
            # called only once the narrator actually reports this encounter
            # to the player -- "once" now means "once you've actually been
            # told", not "once you happened to walk in".
            report["encounter"] = enc
            break  # one encounter at a time

        # Chapter progress no longer advances on arrival (removed -- see
        # app/world/story_progress.py's advance_story, now the only path).
        # Arrival-driven advancement was circular with the hard chapter
        # lock added alongside it (app/world/chapters.py's
        # location_chapter_lock / app/api/world.py's move guard): a
        # location can't be locked AND have simply walking into it be
        # what unlocks it. `advance_for_location`/`advance_to_chapter`
        # themselves are untouched and still tested directly
        # (tests/test_chapters.py) -- just no longer called from here.

        # ── Trap features ────────────────────────────────────────────────
        char = None
        for feat in state.get("features", []):
            if feat.get("kind") != "trap" or feat.get("triggered"):
                continue
            if feat.get("trigger", "on_enter") != "on_enter":
                continue

            if char is None:
                async with get_db() as db:
                    async with db.execute(
                        "SELECT name, hp, wis_score, dex_score, con_score "
                        "FROM player_characters WHERE id = ?",
                        (character_id,),
                    ) as cur:
                        char = await cur.fetchone()
                if not char:
                    break

            name = feat.get("name", "a hidden trap")

            # Passive-Perception detection
            detect_dc = feat.get("detect_dc")
            passive = 10 + ability_modifier(char["wis_score"])
            if detect_dc and passive >= int(detect_dc):
                report["mechanics"].append(
                    f"TRAP SPOTTED: {char['name']} notices {name} before triggering it "
                    f"(passive Perception {passive} vs DC {detect_dc}). It has not been triggered."
                )
                continue

            # Triggered — saving throw for half, then damage
            feat["triggered"] = True
            state_changed = True

            damage = 0
            save_line = ""
            if feat.get("damage"):
                try:
                    damage = parse_roll(str(feat["damage"])).total
                except Exception:
                    damage = 0
                save_dc = feat.get("dc")
                ability = str(feat.get("ability", "DEX")).upper()
                if save_dc:
                    score = {"DEX": char["dex_score"], "CON": char["con_score"],
                             "WIS": char["wis_score"]}.get(ability, char["dex_score"])
                    mod = ability_modifier(score)
                    roll = parse_roll("1d20").total + mod
                    if roll >= int(save_dc):
                        damage //= 2
                        save_line = f" ({ability} save {roll} vs DC {save_dc}: SAVED, half damage)"
                    else:
                        save_line = f" ({ability} save {roll} vs DC {save_dc}: FAILED)"

            if damage > 0:
                new_hp = max(0, char["hp"] - damage)
                async with get_db() as db:
                    await db.execute(
                        "UPDATE player_characters SET hp = ? WHERE id = ?",
                        (new_hp, character_id),
                    )
                    await db.commit()
                respawn_line = ""
                if new_hp <= 0:
                    # Combat has the equivalent guard (CombatManager.
                    # _respawn_defeated_players) -- a trap is the other real
                    # way this engine can drop a player to 0 HP outside
                    # combat, and it needs the same fix rather than leaving
                    # the character to keep exploring at 0 HP indefinitely
                    # (the exact reported bug this closes). As of the
                    # respawn-choice feature, "the fix" is no longer always
                    # an immediate respawn -- when the current chapter's
                    # start and the campaign's own start are two different
                    # real places, this stages the same respawn_choice_
                    # pending_{character_id} world_state entry combat does
                    # and leaves the character at 0 HP until they pick
                    # (app/api/characters.py's respawn-choice endpoint);
                    # narrator.py's process_action and this file's own
                    # /move both refuse to act for them in the meantime.
                    from app.db.repositories.character import CharacterRepository
                    from app.world.chapters import get_respawn_candidates
                    async with get_db() as db:
                        fallen = await CharacterRepository(db).get(character_id)
                        candidates = await get_respawn_candidates(
                            db, campaign_id, fell_at=getattr(fallen, "current_location", None))
                        chapter_id = candidates["chapter_location_id"]
                        chapter_name = candidates["chapter_location_name"]
                        campaign_loc_id = candidates["campaign_location_id"]
                        campaign_loc_name = candidates["campaign_location_name"]
                        offers_real_choice = (
                            chapter_id and campaign_loc_id and chapter_id != campaign_loc_id
                        )
                        if offers_real_choice:
                            await WorldStateRepository(db).set(
                                campaign_id, f"respawn_choice_pending_{character_id}",
                                json.dumps({
                                    "chapter_location_id": chapter_id,
                                    "chapter_location_name": chapter_name,
                                    "campaign_location_id": campaign_loc_id,
                                    "campaign_location_name": campaign_loc_name,
                                }),
                            )
                            respawn_line = (
                                f" DEFEATED: {char['name']} drops, unconscious, and must "
                                f"choose where to wake up before the story can continue -- "
                                f"do NOT narrate them as already awake, healed, or anywhere "
                                f"specific yet."
                            )
                            if event_bus:
                                await event_bus.publish(campaign_id, {
                                    "type": "player_defeated_awaiting_respawn_choice",
                                    "character_name": char["name"],
                                })
                        else:
                            fallback_location = chapter_id or campaign_loc_id
                            fallback_name = chapter_name if chapter_id else campaign_loc_name
                            if fallback_location:
                                await CharacterRepository(db).respawn(character_id, fallback_location)
                                respawn_line = (
                                    f" DEFEATED: immediately wakes up back at {fallback_name}, "
                                    f"wounds fully healed."
                                )
                                if event_bus:
                                    await event_bus.publish(campaign_id, {
                                        "type": "player_respawned",
                                        "character_name": char["name"],
                                        "location_name": fallback_name,
                                    })
                report["mechanics"].append(
                    f"TRAP TRIGGERED: {name} — {char['name']} takes {damage} damage{save_line} "
                    f"(HP {char['hp']} -> {new_hp}). {feat.get('effect', '')}".strip() + respawn_line
                )
            else:
                report["mechanics"].append(
                    f"TRAP TRIGGERED: {name}{save_line}. {feat.get('effect', '')}".strip()
                )

        # Persist consumed encounters / triggered traps
        if state_changed:
            async with get_db() as db:
                await db.execute(
                    "UPDATE locations SET state = ? WHERE campaign_id = ? AND location_id = ?",
                    (json.dumps(state), campaign_id, location["location_id"]),
                )
                await db.commit()

        return report

    async def mark_encounter_consumed(
        self, campaign_id: int, location_id: str, encounter_id: str | None
    ) -> None:
        """Mark one location's on-enter encounter consumed -- called only
        once the narrator has actually reported it to the player this turn
        (PHASES.md Phase 41), not at raw arrival time (process_location_entry
        above deliberately no longer does this itself). A no-op if the
        encounter's own `once` is False (repeatable), it's already marked,
        or it can no longer be found (e.g. the location's content changed
        since -- fail quiet rather than raise over a cosmetic mismatch).
        """
        if not encounter_id:
            return
        async with get_db() as db:
            row = await LocationRepository(db).get(campaign_id, location_id)
            if not row:
                return
            state = row.get("state") or {}
            changed = False
            for enc in state.get("encounters", []):
                if enc.get("id") != encounter_id or enc.get("consumed"):
                    continue
                if enc.get("once", True):
                    enc["consumed"] = True
                    changed = True
                break
            if changed:
                await db.execute(
                    "UPDATE locations SET state = ? WHERE campaign_id = ? AND location_id = ?",
                    (json.dumps(state), campaign_id, location_id),
                )
                await db.commit()

    async def reopen_encounter_after_loss(
        self, campaign_id: int, location_id: str, encounter_id: str | None
    ) -> None:
        """Un-consume a mandatory on_enter encounter the player just LOST
        (respawned, never won or succeeded at its alt_approach), so a
        future visit to the same location offers it again instead of
        leaving the player permanently unable to ever face it -- and by
        extension, permanently unable to ever complete the quest stage
        gated on its `resolved` flag.

        Confirmed real via a live report: a level-11 protagonist lost a
        mandatory wraith fight, respawned at the campaign's starting
        location (app/combat/manager.py's _respawn_defeated_players,
        which heals and relocates the player but never touches the
        encounter itself), and the location's own on_enter selection loop
        (process_location_entry) skips anything already `consumed`
        regardless of whether it was ever `resolved` -- so returning to
        the same hall never re-offered the fight, and the ENTIRE rest of
        the quest chain gated behind it became permanently unreachable.
        The encounter's own authored `outcomes.loss_or_flight` text (where
        present) already narrates this as "must find a way to circumvent
        ... facing a more difficult challenge", not a hard dead end --
        this makes that narrative promise mechanically true.

        A no-op if the encounter is already resolved (a genuine win must
        never be silently undone) or can't be found.
        """
        if not encounter_id:
            return
        async with get_db() as db:
            row = await LocationRepository(db).get(campaign_id, location_id)
            if not row:
                return
            state = row.get("state") or {}
            changed = False
            for enc in state.get("encounters", []):
                if enc.get("id") != encounter_id or enc.get("resolved"):
                    continue
                if enc.get("consumed"):
                    enc["consumed"] = False
                    changed = True
                break
            if changed:
                await db.execute(
                    "UPDATE locations SET state = ? WHERE campaign_id = ? AND location_id = ?",
                    (json.dumps(state), campaign_id, location_id),
                )
                await db.commit()

    async def mark_encounter_resolved(
        self, campaign_id: int, location_id: str, encounter_id: str | None
    ) -> None:
        """Mark one location's on-enter encounter as actually RESOLVED --
        the player won the fight or succeeded at its alt_approach --
        distinct from mark_encounter_consumed above, which fires the
        instant the encounter is NARRATED, well before it's dealt with.

        app/world/story_progress.py's advance_story relies on THIS flag
        (not `consumed`) to gate a quest stage's `location` trigger.
        Confirmed real via a live report: "The King's Proclamation"'s
        first stage ("Defend yourself against the sudden assault in the
        tavern") showed complete the moment the narrator described the
        pockmarked man starting the brawl, with the fight itself never
        begun -- `consumed` was already true by then (it's set at
        narration time), so the stage-gating check that was supposed to
        require the encounter be dealt with had nothing left to gate on.

        Called only for a "players" combat victory (app/api/combat.py's
        combat_action) or a successful alt_approach (attempt_alt_approach)
        -- never for a loss or a flee, both of which leave the encounter
        genuinely unresolved. A no-op if the encounter can't be found
        (fail quiet, same as mark_encounter_consumed) or encounter_id is
        falsy.
        """
        if not encounter_id:
            return
        async with get_db() as db:
            row = await LocationRepository(db).get(campaign_id, location_id)
            if not row:
                return
            state = row.get("state") or {}
            changed = False
            for enc in state.get("encounters", []):
                if enc.get("id") != encounter_id or enc.get("resolved"):
                    continue
                enc["resolved"] = True
                changed = True
                break
            if changed:
                await db.execute(
                    "UPDATE locations SET state = ? WHERE campaign_id = ? AND location_id = ?",
                    (json.dumps(state), campaign_id, location_id),
                )
                await db.commit()

        await self._release_other_characters_from_resolved_encounter(campaign_id, encounter_id)

    async def _release_other_characters_from_resolved_encounter(
        self, campaign_id: int, encounter_id: str
    ) -> None:
        """Party-mode gap, confirmed real: one character resolving a shared
        on-enter encounter (combat win or a successful alt_approach) only
        ever cleared THAT character's own owed_encounter_/last_encounter_
        keys. Any other party member who had already been independently
        flagged for the SAME encounter (e.g. arrived at the location
        earlier, before it was resolved) stayed permanently stuck --
        app/api/world.py's _pending_mandatory_encounter only ever checks
        the acting character's own per-character keys, with no way to
        learn the encounter it's holding them for was since resolved by
        someone else. Scans every last_encounter_<character_id> key in
        this campaign (not just the resolving character's) for the same
        encounter id, and releases the movement lock for each match.
        """
        try:
            rows = await self.list_state(campaign_id)
        except Exception as exc:
            logger.warning("Party-wide encounter-release scan error: %s", exc)
            return
        for row in rows:
            key = row.get("key") or ""
            if not key.startswith("last_encounter_"):
                continue
            try:
                enc = json.loads(row.get("value") or "null")
            except (TypeError, ValueError):
                continue
            if not isinstance(enc, dict) or enc.get("id") != encounter_id:
                continue
            char_suffix = key[len("last_encounter_"):]
            for prefix in ("last_encounter_", "owed_encounter_", "pending_entry_"):
                try:
                    await self.set_state(campaign_id, f"{prefix}{char_suffix}", "")
                except Exception as exc:
                    logger.warning(
                        "Party-wide encounter-release clear error for %s%s: %s",
                        prefix, char_suffix, exc,
                    )

    # ------------------------------------------------------------------
    # World state
    # ------------------------------------------------------------------

    async def get_state(self, campaign_id: int, key: str) -> str | None:
        async with get_db() as db:
            return await WorldStateRepository(db).get(campaign_id, key)

    async def set_state(self, campaign_id: int, key: str, value: str) -> None:
        async with get_db() as db:
            await WorldStateRepository(db).set(campaign_id, key, value)

    async def list_state(self, campaign_id: int) -> list[dict[str, Any]]:
        async with get_db() as db:
            return await WorldStateRepository(db).list_for_campaign(campaign_id)

    # ------------------------------------------------------------------
    # Quest stage progression
    # ------------------------------------------------------------------

    async def advance_quest_stage(self, quest_id: int, stage_index: int) -> dict[str, Any]:
        """Mark a quest stage as completed. Returns updated quest."""
        async with get_db() as db:
            async with db.execute(
                "SELECT stages, current_stage, campaign_id, name FROM quests WHERE id = ?",
                (quest_id,),
            ) as cur:
                row = await cur.fetchone()
            if not row:
                raise ValueError(f"Quest {quest_id} not found")

            stages = json.loads(row["stages"])
            if stage_index < 0 or stage_index >= len(stages):
                raise ValueError(f"Stage index {stage_index} out of range")

            stages[stage_index]["completed"] = True
            # Advance current_stage to the next incomplete stage
            next_stage = row["current_stage"]
            for i, s in enumerate(stages):
                if not s["completed"]:
                    next_stage = i
                    break
            else:
                next_stage = len(stages)  # all done

            all_complete = all(s["completed"] for s in stages)

            await db.execute(
                """UPDATE quests SET stages = ?, current_stage = ?
                   WHERE id = ?""",
                (json.dumps(stages), next_stage, quest_id),
            )
            if all_complete:
                await db.execute(
                    "UPDATE quests SET status = 'completed', completed_at = datetime('now') WHERE id = ?",
                    (quest_id,),
                )
            await db.commit()

        # Fire quest_complete reactions (world consequences of finishing it)
        if all_complete:
            try:
                from app.world.reactions import ReactionEngine, make_trigger
                await ReactionEngine().fire(
                    row["campaign_id"], make_trigger("quest_complete", row["name"])
                )
            except Exception as exc:
                logger.warning("quest_complete reaction error: %s", exc)

        return {"quest_id": quest_id, "stages": stages, "all_complete": all_complete}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _resolve_destination(
    direction_or_id: str, connections: dict[str, str]
) -> str | None:
    """Resolve a direction or location_id to a valid destination id."""
    key = direction_or_id.lower().strip()
    # Try as canonical direction
    if key in connections:
        return connections[key]
    # Descriptive exit names keep their capitals ("down the ramp to Vento Bay Station")
    for name, dest in connections.items():
        if name.lower().strip() == key:
            return dest
    # Try alias → canonical → connections
    canonical = _ALIAS_TO_DIR.get(key)
    if canonical and canonical in connections:
        return connections[canonical]
    # Try as a direct location_id (in case the caller passes one)
    if direction_or_id in connections.values():
        return direction_or_id
    return None


def shortest_location_path(
    all_locations: list[dict[str, Any]], start_id: str, goal_id: str
) -> list[str] | None:
    """BFS over the real `connections` graph -- deterministic, no LLM
    involvement, so a multi-hop direction answer can be grounded in fact
    instead of improvised. Returns the location_id path start→goal
    (inclusive of both ends), or None if unreachable. Treats connections
    as directed (only follows a location's own listed exits), matching
    what a player can actually click through -- not necessarily symmetric
    even when validate_and_fix has added reciprocal edges where possible.

    Shared by app/agents/narrator.py (answering "which way to X" when the
    player names a location several hops away) and
    app/world/story_progress.py (enriching a story-mode hint's "Go to X"
    line the same way -- a hint naming a location that isn't an immediate
    exit was otherwise indistinguishable from a broken/missing one)."""
    if start_id == goal_id:
        return [start_id]
    graph = {loc["location_id"]: list((loc.get("connections") or {}).values()) for loc in all_locations}
    from collections import deque
    frontier = deque([start_id])
    came_from: dict[str, str] = {}
    visited = {start_id}
    while frontier:
        current = frontier.popleft()
        for neighbor in graph.get(current, []):
            if neighbor in visited:
                continue
            visited.add(neighbor)
            came_from[neighbor] = current
            if neighbor == goal_id:
                path = [goal_id]
                while path[-1] != start_id:
                    path.append(came_from[path[-1]])
                return list(reversed(path))
            frontier.append(neighbor)
    return None
