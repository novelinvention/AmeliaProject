"""Rules Agent — interprets the mechanical requirements of a player's action.

Uses the LLM only to classify the action (which check/save/attack is needed).
All actual dice math happens in core/rules.py deterministically.
"""

from __future__ import annotations
import json
import logging
import re
from typing import Any

from app.llm.client import OllamaClient
from app.llm.prompts import RULES_SYSTEM

logger = logging.getLogger(__name__)

# Simple keyword heuristics to avoid an LLM call for obvious non-mechanical actions
_NO_ROLL_KEYWORDS = re.compile(
    r"\b(look|examine|describe|tell me|what|where|who|history|lore|ask|say|speak|talk|wait|rest|camp|sit|stand)\b",
    re.IGNORECASE,
)
_ATTACK_KEYWORDS = re.compile(
    r"\b(attack|strike|hit|stab|shoot|cast|fire|throw|punch|kick|slash|swing)\b",
    re.IGNORECASE,
)
_SKILL_KEYWORDS = re.compile(
    r"\b(sneak|hide|climb|jump|swim|persuade|deceive|intimidate|insight|perception|investigate|"
    r"stealth|athletics|acrobatics|arcana|history|nature|religion|medicine|survival|performance)\b",
    re.IGNORECASE,
)

# Verbs after which a roll might be called for. An action with none of these, and none of the attack/skill words
# above, is talk or story ("hello everyone", "what's the sitrep", "read the readout"): no roll, and no slow AI call
# to find that out (it took 5-9 s before the narration could even start).
_MECHANICAL_VERBS = re.compile(
    r"\b(open|force|pry|break|smash|bash|kick|push|pull|lift|drag|haul|unlock|pick|disarm|defuse|hack|steal|grab|snatch|"
    r"run|flee|chase|tackle|grapple|wrestle|tie|bind|repair|fix|build|craft|drive|pilot|fly|dodge|leap|vault|dive|wade|"
    r"balance|squeeze|crawl|escape|resist|endure|forge|lie|bluff|convince|plead|beg|bargain|haggle|taunt|threaten|"
    r"seduce|charm|sing|dance|play|cook|brew|treat|heal|bandage|track|trail|spy|eavesdrop|pickpocket|lockpick|"
    r"tamper|sabotage|override|bypass|disable|rig|trap|ambush|duel|fight|shove|throw|toss|catch|block|parry|"
    r"jam|wedge|chop|cut|saw|dig|tunnel|scale|rappel|descend|ascend|ride|tame|calm|train|command|order)\b",
    re.IGNORECASE,
)


# "fire" is in _ATTACK_KEYWORDS as the verb ("fire the crossbow"), but it is
# far more often a noun in this game ("the fire on the rock", "signs of a
# fire"). Confirmed live: "I ask Jack if he saw Pip near the fire" matched
# _ATTACK_KEYWORDS, which defeated the no-roll fast path below and sent an
# ordinary question to the LLM for classification. Same for "cast" as a noun
# is not a risk, but "strike" and "hit" have the same shape as "fire" and are
# covered by the article test too.
_NOUNY_ATTACK_WORD_RE = re.compile(
    r"\b(?:the|a|an|his|her|its|their|our|my|that|this|some|any|no)\s+"
    r"(fire|strike|hit|swing|shot)\b",
    re.IGNORECASE,
)


def _looks_like_attack(action: str) -> bool:
    """True if the action really reads as an attack, not merely as text
    containing a word that doubles as a weapon verb."""
    if not _ATTACK_KEYWORDS.search(action):
        return False
    # Strip article+noun uses of the ambiguous words, then re-test: if
    # nothing attack-shaped survives, it was a false positive.
    stripped = _NOUNY_ATTACK_WORD_RE.sub(" ", action)
    return bool(_ATTACK_KEYWORDS.search(stripped))


# Deterministic classification for the verbs that dominate real play.
#
# Measured over one 90-turn session: RulesAgent spent 18 LLM calls at ~11s
# each -- 31% of ALL LLM time that session -- and 13 of those 18 (72%)
# returned "Perception". Worse than the cost, the DC varied between 10, 12,
# 13 and null for near-identical phrasing ("search the ground", "inspect the
# pool", "peek inside the bush"), which is a fairness problem, not just a
# slow one: the same action was harder or easier depending on nothing.
#
# The DCs below are the MODE of what the model itself chose for each class,
# so game feel is preserved while the inconsistency goes away. Anything not
# matched here still falls through to the LLM, so genuinely novel or
# ambiguous actions keep their judgement call.
_PERCEPTION_VERBS = re.compile(
    r"\b(search|searching|inspect|inspecting|peek|peeking|scan|scanning|"
    r"survey|surveying|check|checking|study|studying|observe|observing|"
    r"scour|scouring|comb|rummage|rummaging)\b",
    re.IGNORECASE,
)
_PERSUASION_VERBS = re.compile(
    r"\b(question|questioning|interrogate|interrogating|convince|convincing|"
    r"persuade|persuading|plead|pleading|bargain|bargaining|negotiate|negotiating)\b",
    re.IGNORECASE,
)
# "question" is a verb in _PERSUASION_VERBS ("I question the guard"), but in
# this game it is at least as often the NOUN -- "do you have a moment for a
# question?", "a quick question", "any questions?". Confirmed live: the
# polite opener `I say, "...do you have a moment for a question?"` drew a
# CHA Persuasion check the low-CHA character failed, and the
# dice-contradiction guard then replaced the whole friendly reply with a
# blunt failure line. Strip the noun uses before testing for the verb.
_NOUNY_QUESTION_RE = re.compile(
    r"\b(?:a|an|the|another|one|any|some|no|each|this|that|these|those|my|your|"
    r"his|her|its|their|our|few|couple|more|quick|simple|small|brief|little)\s+"
    r"(?:\w+(?:'s|’s)?\s+){0,2}?questions?\b"
    r"|\b\w+(?:'s|’s)\s+questions?\b"
    r"|\bquestions?\s*[?\"'”’)\].!,;:]"
    r"|\b(?:have|had|got|ask(?:ed|ing)?|answer(?:ed|ing)?|for)\s+(?:a\s+|an\s+|"
    r"some\s+|any\s+)?questions?\b",
    re.IGNORECASE,
)

_DETERMINISTIC_CLASSES = (
    # (pattern, roll_type, ability, skill, dc)
    (_PERCEPTION_VERBS, "ability_check", "WIS", "Perception", 12),
    (_PERSUASION_VERBS, "ability_check", "CHA", "Persuasion", 13),
)


def deterministic_roll_decision(action: str) -> dict[str, Any] | None:
    """A roll decision for the common verb classes, or None to defer to the
    LLM. Attack-shaped actions always defer -- weapon/damage selection
    genuinely needs the character's kit, which this can't see."""
    if _looks_like_attack(action):
        return None
    persuasion_probe = _NOUNY_QUESTION_RE.sub(" ", action)
    for pattern, roll_type, ability, skill, dc in _DETERMINISTIC_CLASSES:
        target = persuasion_probe if pattern is _PERSUASION_VERBS else action
        if pattern.search(target):
            return {
                "requires_roll": True,
                "roll_type": roll_type,
                "ability": ability,
                "skill": skill,
                "dc": dc,
                "attack_mod_source": None,
                "damage_dice": None,
                "reasoning": f"Deterministic: {skill.lower()} verb",
            }
    return None


class RulesAgent:
    def __init__(self, llm: OllamaClient) -> None:
        self.llm = llm

    async def analyse_action(self, action: str, character: Any) -> dict[str, Any]:
        """Return a dict describing what mechanical roll (if any) the action requires."""

        # Fast-path 1: a verb class we can decide consistently ourselves.
        # Checked BEFORE the no-roll path because several of these verbs
        # ("check", "study", "observe") read as narrative but genuinely do
        # warrant a Perception check -- and because this is what removes
        # the bulk of the LLM calls this agent used to make.
        decided = deterministic_roll_decision(action)
        if decided is not None:
            return decided

        # Fast-path 2: obviously narrative actions need no roll.
        if _NO_ROLL_KEYWORDS.search(action) and not _looks_like_attack(action):
            return {"requires_roll": False, "roll_type": "none", "reasoning": "Narrative action"}

        # Fast-path 3: nothing in the action reads as an attack, a skill or a physical/risky verb.
        if not _looks_like_attack(action) and not _SKILL_KEYWORDS.search(action) and not _MECHANICAL_VERBS.search(action):
            return {"requires_roll": False, "roll_type": "none", "reasoning": "No mechanical verb"}

        # Use the LLM to classify (with a small, fast JSON response)
        messages = [
            {"role": "system", "content": RULES_SYSTEM},
            {
                "role": "user",
                "content": (
                    f"Character: {character.name} ({character.character_class} Lv{character.level})\n"
                    f"Action: {action}"
                ),
            },
        ]

        try:
            raw = await self.llm.chat(messages, temperature=0.0)
            return self._parse_response(raw)
        except Exception as exc:
            logger.warning("Rules LLM call failed (%s), falling back to heuristics", exc)
            return self._heuristic_fallback(action)

    # ------------------------------------------------------------------
    # Parsing helpers
    # ------------------------------------------------------------------
    def _parse_response(self, raw: str) -> dict[str, Any]:
        json_match = re.search(r"\{.*\}", raw, re.DOTALL)
        if not json_match:
            return {"requires_roll": False, "roll_type": "none", "reasoning": "No JSON in response"}
        try:
            data = json.loads(json_match.group())
            return data
        except json.JSONDecodeError:
            return {"requires_roll": False, "roll_type": "none", "reasoning": "JSON parse error"}

    def _heuristic_fallback(self, action: str) -> dict[str, Any]:
        if _ATTACK_KEYWORDS.search(action):
            return {
                "requires_roll": True,
                "roll_type": "attack",
                "ability": "STR",
                "attack_mod_source": "STR",
                "damage_dice": "1d6",
                "dc": None,
                "skill": None,
                "reasoning": "Heuristic: attack keyword detected",
            }
        if _SKILL_KEYWORDS.search(action):
            return {
                "requires_roll": True,
                "roll_type": "ability_check",
                "ability": "DEX",
                "skill": None,
                "dc": 12,
                "attack_mod_source": None,
                "damage_dice": None,
                "reasoning": "Heuristic: skill keyword detected",
            }
        return {"requires_roll": False, "roll_type": "none", "reasoning": "No mechanical need detected"}
