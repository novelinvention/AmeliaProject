"""Per-genre character race/class catalogs -- the character-creation-time
counterpart to app/core/loot.py's LOOT_TEMPLATES_BY_GENRE and
app/campaign_loader/loader.py's _TRADING_POST_FLAVOR. Exists to keep
magic/spellcasting a fantasy-only feature end to end: a non-fantasy
campaign should never even OFFER a caster class, not just fail silently
if one is somehow picked.

Every non-fantasy class name below is deliberately NOT one of
app/core/spells.py's FULL_CASTERS/HALF_CASTERS/WARLOCK_CASTERS, so
is_caster() already returns False for it with zero changes to spells.py
itself -- any class name it doesn't recognize as a caster defaults to
non-caster. Each is a reskin of one of spells.py's existing NON_CASTERS
archetypes (Fighter/Rogue/Barbarian/Monk/Artificer), matched for hit-die
purposes too (see app/core/rules.py's HIT_DICE, extended alongside this
file) -- narrative flavor over the same mechanics, not a second parallel
class-mechanics system.

Race carries no mechanical weight anywhere in this engine (nothing
branches on character_class... on `race` specifically) -- these lists are
a character-creation UI concern only, not enforced server-side the way
class is (see app/api/characters.py's create_character).

"fantasy" reproduces the original hardcoded creation-form lists exactly,
so no existing campaign's options change.
"""
from __future__ import annotations

FANTASY_RACES: tuple[str, ...] = (
    "Human", "Elf", "Dwarf", "Halfling", "Half-Elf", "Half-Orc", "Gnome",
    "Tiefling", "Dragonborn", "Aasimar", "Genasi", "Tabaxi", "Kenku",
    "Firbolg", "Goliath",
)
FANTASY_CLASSES: tuple[str, ...] = (
    "Fighter", "Rogue", "Wizard", "Cleric", "Ranger", "Barbarian", "Bard",
    "Druid", "Monk", "Paladin", "Sorcerer", "Warlock", "Artificer",
)

# Fighter-equivalent (d10) / Rogue-equivalent (d8) / Barbarian-equivalent
# (d12) / Monk-equivalent (d8) / Artificer-equivalent (d8) -- same order
# in every genre below, so the mechanical mapping stays easy to audit.
SCI_FI_RACES: tuple[str, ...] = ("Human", "Cyborg", "Android", "Uplifted", "Void-born")
SCI_FI_CLASSES: tuple[str, ...] = ("Trooper", "Infiltrator", "Berserker", "Adept", "Engineer")

HORROR_RACES: tuple[str, ...] = ("Human",)
HORROR_CLASSES: tuple[str, ...] = ("Survivor", "Investigator", "Brawler", "Ascetic", "Tinkerer")

MODERN_RACES: tuple[str, ...] = ("Human",)
MODERN_CLASSES: tuple[str, ...] = ("Operative", "Saboteur", "Enforcer", "Specialist", "Tech Expert")

# A real-world past (pirates, knights, frontier): no magic, but the old-world class names and money. The class names
# that would cast in a fantasy story stay as roles (a ship's surgeon, a fiddler); casting is off for the whole genre.
HISTORICAL_RACES: tuple[str, ...] = ("Human",)
HISTORICAL_CLASSES: tuple[str, ...] = ("Fighter", "Rogue", "Ranger", "Bard", "Cleric", "Barbarian", "Monk", "Artificer")

# A children's book: no magic for the player either, and gentle gear (app/core/loot.py).
CHILDRENS_RACES: tuple[str, ...] = ("Human",)
CHILDRENS_CLASSES: tuple[str, ...] = HISTORICAL_CLASSES

#: How a genre is named in a sentence, where the key is not already English.
GENRE_LABELS: dict[str, str] = {"historical": "historical adventure", "childrens": "children's book"}
#: Genres that say outright that the player has no magic.
NO_MAGIC_GENRES: tuple[str, ...] = ("historical", "childrens")

RACES_BY_GENRE: dict[str, tuple[str, ...]] = {
    "childrens": CHILDRENS_RACES,
    "fantasy": FANTASY_RACES,
    "historical": HISTORICAL_RACES,
    "sci-fi": SCI_FI_RACES,
    "horror": HORROR_RACES,
    "modern": MODERN_RACES,
}
CLASSES_BY_GENRE: dict[str, tuple[str, ...]] = {
    "childrens": CHILDRENS_CLASSES,
    "fantasy": FANTASY_CLASSES,
    "historical": HISTORICAL_CLASSES,
    "sci-fi": SCI_FI_CLASSES,
    "horror": HORROR_CLASSES,
    "modern": MODERN_CLASSES,
}


def races_for_genre(genre: str) -> tuple[str, ...]:
    """Falls back to the fantasy list for an unrecognised genre string --
    same fail-safe default app/core/loot.py's LOOT_TEMPLATES_BY_GENRE.get
    calls already use."""
    return RACES_BY_GENRE.get(genre, FANTASY_RACES)


def classes_for_genre(genre: str) -> tuple[str, ...]:
    return CLASSES_BY_GENRE.get(genre, FANTASY_CLASSES)
