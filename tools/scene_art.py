"""Scene Art -- generates the location background and NPC portrait images
consumed by the engine's optional visual-novel-style art panel (see
SCENE_ART.md).

Why this exists
----------------
The overall idea: render every location as an EMPTY room (no people), and
every NPC as a standalone cutout portrait, then let the engine composite
whichever NPCs are physically present on top of the room's background at
runtime. Nothing here ever generates a combined "room + people" image --
that would have to be regenerated every time who's present changes, which
defeats the whole point of pre-baking art at import time.

This module owns the DETERMINISTIC half: which assets are needed, what
prompt each one gets (reusing the hard-won prompt-engineering rules a
standalone proof-of-concept at ~/source/location_art_poc already validated
by hand -- CLIP's ~77-token attention window, negation being weak in
diffusion text encoders so a "no tactical gear" instruction has to live in
negative_prompt not the positive prompt, a style word conflicting with an
attire word silently winning every time), a manifest the engine reads at
runtime, and a report. It has NO dependency on torch/diffusers/rembg --
those are ~7GB+ of ML dependencies this project's own venv deliberately
does not carry, since only this one optional stage needs them. The actual
model call is injected (`RenderFn`), exactly like tools/cast_guide.py
injects its LLM transport, so this whole module is unit-testable with a
fake renderer and only a real CLI run needs the heavy deps.

Design
------
1. Deterministic prompt building for every location (background, no
   people, from `description`/`dm_notes`) and every NPC (portrait, from
   Cast Guide's `physical_description`/`attire_by_context` if present --
   see `tools/cast_guide.py` -- else a generic role/genre-driven fallback,
   clearly flagged in the manifest/report as unverified so a human knows
   to check it, never silently passed off as book-grounded).
2. One render call per asset via an injected `RenderFn` -- the CLI
   supplies a real diffusers pipeline wrapper (`DiffusersRenderer`,
   bottom of this file, imports torch/diffusers/rembg lazily); tests
   supply a fake. Checkpointed: an asset whose output file already
   exists is skipped, so a killed run resumes for free; `force=True`
   regenerates.
3. A manifest (`art/manifest.json`) the engine reads at runtime --
   location id -> background path, NPC name -> portrait path(s). Never
   required: a campaign with no `art/` or an incomplete manifest just
   shows no panel for that turn (see SCENE_ART.md's fail-open rule).
4. A report (`art/scene_art_report.md`), same shape as Cast Guide's.

Usage (real generation -- needs the art POC's venv, torch/diffusers/rembg
installed there already):

    <art venv>/bin/python tools/scene_art.py \
        campaigns/example_campaign/campaign.yaml --model sdxl
"""
from __future__ import annotations

import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol

HERE = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# Style presets and negative prompts -- ported verbatim from the validated
# proof-of-concept (~/source/location_art_poc/generate.py and
# generate_npc.py). Every comment on these is a real, confirmed-live
# finding from that POC, not a guess.
# ---------------------------------------------------------------------------

_STYLE_BY_GENRE = {
    # "present-day, contemporary 21st-century clothing" added after a real
    # confirmed bug: without an explicit era anchor, SDXL drifted several
    # "modern" NPCs toward Victorian/WWII-era or medieval-fantasy dress
    # (long period overcoats, epaulettes, a held dagger) -- genre alone
    # ("photorealistic, cinematic thriller") wasn't a strong enough signal.
    "modern": "photorealistic, cinematic thriller still, present-day, contemporary "
              "21st-century clothing, desaturated color grading, dramatic lighting, "
              "35mm film look, no text, no watermark",
    # "naturalistic, lived-in, industrial" added at the user's request to
    # evoke the grounded "hard sci-fi" production-design language of
    # modern prestige space-opera TV (worn metal, practical lighting, no
    # chrome/utopian gloss) -- a text-only style descriptor, never an
    # actual reference image/screenshot (that would risk reproducing
    # copyrighted production design and real actors' likenesses).
    #
    # Confirmed live: "concept art" + "detailed illustration" together
    # pulled results toward a painted/comic line-art look (flat ink
    # outlines, cel-shaded color) that fought the "naturalistic" wording
    # rather than reinforcing it -- swapped for "photorealistic, cinematic
    # sci-fi film still", matching how the "modern" preset above already
    # gets a consistent photoreal look. "detailed illustration" dropped
    # entirely.
    # "brushed metal and composite paneling, avionics displays" added
    # after a confirmed bad render: "no chrome, no utopian gloss" alone
    # over-corrected a ship cockpit toward a wood-paneled boat-cabin look
    # -- the negative avoided gloss but left nothing telling the model
    # WHAT material to use instead. Stated positively now, plus an
    # explicit wood negative below.
    "sci-fi": "photorealistic, cinematic sci-fi film still, naturalistic lived-in "
              "industrial design, worn practical spacecraft interiors, brushed metal "
              "and composite paneling, backlit control panels and avionics displays, "
              "no chrome, no utopian gloss, cool color grading, dramatic lighting, "
              "no text, no watermark",
}
_STYLE_BY_TONE = {
    "gritty": "moody digital painting, muted desaturated palette, dramatic side lighting, "
              "painterly fantasy illustration, no text, no watermark",
    "serious": "cinematic sci-fi concept art, cool color grading, dramatic lighting, "
               "detailed illustration, no text, no watermark",
}
_DEFAULT_STYLE = "detailed fantasy concept art, dramatic lighting, no text, no watermark"


def _style_for(campaign: dict) -> str:
    # A campaign whose look the genre presets can't express (the sci-fi
    # preset is tuned for spacecraft interiors) can state its own, with an
    # optional `art_negative` to go with it; see _uses_art_style_override.
    override = (campaign.get("art_style") or "").strip()
    if override:
        return override
    genre = (campaign.get("genre") or "").strip().lower()
    tone = (campaign.get("tone") or "").strip().lower()
    return _STYLE_BY_GENRE.get(genre) or _STYLE_BY_TONE.get(tone) or _DEFAULT_STYLE


def _portrait_style_for(campaign: dict) -> str:
    """Style phrase for NPC/monster portraits. A campaign may give portraits
    their own `art_portrait_style`: a location-oriented `art_style` (golden
    light, motifs, atmosphere) pushes portraits toward halos, busts and
    multi-view sheets, so portraits want plainer, framing-neutral wording."""
    return (campaign.get("art_portrait_style") or "").strip() or _style_for(campaign)


def _uses_art_style_override(campaign: dict) -> bool:
    return bool((campaign.get("art_style") or "").strip())


def _scifi_negative_for(campaign: dict) -> str:
    """The sci-fi genre's own negative prompt, or -- for a campaign with its
    own `art_style` -- just that campaign's `art_negative` (the genre one
    bans neon and wood, both of which a cyberpunk setting needs)."""
    if _uses_art_style_override(campaign):
        return (campaign.get("art_negative") or "").strip()
    return _SCIFI_NEGATIVE_PROMPT


_PEOPLE_NEGATIVE_PROMPT = (
    "person, people, man, men, woman, women, human, figure, silhouette, crowd, "
    "face, portrait, character, body, hands, standing, sitting, worker, staff, "
    "soldier, guard, passenger, "
    # Confirmed live: a LOCATION render (linden_barn) came back as a
    # two-panel split-screen montage -- the same SDXL multi-view/panel
    # failure mode already guarded against for NPC portraits
    # (_PORTRAIT_NEGATIVE_PROMPT), but that guard was never applied to
    # locations.
    "split screen, multiple panels, montage, collage, diptych, before and after"
)

_PORTRAIT_NEGATIVE_PROMPT = (
    "multiple people, crowd, second person, group, text, watermark, "
    "signature, logo, busy background, cluttered background, blurry, "
    "cropped, extra limbs, deformed hands, nudity, nude, naked, nsfw, "
    "exposed breasts, sexualized, explicit, "
    # Confirmed live, twice, including a THREE-way split after the first
    # round of fixes below -- SDXL keeps reaching for a character-
    # turnaround/reference-sheet composition on some prompts. Widened
    # after that second miss: explicit view-count words ("three views")
    # plus "sequence/montage/collage/panels" (the shape a triple-split
    # actually takes) alongside the original single-figure guard.
    "halo, golden disc behind head, mandala, bust, close-up, head and shoulders only, "
    "turnaround, character turnaround, multiple views, two views, three views, "
    "split screen, reference sheet, character sheet, model sheet, sequence, "
    "montage, collage, multiple panels, side by side, "
    # Confirmed live: a stray floating stone pedestal appeared beside an
    # otherwise-correct portrait.
    "furniture, pedestal, floating object, stray object, props, "
    # Confirmed live: a stray cable/tether appeared linking an NPC's two
    # wrists together, reading like handcuffs, on a portrait whose prompt
    # never asked for anything of the kind.
    "handcuffs, restraints, chains, tether, rope binding hands"
)

# Confirmed live (location_art_poc): telling the model "no tactical gear,
# no uniform" in the POSITIVE prompt did nothing -- negation is weak in
# diffusion text encoders, which respond to the noun regardless of "no"
# in front of it. The real fix is the negative_prompt, appended whenever
# attire text argues for a non-tactical/civilian look.
_CIVILIAN_NEGATIVE_PROMPT = (
    "tactical gear, tactical vest, military uniform, combat uniform, "
    "holster, gun belt, ammo belt, harness, webbing, tactical gloves, "
    "body armor, camouflage, ghillie suit, weapon, rifle, sidearm, "
    "sword, blade, dagger, scythe, sickle, holding a weapon, weapon in hand"
)

# Applied only for genre == "modern", alongside the era anchor in
# _STYLE_BY_GENRE above -- confirmed live: several NPCs still drifted into
# medieval-fantasy or WWII/Victorian period dress (a held dagger, an
# ornate royal cape, riding boots and epaulettes) even with the style
# string's genre words present. This is the negative-prompt half of that
# same fix.
_MODERN_ERA_NEGATIVE_PROMPT = (
    "medieval clothing, fantasy armor, cape, cloak, royal robe, embroidered robe, "
    "Victorian clothing, 19th century clothing, WWII uniform, military epaulettes, "
    "riding boots, pocket watch, waistcoat chain, sword, dagger, scabbard, "
    "historical costume, period costume, powdered wig, corset, tabard"
)

# Grounding check for LOCATION prompts (genre == "modern" only, see
# build_location_prompt): a location whose own description already says
# it's gutted/burned/ruined should still render that way -- this only
# guards the unintended default for everything else.
_RUIN_MENTION_RE = re.compile(
    r"\b(?:ruin|ruins|ruined|abandoned|gutted|burned|burnt|wreckage|destroyed|"
    r"collapsed|crumbling|rubble|charred|derelict|decayed|decrepit|bombed|"
    r"blown[- ]?up|razed|breached|holed|punctured|vented|depressurized)\b",
    re.IGNORECASE,
)

# Confirmed live, real false positive: "An undamaged barn beside the
# brick-and-charred RUIN of a house" -- the ruin-mention regex above fired
# on "ruin", but that word describes a DIFFERENT, adjacent structure, not
# this location itself, which its own description explicitly calls
# undamaged. An "undamaged"/"intact" qualifier appearing BEFORE the first
# ruin-word in the text is treated as applying to this location and wins.
_INTACT_OVERRIDE_RE = re.compile(r"\b(?:undamaged|intact|unscathed)\b", re.IGNORECASE)


def _location_already_damaged(desc: str) -> bool:
    ruin_hit = _RUIN_MENTION_RE.search(desc)
    if not ruin_hit:
        return False
    intact_hit = _INTACT_OVERRIDE_RE.search(desc)
    return not (intact_hit and intact_hit.start() < ruin_hit.start())

# Confirmed live: several ordinary a modern-thriller campaign locations (Reed's own
# kitchen, Elelen's flat, a CIA "war room") rendered as decayed, debris-
# strewn ruins -- cracked/littered floors, peeling ceilings, exposed
# wiring, even rust and overgrowth -- with nothing in the prompt pushing
# back against a "cinematic thriller"-flavored drift toward gritty decay.
_RUIN_NEGATIVE_PROMPT = (
    "ruins, rubble, debris, decayed, decrepit, abandoned, dilapidated, derelict, "
    "post-apocalyptic, crumbling walls, collapsed ceiling, peeling paint, exposed "
    "wiring, broken furniture, overgrown vegetation, plants growing indoors, moss, "
    "rust, wreckage, damaged, destroyed"
)

# Applied only for genre == "sci-fi". Confirmed live: without this, NPCs
# repeatedly came back in full NASA-style astronaut suits (helmet, visor,
# life-support chestpack) with a literal American flag patch on the
# sleeve -- SDXL's real-world astronaut training data bleeding through on
# any "spacesuit"-adjacent sci-fi prompt, wrong for a story with no
# "United States" and no real-world space agency. Also guards against the
# glossy "powered armor with neon accent lighting" look that fights the
# "no chrome, no utopian gloss" style wording, and the comic/cel-shaded
# line-art look the photoreal style swap above targets from the other
# direction.
_SCIFI_NEGATIVE_PROMPT = (
    "NASA, American flag, United States flag, national flag, flag patch, national "
    "insignia, real-world space agency logo, full astronaut suit, EVA suit with helmet, "
    "space helmet, helmet visor, glowing armor, powered armor, energy armor, neon "
    "accent lighting, holographic armor, comic book style, cel shading, illustrated "
    "line art, ink outlines, cartoon, anime, "
    # Confirmed live: a ship cockpit rendered as a wood-paneled boat
    # cabin -- "no chrome" alone wasn't enough to keep it on metal.
    "wood paneling, wood grain, timber, log cabin, rustic wood interior"
)

_BRIGHT_COLOR_WORDS = (
    "bright", "lemon", "colorful", "vivid", "tropical", "neon", "yellow",
    "orange", "hot pink", "turquoise", "flashy",
)

# Generic, genre-flavored fallback used only when Cast Guide left
# physical_description/attire_by_context empty (most NPCs in a short or
# thinly-described book) -- never presented as book-grounded; every job
# built from a fallback is flagged `is_generic=True` so the report can
# tell a human which portraits are invented-from-role rather than
# derived from the text.
_GENERIC_PHYSICAL = "an unremarkable person of average build"
_GENERIC_ATTIRE = "clothing appropriate to their role and this story's setting"


# ---------------------------------------------------------------------------
# Prompt building
# ---------------------------------------------------------------------------

_PERSON_MENTION_RE = re.compile(
    r"\b(?:person|people|man|men|woman|women|passengers?|staff|crowd|guards?|"
    r"soldiers?|workers?|figures?)\b", re.IGNORECASE,
)


def build_location_prompt(campaign: dict, location: dict) -> tuple[str, str]:
    """Always the EMPTY-room variant -- see this module's own docstring for
    why a populated-room render is never generated here. Ported from
    location_art_poc/generate.py's build_prompt(..., empty=True)."""
    genre = (campaign.get("genre") or "").strip()
    name = location.get("name") or location.get("id") or "a location"
    desc = (location.get("description") or "").strip()

    # dm_notes is almost always narrative -- what a CHARACTER does here --
    # exactly the content that biases a model toward drawing a person, so
    # it's dropped entirely. `description` itself often still mentions
    # people somewhere ("...and the men around it") -- find the EARLIEST
    # such mention, cut back to the nearest preceding clause boundary.
    first_hit = _PERSON_MENTION_RE.search(desc)
    body = desc
    if first_hit:
        head = desc[:first_hit.start()]
        boundary = max(head.rfind("."), head.rfind(","))
        body = head[:boundary] if boundary != -1 else head
    body = re.sub(r"\s+", " ", body).strip().rstrip(",")[:230]

    style = _style_for(campaign)
    # "contemporary 21st-century clothing" in the modern style preset
    # exists to anchor NPC-portrait era (see that preset's own comment) --
    # nonsensical noise in an empty-room prompt, and confirmed live to be
    # part of a real bug: several a modern-thriller campaign locations (Reed's kitchen,
    # Elelen's flat, the Hollow war room) rendered as decayed, debris-
    # strewn ruins instead of ordinary lived-in/working spaces. Stripped
    # here; the era anchor still applies to every NPC portrait via
    # build_npc_prompt's own call to _style_for.
    style = style.replace(", present-day, contemporary 21st-century clothing", "")
    # Confirmed live, a modern-thriller campaign: `setting` is a whole-BOOK narrative
    # summary ("Airports, a windowless briefing room, a fake plane crash
    # over the Sierra Nevada, the CIA's seventh floor, a dying motel...")
    # -- truncating it to 120 chars for every single location's prompt
    # meant an ordinary rural bedroom converted into a field ICU rendered
    # with an airplane visible through the window, because the setting's
    # first 120 chars happen to be about an unrelated plane crash scene.
    # Genre alone is enough tonal context; each location's own grounded
    # `description` already carries whatever detail is actually relevant
    # to that specific room.
    context = genre
    # User-requested: "rooms on the same ship should look like they
    # belong on the same ship (same color scheme, similar design)".
    # Every location in this campaign's own data follows a "Vessel, Room"
    # naming convention ("Meridian, Hangar Deck" / "Orbit Station,
    # Docking Port") -- a general, reusable signal for which locations
    # share a vessel, in any campaign that follows the same convention.
    # The actual descriptive phrase per vessel is grounded, campaign-
    # specific content, so it lives in the campaign's own optional
    # `vessel_identities` field (never invented here) -- a location whose
    # name has no comma, or whose vessel has no entry, is unaffected.
    vessel_identities = campaign.get("vessel_identities") or {}
    vessel_key = name.split(",")[0].strip().lower()
    vessel_phrase = ""
    if isinstance(vessel_identities, dict):
        for k, v in vessel_identities.items():
            if str(k).strip().lower() == vessel_key and v:
                vessel_phrase = str(v).strip()
                break
    if vessel_phrase:
        context = f"{context}, {vessel_phrase}" if context else vessel_phrase
    # "establishing shot, wide angle" alone reads as an EXTERIOR cue to
    # SDXL, strongly enough to override a genuinely indoor scene -- caught
    # live: a "dungeon"-type location ("The Old Keep Hall", an interior
    # great hall) rendered as a wide exterior castle shot instead, because
    # nothing in the prompt said "indoors" as forcefully as "palace" +
    # "establishing shot, wide angle" said "outdoors". Location `type`
    # (already on every location -- inn/building/dungeon/etc.) is a cheap,
    # already-available signal for which framing phrase to use; an unknown
    # or unset type keeps the original exterior-safe default, so this only
    # changes behavior for types confirmed interior.
    # A narrow, real-world constrained interior (a plane/train/bus cabin,
    # a ship corridor) needs its own framing -- confirmed real, this
    # session: "wide interior shot" on a narrow cabin produced a warped
    # fisheye render (SDXL reaching for an ultra-wide lens to fit a tight
    # space into a "wide shot"), and a named real vehicle ("A320") alone
    # is a strong enough exterior-product-shot cue that it rendered the
    # whole plane from outside in a hangar instead of its interior. Both
    # need an explicit "interior, not exterior" + "no wide-angle/fisheye"
    # steer that a plain room/building doesn't.
    is_large_bay = _is_large_bay(name)
    is_narrow = _is_narrow_interior_type(location.get("type")) and not is_large_bay
    if is_large_bay:
        framing = "wide interior shot, vast cavernous interior bay, large open interior space"
    elif is_narrow:
        framing = ("eye-level interior shot, narrow cabin interior, natural rectilinear "
                   "perspective, no fisheye distortion")
    elif _is_interior_location(location):
        framing = "wide interior shot, indoor scene"
    else:
        framing = "establishing shot, wide angle"
    # Confirmed live, a modern-thriller campaign (modern genre): several ordinary lived-in
    # or working spaces (Reed's own kitchen, Elelen's flat, a CIA "war
    # room") rendered as decayed, debris-strewn ruins -- cracked floors,
    # peeling ceilings, collapsed drywall -- with nothing in the prompt
    # asking for that one way or the other. Only add the "not decayed"
    # steer when the location's OWN grounded description doesn't already
    # call for damage (a location genuinely described as gutted/burned/
    # ruined should still render that way -- this fixes the unintended
    # default, not the intentional case).
    genre_lower = genre.strip().lower()
    # The sci-fi guards below (shuttle-in-a-hangar, void-out-the-window,
    # no plants, no open air on ships) all assume a spacecraft setting; a
    # campaign with its own art_style opts out of them.
    scifi_guards = genre_lower == "sci-fi" and not _uses_art_style_override(campaign)
    already_damaged = _location_already_damaged(desc)
    order_phrase = ""
    if genre_lower == "modern" and not already_damaged:
        # Confirmed live: "well-maintained, orderly" alone pushed several
        # small/cluttered/lived-in spaces (a cramped survivalist hideout
        # above a gutted storefront) toward upscale architectural-
        # photography imagery -- an open, polished loft instead of a
        # cramped apartment -- even with "cramped" stated plainly in the
        # same prompt. Dropped the positive framing; "not decayed, not
        # abandoned" in the negative-prompt-adjacent phrasing below still
        # blocks the original ruin bug without also implying "spacious
        # and photogenic".
        order_phrase = ", not decayed, not abandoned"
    # User-requested, confirmed real across several an example book
    # locations: a ship's own interior should look tidy/orderly by
    # default too, same "unintended default, not the intentional case"
    # rule as the modern-genre guard above -- a location whose own text
    # already calls for damage (_location_already_damaged, now also
    # catching "breached"/"holed"/"vented"/"depressurized") keeps that.
    loc_type_lower = (location.get("type") or "").strip().lower()
    is_ship = loc_type_lower == "ship"
    if is_ship and not already_damaged:
        order_phrase = ", tidy, orderly interior, no clutter, no debris"
    # Confirmed live: a hangar deck -- explicitly large enough to hold a
    # shuttle -- rendered with a CAR parked in it instead of a spacecraft.
    # "Hangar" alone reads as a car-garage/parking-structure cue strongly
    # enough to override "spacecraft hangar deck" context.
    hangar_phrase = ""
    if is_large_bay and scifi_guards:
        hangar_phrase = (", a sleek spacecraft or shuttle docked in its cradle, not a car, "
                         "not a ground vehicle")
    # Confirmed live: "a window looks out on the dark" (deep space)
    # rendered as a window onto a snowy mountain landscape instead --
    # "the dark" alone lost to SDXL's far more common training
    # association of "window with a view" and an earthly vista.
    space_view = scifi_guards and bool(_SPACE_VIEW_MENTION_RE.search(desc))
    space_phrase = (", looking out into the black void of deep space, distant stars, no "
                    "planet, no landscape, no horizon") if space_view else ""
    # User-requested: "no part of a ship should look out into open air
    # (i.e. an atmosphere)" -- broader than the window-specific fix above,
    # this guards every ship-type location even when no window/view is
    # mentioned at all, so an establishing-style render never drifts into
    # showing open sky/atmosphere bleeding into a vacuum-sealed interior.
    atmosphere_guard = is_ship and scifi_guards
    # User-requested, grounded exception: a location whose own text
    # genuinely describes plant life (Eros's radiation-shelter corridor
    # has "a large planter of ferns and stunted trees") must keep it --
    # this only strips the UNINTENDED default of random vegetation
    # appearing in locations that never asked for any.
    has_grounded_vegetation = bool(_VEGETATION_MENTION_RE.search(desc))
    vegetation_guard = scifi_guards and not has_grounded_vegetation
    # User-requested: "no stray organs... this is not a horror book" --
    # scoped to locations a player would recognize as medical (by name),
    # not a blanket genre-wide gore guard that might wrongly suppress a
    # different campaign's own intentional horror content.
    medical_guard = bool(_MEDICAL_LOCATION_NAME_RE.search(name))
    # Confirmed live (NPC portraits already had this guard; locations
    # never did): a stray floating pedestal/object artifact beside an
    # otherwise-correct render.
    # Optional per-location steer (art-only): put a key feature the model
    # keeps dropping (a raised stage, a gate) first so the scene is built
    # around it.
    loc_extra = (location.get("art_prompt_extra") or "").strip()
    if loc_extra:
        body = f"{loc_extra}. {body}"
    prompt = (f"{name}, empty and unoccupied, no people anywhere: {body} "
              f"({context}). {framing}, {style}{order_phrase}{hangar_phrase}"
              f"{space_phrase}")
    # Optional campaign-level lead-in ("A photograph of") for a look the
    # style string alone can't hold: base SDXL slides into line-art or
    # illustration on plain rooms and corridors. Never shown to players.
    art_prefix = (campaign.get("art_prefix") or "").strip()
    if art_prefix:
        prompt = f"{art_prefix} {prompt}"
    negative = f"{_PEOPLE_NEGATIVE_PROMPT}, {_STRAY_OBJECT_NEGATIVE_EXTRA}"
    if is_narrow:
        negative = f"{negative}, {_NARROW_INTERIOR_NEGATIVE_EXTRA}"
    if genre_lower == "modern" and not already_damaged:
        negative = f"{negative}, {_RUIN_NEGATIVE_PROMPT}"
    # Confirmed live: this guard was originally wired into build_npc_prompt
    # only -- a sci-fi ship-interior location (Wayfarer Cockpit) kept
    # coming back as a stylized comic/line-art illustration even after the
    # style preset itself was swapped to "photorealistic", because nothing
    # in the LOCATION prompt path was pushing back against it.
    if genre_lower == "sci-fi" and _scifi_negative_for(campaign):
        negative = f"{negative}, {_scifi_negative_for(campaign)}"
    if is_ship and not already_damaged:
        negative = f"{negative}, {_RUIN_NEGATIVE_PROMPT}"
    loc_neg = (location.get("art_negative_extra") or "").strip()
    if loc_neg:
        negative = f"{negative}, {loc_neg}"
    if hangar_phrase:
        negative = f"{negative}, car, automobile, sedan, truck, ground vehicle, wheels, tires, asphalt"
    if space_view or atmosphere_guard:
        negative = (f"{negative}, mountain, landscape, terrain, snow, planet surface, "
                    f"horizon, daylight sky, blue sky, clouds, grass, trees, open air, "
                    f"atmosphere, outdoor scene")
    if vegetation_guard:
        negative = f"{negative}, plants, vegetation, foliage, leaves, moss, overgrowth, garden, greenery, vines"
    if medical_guard:
        negative = (f"{negative}, organs, viscera, gore, blood, dismembered body parts, "
                    f"guts, entrails, gruesome, horror")
    return prompt, negative


_INTERIOR_LOCATION_TYPES = frozenset({
    "inn", "tavern", "building", "dungeon", "shop", "house", "temple",
    "tower", "ship", "vehicle", "cave", "cellar", "room", "chamber",
})

_NARROW_INTERIOR_LOCATION_TYPES = frozenset({"ship", "vehicle"})

_NARROW_INTERIOR_NEGATIVE_EXTRA = (
    "fisheye lens, distorted perspective, warped, wide-angle lens, aircraft exterior, "
    "airplane exterior, fuselage exterior, tarmac, hangar, runway"
)


def _is_interior_type(location_type: str | None) -> bool:
    return (location_type or "").strip().lower() in _INTERIOR_LOCATION_TYPES


# The importer types most places "building", and "building" is framed as an indoor scene -- but plenty of them are a
# rooftop, a balcony, a plaza, a walled enclosure in the desert: the book spends its time outdoors. The location's own
# name and description decide: an outdoor word in the NAME, or in the description when the name names a room, makes it
# an exterior shot. A location may also say `art_framing: exterior` / `interior` outright.
_OUTDOOR_WORD_RE = re.compile(
    r"\b(roof|rooftop|balcon\w*|plaza|avenue|street|courtyard|court|garden|plain|outside|exterior|outdoor\w*|sky|valley|"
    r"hills?|desert|moss\w*|canal|landscape|horizon|enclosure|field|farm\w*|gates?|battlefield|camp|"
    r"turnpike|crossing|waterway|sea|fleet|ground)\b", re.IGNORECASE)
_ROOM_WORD_RE = re.compile(
    r"\b(chamber|hall|room|quarters|apartments?|corridors?|dungeons?|cell|throne|antechamber|alcove|recess|"
    r"guardroom|barracks|sleeping|study|inn|tavern|pump)\b", re.IGNORECASE)


def _is_interior_location(location: dict) -> bool:
    """Whether to frame this location as an indoor scene (see the note above)."""
    framing = str(location.get("art_framing") or "").strip().lower()
    if framing in ("interior", "exterior"):
        return framing == "interior"
    if not _is_interior_type(location.get("type")):
        return False
    name = str(location.get("name") or "")
    desc = str(location.get("description") or "")
    if _OUTDOOR_WORD_RE.search(name):
        return False
    if _ROOM_WORD_RE.search(name):
        return True
    return not _OUTDOOR_WORD_RE.search(desc)


def _is_narrow_interior_type(location_type: str | None) -> bool:
    return (location_type or "").strip().lower() in _NARROW_INTERIOR_LOCATION_TYPES


# Confirmed live: "Meridian, Hangar Deck" (type: ship -- explicitly
# large enough to hold a whole shuttle, "the Knight", in its cradle)
# still got the narrow-cabin framing meant for a cockpit or passenger
# aisle, and rendered as a cramped little room with no shuttle in sight.
# `type` alone can't distinguish a ship's tight corridor from its vast
# internal bay -- the location's own NAME usually can.
_LARGE_BAY_WORD_RE = re.compile(r"\b(hangar|cargo bay|cargo hold|hold)\b", re.IGNORECASE)


def _is_large_bay(name: str) -> bool:
    return bool(_LARGE_BAY_WORD_RE.search(name))


# Confirmed live: a sci-fi location whose description mentions a window/
# view onto space ("a window looks out on the dark") rendered as a snowy
# mountain landscape instead of the void of space -- "the dark" alone
# isn't a strong enough signal against SDXL's much more common training
# association of "window + landscape view" with an earthly vista.
_SPACE_VIEW_MENTION_RE = re.compile(
    r"\b(window|porthole|viewport)\b.{0,40}\b(dark|space|stars|void|out)\b|"
    r"\b(looks?|looking) out\b",
    re.IGNORECASE,
)

# User-requested exception: a location whose own text genuinely calls for
# plant life (a planter, a garden, hydroponics) should keep it -- only an
# UNINTENDED default (random vegetation in a location that never asked
# for any) gets stripped.
_VEGETATION_MENTION_RE = re.compile(
    r"\b(plant|plants|planter|fern|ferns|tree|trees|garden|hydroponic|moss|vine|vines|"
    r"foliage|greenery|shrub|bush|flower|flowers)\b",
    re.IGNORECASE,
)

# User-requested: "no stray organs... this is not a horror book" -- matched
# against the location's own NAME (medbay/infirmary/sickbay/etc.), not a
# blanket genre-wide gore guard that might wrongly suppress a different
# campaign's own intentional horror content.
_MEDICAL_LOCATION_NAME_RE = re.compile(
    r"\b(med ?bay|medical|infirmary|sick ?bay|hospital|surgery|surgical|clinic)\b",
    re.IGNORECASE,
)

# Confirmed live (NPC portraits already had an equivalent guard; locations
# never did): a stray floating pedestal/object artifact appeared beside an
# otherwise-correct render.
_STRAY_OBJECT_NEGATIVE_EXTRA = (
    "floating object, disembodied object, stray artifact, visual glitch, "
    "extra unexplained object"
)


def build_npc_prompt(
    campaign: dict, npc: dict, *, attire_entry: dict | None = None,
) -> tuple[str, str, bool]:
    """Returns (prompt, negative_prompt, is_generic). `attire_entry`, when
    given, is one of the NPC's own `attire_by_context` entries (a variant
    portrait for that specific scene) -- omitted, the NPC's default/
    everyday look is used. Ported from location_art_poc/generate_npc.py's
    build_npc_prompt."""
    genre = (campaign.get("genre") or "").strip()
    name = npc.get("name") or "a character"
    # `art_role` (optional, art-only) replaces the story role in the prompt when the role's own words
    # mislead the image model (e.g. "mech operator" draws a giant robot).
    role = (npc.get("art_role") or npc.get("role") or "").strip()
    style = _portrait_style_for(campaign)

    # `art_physical` / `art_attire` (optional, art-only): a short, picture-first description for the image model
    # when the narrative physical_description is too story-shaped to draw (a hundred-eyed man rendered as a dog, a
    # centaur teacher rendered as a horse beside a man). Never shown in play.
    physical = (npc.get("art_physical") or npc.get("physical_description") or "").strip()
    if not physical:
        # Confirmed live: a real, grounded schema field (`appearance`, a
        # short one-line descriptor -- e.g. "a red-haired young woman")
        # was never read here, so an NPC with real appearance data but no
        # full physical_description fell straight to the fully generic,
        # genderless fallback below. Cast Guide's own out was a real bug:
        # two NPCs explicitly described as women rendered as men, because
        # nothing in their prompt said otherwise. `appearance` is thin
        # but it's grounded, authored content, not invented -- prefer it
        # over the generic fallback.
        physical = (npc.get("appearance") or "").strip()
    is_generic = not physical
    if not physical:
        physical = _GENERIC_PHYSICAL

    if attire_entry is not None:
        attire = (attire_entry.get("description") or "").strip() or _GENERIC_ATTIRE
    elif (npc.get("art_attire") or "").strip():
        attire = npc["art_attire"].strip()
    else:
        by_context = npc.get("attire_by_context") or []
        attire = (by_context[0].get("description") or "").strip() if by_context else ""
        if not attire:
            attire = _GENERIC_ATTIRE
            is_generic = True

    # Confirmed live (Quenilric Loranvin, location_art_poc): a style word
    # ("desaturated color grading") directly conflicting with an attire
    # word ("bright lemon-yellow...colorful") always let the style word
    # win, regardless of prompt order. Drop it whenever attire itself
    # asks for bright color.
    if any(w in attire.lower() for w in _BRIGHT_COLOR_WORDS):
        style = style.replace("desaturated color grading, ", "").replace("desaturated color grading", "")

    # Framing FIRST: confirmed live that "full-body...plain grey
    # background...standing pose" fell into CLIP's truncated ~77-token
    # tail when framing came last, and the render came back as a close
    # face crop against a busy background -- the opposite of what was
    # asked. `style` is 2nd (a short, fixed-length string that must never
    # be the thing a long attire description pushes out of the window).
    # `personality` is never included -- it doesn't render.
    # Optional per-NPC steering (art-only; never shown in play): fix one
    # portrait that keeps coming out cropped, doubled or holding the wrong
    # prop without bending the grounded physical_description.
    extra = (npc.get("art_prompt_extra") or "").strip()
    prompt = (
        f"Single full-body character portrait of exactly one person, one continuous "
        f"single pose, {name}, a {role}, plain neutral grey background, standing pose, "
        f"facing camera, studio character-reference lighting, {style} "
        + (f"{extra}. " if extra else "")
        + f"{physical}. "
        f"Wearing {attire} ({genre}). Full length shot, feet visible."
    )
    negative = _PORTRAIT_NEGATIVE_PROMPT
    extra_neg = (npc.get("art_negative_extra") or "").strip()
    if extra_neg:
        negative = f"{negative}, {extra_neg}"
    if re.search(r"civilian|no (?:tactical|military|uniform|weapon|gear)|disguise|plain(?:\s|-)?clothes",
                 attire, re.IGNORECASE):
        negative = f"{negative}, {_CIVILIAN_NEGATIVE_PROMPT}"
    genre_lower = genre.strip().lower()
    if genre_lower == "modern":
        negative = f"{negative}, {_MODERN_ERA_NEGATIVE_PROMPT}"
    elif genre_lower == "sci-fi" and _scifi_negative_for(campaign):
        negative = f"{negative}, {_scifi_negative_for(campaign)}"
    return prompt, negative, is_generic


# A campaign's `bestiary:` entries are stat blocks (name/size/type/traits/
# attacks), not NPCs -- no physical_description/role/attire fields exist
# to build from. `traits` is real prose, grounded in the source material,
# but it mixes three things with no reliable punctuation boundary between
# them: appearance, ACTION/behavior ("it flings the furnishings -- a
# chair, a plate..."), and mechanical stat-block language ("Multiattack:
# ...", "DC 13..."). Confirmed live, twice: a keyword-based cut alone
# caught the mechanics but not the action text, which won a direct fight
# against the furniture negative-prompt guard -- a poltergeist rendered
# sitting in an armchair, because its own prompt said "chair" more
# concretely than the negative prompt said "no furniture". The first
# SENTENCE only is the one part of `traits` that's reliably pure
# appearance across every entry checked this session -- action and
# mechanics both start in the sentence(s) after it.
_STAT_BLOCK_KEYWORD_RE = re.compile(
    # Confirmed live: `\d\b` alone only matches a SINGLE digit followed by
    # a word boundary -- "15" in "Reach 15 ft." never matched, because
    # there's no boundary between "1" and "5". `\d+\b` fixes it.
    r"\b(?:Multiattack|Innate|Immune(?:\s+to)?|Reach\s+\d+|Climb\s+\d+|Fly\s+\d+|"
    r"DC\s*\d+|Pack Tactics|Sunlight Sensitivity|Vulnerable|Resistant|"
    r"Resistance|Regenerates?|False Appearance)\b"
)


def _cut_before_stat_block(text: str, *, max_chars: int = 230) -> str:
    first = re.split(r"(?<=[.!?])\s+", text.strip(), maxsplit=1)[0].strip()
    if _STAT_BLOCK_KEYWORD_RE.match(first):
        return ""
    return first[:max_chars].rstrip()


_WEAPON_ATTACK_NAME_RE = re.compile(
    r"\b(sword|dagger|bow|axe|blade|spear|mace|staff|hammer|club|flail|whip)\b",
    re.IGNORECASE,
)

# Confirmed live: a `type: humanoid` entry's own name/nickname containing
# an animal word (e.g. "Wolf Soldier" -- a human soldier whose unit
# emblem is a wolf's head) still rendered as a literal animal-headed
# monster despite `type: humanoid` and grounded "a human" text. See
# build_monster_prompt's reframing for is_humanoid_with_animal_name.
_ANIMAL_NAME_WORD_RE = re.compile(
    r"\b(wolf|bear|cat|snake|bird|hawk|eagle|lion|tiger|fox|rat|spider|bat|"
    r"crow|raven|hound|dog|boar|stag|owl|falcon)\b",
    re.IGNORECASE,
)


def build_monster_prompt(campaign: dict, key: str, entry: dict) -> tuple[str, str]:
    """Builds a full-body creature portrait prompt from a `bestiary:` stat
    block entry (name/size/type/traits/attacks) -- there is no NPC-shaped
    physical_description/role/attire to draw from, so this reads the stat
    block's own fields instead. Always the grounded `traits` prose, never
    invented detail beyond it."""
    genre = (campaign.get("genre") or "").strip()
    name = entry.get("name") or key.replace("_", " ").title()
    size = (entry.get("size") or "").strip()
    creature_type = (entry.get("type") or "").strip()
    style = _portrait_style_for(campaign)

    traits = (entry.get("traits") or "").strip()
    physical = _cut_before_stat_block(traits) if traits else ""
    if not physical:
        # Empty either because `traits` was blank, or because it was
        # pure stat-block text with no flavor sentence before the first
        # recognized keyword (e.g. "Pack Tactics. Sunlight Sensitivity.").
        physical = _GENERIC_PHYSICAL

    size_type = " ".join(x for x in (size.lower(), creature_type.lower()) if x)
    kind_phrase = f"a {size_type}" if size_type else "a creature"

    weapon_hint = ""
    for attack in entry.get("attacks") or []:
        attack_name = str(attack.get("name") or "")
        if _WEAPON_ATTACK_NAME_RE.search(attack_name):
            weapon_hint = f" Wielding {attack_name.lower()}."
            break

    # Confirmed live: `type: plant` entries ("Archer Bush" -- "Rooted and
    # immobile"; "Purple Moss" -- "a carpet of ... growth") both rendered
    # as clawed humanoid monsters with a face, arms, and legs, standing
    # in a posed stance. "Single full-body creature portrait... dynamic
    # pose, facing camera" itself implies an animate, posed body, which
    # fights a genuinely rooted/carpet-shaped plant no matter how the
    # rest of the prompt describes it -- confirmed by "Archer Bush"
    # specifically: the creature's own NAME reads as "a person who is an
    # archer" strongly enough to override "rooted and immobile... a
    # plant" every time. Both the framing and the negative prompt need
    # to push back for this one creature type.
    is_plant = creature_type.lower() == "plant"
    pose_phrase = "in its natural growing form, no pose" if is_plant else "dynamic pose, facing camera"

    # Confirmed live, twice: a creature's own NAME containing an animal
    # word overrides its `type` every time -- "Archer Bush" (type: plant)
    # rendered as a humanoid holding a bow; "Wolf Soldier"/the bestiary
    # key "wolf_warrior" (type: humanoid -- a human soldier whose unit
    # patch is a wolf emblem) rendered as a literal wolf-headed monster.
    # A NAME check alone wasn't enough, though: "Berserker" (a human
    # wearing a wolf PELT as a cloak, no animal word in its own name)
    # rendered the same way from the animal word inside its physical
    # description instead -- even after that text was strengthened with
    # explicit "not an animal, not a werewolf" language. Checking both
    # the name and the physical text catches both real shapes of the bug.
    is_humanoid_with_animal_name = creature_type.lower() == "humanoid" and bool(
        _ANIMAL_NAME_WORD_RE.search(name) or _ANIMAL_NAME_WORD_RE.search(physical)
    )
    if is_plant:
        subject_phrase = f'a plant creature colloquially called "{name}"'
    elif is_humanoid_with_animal_name:
        subject_phrase = f'a human person nicknamed "{name}"'
    else:
        subject_phrase = f"exactly one {name}"
    prompt = (
        f"Single full-body creature portrait of {subject_phrase}, {kind_phrase}, "
        f"plain neutral grey background, {pose_phrase}, studio "
        f"character-reference lighting, {style} {physical}.{weapon_hint} ({genre}). "
        f"Full length shot."
    )
    negative = _PORTRAIT_NEGATIVE_PROMPT
    if is_plant:
        negative = (f"{negative}, humanoid, human face, human eyes, person, human figure, "
                    f"anthropomorphic, arms, legs, standing creature, walking creature, "
                    f"archer, bowman, hunter, holding a bow, warrior, knight, armor, helmet, "
                    f"horns, antlers")
    elif is_humanoid_with_animal_name:
        negative = (f"{negative}, animal head, beast head, wolf head, bear head, fur covered "
                    f"face, muzzle, snout, anthropomorphic animal, werewolf, furry")
    genre_lower = genre.strip().lower()
    if genre_lower == "modern":
        negative = f"{negative}, {_MODERN_ERA_NEGATIVE_PROMPT}"
    elif genre_lower == "sci-fi" and _scifi_negative_for(campaign):
        negative = f"{negative}, {_scifi_negative_for(campaign)}"
    return prompt, negative


COVER_SIZE = (832, 1216)   # portrait, an SDXL-friendly book-cover shape


def build_cover_prompt(campaign: dict) -> tuple[str, str]:
    """A book-cover illustration for the campaign: the title and premise, a vertical painted composition, and no
    lettering (the image model cannot spell; put the title on in an editor if wanted)."""
    name = (campaign.get("name") or "an adventure").strip()
    desc = re.sub(r"\s+", " ", (campaign.get("description") or "")).strip()[:240]
    genre = (campaign.get("genre") or "").strip()
    prompt = (f'Book cover illustration for the adventure novel "{name}"'
              + (f" ({genre})" if genre else "") + (f": {desc}" if desc else "")
              + ". Dramatic painted illustration, vertical book-cover composition, one striking central subject, "
                "epic scale, rich color, strong light, detailed, no text, no title, no lettering, no watermark")
    negative = ("text, letters, words, title, lettering, caption, watermark, signature, logo, border, frame, blurry, "
                "deformed hands, extra limbs, nudity, nude, nsfw, split screen, collage, multiple panels")
    return prompt, negative


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


# ---------------------------------------------------------------------------
# Hand-edited prompts. The importer page lets a person rewrite the prompt for one picture; the edit is kept in
# <art_dir>/prompt_overrides.json (not in campaign.yaml, so nothing is rewritten and a campaign rebuild keeps it):
#   {"locations": {id: {"prompt": "...", "negative": "..."}}, "npcs": {name: {...}}, "monsters": {key: {...}}}
# run_scene_art always applies them: an override REPLACES the built prompt for that picture's main image.
# ---------------------------------------------------------------------------
OVERRIDES_FILE = "prompt_overrides.json"
_ASSET_GROUPS = {"location": "locations", "npc": "npcs", "monster": "monsters", "cover": "covers"}


def load_prompt_overrides(art_dir: Path) -> dict[str, dict[str, dict[str, str]]]:
    out: dict[str, dict[str, dict[str, str]]] = {"locations": {}, "npcs": {}, "monsters": {}, "covers": {}}
    try:
        data = json.loads((Path(art_dir) / OVERRIDES_FILE).read_text("utf-8"))
    except (OSError, ValueError):
        return out
    if not isinstance(data, dict):
        return out
    for group in out:
        rows = data.get(group)
        if isinstance(rows, dict):
            for key, row in rows.items():
                if isinstance(row, dict) and str(row.get("prompt") or "").strip():
                    out[group][str(key)] = {"prompt": str(row["prompt"]).strip(),
                                            "negative": str(row.get("negative") or "").strip()}
    return out


def save_prompt_override(art_dir: Path, kind: str, key: str, prompt: str, negative: str = "") -> None:
    """Set (non-empty prompt) or clear (empty prompt) one picture's override."""
    group = _ASSET_GROUPS[kind]
    art_dir = Path(art_dir)
    art_dir.mkdir(parents=True, exist_ok=True)
    data = load_prompt_overrides(art_dir)
    if prompt.strip():
        data[group][key] = {"prompt": prompt.strip(), "negative": negative.strip()}
    else:
        data[group].pop(key, None)
    (art_dir / OVERRIDES_FILE).write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", "utf-8")


def asset_relpath(kind: str, key: str) -> str:
    """Where a picture's main image lives under the art dir."""
    if kind == "location":
        return f"locations/{key}.png"
    if kind == "cover":
        return "cover.png"
    return f"{_ASSET_GROUPS[kind]}/{_slug(key)}.png"


def built_prompt(campaign: dict, kind: str, key: str) -> tuple[str, str] | None:
    """The prompt the system builds from the campaign text (no override), or None when the item doesn't exist."""
    if kind == "location":
        loc = next((l for l in campaign.get("locations") or [] if l.get("id") == key), None)
        return build_location_prompt(campaign, loc) if loc else None
    if kind == "npc":
        npc = next((n for n in campaign.get("npcs") or [] if n.get("name") == key), None)
        if not npc:
            return None
        prompt, negative, _generic = build_npc_prompt(campaign, npc)
        return prompt, negative
    if kind == "monster":
        entry = (campaign.get("bestiary") or {}).get(key)
        return build_monster_prompt(campaign, key, entry) if isinstance(entry, dict) else None
    if kind == "cover":
        return build_cover_prompt(campaign)
    return None


def _with_override(overrides: dict, group: str, key: str, prompt: str, negative: str) -> tuple[str, str]:
    row = (overrides.get(group) or {}).get(key)
    if not row:
        return prompt, negative
    return row["prompt"], (row.get("negative") or negative)


# ---------------------------------------------------------------------------
# Render jobs -- the seam between orchestration (this file) and the actual
# model call (injected, see Renderer/RenderFn below).
# ---------------------------------------------------------------------------

@dataclass
class RenderJob:
    kind: str  # "location" | "npc_portrait" | "monster_portrait"
    key: str  # location id, or "NPC Name" / "NPC Name::context_key" for a variant
    prompt: str
    negative_prompt: str
    output_path: Path
    # A rendered image (of the SAME NPC's canonical portrait) to condition
    # a variant render on (IP-Adapter), so a second outfit still reads as
    # the same character. None for a location or a canonical portrait.
    reference_image: Path | None = None
    #: Override the renderer's square size (the book cover is portrait).
    width: int | None = None
    height: int | None = None


class Renderer(Protocol):
    def __call__(self, job: RenderJob) -> bool:
        """Render `job` and write it to `job.output_path` (creating parent
        dirs as needed). Returns True on success. Must never raise for an
        ordinary generation failure -- return False and let the caller's
        own try/except in run_scene_art catch anything unexpected instead,
        same fail-open contract as every other enrichment pass in this
        project."""
        ...


RenderFn = Callable[[RenderJob], bool]


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

@dataclass
class SceneArtReport:
    locations_examined: int = 0
    locations_written: int = 0
    locations_skipped: int = 0
    locations_failed: list[str] = field(default_factory=list)
    npcs_examined: int = 0
    portraits_written: int = 0
    portraits_skipped: int = 0
    portraits_failed: list[str] = field(default_factory=list)
    variants_written: int = 0
    variants_failed: list[str] = field(default_factory=list)
    generic_physical: list[str] = field(default_factory=list)
    generic_attire: list[str] = field(default_factory=list)
    monsters_examined: int = 0
    monsters_written: int = 0
    monsters_skipped: int = 0
    monsters_failed: list[str] = field(default_factory=list)
    covers_failed: int = 0


def render_report(report: SceneArtReport) -> str:
    out = ["# Scene Art report", ""]
    out.append(f"- Locations: {report.locations_written} written, "
               f"{report.locations_skipped} already present, "
               f"{len(report.locations_failed)} failed "
               f"({report.locations_examined} examined)")
    if report.locations_failed:
        out.append(f"  - Failed: {', '.join(report.locations_failed)}")
    out.append(f"- NPC portraits: {report.portraits_written} written, "
               f"{report.portraits_skipped} already present, "
               f"{len(report.portraits_failed)} failed "
               f"({report.npcs_examined} examined)")
    if report.portraits_failed:
        out.append(f"  - Failed: {', '.join(report.portraits_failed)}")
    if report.variants_written or report.variants_failed:
        out.append(f"- Attire variants: {report.variants_written} written, "
                   f"{len(report.variants_failed)} failed")
    if report.monsters_examined:
        out.append(f"- Monster portraits: {report.monsters_written} written, "
                   f"{report.monsters_skipped} already present, "
                   f"{len(report.monsters_failed)} failed "
                   f"({report.monsters_examined} examined)")
        if report.monsters_failed:
            out.append(f"  - Failed: {', '.join(report.monsters_failed)}")
    out.append("")
    out.append("## Needs a human's eye")
    out.append("")
    out.append(
        "These NPCs had no `physical_description` and/or `attire_by_context` "
        "(from Cast Guide -- see `tools/cast_guide.py`) to draw from, so their "
        "portrait used a generic, role-driven guess instead of anything "
        "grounded in the book. Not wrong, just unverified -- review before "
        "shipping."
    )
    if report.generic_physical:
        out.append(f"- No physical description: {', '.join(sorted(report.generic_physical))}")
    if report.generic_attire:
        out.append(f"- No attire description: {', '.join(sorted(report.generic_attire))}")
    if not report.generic_physical and not report.generic_attire:
        out.append("- (none -- every portrait drew on a real physical_description/attire_by_context)")
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------

def _load_existing_manifest(art_dir: Path) -> dict[str, Any]:
    """The manifest already on disk, shaped defensively -- {} / a missing
    file / a corrupt file / wrong-shaped keys all fall back to empty,
    same fail-open rule the engine's own reader (app/world/scene_art.py's
    load_art_manifest) already follows."""
    path = art_dir / "manifest.json"
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return {"locations": {}, "npcs": {}, "monsters": {}}
    if not isinstance(data, dict):
        return {"locations": {}, "npcs": {}, "monsters": {}}
    locations = data.get("locations")
    npcs = data.get("npcs")
    monsters = data.get("monsters")
    out = {
        "locations": dict(locations) if isinstance(locations, dict) else {},
        "npcs": dict(npcs) if isinstance(npcs, dict) else {},
        "monsters": dict(monsters) if isinstance(monsters, dict) else {},
    }
    if isinstance(data.get("cover"), str):
        out["cover"] = data["cover"]
    return out


def run_scene_art(
    campaign: dict,
    art_dir: Path,
    render: RenderFn,
    *,
    locations: list[str] | None = None,
    npcs: list[str] | None = None,
    monsters: list[str] | None = None,
    force: bool = False,
    cover: bool = False,
    log: Callable[[str], None] = lambda msg: None,
) -> tuple[SceneArtReport, dict]:
    """Mutates nothing on `campaign` -- all output is files under `art_dir`
    plus the returned manifest dict (also written to art_dir/manifest.json
    by the CLI). Never raises on a single asset's render failure: caught,
    counted, and the run continues, same fail-open rule as Cast Guide.

    Checkpointed: an asset whose output file already exists (from a
    previous run) is skipped unless force=True, so a killed run resumes
    for free and a re-run after a schema/prompt tweak only pays for what
    changed.

    The returned manifest is MERGED with any existing art_dir/manifest.json,
    never a wholesale replacement -- confirmed real, this bit: a targeted
    `--locations old_palace_hall --force` re-render (fixing one bad render)
    silently wiped every other location's manifest entry, because a fresh
    empty dict was always the starting point regardless of `locations`/
    `npcs` scoping -- the files stayed on disk, un-referenced, and the
    engine's art panel could only ever show what that one narrow run
    happened to touch. Loading the existing manifest first means a scoped
    re-run only ever ADDS/UPDATES the keys it actually processed."""
    report = SceneArtReport()
    manifest: dict[str, Any] = _load_existing_manifest(art_dir)
    overrides = load_prompt_overrides(art_dir)

    loc_dir = art_dir / "locations"
    npc_dir = art_dir / "npcs"

    all_locations = campaign.get("locations") or []
    if locations is not None:
        wanted = set(locations)
        all_locations = [l for l in all_locations if l.get("id") in wanted]
    report.locations_examined = len(all_locations)

    for loc in all_locations:
        loc_id = loc.get("id")
        if not loc_id:
            continue
        out_path = loc_dir / f"{loc_id}.png"
        if out_path.exists() and not force:
            report.locations_skipped += 1
            manifest["locations"][loc_id] = str(out_path.relative_to(art_dir))
            continue
        prompt, negative = _with_override(overrides, "locations", loc_id, *build_location_prompt(campaign, loc))
        job = RenderJob(kind="location", key=loc_id, prompt=prompt,
                         negative_prompt=negative, output_path=out_path)
        log(f"[location] {loc_id}")
        try:
            ok = render(job)
        except Exception as exc:  # noqa: BLE001 -- fail open, same as every other pass
            log(f"  failed: {exc}")
            ok = False
        if ok:
            report.locations_written += 1
            manifest["locations"][loc_id] = str(out_path.relative_to(art_dir))
        else:
            report.locations_failed.append(loc_id)

    all_npcs = campaign.get("npcs") or []
    if npcs is not None:
        wanted = set(npcs)
        all_npcs = [n for n in all_npcs if n.get("name") in wanted]
    report.npcs_examined = len(all_npcs)

    for npc in all_npcs:
        name = npc.get("name")
        if not name:
            continue
        slug = _slug(name)
        if not npc.get("physical_description") and not npc.get("appearance"):
            report.generic_physical.append(name)
        if not (npc.get("attire_by_context") or []):
            report.generic_attire.append(name)

        # Canonical (default) portrait.
        canon_path = npc_dir / f"{slug}.png"
        manifest_entry: dict[str, Any] = {}
        canon_rendered = canon_path.exists() and not force
        if canon_rendered:
            report.portraits_skipped += 1
        else:
            prompt, negative, _is_generic = build_npc_prompt(campaign, npc)
            prompt, negative = _with_override(overrides, "npcs", name, prompt, negative)
            job = RenderJob(kind="npc_portrait", key=name, prompt=prompt,
                             negative_prompt=negative, output_path=canon_path)
            log(f"[npc] {name}")
            try:
                ok = render(job)
            except Exception as exc:  # noqa: BLE001
                log(f"  failed: {exc}")
                ok = False
            if ok:
                report.portraits_written += 1
                canon_rendered = True
            else:
                report.portraits_failed.append(name)
        if canon_rendered:
            manifest_entry["default"] = str(canon_path.relative_to(art_dir))

        # Variant portraits -- one per EXTRA attire_by_context entry beyond
        # the first, IP-Adapter conditioned on the canonical portrait (via
        # reference_image) so the same character doesn't come back as a
        # visibly different person in a different outfit. Only ever built
        # when the canonical portrait exists (this run or a previous one)
        # to condition on. The first entry is skipped here -- it's already
        # what the canonical portrait itself rendered (build_npc_prompt
        # uses attire_by_context[0] as the default attire when no explicit
        # attire_entry is given) -- generating it again as a "variant"
        # was a real wasted duplicate render, identical prompt and all.
        variants: dict[str, str] = {}
        if canon_rendered:
            for entry in (npc.get("attire_by_context") or [])[1:]:
                context_key = entry.get("chapter") or entry.get("location") or "variant"
                variant_path = npc_dir / f"{slug}__{_slug(context_key)}.png"
                if variant_path.exists() and not force:
                    variants[context_key] = str(variant_path.relative_to(art_dir))
                    continue
                prompt, negative, _is_generic = build_npc_prompt(campaign, npc, attire_entry=entry)
                job = RenderJob(kind="npc_portrait", key=f"{name}::{context_key}",
                                 prompt=prompt, negative_prompt=negative,
                                 output_path=variant_path, reference_image=canon_path)
                log(f"[npc variant] {name} / {context_key}")
                try:
                    ok = render(job)
                except Exception as exc:  # noqa: BLE001
                    log(f"  failed: {exc}")
                    ok = False
                if ok:
                    report.variants_written += 1
                    variants[context_key] = str(variant_path.relative_to(art_dir))
                else:
                    report.variants_failed.append(f"{name} / {context_key}")
        if variants:
            manifest_entry["variants"] = variants

        if manifest_entry:
            manifest["npcs"][name] = manifest_entry

    monster_dir = art_dir / "monsters"
    all_monsters = list((campaign.get("bestiary") or {}).items())
    if monsters is not None:
        wanted = set(monsters)
        all_monsters = [(k, e) for k, e in all_monsters if k in wanted]
    report.monsters_examined = len(all_monsters)

    for key, entry in all_monsters:
        if not isinstance(entry, dict):
            continue
        slug = _slug(key)
        out_path = monster_dir / f"{slug}.png"
        if out_path.exists() and not force:
            report.monsters_skipped += 1
            manifest["monsters"][key] = str(out_path.relative_to(art_dir))
            continue
        prompt, negative = _with_override(overrides, "monsters", key, *build_monster_prompt(campaign, key, entry))
        job = RenderJob(kind="monster_portrait", key=key, prompt=prompt,
                         negative_prompt=negative, output_path=out_path)
        log(f"[monster] {key}")
        try:
            ok = render(job)
        except Exception as exc:  # noqa: BLE001
            log(f"  failed: {exc}")
            ok = False
        if ok:
            report.monsters_written += 1
            manifest["monsters"][key] = str(out_path.relative_to(art_dir))
        else:
            report.monsters_failed.append(key)

    if cover:
        out_path = art_dir / "cover.png"
        if out_path.exists() and not force:
            manifest["cover"] = "cover.png"
        else:
            prompt, negative = _with_override(overrides, "covers", "cover", *build_cover_prompt(campaign))
            job = RenderJob(kind="cover", key="cover", prompt=prompt, negative_prompt=negative, output_path=out_path,
                            width=COVER_SIZE[0], height=COVER_SIZE[1])
            log("[cover]")
            try:
                ok = render(job)
            except Exception as exc:  # noqa: BLE001
                log(f"  failed: {exc}")
                ok = False
            if ok:
                manifest["cover"] = "cover.png"
            else:
                report.covers_failed += 1

    return report, manifest


# ---------------------------------------------------------------------------
# Real renderer -- torch/diffusers/rembg imported lazily, only reached from
# main() (a real CLI run), never from an import of this module.
# ---------------------------------------------------------------------------

class DiffusersRenderer:
    """Loads one diffusers pipeline (turbo or SDXL) and renders every job
    handed to it. Ported from location_art_poc/generate.py + generate_npc.py:
    same model choices, same VRAM-mode handling for this project's mixed
    GPU fleet (a Tesla P4 with only ~8GB, vs. free 16GB P100s), same
    long-prompt handling via `compel` for SDXL (its raw prompt=/
    negative_prompt= kwargs truncate at each of its two text encoders' own
    77-token window otherwise), same rembg cutout for portraits.
    """

    def __init__(self, *, model: str = "sdxl", steps: int | None = None,
                 size: int | None = None, full_vram: bool = False,
                 need_ip_adapter: bool = True) -> None:
        import torch
        from diffusers import AutoPipelineForText2Image

        self.model = model
        self.steps = steps if steps is not None else (30 if model == "sdxl" else 2)
        self.size = size if size is not None else (1024 if model == "sdxl" else 512)

        if model == "sdxl":
            model_id = "stabilityai/stable-diffusion-xl-base-1.0"
            self.pipe = AutoPipelineForText2Image.from_pretrained(
                model_id, torch_dtype=torch.float16, variant="fp16")
            self.pipe.enable_attention_slicing()
            self.pipe.vae.enable_slicing()
            self.pipe.vae.enable_tiling()
            self.guidance_scale = 7.5

            # IP-Adapter (used only for a job that supplies reference_image
            # -- an attire variant) MUST be loaded before
            # enable_model_cpu_offload() below, not after: diffusers builds
            # its offload hooks from the pipeline's component list at the
            # time offload is enabled, so an IP-Adapter added afterward
            # leaves its own image encoder with no hook at all -- it just
            # stays wherever from_pretrained put it (CPU) while every other
            # component moves to CUDA on demand, a real "two devices"
            # crash confirmed live on this exact ordering (2026-09-28).
            # need_ip_adapter=False (the caller knows in advance this
            # campaign has zero attire_by_context entries -- see main())
            # skips it entirely, saving real VRAM for a card this tight.
            if need_ip_adapter:
                try:
                    self.pipe.load_ip_adapter(
                        "h94/IP-Adapter", subfolder="sdxl_models",
                        weight_name="ip-adapter_sdxl.bin")
                    self._ip_adapter_loaded = True
                except Exception:
                    # Fails open: variants still render, just without identity
                    # conditioning, rather than blocking the whole run on a
                    # missing/unreachable IP-Adapter checkpoint.
                    self._ip_adapter_loaded = False
            else:
                self._ip_adapter_loaded = False

            self._offload = not full_vram
            if full_vram:
                self.pipe = self.pipe.to("cuda")
            else:
                self.pipe.enable_model_cpu_offload()
        else:
            model_id = "stabilityai/sd-turbo"
            self.pipe = AutoPipelineForText2Image.from_pretrained(
                model_id, torch_dtype=torch.float16, variant="fp16")
            self.guidance_scale = 0.0  # turbo is distilled; CFG is disabled by design
            self.pipe = self.pipe.to("cuda")
            self._ip_adapter_loaded = False
            self._offload = False

    def __call__(self, job: RenderJob) -> bool:
        from PIL import Image

        job.output_path.parent.mkdir(parents=True, exist_ok=True)
        pipe_kwargs: dict[str, Any] = dict(
            num_inference_steps=self.steps, guidance_scale=self.guidance_scale,
            height=job.height or self.size, width=job.width or self.size,
        )
        if job.reference_image is not None and self._ip_adapter_loaded:
            pipe_kwargs["ip_adapter_image"] = Image.open(job.reference_image).convert("RGB")

        if self.model == "sdxl":
            from compel import CompelForSDXL
            # Under CPU offload the text encoders sit on the CPU between uses, and compel reaches inside them
            # without waking accelerate's offload hook, so the token ids and the weights end up on different
            # devices and every picture fails. Put both encoders on the card for the encoding, then take them off.
            offload = getattr(self, "_offload", False)
            encoders = [self.pipe.text_encoder, self.pipe.text_encoder_2] if offload else []
            for enc in encoders:
                enc.to("cuda")
            try:
                compel = CompelForSDXL(self.pipe, device="cuda" if offload else None)
                cond = compel(job.prompt, negative_prompt=job.negative_prompt)
            finally:
                for enc in encoders:
                    enc.to("cpu")
            pipe_kwargs.update(
                prompt_embeds=cond.embeds, pooled_prompt_embeds=cond.pooled_embeds,
                negative_prompt_embeds=cond.negative_embeds,
                negative_pooled_prompt_embeds=cond.negative_pooled_embeds,
            )
        else:
            pipe_kwargs["prompt"] = job.prompt
            if self.guidance_scale > 0:
                pipe_kwargs["negative_prompt"] = job.negative_prompt

        image = self.pipe(**pipe_kwargs).images[0]

        if job.kind in ("npc_portrait", "monster_portrait"):
            # The plain grey backdrop only exists to make this cutout step
            # reliable -- these are composited over a location background
            # at runtime, so the shipped file is the cutout, not the
            # studio shot. rembg (U^2-Net) handles hair/edge anti-aliasing
            # far better than a flat color-key would.
            from rembg import remove
            image = remove(image)

        image.save(job.output_path)
        return True


def main() -> None:
    import argparse
    import yaml

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("campaign_yaml", type=Path)
    ap.add_argument("--art-dir", type=Path, default=None,
                     help="Default: <campaign_yaml's dir>/art")
    ap.add_argument("--locations", nargs="*", default=None, help="Restrict to these location ids.")
    ap.add_argument("--npcs", nargs="*", default=None, help="Restrict to these NPC names.")
    ap.add_argument("--monsters", nargs="*", default=None,
                     help="Restrict to these bestiary keys.")
    ap.add_argument("--cover", action="store_true", help="Also (re)draw the book cover (art/cover.png).")
    ap.add_argument("--model", choices=["turbo", "sdxl"], default="sdxl")
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--size", type=int, default=None)
    ap.add_argument("--full-vram", action="store_true")
    ap.add_argument("--force", action="store_true", help="Regenerate assets that already exist.")
    args = ap.parse_args()

    campaign = yaml.safe_load(args.campaign_yaml.read_text())
    art_dir = args.art_dir or (args.campaign_yaml.parent / "art")
    art_dir.mkdir(parents=True, exist_ok=True)

    # No point paying IP-Adapter's load time/VRAM -- or its real crash
    # risk under CPU offload, confirmed live (device-mismatch failures
    # cascading across unrelated render jobs in the same run) -- unless
    # this campaign actually has a genuine costume-change variant to
    # condition on. A SINGLE attire_by_context entry is just an NPC's one
    # default outfit (used directly by the canonical portrait, no IP-
    # Adapter involved -- see the variant loop above skipping entry 0);
    # only 2+ entries mean a real second look needs identity conditioning.
    need_ip_adapter = any(
        len(n.get("attire_by_context") or []) > 1 for n in campaign.get("npcs") or []
    )
    renderer = DiffusersRenderer(model=args.model, steps=args.steps, size=args.size,
                                  full_vram=args.full_vram, need_ip_adapter=need_ip_adapter)
    report, manifest = run_scene_art(
        campaign, art_dir, renderer,
        locations=args.locations, npcs=args.npcs, monsters=args.monsters,
        force=args.force, cover=args.cover, log=print,
    )

    (art_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    (art_dir / "scene_art_report.md").write_text(render_report(report))
    print()
    print(render_report(report))
    print(f"Manifest: {art_dir / 'manifest.json'}")
    failed = (len(report.locations_failed) + len(report.portraits_failed) + len(report.variants_failed)
              + len(report.monsters_failed) + report.covers_failed)
    if failed:
        # A run that drew nothing it was asked to must not read as a success to the importer page.
        print(f"{failed} picture(s) failed to draw.")
        sys.exit(1)


if __name__ == "__main__":
    main()
