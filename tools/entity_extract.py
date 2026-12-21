"""Per-entity, bounded extraction -- Phases 3-5 of
EXTRACTION_REARCHITECTURE_PLAN.md.

This is the core surgery the whole re-architecture plan builds toward.
Today's extraction (`prompts/importer/story_chunk_extract.txt`, driven
per-chunk from `tools/import_adventure.py`) asks a single small model to
read a whole ~3,500-char chunk and freely DECIDE, in one pass, which
entities exist, what they're named, and how to describe them -- exactly
the task shape that made every model tested (mistral:7b through
granite4.1:8b) hallucinate the same way, since it requires actively
suppressing a strong pretrained prior for any recognizable work.

This module inverts that: entities are never discovered by the model.
`discover_entities` runs Phases 0-2 (deterministic_extract.py,
npc_stat_tiers.py) ONCE over the WHOLE book -- zero LLM calls -- to
establish chapters, every named entity (with Phase 1's naming-continuity
ledger keeping an unnamed character under one stable placeholder instead
of letting a model invent a name early), attributed quotes, and (for
people) a stat tier. Only THEN does an LLM get involved, and only for one
narrow job per already-confirmed entity: phrase a personality/goals/
secrets (or location description/dm_notes) from a small, pre-gathered
excerpt of the ACTUAL sentences that mention it -- a bounded
summarization task, not a discovery task. Each output is checked against
that same small excerpt with the grounding-check heuristic already built
in tools/compare_extraction_models.py, which is far more precise here
than at whole-chunk scale, since "anything not in this small excerpt" is
a tight, reliable signal.

Deliberately calls `tools/import_adventure.py`'s own synchronous
`ollama_generate` (the actual interface this CLI import tool already
uses), not `app/llm/client.py`'s async `OllamaClient` (that one is the
live-gameplay narration path, a different call boundary entirely).

Phase 4 extends the same pattern to LORE and ENCOUNTER: candidates are
flagged deterministically (keyword proximity, see
deterministic_extract.py's flag_lore_candidates/flag_encounter_candidates)
first, then ONE bounded yes/no-plus-summary LLM call judges each
candidate against the real bar (genuine backstory vs. incidental
logistics; a genuine sustained threat vs. story_chunk_extract.txt's own
long exclusion list -- animal hunts, play-fights, single blows, rumors,
...), never asked to search a whole chunk for either.

Phase 5 (QUEST) is the one that doesn't shrink to a single bounded
excerpt -- a quest's stages span the whole book, not one passage. It
still keeps the LLM out of the STRUCTURAL decisions: build_significant_events
assembles QUEST-worthy beats from Phase 4's own ALREADY-CONFIRMED
lore/encounters (never raw keyword flags -- those already passed a
grounding-checked yes/no classification), tagged deterministically with
which already-discovered entities each beat mentions and which chapter it
falls in. cluster_events groups them by shared-entity overlap alone via
union-find (NOT a model call, and NOT the fuller "shared-entity overlap
AND location-chain proximity" the plan doc describes -- Phase 3
deliberately deferred building a real location-chain graph, so that half
of the criterion isn't available yet; documented here rather than
faked with a chapter-based proxy that would merge unrelated beats sharing
nothing but a scene). Only phrase_quest touches an LLM, and only to word
an already-fixed, already-ordered stage list -- never to decide grouping
or order, which is exactly the failure mode that produced 21 fragmented
quests for a ~7-quest story when this was attempted per-chunk (see
PHASES.md / the claude-import skill's own step 9).
"""

from __future__ import annotations

import json
import re
import sys
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))

import import_adventure  # noqa: E402
from compare_extraction_models import _candidate_phrases, grounding_check  # noqa: E402
from prompt_loader import load_prompt  # noqa: E402
from deterministic_extract import (  # noqa: E402
    EntityLedger,
    attribute_quote,
    detect_chapters,
    detect_named_entities,
    detect_self_identification,
    extract_quotes,
    find_ambiguous_descriptor_pairs,
    find_apposition_merges,
    find_generic_unnamed_references,
    find_person_spelling_variant_aliases,
    find_prefix_synonym_merges,
    find_title_list_territory_names,
    flag_encounter_candidates,
    flag_lore_candidates,
    mention_is_rhetorical_identity_question,
    self_id_dialogue_tag_name,
    strip_royal_title_prefix,
    _chunk_index_for_offset,
    _is_bare_generic_gender_phrase,
    _is_suppressible_vague_reference,
)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.core.npc_stat_tiers import assign_npc_stats  # noqa: E402

# Relative to prompts/ -- loaded via load_prompt() (not a bare .read_text(),
# which was a real, confirmed bug: it sends this file's leading '#'-comment
# documentation block straight to the LLM as if it were part of the prompt
# itself, since only load_prompt() strips those. Fixed 2026-09-22 across
# every prompt path in this file -- see summarize_entity/classify_lore_
# candidate/classify_encounter_candidate/classify_descriptor_synonym/
# phrase_quest/_render_job_prompt, all of which now go through load_prompt().
_PROMPT_RELPATH = "importer/entity_summarize.txt"
_LORE_PROMPT_RELPATH = "importer/lore_classify.txt"
_ENCOUNTER_PROMPT_RELPATH = "importer/encounter_classify.txt"
_QUEST_PROMPT_RELPATH = "importer/quest_phrase.txt"
_DESCRIPTOR_SYNONYM_PROMPT_RELPATH = "importer/descriptor_synonym_classify.txt"
_NOUN_CLASSIFY_CHUNK_PROMPT_RELPATH = "importer/noun_classify_chunk.txt"

_LOCATION_NER_TYPES = ("GPE", "LOC", "ORG")

# How many sentences of context to include on each side of a mention when
# building an entity's evidence excerpt, and how long that excerpt may
# grow before being truncated -- this cap is what keeps the later LLM
# call BOUNDED (a narrow paraphrase-of-given-text task) rather than open.
_EVIDENCE_CONTEXT_SENTENCES = 1
_EVIDENCE_CHAR_CAP = 1_200


def _split_sentences(text: str) -> list[str]:
    return re.split(r"(?<=[.!?])\s+", text)


def build_evidence_excerpt(surface_forms: set[str], sentences: list[str]) -> str:
    """Every sentence mentioning ANY of `surface_forms` (all the different
    ways the source text referred to one canonical entity -- e.g. "the
    stranger", "the outsider", "the Valish" for one still-unnamed
    protagonist), with a sentence of context on each side, capped small.

    Matching on the whole surface-form SET, not just the canonical name
    alone, is what lets the excerpt actually gather every relevant
    sentence for an entity the text refers to inconsistently -- using
    only the canonical name would miss every mention made under a
    different surface form.

    Matched at WORD boundaries, not a bare substring check -- confirmed
    real and needed: a plain `"rivia" in sentence.lower()` check also
    matches "Valish" (a completely different word, Alden's demonym, not
    the place), so the location "Rivia" -- which the book itself only
    ever mentions three times, purely to state Alden's origin, never as
    a place anyone visits or describes -- had its evidence excerpt
    flooded with unrelated "you Valish vagabond!"-style insults aimed at
    Alden personally. The LLM summarization step, given that jumble,
    produced a GM note that doesn't even make sense on its own terms:
    "Locals dislike people from Rivia" attached to Rivia's own entry.
    """
    lowers = {sf.lower() for sf in surface_forms if sf.strip()}
    if not lowers:
        return ""
    patterns = [re.compile(r"\b" + re.escape(sf) + r"\b") for sf in lowers]
    mention_indices = [
        i for i, s in enumerate(sentences)
        if any(p.search(s.lower()) for p in patterns)
    ]
    if not mention_indices:
        return ""
    window: set[int] = set()
    for i in mention_indices:
        window.update(range(
            max(0, i - _EVIDENCE_CONTEXT_SENTENCES),
            min(len(sentences), i + _EVIDENCE_CONTEXT_SENTENCES + 1),
        ))
    excerpt = " ".join(sentences[i] for i in sorted(window))
    return excerpt[:_EVIDENCE_CHAR_CAP]


def discover_entities(
    text: str, model: str | None = None, ollama_url: str | None = None
) -> dict[str, Any]:
    """Run Phase 0-1 once over the WHOLE book -- deterministic, zero LLM
    calls BY DEFAULT -- to establish the canonical entity list, chapters,
    and attributed quotes.

    Returns:
      "chapters": detect_chapters's own output
      "quotes": extract_quotes's own output (unattributed spans)
      "person_entities": raw PERSON-type NER hits (kept for quote
        attribution's nearest-preceding-entity fallback, which needs real
        offsets, not canonical names)
      "people": [(canonical_name, surface_forms), ...] in first-seen order
      "locations": [(canonical_name, surface_forms), ...] in first-seen order
      "mention_chunks": {canonical_name: {chunk_index, ...}} -- coarse
        "roughly where in the book this person was mentioned" bucket per
        canonical name (see deterministic_extract._chunk_index_for_offset),
        used both to give classify_descriptor_synonym positional context
        and to let run_entity_extraction record a `_chunks_mentioned`
        field on each NPC for traceability.
      "canonical_first_offset": {canonical_name: offset} -- the FIRST
        offset any surface form of this person was mentioned at, used by
        run_entity_extraction/_nearest_location_for_offset to decide
        which location an NPC belongs to.
      "location_mentions": [(offset, canonical_location_name), ...],
        every location mention in the whole text (not just the first
        per location) -- the lookup table _nearest_location_for_offset
        searches. Already has any name that's ALSO a confirmed person
        (cross-contamination -- see that filter's own comment below)
        removed.

    The people list is built by walking every generic-unnamed-reference
    and real-PERSON-NER mention IN TEXT ORDER through one EntityLedger,
    interleaved with self-identification events at the exact offset they
    occur -- order matters, since a self-ID's position marks the exact
    point after which mentions should resolve to the real name instead of
    the placeholder that came before it.

    `model`/`ollama_url` are OPTIONAL and OFF by default -- when omitted
    (as every existing caller/test does), this function makes zero model
    or network calls, exactly as documented. When both are given (as
    run_entity_extraction does for a real import), every same-head-noun
    descriptor pair the deterministic prefix check
    (find_prefix_synonym_merges, always run regardless) left ambiguous is
    resolved using every resource available, in order: first a free,
    no-key web lookup against real synonym data
    (query_web_descriptor_synonym), then -- only if the web has no answer
    -- one bounded LLM call (classify_descriptor_synonym). See
    find_ambiguous_descriptor_pairs for why this is a real judgment call,
    not something a regex can safely decide on its own. When both are
    given, every remaining discovered LOCATION also gets a chunk-vote
    person/place/thing classification pass (classify_nouns_by_chunk_vote)
    -- see that function's own docstring.
    """
    sentences = _split_sentences(text)
    chapters = detect_chapters(text)
    quote_spans = extract_quotes(text)
    all_entities = detect_named_entities(text)
    self_ids = detect_self_identification(text)
    generic_refs = find_generic_unnamed_references(text)

    person_entities = [e for e in all_entities if e["type"] == "PERSON"]
    location_entities = [e for e in all_entities if e["type"] in _LOCATION_NER_TYPES]

    events: list[tuple[int, str, str]] = []
    for ref in generic_refs:
        events.append((ref["offset"], "mention", ref["phrase"]))
    for ent in person_entities:
        events.append((ent["start"], "mention", ent["text"]))
    for sid in self_ids:
        events.append((sid["offset"], "self_id", sid["name"]))
    events.sort(key=lambda e: e[0])

    ledger = EntityLedger()
    # Whole-text pre-pass, zero: PDF-extraction spelling-variant typos of
    # the SAME real proper name ("Corvin"/"Velerod", "Selarzel"/"Segelen"
    # -- confirmed real on this project's own source book, see
    # find_person_spelling_variant_aliases's own docstring) resolve to
    # whichever spelling is more frequent, before anything else runs.
    for minority_spelling, majority_spelling in find_person_spelling_variant_aliases(person_entities).items():
        ledger.alias_proper_name(minority_spelling, majority_spelling)

    # Whole-text pre-pass: explicit appositive constructions ("the
    # pockmarked man, one of the thugs") tie two otherwise-separately-
    # tracked descriptions to the SAME entity -- applied before any real
    # mention is processed, since EntityLedger.merge's aliasing takes
    # effect regardless of processing order. Confirmed necessary by a
    # real failure in the OTHER direction from the split fix below (see
    # EntityLedger's own docstring): splitting perfectly does nothing to
    # prevent a single character from being wrongly treated as two
    # people once the story starts describing them by a different noun.
    for phrase_a, phrase_b in find_apposition_merges(text):
        ledger.merge(phrase_a, phrase_b)

    # Second whole-text pre-pass: two different modifiers on the SAME head
    # noun ("the pocked man" / "the pockmarked man") with no explicit
    # apposition tying them together, but similar/synonymous enough that
    # they very likely describe one trait, not two people. The cheap,
    # deterministic half (shared-root prefix match) always runs; the
    # judgment-call half only runs when a model was actually supplied --
    # this function still makes zero model calls otherwise, exactly as
    # documented above.
    for phrase_a, phrase_b in find_prefix_synonym_merges(text):
        ledger.merge(phrase_a, phrase_b)
    if model and ollama_url:
        ambiguous_pairs = find_ambiguous_descriptor_pairs(text)
        if ambiguous_pairs:
            import_adventure.print_step(
                f"Resolving {len(ambiguous_pairs)} ambiguous descriptor pair(s) (web lookup, "
                "then bounded LLM fallback)…"
            )
        # Pass 1: the free, no-API-key web lookup resolves some pairs
        # outright (merge immediately, no LLM needed); every pair it
        # DIDN'T resolve needs the bounded local-model fallback, and each
        # of those calls is independent of every other pair's (this loop
        # only ever WRITES to `ledger`, an earlier pair's merge is never
        # read back to inform a later pair's own classification) -- so
        # all the fallback calls are dispatched concurrently via
        # _concurrent_ollama_calls (2026-09-23) instead of one at a time.
        descriptor_template = load_prompt(_DESCRIPTOR_SYNONYM_PROMPT_RELPATH)
        fallback_pairs: list[tuple[str, str]] = []  # (phrase_a, phrase_b)
        fallback_calls: list[tuple[str, dict]] = []
        for phrase_a, phrase_b, head_noun, modifier_a, modifier_b, chunk_a, chunk_b in ambiguous_pairs:
            if query_web_descriptor_synonym(modifier_a, modifier_b):
                ledger.merge(phrase_a, phrase_b)
                continue
            prompt = descriptor_template.format(
                head_noun=head_noun, modifier_a=modifier_a, modifier_b=modifier_b,
                chunk_a=chunk_a, chunk_b=chunk_b,
            )
            fallback_pairs.append((phrase_a, phrase_b))
            fallback_calls.append((
                prompt,
                dict(expect_json=False, temperature=0.1, num_ctx=import_adventure._prompt_ctx(prompt, headroom=128)),
            ))

        for i, raw, exc in import_adventure._concurrent_ollama_calls(model, ollama_url, fallback_calls, label="descriptor pair"):
            phrase_a, phrase_b = fallback_pairs[i]
            import_adventure.print_substep(f"[{i + 1}/{len(fallback_pairs)}] {phrase_a!r} vs {phrase_b!r}")
            if exc is not None:
                continue
            same, _ = _parse_yes_no_response(raw or "", "same", "reason")
            if same:
                ledger.merge(phrase_a, phrase_b)

    surface_forms: dict[str, set[str]] = {}
    mention_chunks: dict[str, set[int]] = {}
    person_mention_counts: dict[str, int] = {}
    phrase_first_offset: dict[str, int] = {}
    canonical_first_offset: dict[str, int] = {}
    order: list[str] = []

    for offset, kind, value in events:
        if kind == "self_id":
            # A same-name dialogue tag on the self-ID's own quote ("'I am
            # Corvin,' said Corvin") is explicit textual confirmation
            # of who's speaking -- when present, skip the blind
            # last-touched-slot promotion below, since it assumes the
            # self-ID follows a reference to the SAME person and can
            # otherwise wrongly merge in whichever different character
            # was mentioned most recently. See
            # self_id_dialogue_tag_name's own docstring for the confirmed
            # real failure this prevents.
            tag_name = self_id_dialogue_tag_name(offset, quote_spans, text)
            if tag_name == value:
                continue
            old_placeholder = ledger.promote(value)
            if old_placeholder is not None and old_placeholder in surface_forms:
                # The placeholder already collected surface forms before
                # this promotion -- fold them onto the real name so its
                # evidence excerpt still includes every earlier mention.
                if value not in surface_forms:
                    surface_forms[value] = set()
                    mention_chunks[value] = set()
                    order.append(value)
                surface_forms[value] |= surface_forms.pop(old_placeholder)
                mention_chunks[value] |= mention_chunks.pop(old_placeholder, set())
                person_mention_counts[value] = person_mention_counts.get(value, 0) + person_mention_counts.pop(old_placeholder, 0)
                canonical_first_offset[value] = min(
                    canonical_first_offset.get(value, offset),
                    canonical_first_offset.pop(old_placeholder, offset),
                )
                order.remove(old_placeholder)
            continue
        canonical = ledger.resolve_reference(value)
        if canonical not in surface_forms:
            surface_forms[canonical] = set()
            mention_chunks[canonical] = set()
            order.append(canonical)
        canonical_first_offset.setdefault(canonical, offset)
        surface_forms[canonical].add(value)
        mention_chunks[canonical].add(_chunk_index_for_offset(offset))
        person_mention_counts[canonical] = person_mention_counts.get(canonical, 0) + 1
        phrase_first_offset.setdefault(value, offset)

    # Prefer a distinctive surface form (a curated visitor synonym, or any
    # modified phrase) over a bare, uninformative gender noun as an
    # entity's own displayed name -- see
    # deterministic_extract._is_bare_generic_gender_phrase. Done as a
    # ONE-TIME rename over the already-finished surface-form sets, not
    # live mid-stream, so it can never fragment one entity's forms across
    # two different keys the way changing what resolve_reference returns
    # mid-loop would. Never touches an entity that was actually promoted
    # to a real name -- self_id handling above already renamed those, so
    # anything still bare here was never promoted, by construction.
    #
    # Among multiple non-bare candidates, prefer whichever appeared
    # EARLIEST in the book (by phrase_first_offset), not an arbitrary
    # alphabetical tie-break -- confirmed real: this book's own text uses
    # "the stranger" (offset 497) well before "the Valish" (offset 1859)
    # for the same not-yet-named protagonist; preferring reading order
    # over alphabetical sort is both more defensible in general (the
    # book's own first choice of words) and, checked directly against
    # this text, lands on the same word a human reference author did.
    for name in list(order):
        if not _is_bare_generic_gender_phrase(name):
            continue
        candidates = [f for f in surface_forms[name] if not _is_bare_generic_gender_phrase(f)]
        better = min(candidates, key=lambda f: phrase_first_offset.get(f, float("inf"))) if candidates else None
        if better is None:
            continue
        idx = order.index(name)
        order[idx] = better
        surface_forms[better] = surface_forms.pop(name)
        mention_chunks[better] = mention_chunks.pop(name, set())
        canonical_first_offset[better] = min(
            canonical_first_offset.get(better, canonical_first_offset.get(name, offset)),
            canonical_first_offset.pop(name, offset),
        )

    people = [(name, surface_forms[name]) for name in order]

    # Royal-/noble-title list members ("King of Temeria, Pontar and
    # Mahaka") are bare enumerations with no independent descriptive
    # content of their own -- suppressed as their own NPC candidate only
    # when their ONLY mention in the whole text is inside such a
    # construction (a name that's ALSO genuinely, separately mentioned
    # elsewhere keeps its real NPC entry). Person-side counterpart of the
    # LOCATION-side filter below -- confirmed real that spaCy tags
    # different list members inconsistently (a location type for some,
    # PERSON for others) even within the exact same sentence, so both
    # sides need the same suppression. See
    # find_title_list_territory_names's own docstring for the confirmed
    # real fabrication this prevents.
    title_list_names_lower = {n.lower() for n in find_title_list_territory_names(text)}
    if title_list_names_lower:
        people = [
            (name, forms) for name, forms in people
            if not (name.lower() in title_list_names_lower and person_mention_counts.get(name, 0) == 1)
        ]

    location_surface_forms: dict[str, set[str]] = {}
    location_order: list[str] = []
    location_mentions: list[tuple[int, str]] = []
    for ent in location_entities:
        key = ent["text"]
        existing = next((k for k in location_order if k.lower() == key.lower()), None)
        if existing is None:
            location_surface_forms[key] = {key}
            location_order.append(key)
            location_mentions.append((ent["start"], key))
        else:
            location_surface_forms[existing].add(key)
            location_mentions.append((ent["start"], existing))
    location_mentions.sort(key=lambda m: m[0])
    locations = [(name, location_surface_forms[name]) for name in location_order]

    # Cross-contamination guard: a name that's ALSO a confirmed person
    # (some of its own mentions tagged PERSON, others separately
    # mistagged as a location type) must never additionally appear as
    # its own location -- confirmed real: "Ulorric," a real named
    # character, showed up as both an NPC and a location in the same
    # real import. Person wins; a location entry is dropped if its name
    # matches any people canonical name or surface form, case-insensitive
    # -- OR matches one once a leading royal/noble title is stripped
    # ("King Vizimir" -> "Vizimir"). Confirmed real: spaCy tagged "King
    # Vizimir" as its own separate, wrongly-typed location entity,
    # distinct from (and in addition to) the correctly-PERSON-tagged bare
    # "Vizimir" mentions elsewhere in the same text -- an exact-match-only
    # guard never catches a title-decorated duplicate like this. See
    # strip_royal_title_prefix's own docstring.
    people_names_lower = {name.lower() for name, _ in people}
    for _name, forms in people:
        people_names_lower.update(f.lower() for f in forms)

    def _is_person_location(name: str) -> bool:
        if name.lower() in people_names_lower:
            return True
        stripped = strip_royal_title_prefix(name)
        return stripped is not None and stripped.lower() in people_names_lower

    locations = [(name, forms) for name, forms in locations if not _is_person_location(name)]
    location_mentions = [(off, name) for off, name in location_mentions if not _is_person_location(name)]

    # Royal-/noble-title list members -- LOCATION-side counterpart of the
    # NPC-side filter above (same title_list_names_lower, computed once);
    # see that filter's own comment and find_title_list_territory_names's
    # docstring for why and what this prevents.
    if title_list_names_lower:
        location_mention_counts = Counter(name for _, name in location_mentions)
        locations = [
            (name, forms) for name, forms in locations
            if not (name.lower() in title_list_names_lower and location_mention_counts[name] == 1)
        ]
        location_mentions = [
            (off, name) for off, name in location_mentions
            if not (name.lower() in title_list_names_lower and location_mention_counts[name] == 1)
        ]

    # Rhetorical-identity-question guard: a location whose ONLY mention in
    # the whole text is a mocking "A Magician?"-shaped taunt inside quoted
    # dialogue is describing a role someone might BE, not a physical
    # place -- confirmed real, see mention_is_rhetorical_identity_question's
    # own docstring. Scoped to single-mention locations only, same
    # restriction as the royal-title filter above: a location genuinely
    # described multiple times has much stronger support and shouldn't be
    # dropped just because ONE of its mentions happens to also read this
    # way.
    rhetorical_mention_counts = Counter(name for _, name in location_mentions)
    rhetorical_names = {
        ent["text"] for ent in location_entities
        if rhetorical_mention_counts.get(ent["text"], 0) == 1
        and mention_is_rhetorical_identity_question(ent, text, quote_spans)
    }
    if rhetorical_names:
        locations = [(name, forms) for name, forms in locations if name not in rhetorical_names]
        location_mentions = [(off, name) for off, name in location_mentions if name not in rhetorical_names]

    # Person/place/thing chunk-vote classification (opt-in, same
    # model-given gate as the ambiguous-descriptor-pair resolution
    # above) -- a broader safety net after the narrow deterministic
    # filters just above, which each catch one specific real failure
    # shape but don't generalize to every way a book can phrase
    # "mentioned, not visited". See classify_nouns_by_chunk_vote's own
    # docstring for why chunk-accumulated LLM votes are used instead of
    # another regex, and PROOFREAD_LOOP_LOG.md for the confirmed real
    # locations (Rivia, Harrow Gate, Novigrad, Redania) this catches
    # that no filter above does. Scoped to LOCATIONS only, not people --
    # every confirmed real failure this loop has found is a location
    # that shouldn't be one; there's no confirmed real case yet of a
    # genuine PERSON needing this same correction, and speculatively
    # dropping/reclassifying already-confirmed people on noisy vote
    # signal risks silently losing a real NPC for no evidenced reason.
    if model and ollama_url and locations:
        location_votes = classify_nouns_by_chunk_vote(text, locations, model, ollama_url)
        if location_votes:
            people_names_lower = {n.lower() for n, _ in people}
            promoted = [
                (name, forms) for name, forms in locations
                if location_votes.get(name) == "person" and name.lower() not in people_names_lower
            ]
            people = people + promoted
            keep_as_location = {
                name for name, _ in locations
                if location_votes.get(name, "place") == "place"
            }
            locations = [(name, forms) for name, forms in locations if name in keep_as_location]
            location_mentions = [
                (off, name) for off, name in location_mentions if name in keep_as_location
            ]

    return {
        "chapters": chapters,
        "quotes": quote_spans,
        "person_entities": person_entities,
        "people": people,
        "locations": locations,
        "mention_chunks": mention_chunks,
        "canonical_first_offset": canonical_first_offset,
        "location_mentions": location_mentions,
    }


def _nearest_location_for_offset(offset: int, location_mentions: list[tuple[int, str]]) -> str:
    """Which location was most recently mentioned AT OR BEFORE `offset`,
    given `location_mentions` (a list of (offset, canonical_name), any
    order) -- the natural "where is this NPC/quote/encounter" reading,
    matching how a reader tracks "the current scene" while reading
    forward through prose. Falls back to the NEAREST following mention if
    nothing precedes (an entity introduced before any location has been
    mentioned yet in the whole text). Returns "" if there are no location
    mentions at all.
    """
    if not location_mentions:
        return ""
    ordered = sorted(location_mentions, key=lambda m: m[0])
    preceding = None
    for loc_offset, name in ordered:
        if loc_offset <= offset:
            preceding = name
        else:
            return preceding if preceding is not None else name
    return preceding


def summarize_entity(
    entity_name: str,
    entity_type: str,
    evidence: str,
    model: str,
    ollama_url: str,
    debug: dict[str, str] | None = None,
) -> dict[str, str]:
    """ONE bounded LLM call: phrase a profile for `entity_name` from ONLY
    `evidence` (see build_evidence_excerpt). Never asked to decide who
    exists or search a whole chunk -- only to summarize what's already
    been found. Returns the parsed field dict; any field the model
    omitted is simply absent, not defaulted here (callers decide fallback
    behavior).

    `debug`, if given a dict, gets `debug["raw"]` set to the unparsed LLM
    response as a side effect -- purely for run_entity_extraction's
    optional trace-writing (see write_extraction_trace), never used by
    this function itself. Confirmed real and needed: with no persisted
    record of a bounded call's raw response anywhere, diagnosing why one
    entity's fields came back blank required writing a one-off
    throwaway script to re-run the call by hand -- not something anyone
    else could repeat or inspect after the fact.
    """
    template = load_prompt(_PROMPT_RELPATH)
    prompt = template.format(entity_name=entity_name, entity_type=entity_type, evidence=evidence)
    raw = import_adventure.ollama_generate(
        prompt, model, ollama_url,
        expect_json=False,
        temperature=0.1,
        num_ctx=import_adventure._prompt_ctx(prompt, headroom=512),
    )
    if debug is not None:
        debug["raw"] = raw or ""
    return _parse_entity_response(raw or "", entity_type)


_PERSON_FIELDS = ("personality", "goals", "secrets")
_LOCATION_FIELDS = ("description", "dm_notes")


def _clean_response_key(key: str) -> str:
    """Normalizes a "key: value" line's key for comparison against an
    expected field name -- strips whitespace, lowercases, and strips
    markdown bold/italic/heading/blockquote markers. Confirmed real and
    severe: a real bounded call's response, "**Personality:** He is an
    outsider with a black coat...", is a perfectly good, grounded answer
    -- but the literal key after only strip()+lower() is "**personality",
    which never matches the expected bare "personality", so EVERY field
    in that response was silently discarded, leaving an NPC's
    personality/goals/secrets completely blank despite the model having
    answered correctly. Shared by every bounded-call response parser in
    this module (_parse_entity_response, _parse_yes_no_response,
    _parse_quest_response) -- markdown-formatted labels are an entirely
    ordinary LLM habit, not specific to one prompt or one field.
    """
    return key.strip().lower().strip("*_# ")


def _clean_response_value(value: str) -> str:
    """Strips a leading markdown marker left over from a bold/italic
    LABEL ("**Personality:** the value" -> value starts as "** the
    value") -- see _clean_response_key's own docstring for why this
    matters."""
    return value.strip().lstrip("*_").strip()


def _parse_entity_response(raw: str, entity_type: str) -> dict[str, str]:
    allowed = _PERSON_FIELDS if entity_type == "person" else _LOCATION_FIELDS
    fields: dict[str, str] = {}
    for line in raw.splitlines():
        if ":" not in line:
            continue
        key, _, value = line.partition(":")
        key = _clean_response_key(key)
        if key in allowed:
            fields[key] = _clean_response_value(value)
    return fields


def _strip_flagged_content(fields: dict[str, str], flagged: list[str]) -> dict[str, str]:
    """Blank out (never guess a fix for) any field whose text contains a
    phrase the grounding check flagged against this entity's OWN small
    evidence excerpt -- a much tighter, more reliable signal here than
    the same check run against a whole chunk (see module docstring)."""
    if not flagged:
        return fields
    cleaned = dict(fields)
    for key, value in fields.items():
        if any(phrase in value for phrase in flagged):
            cleaned[key] = ""
    return cleaned


def _parse_yes_no_response(raw: str, flag_key: str, detail_key: str) -> tuple[bool, str]:
    """Parses a 2-line "flag_key: yes/no" + "detail_key: ..." response --
    used by both classify_lore_candidate and classify_encounter_candidate.
    Fails toward (False, "") on anything unparseable: an empty/garbled
    response must never be interpreted as a "yes", since "skip" is always
    the safe default here (both prompts state this bias explicitly).
    """
    flag = False
    detail = ""
    for line in raw.splitlines():
        if ":" not in line:
            continue
        key, _, value = line.partition(":")
        key = _clean_response_key(key)
        value = _clean_response_value(value)
        if key == flag_key:
            flag = value.lower().startswith("y")
        elif key == detail_key:
            detail = value
    if not flag or detail.strip().lower() in ("", "n/a", "none"):
        return False, ""
    return True, detail


def classify_lore_candidate(
    passage: str, model: str, ollama_url: str, debug: dict[str, str] | None = None
) -> dict[str, str] | None:
    """ONE bounded LLM call: judge whether `passage` (already flagged
    deterministically -- see deterministic_extract.flag_lore_candidates)
    is genuine backstory/worldbuilding, per the same bar
    story_chunk_extract.txt already documents. Returns {"value": str,
    "title": str} if yes, None if no (or unparseable) -- never invents a
    lore entry from a bad parse. `title` may be "" if the model's
    response didn't include a parseable one (a real, if rare, format
    drift) -- callers must fall back to a deterministic title in that
    case, never crash on a missing key. `debug`, if given a dict, gets
    `debug["raw"]` set to the unparsed LLM response -- see
    summarize_entity's own docstring for why.

    `title` exists as its own field, distinct from `value`, because the
    previous design had no title at all -- the rendered module derived
    one by truncating `value` itself at a word boundary and slugifying
    it, which produces a technically-clean but genuinely awkward result
    ("**Addas Incestuous Relationship Resulted:**" immediately followed
    by that exact sentence spelled out in full) -- confirmed real,
    flagged by an LLM proofread pass as reading like a redundant
    restatement rather than a real heading, the same category of problem
    the quest `name:` field (prompts/importer/quest_phrase.txt) was
    already added to solve for quests.
    """
    template = load_prompt(_LORE_PROMPT_RELPATH)
    prompt = template.format(passage=passage)
    raw = import_adventure.ollama_generate(
        prompt, model, ollama_url,
        expect_json=False, temperature=0.1,
        num_ctx=import_adventure._prompt_ctx(prompt, headroom=256),
    )
    if debug is not None:
        debug["raw"] = raw or ""
    return _parse_lore_classify_response(raw or "")


def _parse_lore_classify_response(raw: str) -> dict[str, str] | None:
    """Parses classify_lore_candidate's own response shape -- split out
    (2026-09-23) so run_entity_extraction's lore loop can dispatch every
    candidate's call concurrently via _concurrent_ollama_calls while still
    sharing this exact parsing logic with the single-item function above,
    which keeps its own tested signature unchanged."""
    is_lore, value = _parse_yes_no_response(raw, "lore", "value")
    if not is_lore:
        return None
    title = ""
    for line in raw.splitlines():
        if ":" not in line:
            continue
        key, _, line_value = line.partition(":")
        if _clean_response_key(key) == "title":
            title = _clean_response_value(line_value)
            break
    if title.lower() in ("", "n/a", "none"):
        title = ""
    return {"value": value, "title": title}


def classify_encounter_candidate(
    passage: str, model: str, ollama_url: str, debug: dict[str, str] | None = None
) -> dict[str, str] | None:
    """ONE bounded LLM call: judge whether `passage` (already flagged
    deterministically -- see deterministic_extract.flag_encounter_candidates)
    depicts a genuine, sustained ENCOUNTER, per story_chunk_extract.txt's
    own strict bar and exclusion list (animal hunts, play-fights, single
    blows, rumors, ...). Returns {"behavior": str} if yes, None if no.
    `debug`, if given a dict, gets `debug["raw"]` set to the unparsed LLM
    response -- see summarize_entity's own docstring for why.
    """
    template = load_prompt(_ENCOUNTER_PROMPT_RELPATH)
    prompt = template.format(passage=passage)
    raw = import_adventure.ollama_generate(
        prompt, model, ollama_url,
        expect_json=False, temperature=0.1,
        num_ctx=import_adventure._prompt_ctx(prompt, headroom=256),
    )
    if debug is not None:
        debug["raw"] = raw or ""
    is_encounter, behavior = _parse_yes_no_response(raw or "", "encounter", "behavior")
    return {"behavior": behavior} if is_encounter else None


_DATAMUSE_TIMEOUT_SECONDS = 5


def query_web_descriptor_synonym(modifier_a: str, modifier_b: str) -> bool:
    """Real-world lexical resource, tried BEFORE the local-model fallback
    (classify_descriptor_synonym) -- queries the free, no-API-key Datamuse
    word-relations API (https://www.datamuse.com/api/) for modifier_a's
    known synonyms and checks whether modifier_b is among them. Confirmed
    real against this project's own motivating example: querying "pocked"
    returns "pockmarked" as a direct WordNet synonym relation, and vice
    versa -- this is genuine external evidence, not a guess.

    Only single-word modifiers are looked up (Datamuse's rel_syn relation
    is a single-word lookup; a multi-word descriptive phrase has no
    meaningful query here) -- returns False immediately for anything
    else, same as any lookup failure. NEVER raises: a network error,
    timeout, or malformed response degrades to "inconclusive" (False),
    the same fail-toward-caution bias as classify_descriptor_synonym --
    the caller falls back to the bounded LLM judgment call rather than
    ever silently skipping the pair because the network happened to be
    unavailable.
    """
    if not modifier_a.strip() or not modifier_b.strip():
        return False
    if " " in modifier_a.strip() or " " in modifier_b.strip():
        return False
    try:
        url = f"https://api.datamuse.com/words?rel_syn={urllib.parse.quote(modifier_a.strip())}&max=25"
        req = urllib.request.Request(url, headers={"User-Agent": "DND_LLM-import-tool/1.0"})
        with urllib.request.urlopen(req, timeout=_DATAMUSE_TIMEOUT_SECONDS) as resp:
            results = json.loads(resp.read().decode("utf-8"))
        synonyms = {entry["word"].lower() for entry in results if "word" in entry}
        return modifier_b.strip().lower() in synonyms
    except Exception:
        return False


def classify_descriptor_synonym(
    head_noun: str, modifier_a: str, modifier_b: str,
    chunk_a: int, chunk_b: int, model: str, ollama_url: str,
) -> bool:
    """ONE bounded LLM call: judge whether two different descriptive
    modifiers applied to the same head noun (e.g. "pocked" / "pockmarked"
    both modifying "man") most likely describe the SAME underlying trait --
    and therefore probably the same person -- rather than two different
    people who both happen to be an unnamed "<head_noun>".

    Only ever invoked for pairs deterministic_extract.find_ambiguous_descriptor_pairs
    already flagged as sharing a head noun but NOT confidently the same
    root (see find_prefix_synonym_merges, which handles the cheap,
    deterministic cases first) -- never asked to search text or invent
    anything, purely a same/different judgment on two words handed to it
    directly, now WITH `chunk_a`/`chunk_b` (each phrase's coarse
    "roughly where in the book" position, see
    deterministic_extract._chunk_index_for_offset) given as extra
    context -- the model is free to weigh how far apart they are however
    it judges appropriate; this deliberately does not assert a directional
    rule about what proximity means, since that isn't something this
    project has actually verified either way. Fails toward "different"
    (False) on anything unparseable, same bias as
    classify_lore_candidate/classify_encounter_candidate: a missed merge
    leaves two NPCs instead of one (annoying, easily spotted and fixed by
    hand); a wrong merge erases a real character entirely.
    """
    template = load_prompt(_DESCRIPTOR_SYNONYM_PROMPT_RELPATH)
    prompt = template.format(
        head_noun=head_noun, modifier_a=modifier_a, modifier_b=modifier_b,
        chunk_a=chunk_a, chunk_b=chunk_b,
    )
    raw = import_adventure.ollama_generate(
        prompt, model, ollama_url,
        expect_json=False, temperature=0.1,
        num_ctx=import_adventure._prompt_ctx(prompt, headroom=128),
    )
    same, _ = _parse_yes_no_response(raw or "", "same", "reason")
    return same


_NOUN_VOTE_TYPES = ("person", "place", "thing")


def classify_nouns_by_chunk_vote(
    text: str,
    candidates: list[tuple[str, set[str]]],
    model: str,
    ollama_url: str,
    chunk_size: int = 3_500,
) -> dict[str, str]:
    """Classify each of `candidates` (discover_entities's own
    `[(canonical_name, surface_forms), ...]` shape) as "person", "place",
    or "thing" -- a broader safety net after this project's narrow
    deterministic filters (title/kinship apposition, royal-title lists,
    rhetorical-identity questions), which each catch ONE specific real
    failure shape but don't generalize. Confirmed real against this
    project's own source book: "Rivia", "Harrow Gate", "Novigrad", and
    "Redania" are all genuine GPE-tagged spans with real supporting
    evidence, yet NONE of them are ever actually depicted as a place
    anyone stands in -- each is only ever someone's stated origin, a
    title, or a place described from a distance. No single regex safely
    covers every way a book can phrase "mentioned, not visited" -- this
    asks a model instead.

    Deliberately NOT one whole-book call (that's the exact free-form
    "read this and decide" task shape that made every model tested for
    this project's own extraction hallucinate -- see this module's own
    top docstring) and NOT one call per candidate (a single mention, read
    in isolation, is a weak signal -- a name introduced by title in one
    paragraph can read differently the very next one). Instead: the text
    is split into chunks (reusing import_adventure.chunk_text, so this
    is the same natural reading order every other chunked pass in this
    project uses), and for each chunk, ONLY the candidates a deterministic
    word-boundary check confirms actually appear in that chunk's own text
    are sent for classification -- one bounded call per chunk, never
    per-candidate, and the model is never asked to search for anything,
    only to classify names already placed in front of it. Every chunk a
    candidate appears in casts one vote; the majority across all its
    votes is the final answer, so one ambiguous or oddly-phrased mention
    can never flip a well-established character or place on its own.

    Returns a name -> type mapping. A candidate with NO valid vote at all
    (never actually matched inside any chunk facing a working LLM call,
    or every response for its chunks failed to parse) is simply ABSENT
    from the returned dict -- callers must treat a missing key as "no
    information", never as an implicit "thing", so a run where every
    LLM call happens to fail can never silently delete every candidate.
    """
    if not candidates:
        return {}

    name_by_lower = {name.lower(): name for name, _ in candidates}
    patterns: dict[str, list[re.Pattern[str]]] = {
        name: [re.compile(r"\b" + re.escape(sf) + r"\b", re.IGNORECASE) for sf in (forms | {name}) if sf.strip()]
        for name, forms in candidates
    }
    votes: dict[str, Counter[str]] = {name: Counter() for name, _ in candidates}
    template = load_prompt(_NOUN_CLASSIFY_CHUNK_PROMPT_RELPATH)

    # This scans the WHOLE book chunk by chunk (same chunk_text() split as
    # the main extraction pass) but, before this, printed nothing at all
    # between "Classifying discovered locations…" and the final drop
    # count -- on a full novel that's the same multi-minute silent stretch
    # print_step's own docstring elsewhere in this file warns about,
    # except this one had no per-chunk lines whatsoever, not even for the
    # chunks that actually trigger a bounded call. Mirrors run_chunked_
    # extraction's own "Chunk i/total" numbering so this pass reads as
    # the same kind of progress, not a different, quieter one.
    all_chunks = import_adventure.chunk_text(text, chunk_size=chunk_size)
    total_chunks = len(all_chunks)
    failed = 0
    import_adventure.print_step(
        f"Scanning {total_chunks} chunk(s) for {len(candidates)} candidate name(s) "
        "(one bounded call per chunk that actually contains one)…"
    )

    # Two-pass dispatch (2026-09-22): find which chunks actually contain a
    # candidate first (deterministic, no LLM), then run every resulting
    # call through _concurrent_ollama_calls -- the same bounded-sliding-
    # window helper run_chunked_extraction's own loop and several other
    # one-call-per-item passes in import_adventure.py already use (see
    # that function's own docstring: "the many OTHER one-call-per-item
    # enrichment loops... can get the same real throughput against a
    # load-balanced model"). This loop was calling ollama_generate directly
    # in a plain sequential for-loop -- one connection at a time regardless
    # of how many backend instances `model` load-balances across -- simply
    # because it lives in this separate module rather than
    # import_adventure.py itself, not for any correctness reason; each
    # chunk's classification call has no dependency on any other chunk's
    # (votes are only tallied afterward), so it's exactly the shape
    # _concurrent_ollama_calls exists for.
    eligible_idx: list[int] = []
    eligible_present: list[list[str]] = []
    calls: list[tuple[str, dict]] = []
    for idx, chunk in enumerate(all_chunks, start=1):
        present = [name for name, pats in patterns.items() if any(p.search(chunk) for p in pats)]
        if not present:
            continue
        eligible_idx.append(idx)
        eligible_present.append(present)
        prompt = template.format(chunk_text=chunk, candidate_list="\n".join(present))
        calls.append((
            prompt,
            dict(expect_json=False, temperature=0.1,
                 num_ctx=import_adventure._prompt_ctx(prompt, headroom=256)),
        ))
    relevant = len(calls)

    # Applied in original chunk order (_concurrent_ollama_calls' own
    # guarantee), so this print/vote-tally logic is unchanged from the old
    # sequential loop -- only where the network call itself happens moved.
    for i, raw, exc in import_adventure._concurrent_ollama_calls(model, ollama_url, calls, label="passage"):
        idx = eligible_idx[i]
        present = eligible_present[i]
        names_shown = ", ".join(present[:3]) + (f", +{len(present) - 3} more" if len(present) > 3 else "")
        import_adventure.print_substep(f"Chunk {idx}/{total_chunks}  ({names_shown})…")
        if exc is not None:
            failed += 1
            import_adventure.print_warn(f"  chunk {idx}/{total_chunks} classification call failed: {exc}")
            continue
        for line in (raw or "").splitlines():
            if ":" not in line:
                continue
            raw_name, _, raw_type = line.partition(":")
            resolved = name_by_lower.get(raw_name.strip().strip("*_ ").lower())
            vote_type = raw_type.strip().lower()
            if resolved and vote_type in _NOUN_VOTE_TYPES:
                votes[resolved][vote_type] += 1

    result = {
        name: counter.most_common(1)[0][0]
        for name, counter in votes.items()
        if counter
    }
    unvoted = len(candidates) - len(result)
    import_adventure.print_step(
        f"Classification scan complete — {relevant}/{total_chunks} chunk(s) contained a "
        f"candidate, {len(result)}/{len(candidates)} candidate(s) got a vote"
        + (f", {failed} chunk call(s) failed" if failed else "")
        + (f", {unvoted} candidate(s) never matched (kept by default)" if unvoted else "")
    )
    return result


def _entities_mentioned(
    passage: str, name_forms: list[tuple[str, set[str]]]
) -> set[str]:
    """Which of the already-discovered canonical entities (people and
    locations both) appear in `passage` -- the deterministic signal
    cluster_events unions events on. Checked against EVERY known surface
    form of each entity, case-insensitively, not just its bare canonical
    name -- confirmed real and needed: a real climactic fight scene
    refers to Alden throughout only as "the hunter"/"he"/"him", never
    once by the literal string "Alden", so a canonical-name-only check
    found zero shared entities across 9 consecutive real fight-beat
    events in the same chapter, and cluster_events (which requires a
    shared entity AND the same chapter to merge two events) left every
    one of them as its own single-stage quest -- 9 separate "quests" for
    what's really one fight. "the hunter" is already a tracked surface
    form of Alden (see EntityLedger / find_generic_unnamed_references),
    so checking forms instead of just the canonical name catches this
    directly with no new detection logic -- the data was already being
    collected by discover_entities and then discarded before reaching
    here. `name_forms` is discovered["people"]/["locations"]'s own
    `[(canonical_name, surface_forms), ...]` shape; the returned set
    always contains canonical names, never a raw surface form, so two
    events mentioning the same entity by different epithets still union
    on one shared key rather than looking unrelated.
    """
    passage_lower = passage.lower()
    mentioned: set[str] = set()
    for canonical_name, forms in name_forms:
        candidates = forms | {canonical_name}
        if any(form.lower() in passage_lower for form in candidates):
            mentioned.add(canonical_name)
    return mentioned


def _chapter_for_offset(offset: int, chapters: list[dict[str, Any]]) -> str | None:
    """Which chapter (from detect_chapters's own {"title", "offset"}
    list) `offset` falls within -- the most recent chapter heading at or
    before that position. None if the offset precedes every chapter
    heading (or the book has none at all)."""
    current: str | None = None
    for ch in chapters:
        if ch["offset"] <= offset:
            current = ch["title"]
        else:
            break
    return current


def build_significant_events(
    lore_events: list[dict[str, Any]],
    encounter_events: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Merge and chronologically order the QUEST-worthy events collected
    during run_entity_extraction's LORE/ENCOUNTER passes (each already
    tagged with its own entities/chapter/offset at collection time -- see
    run_entity_extraction, which builds these alongside the confirmed
    lore/encounters output rather than trying to re-derive them
    afterward, since a candidate that got dropped as unconfirmed or
    fabricated must never resurface here).
    """
    events = list(lore_events) + list(encounter_events)
    events.sort(key=lambda e: e["offset"])
    return events


def cluster_events(
    events: list[dict[str, Any]],
    chapters: list[dict[str, Any]] | None = None,
) -> list[list[dict[str, Any]]]:
    """Non-LLM clustering of significant events into quest-sized groups:
    two events merge only if they BOTH (a) share at least one
    already-discovered entity name AND (b) fall in the exact same
    chapter. An event that merges with nothing stays its own
    single-stage quest, which is a real, honest, "measurably better than
    today's fragmentation" result, not a failure -- see this plan's own
    explicit caveat on Phase 5.

    Same-chapter stands in for the plan's own "location-chain proximity"
    half of this criterion, which Phase 3 deferred (no real location-
    chain graph exists yet) -- a legitimate proxy specifically because
    this project's own source material's chapters correspond to distinct
    scenes/locations (Chapter I is the tavern, II the castellan's
    chambers, III the throne room, ...), not an arbitrary substitute.

    **Both conditions are required, not "entity overlap alone", because
    that alone was confirmed insufficient against real book text**: 34 of
    51 real significant events collapsed into one mega-cluster under
    entity-overlap-only clustering. This was NOT one single ubiquitous
    entity dominating (excluding just the most-common name, e.g. the
    protagonist, didn't fix it -- no entity even reached a bare majority
    of events). It was a small-world TRANSITIVE effect across MANY
    separately-common entities: event A shares the protagonist with B, B
    shares Corvin with C, C shares Ivardra with D, and so on, chaining a
    small, richly-interconnected cast into one component despite no
    pairwise share being individually suspicious.

    **Exact same chapter, not "adjacent", because adjacency was ALSO
    confirmed insufficient**: a first attempt required chapter-adjacency
    (same or neighboring chapter) instead, which reduced the mega-cluster
    from 34 to 33 events -- essentially unchanged, because union-find's
    transitivity still bridges I-II, II-III, III-IV, IV-V pairwise into
    one component spanning the WHOLE book, even though chapters I and V
    are never themselves adjacent or directly merged. Bounding to the
    exact same chapter is what actually caps a cluster's size (provably,
    not just empirically) at one chapter's worth of events -- re-verified
    against the same real text: the same 51 events now produce a largest
    cluster of 16 (within one long, single-scene chapter of backstory
    exposition -- a legitimately large but real single scene, not a
    cross-book merge), down from 34.

    `chapters` should be detect_chapters's own {"title","offset"} list,
    in book order (order itself isn't actually used by the same-chapter
    check, but is accepted in this shape for symmetry with
    _chapter_for_offset and so a future adjacency-aware refinement has it
    on hand). `chapters=None` or `[]` (no chapter data at all) disables
    the chapter requirement entirely, falling back to entity-overlap
    alone -- better to slightly over-merge than to apply a constraint
    with zero real data behind it.

    A THIRD pass after the entity-overlap union above chains any event
    with an EMPTY entity set to its nearest same-chapter chronological
    neighbor (see the inline comment below) -- entity overlap alone can
    never catch a bare-pronoun-only action beat ("She swiped him across
    the neck..."), no matter how obviously it continues the immediately
    surrounding scene.

    Returned clusters -- and each cluster's own events -- are in
    chronological (source-text offset) order; phrase_quest is never
    asked to reorder them.
    """
    n = len(events)
    if n == 0:
        return []
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    has_chapter_data = bool(chapters)

    def same_chapter(a: str | None, b: str | None) -> bool:
        if not has_chapter_data:
            return True  # no chapter data at all -- don't apply this constraint
        return a == b and a is not None

    for i in range(n):
        for j in range(i + 1, n):
            if events[i]["entities"] & events[j]["entities"] and same_chapter(events[i]["chapter"], events[j]["chapter"]):
                union(i, j)

    # Empty-entity chaining: an event that mentions NO already-discovered
    # entity at all (bare pronouns only -- "She swiped him across the neck
    # with her talons") carries no entity-overlap signal, so the check
    # above can never merge it with anything -- even when it's plainly the
    # very next beat of the SAME scene as its immediate chronological
    # neighbor. Chain it to whichever same-chapter neighbor (the
    # immediately preceding or following event by raw text offset) is
    # closer. Confirmed real and needed: this project's own source book
    # has 18 of 81 real significant events with zero tracked entities,
    # almost entirely bare-pronoun action beats in the middle of an
    # ongoing fight/conversation where the participants are never renamed.
    # Verified against the whole real book: every one of the resulting
    # chained pairs reads as a genuinely continuous beat of its neighbor's
    # scene, not an unrelated merge, and the largest resulting cluster
    # stayed bounded (not a return to the mega-cluster failure mode the
    # same-chapter constraint above exists to prevent).
    order = sorted(range(n), key=lambda i: events[i]["offset"])
    for pos, i in enumerate(order):
        if events[i]["entities"]:
            continue
        candidates = []
        if pos > 0:
            candidates.append(order[pos - 1])
        if pos < len(order) - 1:
            candidates.append(order[pos + 1])
        candidates = [
            j for j in candidates
            if same_chapter(events[i]["chapter"], events[j]["chapter"])
        ]
        if candidates:
            nearest = min(candidates, key=lambda j: abs(events[j]["offset"] - events[i]["offset"]))
            union(i, nearest)

    groups: dict[int, list[dict[str, Any]]] = {}
    for i, event in enumerate(events):
        groups.setdefault(find(i), []).append(event)

    clusters = list(groups.values())
    for cluster in clusters:
        cluster.sort(key=lambda e: e["offset"])
    clusters.sort(key=lambda c: c[0]["offset"])
    return clusters


_STAGE_KEY_RE = re.compile(r"^stage_(\d+)$")


def _parse_quest_response(raw: str, cluster: list[dict[str, Any]]) -> dict[str, Any] | None:
    name = ""
    description = ""
    stages: dict[int, str] = {}
    for line in raw.splitlines():
        if ":" not in line:
            continue
        key, _, value = line.partition(":")
        key = _clean_response_key(key)
        value = _clean_response_value(value)
        if key == "name":
            name = value
            continue
        if key == "description":
            description = value
            continue
        m = _STAGE_KEY_RE.match(key)
        if m:
            stages[int(m.group(1))] = value

    if not stages:
        return None

    stage_dicts: list[dict[str, Any]] = []
    for order, idx in enumerate(sorted(stages), start=1):
        event = cluster[idx - 1] if 0 <= idx - 1 < len(cluster) else None
        stage_dicts.append({
            "description": stages[idx],
            "chapter": event["chapter"] if event else None,
            "order": order,
        })
    return {"name": name, "description": description, "stages": stage_dicts}


def _fallback_quest_name(description: str, limit: int = 60) -> str:
    """Word-boundary-aware truncation for the rare case phrase_quest's own
    response has no usable `name` line -- never used when the model
    actually answers the `name` field (quest_phrase.txt asks for one
    explicitly), only as a safety net so a quest still gets SOME short
    name instead of falling back to the bare word "Quest". Cuts at the
    last whitespace before `limit`, never mid-word, and marks a real cut
    with an ellipsis so it reads as a fragment, not a bug. Confirmed real
    and worth guarding against: the previous behavior, a bare
    `description[:60]` with no word-boundary awareness, produced every
    quest's "Objectives" bullet in a real paper-module render cut off
    mid-word ("...escalating tensions and potentially l") -- see
    PHRASING_LOOP_LOG.md.
    """
    text = (description or "").strip()
    if not text:
        return "Quest"
    if len(text) <= limit:
        return text.rstrip(".")
    cut = text[:limit].rsplit(" ", 1)[0]
    return (cut or text[:limit]).rstrip(".") + "…"


def _lore_key_seed(value: str, limit: int = 40) -> str:
    """Word-boundary-aware truncation for the text handed to `slugify()`
    when building a lore entry's `key` -- never mid-word, same shape as
    _fallback_quest_name above. `key` is a real functional identifier
    (app/world/reactions.py's `reveal_lore` action matches on it, as does
    tools/reconcile_campaign.py), not display prose -- but
    app/core/module_document.py's `_render_lore` Title-Cases it directly
    as the section's display heading, so a mid-word slice lands straight
    in the rendered module. Confirmed real: a bare `value[:40]` produced
    "A Proclamation Offers A Three Thousand O:" in a real generated
    module -- the trailing "O" is what's left of "Oren", the in-fiction
    currency.
    """
    text = (value or "").strip()
    if len(text) <= limit:
        return text
    cut = text[:limit].rsplit(" ", 1)[0]
    return cut or text[:limit]


def phrase_quest(
    cluster: list[dict[str, Any]], model: str, ollama_url: str, debug: dict[str, str] | None = None
) -> dict[str, Any] | None:
    """ONE bounded LLM call per cluster: phrase a quest description and
    per-stage text from an ALREADY-FIXED, ALREADY-ORDERED list of real
    events (see build_significant_events/cluster_events) -- never asked
    to decide which events belong together or what order they occur in,
    only to word them. Returns None if the response can't be parsed into
    at least one stage -- fails toward skipping this cluster, never
    toward inventing quest content from a bad parse. `debug`, if given a
    dict, gets `debug["raw"]` set to the unparsed LLM response -- see
    summarize_entity's own docstring for why.
    """
    events_text = "\n".join(f"{i + 1}. {e['summary']}" for i, e in enumerate(cluster))
    template = load_prompt(_QUEST_PROMPT_RELPATH)
    prompt = template.format(events=events_text)
    raw = import_adventure.ollama_generate(
        prompt, model, ollama_url,
        expect_json=False, temperature=0.1,
        num_ctx=import_adventure._prompt_ctx(prompt, headroom=512),
    )
    if debug is not None:
        debug["raw"] = raw or ""
    return _parse_quest_response(raw or "", cluster)


def run_entity_extraction(
    text: str,
    model: str,
    ollama_url: str,
    trace: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """The Phase 3-5 orchestrator: discover entities and LORE/ENCOUNTER
    candidates deterministically, make one bounded, grounding-checked
    (where the checker supports it -- see below) LLM call per entity or
    candidate, then cluster the confirmed LORE/ENCOUNTER events into
    quests (shared-entity overlap only, not a model call) and phrase each
    cluster with one final bounded call. Returns a dict shaped like
    _parse_chunk_markdown's output (tools/import_adventure.py) so the
    rest of the pipeline -- _merge_extracts, validate_and_fix, YAML
    assembly -- can consume it unchanged.

    NPC/quote/ENCOUNTER `location` linking (which specific place an
    entity or event belongs to) is a real heuristic, not proper
    scene-linking: `_nearest_location_for_offset` assigns whichever
    location was most recently mentioned before the entity/event's own
    offset -- an NPC who moves location mid-book still only gets the one
    place they were first introduced (see cluster_events's own docstring
    for why quest clustering specifically only has half of its intended
    criterion available yet, for the same underlying reason). Confirmed
    real and needed: leaving this blank (the previous behavior) caused
    validate_and_fix to flag every single NPC for manual review on a
    real full-book import, and silently dropped every quote/encounter
    tied to an NPC whose location was never set. FEATURE/EVENT (traps,
    timed effects) are still not attempted. All left as empty/blank
    fields, not silently guessed at.

    `trace`, if given a list, gets one dict appended per bounded call
    (kind, name, the raw text fed to the model, the model's own raw
    response, the parsed fields, any grounding-check flags, and whether
    the result was kept or dropped) -- see write_extraction_trace, which
    turns this into a human-readable file. Confirmed real and needed:
    with no persisted record of what a bounded call actually returned,
    diagnosing a real bug (a blank NPC bio, caused by the model
    formatting its response as "**Personality:**" instead of the
    expected "personality:") required writing a one-off script to
    re-run that single call by hand -- not something repeatable or
    inspectable by anyone else after the fact.
    """
    discovered = discover_entities(text, model, ollama_url)
    sentences = _split_sentences(text)

    # discover_entities' own bounded-call passes (descriptor-synonym web/LLM
    # tiers) already ran silently above -- everything from here on is ALSO
    # one bounded LLM call apiece, and on a real full-book import this is
    # the single longest-running, most silent stretch of the whole tool
    # (confirmed real: a user watching a live log with zero progress lines
    # for a long real import correctly worried it might be hung). Printed
    # counts up front, then one line per item actually being processed, so
    # the console never goes quiet for more than one bounded call's worth
    # of time.
    lore_candidates = flag_lore_candidates(text)
    encounter_candidates = flag_encounter_candidates(text)
    import_adventure.print_step(
        f"Discovered {len(discovered['people'])} people, {len(discovered['locations'])} locations, "
        f"{len(lore_candidates)} lore candidate(s), {len(encounter_candidates)} encounter candidate(s) -- "
        "phrasing each with one bounded LLM call…"
    )

    # Two-pass dispatch (2026-09-23), matching import_adventure.py's own
    # established pattern (_concurrent_ollama_calls' docstring): every
    # person's summarize_entity call is independent of every other's, so
    # find eligible people and build every prompt first (deterministic,
    # no LLM -- same filtering summarize_entity's own call site used to
    # do inline), then dispatch all of them concurrently. The prompt is
    # built the same way summarize_entity() itself builds it (that
    # function is left alone -- it has its own direct unit tests exercising
    # its single-item signature) rather than routed through it, so the
    # network call can be pulled out into the shared dispatch list.
    person_template = load_prompt(_PROMPT_RELPATH)
    eligible_people: list[tuple[str, str]] = []  # (canonical_name, evidence)
    person_calls: list[tuple[str, dict]] = []
    for canonical_name, forms in discovered["people"]:
        # A generic reference with no genuine individuating trait and no
        # real narrative function of its own ("a woman" glimpsed once,
        # "the second man", "a few other guests") never becomes a full,
        # stat-blocked NPC at all -- see
        # deterministic_extract._is_suppressible_vague_reference. A real
        # promoted name never matches this check in the first place.
        if _is_suppressible_vague_reference(canonical_name):
            continue
        evidence = build_evidence_excerpt(forms, sentences)
        if not evidence:
            continue
        prompt = person_template.format(entity_name=canonical_name, entity_type="person", evidence=evidence)
        eligible_people.append((canonical_name, evidence))
        person_calls.append((
            prompt,
            dict(expect_json=False, temperature=0.1, num_ctx=import_adventure._prompt_ctx(prompt, headroom=512)),
        ))

    npcs: list[dict[str, Any]] = []
    for i, raw, exc in import_adventure._concurrent_ollama_calls(model, ollama_url, person_calls, label="NPC"):
        canonical_name, evidence = eligible_people[i]
        import_adventure.print_substep(f"[{i + 1}/{len(eligible_people)}] NPC: {canonical_name}")
        raw = raw or "" if exc is None else ""
        fields = _parse_entity_response(raw, "person")
        flagged = grounding_check(
            {"npcs": [{"name": canonical_name, **fields}], "locations": [], "lore": [], "quotes": []},
            evidence,
        )
        fields = _strip_flagged_content(fields, flagged)
        if trace is not None:
            trace.append({
                "kind": "NPC", "name": canonical_name, "input": evidence,
                "raw": raw, "parsed": dict(fields), "flagged": list(flagged),
                "kept": True,
            })
        stats = assign_npc_stats(canonical_name, evidence)
        # "Where is this NPC" -- the nearest location mentioned at or
        # before this NPC's own first-mention offset (see
        # discover_entities._nearest_location_for_offset). A real
        # heuristic, not scene-linking done properly (an NPC who moves
        # location mid-book still only gets the one place they were
        # first introduced) -- but confirmed real that leaving this
        # blank, the previous behavior, causes validate_and_fix to flag
        # EVERY SINGLE NPC for manual location review on a real
        # full-book import (28 of 28 in one real run) and silently drops
        # every quote/encounter tied to them, since neither can resolve
        # to a location that was never set.
        npc_offset = discovered["canonical_first_offset"].get(canonical_name)
        npc_location = (
            _nearest_location_for_offset(npc_offset, discovered["location_mentions"])
            if npc_offset is not None else ""
        )
        npcs.append({
            "name": canonical_name,
            "race": "Human",
            "role": "",
            "hp": stats["hp"],
            "ac": stats["ac"],
            "cr": stats["cr"],
            "location": import_adventure.slugify(npc_location) if npc_location else "",
            "personality": fields.get("personality", ""),
            "goals": fields.get("goals", ""),
            "secrets": fields.get("secrets", ""),
            "fate": "alive",
            # Internal bookkeeping only -- never saved to campaign.yaml
            # (stripped in tools/import_adventure.py's _merge_extracts,
            # same convention as locations' own "_chunk_idx"). Traceability
            # for where in the book this person was mentioned, not
            # something the game itself needs.
            "_chunks_mentioned": sorted(discovered["mention_chunks"].get(canonical_name, set())),
        })

    eligible_locs: list[tuple[str, str]] = []  # (canonical_name, evidence)
    loc_calls: list[tuple[str, dict]] = []
    for canonical_name, forms in discovered["locations"]:
        evidence = build_evidence_excerpt(forms, sentences)
        if not evidence:
            continue
        prompt = person_template.format(entity_name=canonical_name, entity_type="location", evidence=evidence)
        eligible_locs.append((canonical_name, evidence))
        loc_calls.append((
            prompt,
            dict(expect_json=False, temperature=0.1, num_ctx=import_adventure._prompt_ctx(prompt, headroom=512)),
        ))

    locations: list[dict[str, Any]] = []
    for i, raw, exc in import_adventure._concurrent_ollama_calls(model, ollama_url, loc_calls, label="location"):
        canonical_name, evidence = eligible_locs[i]
        import_adventure.print_substep(f"[{i + 1}/{len(eligible_locs)}] Location: {canonical_name}")
        raw = raw or "" if exc is None else ""
        fields = _parse_entity_response(raw, "location")
        flagged = grounding_check(
            {"npcs": [], "locations": [{"name": canonical_name, **fields}], "lore": [], "quotes": []},
            evidence,
        )
        fields = _strip_flagged_content(fields, flagged)
        if trace is not None:
            trace.append({
                "kind": "LOCATION", "name": canonical_name, "input": evidence,
                "raw": raw, "parsed": dict(fields), "flagged": list(flagged),
                "kept": True,
            })
        locations.append({
            "id": import_adventure.slugify(canonical_name),
            "name": canonical_name,
            "type": "unknown",
            "description": fields.get("description", ""),
            "dm_notes": fields.get("dm_notes", ""),
        })

    quotes: list[dict[str, Any]] = []
    for q in discovered["quotes"]:
        speaker = attribute_quote(
            q, text, entities=discovered["person_entities"], quotes=discovered["quotes"]
        )
        quote_location = _nearest_location_for_offset(q["start"], discovered["location_mentions"])
        quotes.append({
            "npc": speaker or "",
            "location": import_adventure.slugify(quote_location) if quote_location else "",
            "text": q["text"],
            "citation": "",
        })

    # LORE/ENCOUNTER: unlike an NPC/location (which still has a valid
    # name/stats even if one field gets blanked), a LORE entry or
    # ENCOUNTER with fabricated content has nothing else worth keeping --
    # a flagged candidate is dropped entirely, not partially stripped.
    # Each CONFIRMED candidate also becomes a Phase 5 "significant event"
    # here, alongside the confirmed output (not re-derived afterward by
    # zipping confirmed results back against raw candidates -- that would
    # silently misalign the moment any candidate got dropped along the
    # way, since the two lists would no longer be the same length).
    all_names = discovered["people"] + discovered["locations"]

    lore_template = load_prompt(_LORE_PROMPT_RELPATH)
    lore_calls: list[tuple[str, dict]] = []
    for candidate in lore_candidates:
        prompt = lore_template.format(passage=candidate["passage"])
        lore_calls.append((
            prompt,
            dict(expect_json=False, temperature=0.1, num_ctx=import_adventure._prompt_ctx(prompt, headroom=256)),
        ))

    lore: list[dict[str, Any]] = []
    lore_events: list[dict[str, Any]] = []
    for i, raw, exc in import_adventure._concurrent_ollama_calls(model, ollama_url, lore_calls, label="lore candidate"):
        candidate = lore_candidates[i]
        import_adventure.print_substep(f"[{i + 1}/{len(lore_candidates)}] LORE candidate")
        raw = raw or "" if exc is None else ""
        debug = {"raw": raw}
        result = _parse_lore_classify_response(raw)
        if not result:
            if trace is not None:
                trace.append({
                    "kind": "LORE", "name": candidate["passage"][:60], "input": candidate["passage"],
                    "raw": debug.get("raw", ""), "parsed": {}, "flagged": [], "kept": False,
                })
            continue
        flagged = grounding_check(
            {"npcs": [], "locations": [], "lore": [{"value": result["value"]}], "quotes": []},
            candidate["passage"],
        )
        if flagged:
            if trace is not None:
                trace.append({
                    "kind": "LORE", "name": candidate["passage"][:60], "input": candidate["passage"],
                    "raw": debug.get("raw", ""), "parsed": dict(result), "flagged": list(flagged),
                    "kept": False,
                })
            continue
        if trace is not None:
            trace.append({
                "kind": "LORE", "name": candidate["passage"][:60], "input": candidate["passage"],
                "raw": debug.get("raw", ""), "parsed": dict(result), "flagged": [], "kept": True,
            })
        lore.append({
            "key": import_adventure.slugify(_lore_key_seed(result["value"])) or "lore_entry",
            "value": result["value"],
            "title": result.get("title") or "",
            "discovered": True,
        })
        lore_events.append({
            "summary": result["value"],
            "kind": "lore",
            "entities": _entities_mentioned(candidate["passage"], all_names),
            "chapter": _chapter_for_offset(candidate["offset"], discovered["chapters"]),
            "offset": candidate["offset"],
        })

    encounter_template = load_prompt(_ENCOUNTER_PROMPT_RELPATH)
    encounter_calls: list[tuple[str, dict]] = []
    for candidate in encounter_candidates:
        prompt = encounter_template.format(passage=candidate["passage"])
        encounter_calls.append((
            prompt,
            dict(expect_json=False, temperature=0.1, num_ctx=import_adventure._prompt_ctx(prompt, headroom=256)),
        ))

    encounters: list[dict[str, Any]] = []
    encounter_events: list[dict[str, Any]] = []
    for i, raw, exc in import_adventure._concurrent_ollama_calls(model, ollama_url, encounter_calls, label="encounter candidate"):
        candidate = encounter_candidates[i]
        import_adventure.print_substep(f"[{i + 1}/{len(encounter_candidates)}] ENCOUNTER candidate")
        raw = raw or "" if exc is None else ""
        debug = {"raw": raw}
        is_encounter, behavior = _parse_yes_no_response(raw, "encounter", "behavior")
        result = {"behavior": behavior} if is_encounter else None
        if not result:
            if trace is not None:
                trace.append({
                    "kind": "ENCOUNTER", "name": candidate["passage"][:60], "input": candidate["passage"],
                    "raw": debug.get("raw", ""), "parsed": {}, "flagged": [], "kept": False,
                })
            continue
        # grounding_check itself has no "encounters"/"behavior" field
        # coverage (only locations/npcs/lore/quotes) -- reuse its own
        # phrase-extraction helper directly for the same protection here
        # rather than leaving this one field silently unchecked.
        flagged = [
            p for p in _candidate_phrases(result["behavior"], is_prose=True)
            if p.lower() not in candidate["passage"].lower()
        ]
        if flagged:
            if trace is not None:
                trace.append({
                    "kind": "ENCOUNTER", "name": candidate["passage"][:60], "input": candidate["passage"],
                    "raw": debug.get("raw", ""), "parsed": dict(result), "flagged": list(flagged),
                    "kept": False,
                })
            continue
        if trace is not None:
            trace.append({
                "kind": "ENCOUNTER", "name": candidate["passage"][:60], "input": candidate["passage"],
                "raw": debug.get("raw", ""), "parsed": dict(result), "flagged": [], "kept": True,
            })
        encounter_location = _nearest_location_for_offset(candidate["offset"], discovered["location_mentions"])
        encounters.append({
            "location": import_adventure.slugify(encounter_location) if encounter_location else "",
            "behavior": result["behavior"],
        })
        encounter_events.append({
            "summary": result["behavior"],
            "kind": "encounter",
            "entities": _entities_mentioned(candidate["passage"], all_names),
            "chapter": _chapter_for_offset(candidate["offset"], discovered["chapters"]),
            "offset": candidate["offset"],
        })

    # QUEST (Phase 5): cluster the confirmed events by shared-entity
    # overlap (deterministic, no model call), then phrase each cluster
    # with one bounded LLM call that only words an already-fixed,
    # already-ordered stage list -- it never decides grouping or order.
    quest_template = load_prompt(_QUEST_PROMPT_RELPATH)
    significant_events = build_significant_events(lore_events, encounter_events)
    quest_clusters = cluster_events(significant_events, discovered["chapters"])
    quest_events_texts: list[str] = []
    quest_calls: list[tuple[str, dict]] = []
    for cluster in quest_clusters:
        events_text = "\n".join(f"{j + 1}. {e['summary']}" for j, e in enumerate(cluster))
        quest_events_texts.append(events_text)
        prompt = quest_template.format(events=events_text)
        quest_calls.append((
            prompt,
            dict(expect_json=False, temperature=0.1, num_ctx=import_adventure._prompt_ctx(prompt, headroom=512)),
        ))

    quests: list[dict[str, Any]] = []
    for i, raw, exc in import_adventure._concurrent_ollama_calls(model, ollama_url, quest_calls, label="quest cluster"):
        cluster = quest_clusters[i]
        events_text = quest_events_texts[i]
        import_adventure.print_substep(f"[{i + 1}/{len(quest_clusters)}] QUEST cluster")
        raw = raw or "" if exc is None else ""
        debug = {"raw": raw}
        result = _parse_quest_response(raw, cluster)
        if not result:
            if trace is not None:
                trace.append({
                    "kind": "QUEST", "name": f"cluster {i}", "input": events_text,
                    "raw": debug.get("raw", ""), "parsed": {}, "flagged": [], "kept": False,
                })
            continue
        if trace is not None:
            trace.append({
                "kind": "QUEST", "name": f"cluster {i}", "input": events_text,
                "raw": debug.get("raw", ""), "parsed": dict(result), "flagged": [], "kept": True,
            })
        quests.append({
            "name": result.get("name") or _fallback_quest_name(result["description"]),
            "description": result["description"],
            "stages": result["stages"],
            # _parse_chunk_markdown's own QUEST parsing always includes
            # this sub-dict (tools/import_adventure.py), and _merge_extracts'
            # quest fuzzy-dedup (_dedup_quests_fuzzy) assumes it's already
            # present on every quest without a fallback -- confirmed real:
            # a full deterministic-hybrid CLI import crashed with
            # `KeyError: 'rewards'` the first time this path was ever run
            # through _merge_extracts instead of called directly (every
            # validation this whole project's Phase 6 work did called
            # run_entity_extraction directly, bypassing _merge_extracts
            # entirely, which is exactly why this went unnoticed until
            # now). Left zero/empty, never invented -- phrase_quest only
            # words an already-fixed stage list, it's never asked to
            # determine a reward amount.
            "rewards": {"gp": 0, "xp": 0, "items": []},
        })

    return {
        "locations": locations,
        "npcs": npcs,
        "lore": lore,
        "quests": quests,
        "encounters": encounters,
        "features": [],
        "events": [],
        "quotes": quotes,
        "chapters": [c["title"] for c in discovered["chapters"]],
        "book_info": {},
    }


def write_extraction_trace(trace: list[dict[str, Any]], out_path: Path) -> None:
    """Renders a `trace` list (built by run_entity_extraction's own
    `trace=` parameter) into a human-readable markdown file, one section
    per bounded LLM call in the order they were made -- the
    deterministic-hybrid path's counterpart to the OLD chunked path's
    `_extracts/chunk_NNN.md` files, which this path had no equivalent of
    at all until now: every raw LLM response was parsed and immediately
    discarded, with zero persisted record of what any individual bounded
    call actually returned. Confirmed real and needed: diagnosing why one
    NPC came back with completely blank fields required writing a
    one-off throwaway script to re-run that one call by hand -- not
    something repeatable, or inspectable by anyone without reading
    Python.

    Deliberately NOT `--from-extracts`-compatible (unlike chunk_NNN.md) --
    this is a diagnostic trace of individual bounded calls, not a
    reusable extraction the pipeline could rebuild a campaign from
    without re-running the LLM (there's no single-file grouping that
    would even make sense here, since this path never chunks the source
    text at all). Kept and named separately from anything
    `_parse_chunk_markdown` would try to read.
    """
    lines = [
        "# Deterministic-Hybrid Extraction Trace",
        "",
        "One section per bounded LLM call, in the order they were made --",
        "a diagnostic record of what each call actually received and",
        "returned, for tracing exactly which stage a real problem came from.",
        "Not consumable via --from-extracts; see campaign.yaml/module.md for",
        "the final, assembled result.",
        "",
    ]
    for i, record in enumerate(trace, start=1):
        status = "KEPT" if record["kept"] else "DROPPED"
        lines.append(f"## [{i}/{len(trace)}] {record['kind']}: {record['name']}  ({status})")
        lines.append("")
        lines.append("**Input given to the model:**")
        lines.append("```")
        lines.append(record["input"])
        lines.append("```")
        lines.append("**Raw LLM response:**")
        lines.append("```")
        lines.append(record["raw"] or "(empty response)")
        lines.append("```")
        lines.append(f"**Parsed fields:** `{record['parsed']}`")
        if record["flagged"]:
            lines.append(f"**Grounding-check flags (why this was dropped/stripped):** `{record['flagged']}`")
        lines.append("")
        lines.append("---")
        lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")


def _render_job_prompt(kind: str, name: str, input_text: str) -> str:
    """Renders the EXACT prompt string the local engine was sent for one
    trace record, by reusing the same template file + `.format()` call
    `summarize_entity`/`classify_lore_candidate`/`classify_encounter_candidate`/
    `phrase_quest` already use internally -- never a paraphrase of the
    task, so a second "engine" (e.g. Claude, answering by hand) is judged
    under literally identical instructions to the local model, not a
    softer or stricter restatement of them.
    """
    if kind == "NPC":
        template = load_prompt(_PROMPT_RELPATH)
        return template.format(entity_name=name, entity_type="person", evidence=input_text)
    if kind == "LOCATION":
        template = load_prompt(_PROMPT_RELPATH)
        return template.format(entity_name=name, entity_type="location", evidence=input_text)
    if kind == "LORE":
        template = load_prompt(_LORE_PROMPT_RELPATH)
        return template.format(passage=input_text)
    if kind == "ENCOUNTER":
        template = load_prompt(_ENCOUNTER_PROMPT_RELPATH)
        return template.format(passage=input_text)
    if kind == "QUEST":
        template = load_prompt(_QUEST_PROMPT_RELPATH)
        return template.format(events=input_text)
    raise ValueError(f"Unknown trace record kind: {kind!r}")


def write_phrasing_worksheet(trace: list[dict[str, Any]], out_dir: Path) -> None:
    """Turns a `trace` list (see run_entity_extraction's `trace=` parameter)
    into a job list a SECOND phrasing engine can answer under the same
    conditions as the local model -- the shared substrate for comparing
    the local model's bounded-call phrasing against any other engine
    (see tools/compare_phrasing_chains.py).

    Writes two files into `out_dir`:
      - `phrasing_worksheet.md`: one numbered section per job (job_id,
        kind, name, the full rendered prompt) -- deliberately OMITS the
        local model's own `raw`/`parsed`/`flagged`/`kept` fields. This is
        the file a second engine reads and answers; showing it the local
        engine's own answer first would turn "an independent answer" into
        "an edit of the local model's answer," which is a different and
        much less useful comparison than the one this exists to run.
      - `phrasing_jobs.json`: the machine-readable manifest
        `[{job_id, kind, name, input}, ...]`, same order, so
        compare_phrasing_chains.py never has to re-derive a job's
        identity or original input from anywhere else.

    `job_id` is `f"{kind}-{i:03d}"` using the record's 1-based position in
    `trace` (stable and matches the order bounded calls were actually
    made in, same as write_extraction_trace's own numbering).
    """
    jobs: list[dict[str, str]] = []
    lines = [
        "# Phrasing Worksheet",
        "",
        "One job per bounded LLM call the local engine made, in the same",
        "order -- answer each one grounded ONLY in its own input, exactly",
        "as the prompt itself instructs. This worksheet deliberately does",
        "NOT show what the local model answered for any job; answering",
        "blind is what makes the comparison meaningful.",
        "",
        "Write answers to `claude_phrasing_answers.json` as",
        '`[{"job_id": ..., "raw": "<response text in the exact format the',
        'prompt below asks for>"}, ...]`, one entry per job below.',
        "",
    ]
    for i, record in enumerate(trace, start=1):
        kind = record["kind"]
        name = record["name"]
        input_text = record["input"]
        job_id = f"{kind}-{i:03d}"
        prompt = _render_job_prompt(kind, name, input_text)
        jobs.append({"job_id": job_id, "kind": kind, "name": name, "input": input_text})
        lines.append(f"## [{job_id}] {kind}: {name}")
        lines.append("")
        lines.append("```")
        lines.append(prompt)
        lines.append("```")
        lines.append("")
        lines.append("---")
        lines.append("")
    (out_dir / "phrasing_worksheet.md").write_text("\n".join(lines), encoding="utf-8")
    (out_dir / "phrasing_jobs.json").write_text(json.dumps(jobs, indent=2), encoding="utf-8")
