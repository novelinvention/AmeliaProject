#!/usr/bin/env python3
"""
voice_probe.py -- deterministic check that quoted dialogue is attributed
to the right speaker (and gets a fitting voice).

No LLM, no server, no DB. It replicates EXACTLY the attribution pipeline
the TTS engine runs at synthesis time --

    _cast rows -> appearance_alias_map(npcs, present)
               -> split_dialogue(text, names, genders,
                                 npc_aliases=aliases, present=present)
               -> engine._pick_voice(...) per speaker segment

-- against a corpus of realistic narration passages, each annotated with
the speaker every quote SHOULD land on. Run it after any change to
app/core/dialogue_split.py, app/core/voice_cast.py, or
app/world/npc_identity.py, and grow CASES whenever a real playthrough
turns up a line read in the wrong voice.

    venv/bin/python tools/voice_probe.py
    venv/bin/python tools/voice_probe.py --campaign campaigns/<name>/campaign.yaml
    venv/bin/python tools/voice_probe.py -v          # show every segment

Exit code is non-zero if any case fails.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.core.dialogue_split import split_dialogue, _norm_name          # noqa: E402
from app.core.voice_cast import guess_gender                            # noqa: E402
from app.world.npc_identity import appearance_alias_map                 # noqa: E402

NARRATOR = "narrator"     # sentinel: this quote must NOT get a distinct voice

# --------------------------------------------------------------------------
# The corpus. Each case names the NPCs on the roster, which of them are in
# the scene, the passage, and the expected speaker for each quoted span.
# `speaker == NARRATOR` means the line must stay with the narrator voice.
# Passages are written in the register the local models actually produce.
# --------------------------------------------------------------------------
CASES: list[dict] = [
    dict(
        id="adjacent-name-tag",
        present=["Selarmon", "Varisa"],
        text='Selarmon leans on the wagon. "Well now, traveller," he says, '
             '"you have the look of someone with questions."',
        expect=[("Well now, traveller,", "Selarmon"),
                ("you have the look", "Selarmon")],
    ),
    dict(
        id="pronoun-tag-name-upstream",
        present=["Selarmon", "Varisa"],
        text='The old tinker turns a cracked lens over in his hands. A long '
             'moment passes. "Not many stop here anymore," he murmurs.',
        expect=[("Not many stop here", "Selarmon")],
    ),
    dict(
        id="descriptor-tag-before",
        present=["Selarmon", "Varisa"],
        text='The old tinker sighs, a sound heavy with old memories. '
             '"There is no need for names, traveller."',
        expect=[("There is no need for names", "Selarmon")],
    ),
    dict(
        id="descriptor-tag-after",
        present=["Selarmon", "Varisa"],
        text='"You should not have come here," the red-haired young woman says, '
             'her voice tight.',
        expect=[("You should not have come here,", "Varisa")],
    ),
    dict(
        id="generic-shared-descriptor-one-present",
        present=["Varisa"],   # three women share "young woman"; only one here
        text='The young woman keeps her eyes on the ground. "The valley '
             'remembers what was done to it," she says quietly.',
        expect=[("The valley remembers", "Varisa")],
    ),
    dict(
        id="generic-descriptor-ambiguous-two-present",
        present=["Garemon", "Duchess"],
        text='"We only want safe passage," the young woman says.',
        expect=[("We only want safe passage,", NARRATOR)],   # can't tell which
    ),
    dict(
        id="lead-action-beat-plus-name",
        present=["Selarmon", "Varisa"],
        text='Selarmon sets down the blade he was polishing. "Once these '
             'things mattered to many people. Now they matter only to me."',
        expect=[("Once these things mattered", "Selarmon")],
    ),
    dict(
        id="capitalised-descriptor-subject-then-quote",
        present=["Selarmon", "Varisa"],
        text='The tinker nods, his eyes narrowing slightly. "True enough, '
             'lass. The path is fraught with danger and old grief."',
        expect=[("True enough, lass.", "Selarmon")],
    ),
    dict(
        id="lead-action-beat-plus-pronoun",
        present=["Selarmon", "Varisa"],
        text='Selarmon studies you for a while. He pauses, letting the quiet '
             'stretch. "The legend of the ruby is not a happy one."',
        expect=[("The legend of the ruby", "Selarmon")],
    ),
    dict(
        id="lead-pronoun-verb-outside-any-whitelist",
        present=["Selarmon", "Varisa"],
        text='Varisa leans back, her expression unreadable in the dim light. '
             'She taps a finger lightly on the wagon step, the sound sharp in '
             'the quiet. "The valley remembers what was done to it."',
        expect=[("The valley remembers", "Varisa")],
    ),
    dict(
        id="fragmented-continuation",
        present=["Selarmon", "Varisa"],
        text='"The ruby," Selarmon says, turning it over in his mind, '
             '"was my lady\'s heart, or near enough."',
        expect=[("The ruby,", "Selarmon"), ("was my lady", "Selarmon")],
    ),
    dict(
        id="handoff-between-two-quotes",
        present=["Selarmon", "Varisa"],
        text='"Ask him about the ruby," Varisa says. Selarmon chuckles '
             'softly. "She is not wrong. What is it you want to know?"',
        expect=[("Ask him about the ruby,", "Varisa"),
                ("She is not wrong.", "Selarmon")],
    ),
    dict(
        id="two-npc-alternating",
        present=["Garemon", "Duchess"],
        text='"We are travelling merchants," Garemon says smoothly, spreading '
             'her hands. Duchess does not look up. "Nothing more than that," '
             'she adds.',
        expect=[("We are travelling merchants,", "Garemon"),
                ("Nothing more than that,", "Duchess")],
    ),
    dict(
        id="player-line-stays-narrator",
        present=["Selarmon", "Varisa"],
        text='You meet the old man\'s eyes. "I am looking for the palace," '
             'you say.',
        expect=[("I am looking for the palace,", NARRATOR)],
    ),
    dict(
        id="impersonal-say-stays-narrator",
        present=["Selarmon", "Varisa"],
        text='Selarmon shrugs. "Who can say." It is said the ruby was hidden '
             'somewhere no living hand could reach.',
        expect=[("Who can say.", "Selarmon"),
                ("It is said the ruby", NARRATOR)],
    ),
    dict(
        id="disembodied-voice-stays-narrator",
        present=["Varisa"],
        text='The wind moves through the dead grass. "Turn back," something '
             'whispers, from no direction at all.',
        expect=[("Turn back,", NARRATOR)],
    ),
    dict(
        id="known-name-still-voiced",
        present=["Selarmon", "Varisa"],
        known=["Selarmon"],   # party has learned the name -> narration uses it
        text='Selarmon spreads his hands. "You will want the entrance on the '
             'north side," he says.',
        expect=[("You will want the entrance", "Selarmon")],
    ),
    dict(
        id="three-quote-scene",
        present=["Selarmon", "Varisa"],
        text='"You are headed for the palace." Selarmon does not make it a '
             'question. "Then you should know what waits there." He lowers '
             'his voice. "The ruby is guarded still."',
        expect=[("You are headed for the palace.", "Selarmon"),
                ("Then you should know", "Selarmon"),
                ("The ruby is guarded still.", "Selarmon")],
    ),
    dict(
        id="male-descriptor-elsewhere-on-roster",
        present=["Bralen"],
        text='The lean man in dark robes does not rise. "You are a long way '
             'from anywhere friendly," he observes.',
        expect=[("You are a long way", "Bralen")],
    ),
    dict(
        id="ghost-descriptor",
        present=["Lady Varesa"],
        text='The ghost of a golden-haired woman drifts between the pillars. '
             '"My heart was taken from me," she says, "and hidden."',
        expect=[("My heart was taken from me,", "Lady Varesa"),
                ("and hidden.", "Lady Varesa")],
    ),
    # Live, an example book 2026-11-04: the player's untagged replies in a back-and-forth were read in the NPC's
    # voice, and "you inquire" (not a listed say-verb) was not recognised as a player tag.
    dict(
        id="untagged-exchange-trades-turns-with-the-player",
        present=["Selarmon"],
        text='Selarmon looks up from the blade. "Who sent you?" he asks.\n\n'
             'You answer, "A friend."\n\n'
             '"What kind of friend?"\n\n'
             '"One who pays well."\n\n'
             '"Then you had best come in," Selarmon says.',
        expect=[("Who sent you?", "Selarmon"),
                ("A friend.", NARRATOR),
                ("What kind of friend?", "Selarmon"),
                ("One who pays well.", NARRATOR),
                ("Then you had best come in,", "Selarmon")],
    ),
    dict(
        id="player-tag-with-an-unlisted-verb",
        present=["Selarmon"],
        text='Selarmon sets the blade down. "The road is closed," he says.\n\n'
             '"Closed since when?" you inquire.\n\n'
             '"Since the rains," Selarmon says.',
        expect=[("The road is closed,", "Selarmon"),
                ("Closed since when?", NARRATOR),
                ("Since the rains,", "Selarmon")],
    ),
]


def load_roster(campaign_path: Path) -> list[dict]:
    data = yaml.safe_load(campaign_path.read_text()) or {}
    rows = []
    for n in data.get("npcs", []):
        rows.append({
            "name": n.get("name", ""),
            "appearance": n.get("appearance", "") or "",
            "personality": n.get("personality", "") or "",
            "history": n.get("history", "") or "",
            "goals": n.get("goals", "") or "",
        })
    return [r for r in rows if r["name"]]


def build_engine():
    """The real configured TTS engine, for _pick_voice. None if unavailable
    (no voice model files) -- attribution is still graded without it."""
    try:
        from app.config import get_config
        cfg = get_config()
        if str(getattr(cfg.tts, "engine", "kokoro")).lower() == "piper":
            from app.core.tts_piper import PiperTTSEngine
            eng = PiperTTSEngine(cfg.tts)
        else:
            from app.core.tts import TTSEngine
            eng = TTSEngine(cfg.tts)
        return eng if eng.available else None
    except Exception as exc:  # pragma: no cover
        print(f"  (voice picker unavailable: {exc})")
        return None


def run(campaign_path: Path, verbose: bool) -> int:
    roster = load_roster(campaign_path)
    by_name = {r["name"]: r for r in roster}
    genders_all = {r["name"]: guess_gender(r) for r in roster}
    eng = build_engine()
    narrator_voice = None
    voice_gender = {}
    if eng is not None:
        narrator_voice = eng.status().get("default_voice") or eng._default_voice()
        from app.core.tts_piper import _VOICES as PV  # type: ignore
        try:
            voice_gender = {k: v.get("gender") for k, v in PV.items()}
        except Exception:
            voice_gender = {}

    total = passed = 0
    voice_total = voice_ok = 0
    failed_cases: list[str] = []

    for c in CASES:
        present = c["present"]
        known = {k.lower() for k in c.get("known", [])}
        npcs = [by_name[n] for n in present_scope(roster, present)]
        # display: a present NPC whose name the party has NOT learned is
        # referred to by appearance -- exactly what resolve_display_names
        # would return. It does not change attribution inputs (names stay
        # real) but mirrors the real call for realism.
        names = [r["name"] for r in roster]
        genders = dict(genders_all)
        alias_src = [
            {**r, "appearance": ("" if r["name"].lower() in known else r["appearance"])}
            for r in roster
        ]
        aliases = appearance_alias_map(alias_src, present)
        segs = split_dialogue(c["text"], names, genders,
                              npc_aliases=aliases, present=present)
        spoken = [s for s in segs if s.role == "speaker"]

        case_ok = True
        lines: list[str] = []
        for substr, want in c["expect"]:
            total += 1
            hit = next((s for s in spoken if substr in s.text), None)
            got = hit.speaker if hit else NARRATOR
            ok = (got == want)
            if ok:
                passed += 1
            else:
                case_ok = False
            lines.append(
                f"    [{'ok ' if ok else 'MISS'}] {substr!r:<34} "
                f"want={want:<14} got={got}"
            )
            # voice-gender sanity for a correctly attributed NPC line
            if ok and want != NARRATOR and eng is not None:
                voice_total += 1
                used: set[str] = set()
                v = eng._pick_voice(9999, want, narrator_voice,
                                    by_name.get(want), used,
                                    pronoun=getattr(hit, "pronoun", None))
                want_g = genders_all.get(want)
                vg = voice_gender.get(v)
                vok = (v != narrator_voice and (want_g in (None, "unknown")
                                                or vg is None or vg == want_g))
                if vok:
                    voice_ok += 1
                lines.append(
                    f"           voice={v} ({vg}) vs {want} ({want_g}) "
                    f"{'ok' if vok else 'MISMATCH'}"
                )

        if verbose:
            lines.append("    segments: " + " | ".join(
                f"{s.role[:4]}:{s.speaker or '-'}={s.text[:24]!r}" for s in segs))

        status = "PASS" if case_ok else "FAIL"
        if not case_ok:
            failed_cases.append(c["id"])
        print(f"[{status}] {c['id']}")
        if verbose or not case_ok:
            print("\n".join(lines))

    print()
    print(f"attribution: {passed}/{total} quote spans correct "
          f"({len(CASES) - len(failed_cases)}/{len(CASES)} cases clean)")
    if voice_total:
        print(f"voice fit  : {voice_ok}/{voice_total} attributed lines got a "
              f"non-narrator voice of the right gender")
    elif eng is None:
        print("voice fit  : skipped (no TTS voice model files present)")
    if failed_cases:
        print("failed     : " + ", ".join(failed_cases))
        return 1
    return 0


def present_scope(roster, present):
    order = {r["name"]: i for i, r in enumerate(roster)}
    return sorted((p for p in present if p in order), key=lambda p: order[p])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--campaign", type=Path,
                    default=Path("campaigns/palaceofthesilverprincess_b3_gold/campaign.yaml"),
                    help="campaign.yaml whose NPC roster the cases reference")
    ap.add_argument("-v", "--verbose", action="store_true",
                    help="print every segment of every case")
    args = ap.parse_args()
    if not args.campaign.is_file():
        ap.error(f"no such campaign file: {args.campaign}")
    raise SystemExit(run(args.campaign, args.verbose))
