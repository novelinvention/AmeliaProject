---
name: dialog-triage
description: Work the dialog test-fix-test loop — replay logged narrations through the game's own text cleanup and the speaker splitter, find who-speaks-each-line bugs, fix the cause, add a regression case, repeat until clean. Use when the user reports wrong speakers, "Name said," labels, "You" replaced by a name, a line voiced as the wrong person, or asks to run/automate the dialog checks.
---

# Dialog triage

Run `venv/bin/python tools/dialog_loop.py` (add `--since YYYY-MM-DD` for recent play). No model is called; it takes seconds.
Exit 0 = clean. Exit 10 = it wrote `logs/dialog_audit/issue_NNN.md` and saved each new finding as a case in
`tests/fixtures/dialog_cases/`. Loop: triage → fix → re-run, until exit 0.

## Triage each finding (kind → where to look)
- `wrong-speaker`, `npc-says-player`, `speaks-own-name`, `absent-speaker`: `app/core/dialogue_split.py` (`split_dialogue`,
  `_lead_sentence_subject`, `_adjacent_speaker`, the `player_line` block). Reproduce with a 3-line `split_dialogue` call before editing.
- `label-prefix`, `name-for-you`, `unbalanced-quotes`, `trailing-echo`, `scene-recap`: `app/agents/narrator.py` `clean_narration_text`
  and the functions it calls.
- `addressed-silent`, `group-reply-thin`: the model's own writing (informational, never fails the loop). Only the prompt can help.
- Read the raw reply first (report JSON has `raw` and `final`). If the text itself is ambiguous or the model really wrote the
  echo (an NPC repeating the player's question), it is a checker false alarm: tighten `tools/dialog_checks.py`, or accept with
  `python tools/dialog_audit.py --update-baseline`.

## Fix rules
- Prefer the narrowest rule; every splitter change must keep `-k "dialogue or voice or split or speaker or tts or wrong"` green.
- Add a minimal test to `tests/test_dialog_loop.py` for each real fix. Never run the whole test suite (too slow); use `-k` subsets.
- The live playtests (`tools/self_improve_loop.py`, `tools/playtest.py`) now run the same checks as `dialog-*` invariants.
- Commit/push only when asked, and sync the Windows build (only `app/` files go there; tools/tests stay here).
