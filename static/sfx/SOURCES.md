# Combat sound effect sources

All CC0 (public domain) -- no attribution legally required, but recorded
here for provenance. Replaces/supplements the purely-synthesized combat
SFX in static/js/app.js (see that file's own comments) after a user
report that the synthesized sounds were unrealistic and too quiet.

- **gunshot/gunshot1.wav** -- "Revolver Gunshots" by C-V, freesound.org
  (https://freesound.org/people/C-V/sounds/835200/). Real .38 special
  revolver, shooting range. **Trimmed**: the source file is 8.8s of SIX
  shots back to back (a range session, not a single report) -- confirmed
  real, live: this made the gunshot category sound broken/inaudible,
  since only the first ~0.2s of that clip is the actual bang. Cut down to
  just the first shot (0.15-0.75s of the original) and peak-normalized;
  re-exported as WAV since the trim tooling here can't re-encode MP3.
- **gunshot/gunshot2.mp3** -- "Single Pistol Gunshot 2.wav" by
  morganpurkis, freesound.org
  (https://freesound.org/people/morganpurkis/sounds/371440/). Already a
  clean single shot; only peak-normalized.
- **bow/bow1.wav** -- "CompoundBow_CloseTarget.wav" by MHockett,
  freesound.org (https://freesound.org/people/MHockett/sounds/249160/).
  **Trimmed**: same problem as gunshot1 -- 12.2s total, but the actual
  release+impact doesn't happen until ~10.3s in (over 10s of near-silent
  lead-in). Cut down to just that moment (10.15-11.6s of the original)
  and peak-normalized; re-exported as WAV for the same reason as above.
- **sword_swing/swing1-4.ogg** -- "20 Sword Sound Effects (Attacks and
  Clashes)" by StarNinjas, OpenGameArt.org
  (https://opengameart.org/content/20-sword-sound-effects-attacks-and-clashes),
  attack half (sword.1-4.ogg of 10). Peak-normalized (several of these
  originally peaked as high as 2.4 -- true clipping once played back
  through this project's own gain staging).
- **sword_hit/hit1-4.ogg** -- same pack, clash half (sword_clash.1-4.ogg
  of 10). Peak-normalized, same reason.
- **punch/punch1-5.ogg** -- Kenney "Impact Sounds" pack
  (https://kenney.nl/assets/impact-sounds), impactPunch_heavy_000-004.
  Peak-normalized.
- **grunt/grunt1.mp3** -- "WarriorPain1.wav" by EvilOldScratch,
  freesound.org (https://freesound.org/people/EvilOldScratch/sounds/670857/).
  Peak-normalized.
- **grunt/grunt2.mp3** -- "Voice_AdultMale_PainGrunts_09.wav" by MrFossy,
  freesound.org (https://freesound.org/people/MrFossy/sounds/547209/).
  Peak-normalized.

Every file above (except the two trims, done by hand with soundfile) was
peak-normalized to ~0.85 with soundfile -- the raw downloads varied
wildly in native loudness (0.5 to 2.4 peak) and this project's own gain
staging (_SFX_VOLUME, currently 1.15x) assumes none of them start out
already close to or past full scale.

Energy-weapon (laser/plasma), blunt-weapon, and piercing-weapon hits, plus
every MISS other than a sword's/gun's/bow's, stay purely synthesized (no
free sample searched/needed) -- see _sfxHitByCategory / _sfxMiss in app.js.
