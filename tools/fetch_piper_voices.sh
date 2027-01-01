#!/usr/bin/env bash
# Download the Piper voice models this project uses into data/tts/piper/.
#
#   bash tools/fetch_piper_voices.sh            # named voices + all banks (~3.3 GB)
#   bash tools/fetch_piper_voices.sh --core     # just the named single-speaker voices (~2.8 GB)
#
# Files are ~63 MB (single-speaker medium) / ~77 MB (a multi-speaker bank).
# The 6 English banks hold ~1,070 speakers between them; per-speaker gender is
# probed by pitch on the first server start after downloading and cached to
# data/tts/piper/_speaker_genders.json (a couple of minutes, once). The one
# non-English bank (ja_JA-hi_fi_captain) has just 2 speakers, literally named
# "female"/"male" in its own speaker map, and is treated as narrator-eligible
# in app/core/tts_piper.py -- see _BANK_NARRATOR_VOICES there.
#
# Chinese also needs the `unicode_rbnf` package and Japanese `pyopenjtalk-plus`
# (see requirements.txt) -- everything else here works with piper-tts alone.
set -u
cd "$(dirname "$0")/.."
D=data/tts/piper
BASE=https://huggingface.co/rhasspy/piper-voices/resolve
# The Chinese voice retrained upstream on 2026-12-28 needs the much larger g2pW add-on: take the one before it.
ZH_REV=6992629d6fdfcf57cbf19cae34e747a532a390f6
mkdir -p "$D"

dl() {  # $1 = voice key, e.g. es_ES-davefx-medium
  local key=$1 lang family rest name qual f url
  lang=${key%%-*}; family=${lang%%_*}; rest=${key#*-}; name=${rest%-*}; qual=${rest##*-}
  for ext in onnx onnx.json; do
    f="$D/$key.$ext"
    if [ -s "$f" ]; then echo "have $key.$ext"; continue; fi
    rev=main; [ "$key" = zh_CN-huayan-medium ] && rev=$ZH_REV
    url="$BASE/$rev/$family/$lang/$name/$qual/$key.$ext"
    if curl -sL --fail -o "$f" "$url"; then
      echo "ok   $key.$ext"
    else
      rm -f "$f"; echo "FAIL $key.$ext ($url)"
    fi
  done
}

NAMED="
en_GB-alan-medium en_GB-northern_english_male-medium en_GB-alba-medium
en_GB-cori-medium en_GB-jenny_dioco-medium
en_US-lessac-medium en_US-ryan-medium en_US-ryan-high en_US-hfc_male-medium
en_US-joe-medium en_US-john-medium en_US-norman-medium en_US-bryce-medium
en_US-mike-medium en_US-kusal-medium en_US-sam-medium en_US-reza_jorarlis-medium
en_US-hfc_female-medium en_US-amy-medium en_US-kristin-medium en_US-ljspeech-medium
"
BANKS="
en_GB-vctk-medium en_US-libritts_r-medium en_US-arctic-medium
en_US-l2arctic-medium en_GB-aru-medium en_GB-semaine-medium
"

# Several per language the "Narrator responds in" campaign-creation dropdown
# offers (templates/index.html), so a translated campaign gets a matching
# voice instead of English narration reading translated text -- AND so NPC
# casting has real voices left to draw from once the narrator claims one.
# Confirmed real: with only a male/female PAIR per language, the narrator
# picking either one left exactly ONE voice for the entire rest of the
# cast, so every NPC in a Spanish campaign (regardless of name or gender)
# came out in that same single remaining voice, with identical color-coding
# to match (both keyed off voice id). See app/core/tts_piper.py's _VOICES
# for exact labels/genders (several verified by pitch-probing the actual
# synthesized audio, not assumed from the voice's name -- e.g. ru_RU-dmitri
# measures female despite the name, and es_MX-ald/es_MX-claude both measure
# female too). Some languages are still thin because that's genuinely all
# that exists upstream in rhasspy/piper-voices (Portuguese has no female
# voice at all; Korean and Japanese have only one/two voices, period).
NON_ENGLISH="
es_ES-davefx-medium es_ES-carlfm-medium es_AR-daniela-high
es_MX-ald-medium es_MX-claude-high
fr_FR-siwis-medium fr_FR-tom-medium fr_FR-gilles-medium
de_DE-thorsten-medium de_DE-kerstin-low de_DE-karlsson-low de_DE-ramona-low
it_IT-paola-medium it_IT-riccardo-x_low it_IT-serena-medium
pt_BR-faber-medium pt_BR-cadu-medium pt_BR-jeff-medium
zh_CN-huayan-medium
ko_KR-kss-medium
ru_RU-irina-medium ru_RU-denis-medium ru_RU-dmitri-medium ru_RU-ruslan-medium
"
NON_ENGLISH_BANKS="
ja_JP-hi_fi_captain-medium
"

for k in $NAMED; do dl "$k"; done
for k in $NON_ENGLISH; do dl "$k"; done
if [ "${1:-}" != "--core" ]; then
  for k in $BANKS; do dl "$k"; done
  for k in $NON_ENGLISH_BANKS; do dl "$k"; done
fi

echo "---"
du -sh "$D"
echo "$(ls "$D"/*.onnx 2>/dev/null | wc -l) model files in $D"
