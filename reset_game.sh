#!/usr/bin/env bash
# Erase all saved games and characters and start fresh (campaigns and settings are kept).
cd "$(dirname "$0")" || exit 1
read -r -p "This erases all saved games and characters. Are you sure? [y/N] " ans
[ "${ans:-n}" = "y" ] || [ "${ans:-n}" = "Y" ] || exit 0
rm -f data/dnd.db data/dnd.db-wal data/dnd.db-shm
rm -rf data/tts/cache data/chroma
echo "Done. Run ./play.sh for a fresh game."
