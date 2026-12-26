#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
dest=target/npc-check
mkdir -p "$dest"
for engine in RSProt Scalar IspcSharp; do
    cp="target/classes:$(cat target/cp)"
    workers=1
    if [[ $engine != RSProt ]]; then
        cp="target/patched:$cp"
        workers=4
    fi
    java --enable-native-access=ALL-UNNAMED -Xmx2g -Dengine="$engine" -Dworkers="$workers" \
        -cp "$cp" NpcCheckKt "$dest/$engine.bin"
    cmp "$dest/RSProt.bin" "$dest/$engine.bin"
done
echo "NPC field boundaries, source-specific hits, worlds and list transitions match"
