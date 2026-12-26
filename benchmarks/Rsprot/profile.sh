#!/usr/bin/env bash
# Profile the compiled overlay separately from the measured comparison.
set -euo pipefail
cd "$(dirname "$0")"
if [[ -n ${CPU:-} ]]; then
    taskset -pc "$CPU" $$ >&2
fi
dest=target/profile
mkdir -p "$dest"
classpath="target/patched:target/classes:$(cat target/cp)"
for spec in "16 mixed" "25 churn"; do
    read -r group scenario <<< "$spec"
    java --enable-native-access=ALL-UNNAMED -Dengine=IspcSharp \
        "-XX:StartFlightRecording=delay=8s,filename=$dest/$scenario.jfr,settings=profile" \
        -Xms1g -Xmx2g -cp "$classpath" BenchKt "$group" "$scenario" "$dest" 64 224 \
        > "$dest/$scenario.log"
    jfr view --width 146 hot-methods "$dest/$scenario.jfr" > "$dest/$scenario.txt"
    echo "$scenario"
    head -20 "$dest/$scenario.txt"
done
