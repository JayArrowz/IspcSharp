#!/usr/bin/env bash
# Profile the compiled overlay separately from the measured comparison.
set -euo pipefail
cd "$(dirname "$0")"
if [[ -n ${CPU:-} ]]; then
    taskset -pc "$CPU" $$ >&2
fi
workers=${WORKERS:-1}
dest=target/profile-$workers
mkdir -p "$dest"
classpath="target/patched:target/classes:$(cat target/cp)"
cases=("256 packed" "400 resize" "16 mixed" "25 churn")
recording="delay=8s,settings=profile"
warm=64
ticks=224
if [[ ${1:-} == --npc ]]; then
    cases=("25 churn" "256 packed" "16 mixed")
    jfr configure --input profile.jfc 'jdk.ExecutionSample#period=2ms' --output "$dest/npc.jfc"
    recording="delay=5s,settings=$dest/npc.jfc"
    warm=48
    ticks=144
fi
stacks=()
for spec in "${cases[@]}"; do
    read -r group scenario <<< "$spec"
    java --enable-native-access=ALL-UNNAMED -Dengine=IspcSharp "-Dworkers=$workers" "-XX:ActiveProcessorCount=$workers" \
        "-XX:StartFlightRecording=$recording,filename=$dest/$scenario.jfr" \
        -Xms1g -Xmx2g -cp "$classpath" BenchKt "$group" "$scenario" "$dest" "$warm" "$ticks" \
        > "$dest/$scenario.log"
    if [[ ${1:-} == --npc ]]; then
        jfr print --events jdk.ExecutionSample --stack-depth 48 "$dest/$scenario.jfr" > "$dest/$scenario.txt"
        stacks+=("$dest/$scenario.txt")
        continue
    fi
    jfr view --width 146 hot-methods "$dest/$scenario.jfr" > "$dest/$scenario.txt"
    echo "$scenario"
    head -20 "$dest/$scenario.txt"
done
if (( ${#stacks[@]} )); then
    python3 npc_samples.py "${stacks[@]}" | tee "$dest/npc-samples.csv"
fi
