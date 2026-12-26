#!/usr/bin/env bash
# Sequential single-worker trials, reversing engine order between forks.
set -euo pipefail
cd "$(dirname "$0")"
warm=${WARM:-64}
ticks=${TICKS:-96}
runs=${RUNS:-2}
(( warm >= 0 && ticks > 0 && runs > 0 ))
if [[ ${1:-} != --no-build ]]; then ./build.sh; fi
python3 bridge/test_native.py
java --enable-native-access=ALL-UNNAMED -Dengine=IspcSharp \
    -cp "target/patched:target/classes:$(cat target/cp)" bridge/CacheTest.java
if [[ -n ${CPU:-} ]]; then
    taskset -pc "$CPU" $$ >&2
fi
cases=("16 mixed" "25 churn")
summary=()
if [[ ${MIXED_ONLY:-0} == 1 ]]; then
    cases=("16 mixed")
    summary=(--mixed-only)
fi
dest=target/fair${RESULT_SUFFIX:-}
mkdir -p "$dest"
echo 'engine,group,scenario,tick,player_ns,npc_ns,player_bytes,npc_bytes,fork' > "$dest/results.csv"
for ((run=1;run<=runs;run++)); do
    engines=(RSProt Scalar IspcSharp)
    if ((run % 2 == 0)); then engines=(IspcSharp Scalar RSProt); fi
    for spec in "${cases[@]}"; do
        read -r group scenario <<< "$spec"
        for engine in "${engines[@]}"; do
            echo "Fork $run, $scenario, $engine" >&2
            classpath="target/classes:$(cat target/cp)"
            if [[ $engine != RSProt ]]; then classpath="target/patched:$classpath"; fi
            mkdir -p "$dest/$engine"
            java --enable-native-access=ALL-UNNAMED -Xms1g -Xmx2g -Dengine="$engine" \
                -cp "$classpath" BenchKt "$group" "$scenario" "$dest/$engine" "$warm" "$ticks" \
                | awk -v fork="$run" -F, '$1 ~ /^(RSProt|Scalar|IspcSharp)$/ {print $0 "," fork}' >> "$dest/results.csv"
        done
        for engine in Scalar IspcSharp; do
            for suffix in .bin -end.bin; do
                f="$group-$scenario$suffix"
                cmp "$dest/RSProt/$f" "$dest/$engine/$f"
            done
        done
        echo "Both payload and list captures match" >&2
    done
done
python3 summarize.py "$dest/results.csv" "$runs" "$ticks" "${summary[@]}"
