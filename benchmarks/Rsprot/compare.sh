#!/usr/bin/env bash
# Sequential single-worker trials, reversing engine order between forks.
set -euo pipefail
cd "$(dirname "$0")"
warm=${WARM:-64}
ticks=${TICKS:-96}
runs=${RUNS:-2}
(( warm >= 0 && ticks > 0 && runs > 0 ))
if [[ ${1:-} != --no-build ]]; then
    mkdir -p target
    if [[ ! -s target/model-sources.jar ]]; then
        curl -fsSL https://repo.maven.apache.org/maven2/net/rsprot/osrs-243-model/1.0.0-ALPHA-20261211/osrs-243-model-1.0.0-ALPHA-20261211-sources.jar -o target/model-sources.jar
    fi
    python3 bridge/attach.py
    mvn -q -Dkotlin.compiler.daemon=false compile org.apache.maven.plugins:maven-dependency-plugin:3.8.1:build-classpath -Dmdep.outputFile=target/cp
    model=$(tr ':' '\n' < target/cp | grep /osrs-243-model/)
    mvn -q -Dkotlin.compiler.daemon=false -Poverlay -Dmodel="$model" compile
    dotnet publish native/Visibility.csproj -c Release -r linux-x64 -m:1 -p:UseSharedCompilation=false -o target/aot
fi
python3 bridge/test_native.py
if [[ -n ${CPU:-} ]]; then
    taskset -pc "$CPU" $$ >&2
fi
dest=target/fair${RESULT_SUFFIX:-}
mkdir -p "$dest"
echo 'engine,group,scenario,tick,player_ns,npc_ns,player_bytes,npc_bytes,fork' > "$dest/results.csv"
for ((run=1;run<=runs;run++)); do
    engines=(RSProt Scalar IspcSharp)
    if ((run % 2 == 0)); then engines=(IspcSharp Scalar RSProt); fi
    for spec in "16 mixed" "25 churn"; do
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
python3 summarize.py "$dest/results.csv" "$runs" "$ticks"
