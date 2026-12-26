#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
warm=${WARM:-192}
ticks=${TICKS:-160}
runs=${RUNS:-2}
(( warm >= 0 && ticks > 0 && runs > 0 ))
if [[ -n ${CPU:-} ]]; then
    taskset -pc "$CPU" $$ >&2
fi
mvn -q -Dkotlin.compiler.daemon=false compile org.apache.maven.plugins:maven-dependency-plugin:3.8.1:build-classpath -Dmdep.outputFile=target/cp
dotnet build -c Release -m:1 -p:UseSharedCompilation=false
echo 'engine,group,scenario,tick,player_ns,npc_ns,player_bytes,npc_bytes' > target/results.csv
for ((run=1;run<=runs;run++)); do
    for spec in "16 idle" "16 mixed" "25 mixed"; do
        read -r group scenario <<< "$spec"
        echo "Run $run, group $group, $scenario" >&2
        args=("$group" "$scenario" target "$warm" "$ticks")
        java -Xbatch -Xms1g -Xmx2g -cp "target/classes:$(cat target/cp)" BenchKt "${args[@]}" \
            | grep '^RSProt,' >> target/results.csv
        DOTNET_TieredCompilation=0 dotnet bin/Release/net10.0/Rsprot.dll "${args[@]}" >> target/results.csv
    done
done
python3 summarize.py target/results.csv
