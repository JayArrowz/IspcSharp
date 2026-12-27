#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p target
if [[ ! -s target/model-sources.jar ]]; then
    curl -fsSL https://repo.maven.apache.org/maven2/net/rsprot/osrs-243-model/1.0.0-ALPHA-20261211/osrs-243-model-1.0.0-ALPHA-20261211-sources.jar -o target/model-sources.jar
fi
python3 bridge/attach.py
mvn -q -Dkotlin.compiler.daemon=false compile org.apache.maven.plugins:maven-dependency-plugin:3.8.1:build-classpath -Dmdep.outputFile=target/cp
model=$(tr ':' '\n' < target/cp | grep /osrs-243-model/)
mvn -q -Dkotlin.compiler.daemon=false -Poverlay -Dmodel="$model" compile
# Isolate the experimental protocol classes so the CPU and visibility-only
# paths keep the same bytecode and JIT decisions as before the experiment.
python3 bridge/attach.py --pipeline
mvn -q -Dkotlin.compiler.daemon=false -Poverlay -Dmodel="$model" \
    -Dsources=target/stream-overlay -Dclasses=target/stream-classes compile
python3 bridge/attach.py --resident
mvn -q -Dkotlin.compiler.daemon=false -Poverlay -Dmodel="$model" \
    -Dsources=target/resident-overlay -Dclasses=target/resident-classes compile
# Keep the larger NativeAOT image out of the existing modes. Use the same
# experimental image for all contenders in the resident comparison.
publish=(dotnet publish native/Visibility.csproj -c Release -r linux-x64 -m:1 -p:UseSharedCompilation=false)
"${publish[@]}" -p:IncludeResident=false -o target/aot
mkdir -p target/resident-run/target
for name in cp classes patched stream-classes resident-classes; do
    ln -sfn "../../$name" "target/resident-run/target/$name"
done
"${publish[@]}" -p:IncludeResident=true -o target/resident-run/target/aot
