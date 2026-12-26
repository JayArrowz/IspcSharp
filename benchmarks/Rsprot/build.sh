#!/usr/bin/env bash
# An optional path allows the same build steps on an archived benchmark.
set -euo pipefail
cd "${1:-$(dirname "$0")}"
mkdir -p target
if [[ ! -s target/model-sources.jar ]]; then
    curl -fsSL https://repo.maven.apache.org/maven2/net/rsprot/osrs-243-model/1.0.0-ALPHA-20261211/osrs-243-model-1.0.0-ALPHA-20261211-sources.jar -o target/model-sources.jar
fi
python3 bridge/attach.py
mvn -q -Dkotlin.compiler.daemon=false compile org.apache.maven.plugins:maven-dependency-plugin:3.8.1:build-classpath -Dmdep.outputFile=target/cp
model=$(tr ':' '\n' < target/cp | grep /osrs-243-model/)
mvn -q -Dkotlin.compiler.daemon=false -Poverlay -Dmodel="$model" compile
dotnet publish native/Visibility.csproj -c Release -r linux-x64 -m:1 -p:UseSharedCompilation=false -o target/aot
