#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ ${1:-} == --help ]]; then exec python3 benchmark.py --help; fi
if [[ ${1:-} == --no-build ]]; then shift; else ./build.sh; fi
gpu=()
for arg in "$@"; do
    if [[ $arg == --gpu ]]; then gpu=(--gpu); fi
done
python3 bridge/test_native.py "${gpu[@]}"
bash bridge/check_npcs.sh "${gpu[@]}"
classpath="target/patched:target/classes:$(cat target/cp)"
for engine in Scalar IspcSharp; do
    java --enable-native-access=ALL-UNNAMED -Dengine="$engine" -cp "$classpath" bridge/CacheTest.java
done
java --enable-native-access=ALL-UNNAMED -Dengine=IspcSharp -Dworkers=4 \
    -cp "$classpath" bridge/WorkerTest.java
python3 benchmark.py "$@"
