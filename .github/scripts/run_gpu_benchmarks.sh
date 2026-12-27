#!/usr/bin/env bash
# All comparisons use the same CPU, Vulkan device and build.
set -euo pipefail
project=benchmarks/IspcSharp.Benchmarks
out=${1:-BenchmarkDotNet.Artifacts/gpu}
mkdir -p "$out"
export ISPCSHARP_REQUIRE_GPU=1
dotnet build "$project" -c Release -f net10.0
git rev-parse HEAD > "$out/revision.txt"
for suite in gpu gpu-manual gpu-api gpu-features gpu-parity gpu-reductions; do
    dotnet run --no-build -c Release -f net10.0 --project "$project" -- "--$suite" | tee "$out/$suite.txt"
done
