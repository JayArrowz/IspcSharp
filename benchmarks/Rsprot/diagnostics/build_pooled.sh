#!/usr/bin/env bash
# Temporary staging experiment. Keep both the library and timed AOT build intact.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p target
probe=$(mktemp -d target/gpu-probe.XXXXXX)
lib=$probe/src/IspcSharp.Vulkan
bench=$probe/benchmarks/Rsprot
mkdir -p "$bench/native" "$bench/diagnostics"
tar -C ../.. --exclude=bin --exclude=obj -cf - src/IspcSharp src/IspcSharp.Generators src/IspcSharp.Vulkan |
    tar -C "$probe" -xf -
cp native/*.{cs,csproj} "$bench/native/"
cp diagnostics/GpuTiming.cs "$bench/diagnostics/"
patch --batch -d "$lib" -p1 <diagnostics/staging.patch
dotnet publish "$bench/native/Visibility.csproj" -c Release -r linux-x64 -m:1 \
    -p:UseSharedCompilation=false -p:GpuTiming=true -o target/gpu-pooled
