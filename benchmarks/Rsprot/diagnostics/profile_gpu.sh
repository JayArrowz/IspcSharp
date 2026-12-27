#!/usr/bin/env bash
# Keep instrumentation out of the timed NativeAOT binary.
set -euo pipefail
cd "$(dirname "$0")/.."
cpu=${CPU:-4}
dotnet publish native/Visibility.csproj -c Release -r linux-x64 -m:1 \
    -p:UseSharedCompilation=false -p:GpuTiming=true -o target/gpu-timing
for scene in mixed resize packed churn; do
    python3 diagnostics/stages.py "$scene" --cpu "$cpu" --reference gpu --order 33333333 --label simd-profile
    python3 diagnostics/stages.py "$scene" --cpu "$cpu" --gpu --label profile
    python3 diagnostics/stages.py "$scene" --cpu "$cpu" --gpu-timing --label profile
done
python3 diagnostics/gpu_summary.py
