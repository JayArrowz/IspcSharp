#!/usr/bin/env bash
# Measure both revisions on this runner with identical runtime and ISA settings.
set -euo pipefail

artifacts="${1:-BenchmarkDotNet.Artifacts}"
previous=$(git rev-parse HEAD^)
if [[ $(git log -1 --format=%s) == "[skip ci] Update benchmark report link" ]]; then
    previous=$(git rev-parse HEAD^^)
fi
project=benchmarks/IspcSharp.Benchmarks
iterations=7
if [[ ${RUNNER_OS:-} == macOS ]]; then
    iterations=10
fi
options=(--filter '*' --launchCount 1 --warmupCount 3 --iterationCount "$iterations" --iterationTime 175)

# Keep the checkout outside the current project tree so BenchmarkDotNet
# cannot resolve the wrong project when it generates its isolated builds.
baseline=$(mktemp -d)
git archive "$previous" | tar -x -C "$baseline"
echo "Benchmarking previous revision $previous"
(
    cd "$baseline"
    dotnet run -c Release --project "$project" -- "${options[@]}"
)

echo "Benchmarking current revision $(git rev-parse HEAD)"
dotnet run -c Release --project "$project" -- "${options[@]}" --artifacts "$artifacts"
results="$artifacts/results"
DOTNET_TieredCompilation=0 dotnet run -c Release --no-build --project "$project" -- \
    --lookup-pairs "$results/lookup-pairs.csv"
mkdir -p "$results/previous"
cp "$baseline/BenchmarkDotNet.Artifacts/results/"*-report-github.md "$results/previous/"
printf '%s\n' "$previous" "$(git rev-parse HEAD)" > "$results/revisions.txt"
