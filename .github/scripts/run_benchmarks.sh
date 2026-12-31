#!/usr/bin/env bash
# Measure both revisions on this runner with identical runtime and ISA settings.
set -euo pipefail

artifacts="${1:-BenchmarkDotNet.Artifacts}"
# A series of tuning commits can be measured against its starting point.
# Never build an arbitrary ref or a revision outside the branch's history.
previous=$(git log -1 --format='%(trailers:key=Benchmark-base,valueonly)')
if [[ -n $previous ]]; then
    [[ $previous =~ ^[0-9a-f]{40}$ ]] && git merge-base --is-ancestor "$previous" HEAD^ || {
        echo "Benchmark-base must be the full SHA of an ancestor of HEAD" >&2
        exit 1
    }
elif [[ $(git log -1 --format=%s) == "[skip ci] Update benchmark report link" ]]; then
    previous=$(git rev-parse HEAD^^)
else
    previous=$(git rev-parse HEAD^)
fi
project=benchmarks/IspcSharp.Benchmarks
iterations=7
if [[ ${RUNNER_OS:-} == macOS ]]; then
    iterations=10
fi
# Use optimized code from the first call in each isolated benchmark process.
options=(--launchCount 1 --warmupCount 3 --iterationCount "$iterations"
         --iterationTime 175 --envVars DOTNET_TieredCompilation:0)

# Keep the checkout outside the current project tree so BenchmarkDotNet
# cannot resolve the wrong project when it generates its isolated builds.
baseline=$(mktemp -d)
git archive "$previous" | tar -x -C "$baseline"
echo "Benchmarking previous revision $previous"
(
    # The archive has no .git metadata. Match the repository's CS1591 setting
    # even when Roslyn misses .editorconfig under a symlinked macOS temp path.
    cd -P "$baseline"
    dotnet run -c Release --project "$project" \
        -p:MinVerSkip=true -p:EnableSourceControlManagerQueries=false \
        -p:EnableSourceLink=false -p:NoWarn=1591 -- --filter '*' "${options[@]}"
)

echo "Benchmarking current revision $(git rev-parse HEAD)"
dotnet run -c Release --project "$project" -- --filter '*' "${options[@]}" --artifacts "$artifacts"
results="$artifacts/results"
DOTNET_TieredCompilation=0 dotnet run -c Release --no-build --project "$project" -- \
    --lookup-pairs "$results/lookup-pairs.csv"
mkdir -p "$results/previous"
cp "$baseline/BenchmarkDotNet.Artifacts/results/"*-report-github.md "$results/previous/"
printf '%s\n' "$previous" "$(git rev-parse HEAD)" > "$results/revisions.txt"

# Keep diagnostics separate from the timing processes. Each revision gets a
# fresh JIT with the job's ISA settings and the same tiering policy as above.
dump_jit() {
    DOTNET_TieredCompilation=0 DOTNET_JitDisasm='*_Simd *WideProducts* *_ParallelSimd* LaneShiftSimd RotateSimd ShuffleSimd TopKSimd Pack64Auto WidenSimd NarrowSimd MaskWalk SimdVByte SimdVShort Full64Simd Pack32Simd ArgMinMaxSimd Separate Plain TopK Pack PackGreaterThan SumBytes LookupIndependent PackedStoreActive' \
        dotnet "$artifacts/jit/JitDump.dll" "$1/bin/Release/net10.0/IspcSharp.Benchmarks.dll" > "$2"
    grep -q 'Assembly listing for method .*:IntMix_Simd(' "$2"
}

dotnet build .github/scripts/JitDump.cs -c Release -o "$artifacts/jit"
dump_jit "$baseline/$project" "$results/previous/kernels.asm"
dump_jit "$project" "$results/kernels.asm"

# Recheck every flagged method on this host in the opposite order. Use the
# same job settings and fresh processes. Preserve both original result sets.
python_cmd=python3
if [[ ${RUNNER_OS:-} == Windows ]]; then
    python_cmd=python
fi
"$python_cmd" .github/scripts/recheck.py "$results" > "$artifacts/recheck-filters.txt"
filters=()
while IFS= read -r pattern; do
    filters+=("${pattern%$'\r'}")
done < "$artifacts/recheck-filters.txt"
if [[ -s "$artifacts/recheck-filters.txt" ]]; then
    echo "Rechecking flagged methods, current revision first"
    dotnet run -c Release --no-build --project "$project" -- \
        --filter "${filters[@]}" "${options[@]}" --artifacts "$artifacts/recheck"
    (
        cd -P "$baseline"
        dotnet run -c Release --no-build --project "$project" \
            -p:MinVerSkip=true -p:EnableSourceControlManagerQueries=false \
            -p:EnableSourceLink=false -p:NoWarn=1591 -- \
            --filter "${filters[@]}" "${options[@]}" --artifacts recheck
    )
    mkdir -p "$results/recheck/previous"
    cp "$artifacts/recheck/results/"*-report-github.md "$results/recheck/"
    cp "$baseline/recheck/results/"*-report-github.md "$results/recheck/previous/"
fi
