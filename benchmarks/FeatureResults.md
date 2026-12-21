# SIMD feature benchmarks

These are BenchmarkDotNet 0.15.8 means from one Linux x64 machine running .NET 10.0.10 on a Ryzen 9 5900X. The process used one pinned CPU, AVX2 with eight float lanes, FMA, and disabled tiered compilation. The run used one in-process launch, three warmups and nine measurement iterations targeting 120 ms each. Each input contains 1,048,576 elements except for the 512×512 spatial workloads.

Both runs used the same 25 [benchmark cases](IspcSharp.Benchmarks/FeatureBenchmarks.cs). The **before** columns are a fresh run of `ee5266d`. The **after** columns use the optimized code on the same machine. All times are means in microseconds, so lower is better. The last column divides the reference time by the feature time in the after run. A ratio above 1 means the feature won.

| Workload | Reference | Feature | Reference before | Feature before | Reference after | Feature after | Speedup vs reference |
|---|---|---|---:|---:|---:|---:|---:|
| Filter, 1% pass | Scalar | Packed | 899.6 | 399.6 | 770.2 | 134.0 | 5.75× |
| Filter, 50% pass | Scalar | Packed | 4053.1 | 855.5 | 4021.9 | 803.9 | 5.00× |
| Filter, 99% pass | Scalar | Packed | 817.2 | 435.2 | 803.2 | 436.9 | 1.84× |
| Filter, 1% pass | MaskWalk | Packed | 178.0 | 399.6 | 168.5 | 134.0 | 1.26× |
| Filter, 50% pass | MaskWalk | Packed | 1357.8 | 855.5 | 1328.7 | 803.9 | 1.65× |
| Filter, 99% pass | MaskWalk | Packed | 929.1 | 435.2 | 915.4 | 436.9 | 2.10× |
| Lookup, one key per gang | Gather | Coherent | 976.2 | 456.3 | 982.8 | 445.7 | 2.21× |
| Lookup, random keys | Gather | Coherent | 1057.5 | 1165.3 | 1064.2 | 894.3 | 1.19× |
| Spatial, vertical stripes | Rows | Compact | 4625.0 | 3231.0 | 4486.0 | 1986.0 | 2.26× |
| Spatial, uniform work | Rows | Compact | 4549.0 | 5626.0 | 4488.0 | 3301.0 | 1.36× |
| Branch, random signs | AnyGuards | FullBranches | 800.0 | 362.9 | 800.7 | 363.6 | 2.20× |
| Branch, groups of 256 | AnyGuards | FullBranches | 297.5 | 338.7 | 294.3 | 327.8 | 0.90× |
| Sine × cosine | Separate | Paired | 1195.0 | 1035.0 | 1186.0 | 1022.0 | 1.16× |
| Unsigned compare, shift and multiply | Scalar | UnsignedSimd | 3628.1 | 302.8 | 3600.8 | 304.8 | 11.81× |

## Reading the results

- The generated filter packs selected values in order. For simple comparisons it first walks the hits from four gangs together. The first batch over 25% occupancy switches the remainder of that chunk to vector stores. The mask-walk reference walks each gang separately.
- The lookup table contains 16,384 floats. On eight-lane AVX2, a failed shared-index check now falls through to an inline, bounds-checked hardware gather. Grouped indices still use a broadcast.
- The spatial loop alternates 2 and 96 steps in vertical stripes as wide as a compact gang. The uniform case always runs 96 steps. Compact gangs skip masked updates while all lanes remain active. Short, memory-bound kernels can still favor row traversal.
- The branch reference uses a pair of masked `Any()` guards. The full-branch version won with random signs but was slower with groups of 256 in both runs. This benchmark is separate from the shared-index optimization.
- The trig reference calls separate SIMD functions. The unsigned scalar comparison uses random input and roughly 50% branch probability. Small differences between runs can reflect CPU and measurement variation.

## Reproduce

Run from the repository root and select an available CPU for `taskset`.

```sh
dotnet build -c Release -m:1 benchmarks/IspcSharp.Benchmarks
DOTNET_TieredCompilation=0 taskset -c 2 dotnet benchmarks/IspcSharp.Benchmarks/bin/Release/net10.0/IspcSharp.Benchmarks.dll \
  --filter '*PackedFilterBench*' '*CoherentLookupBench*' '*CoherentBranchBench*' '*PairedTrigBench*' '*UnsignedBench*' '*SpatialWorkBench*' \
  --inProcess --warmupCount 3 --iterationCount 9 --iterationTime 120 --launchCount 1
```

These short single-core measurements cover the generated hot paths. Parallel scaling, other architectures, half conversion, profiling overhead and individual runtime helpers were outside this run.
