# SIMD feature benchmarks

These are BenchmarkDotNet 0.15.8 means from one Linux x64 machine running .NET 10.0.10 on a Ryzen 9 5900X. The process used one pinned CPU, AVX2 with eight float lanes, FMA, and disabled tiered compilation. The run used one in-process launch, three warmups and nine measurement iterations targeting 120 ms each. Each input contains 1,048,576 elements except for the 512×512 spatial workloads.

Speedup is the baseline mean divided by the feature mean. Each row compares two implementations of the same workload in [FeatureBenchmarks.cs](IspcSharp.Benchmarks/FeatureBenchmarks.cs). The branch baseline implements the previous pair of masked `Any()` guards. The trig baseline calls the individual SIMD functions. Filtering and unsigned kernels use scalar baselines because the generator previously lacked those operations.

| Workload | Baseline | Feature | Baseline µs | Feature µs | Speedup |
|---|---|---|---:|---:|---:|
| Filter, 1% pass | Scalar | Packed | 805.1 | 393.0 | 2.05× |
| Filter, 50% pass | Scalar | Packed | 4066.6 | 836.8 | 4.86× |
| Filter, 99% pass | Scalar | Packed | 805.7 | 437.0 | 1.84× |
| Filter, 1% pass | Mask walk | Packed | 184.7 | 393.0 | 0.47× |
| Filter, 50% pass | Mask walk | Packed | 1369.3 | 836.8 | 1.64× |
| Filter, 99% pass | Mask walk | Packed | 947.4 | 437.0 | 2.17× |
| Lookup, one key per gang | Gather | Coherent index | 1054.6 | 463.5 | 2.28× |
| Lookup, random keys | Gather | Coherent index | 1072.3 | 1168.0 | 0.92× |
| Branch, random signs | Any guards | Full branches | 775.9 | 393.7 | 1.97× |
| Branch, groups of 256 | Any guards | Full branches | 328.3 | 341.1 | 0.96× |
| Sine × cosine | Separate SIMD | Paired SIMD | 1198 | 1034 | 1.16× |
| Spatial, vertical stripes | Horizontal | Compact | 4565 | 2961 | 1.54× |
| Spatial, uniform work | Horizontal | Compact | 4559 | 5654 | 0.81× |
| Unsigned compare, shift and multiply | Scalar | SIMD | 3704.6 | 313.8 | 11.81× |

## Choosing a path

- A mask walk won for very sparse filters. The packed store benefited most at moderate and high occupancy.
- Use `CoherentIndex` for repeated indices. Testing unrelated keys costs extra work. The lookup table here had 16,384 floats.
- The grouped branch comparison was noisy (baseline standard deviation 48.3 µs). There was no clear speedup for that case.
- Compact gangs avoid idle lanes when expensive and cheap pixels occupy adjacent vertical stripes. This synthetic workload alternates 2 and 96 steps in stripes as wide as a compact gang. The uniform case always runs 96 steps. Horizontal gangs retain a memory-access advantage when the work is uniform.
- The unsigned benchmark uses random data near a 50% branch probability. This speedup depends on the scalar branch cost.

## Reproduce

Run from the repository root and select an available CPU for `taskset`.

```sh
dotnet build -c Release -m:1 benchmarks/IspcSharp.Benchmarks
DOTNET_TieredCompilation=0 taskset -c 2 dotnet benchmarks/IspcSharp.Benchmarks/bin/Release/net10.0/IspcSharp.Benchmarks.dll \
  --filter '*PackedFilterBench*' '*CoherentLookupBench*' '*CoherentBranchBench*' '*PairedTrigBench*' '*UnsignedBench*' '*SpatialWorkBench*' \
  --inProcess --warmupCount 3 --iterationCount 9 --iterationTime 120 --launchCount 1
```

These short single-core measurements cover the generated hot paths. Parallel scaling, other architectures, half conversion, profiling overhead and individual runtime helpers were outside this run.
