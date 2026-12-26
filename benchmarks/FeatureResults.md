# SIMD feature benchmarks

## Bit packing and lane operations

[LaneFeatureBench](IspcSharp.Benchmarks/LaneFeatureBench.cs) compares each kernel with a scalar implementation on the same 4,096 inputs. Setup verifies matching output before timing. Times are BenchmarkDotNet means in microseconds per batch on a Ryzen 9 5900X, Linux x64, .NET 10.0.10 and AVX2. Each run used one pinned logical CPU, three warm-ups and seven requested measurement iterations of 100 ms in process, with tiered compilation disabled. Speedup divides scalar time by library time. Sub-percent differences are too small to interpret.

![Speedups over scalar for 13 operations. Full-width 64-bit packing leads at 7.79×. Mixed-width 64-bit packing trails scalar at 0.97×.](lane-speedup.svg)

| Operation | Scalar µs | Library µs | Speedup |
|---|---:|---:|---:|
| First minimum and maximum indices | 3.968 | 1.280 | 3.10× |
| Pack 64-bit values, all widths 64 | 6.583 | 0.845 | 7.79× |
| Shift 64-bit lanes by one | 1.647 | 1.019 | 1.62× |
| Truncate to unsigned 32 bits | 1.984 | 0.661 | 3.00× |
| Pack 32-bit values, widths 18/17/13 | 6.830 | 3.345 | 2.04× |
| Pack 64-bit values, mixed widths 1–64 | 7.303 | 7.555 | 0.97× |
| Rotate 64-bit lanes by one | 1.753 | 0.988 | 1.77× |
| Exclusive integer prefix sums | 2.469 | 1.727 | 1.43× |
| Generated variable left and arithmetic right shifts | 3.399 | 0.782 | 4.35× |
| Swap neighbouring 64-bit lanes | 2.193 | 1.075 | 2.04× |
| Pack 64-bit values, widths 18/17/13 | 6.894 | 3.660 | 1.88× |
| Top eight indices, descending | 3.286 | 0.872 | 3.77× |
| Zero-extend 32 bits to 64 bits | 1.966 | 0.740 | 2.66× |

The packing baselines use the same validation and scalar bit writer with SIMD disabled. The 18/17/13 trace includes pairs wider than 32 bits. The library merges those in 64-bit lanes. For 64-bit inputs the automatic path uses a bulk copy or byte swap for full widths, paired packing when all widths fit 32 bits and the scalar writer for wider mixed fields. Scans and index reductions operate independently on each group of eight integers. Top-K selects from the whole input, with ties resolved by input order.

Run from the repository root with an available CPU number. After updating the table, run `python3 benchmarks/charts.py` with Python 3.10 or later to regenerate the chart.

```sh
dotnet build benchmarks/IspcSharp.Benchmarks -c Release
DOTNET_TieredCompilation=0 taskset -c 4 dotnet benchmarks/IspcSharp.Benchmarks/bin/Release/net10.0/IspcSharp.Benchmarks.dll --filter '*LaneFeatureBench*' --inProcess --warmupCount 3 --iterationCount 7 --iterationTime 100
```

A separate regression check compared existing operations with `10eca46` on the same CPU. The table shows median µs per 4,096 inputs over 60 alternating trials per build at the same executable path, swapping only the runtime DLL, each timing 30,000 calls after 3,000 warm-ups with tiered compilation disabled.

| Operation | Baseline µs | Updated µs |
|---|---:|---:|
| Integer exclusive prefix scan | 2.860 | 1.433 |
| 32-bit variable left shift | 0.810 | 0.805 |
| 64-bit uniform right shift | 1.561 | 1.553 |

The two shift loops produced identical JIT instructions apart from addresses. An initial run launching from different paths showed 3.5% and 8.5% higher shift times. The difference disappeared when both builds used the same launch command. The new mixed-width 64-bit packing path took about 3% longer than forcing scalar in this run. It checks the widths before falling back. These checks cover one AVX2 machine. Other CPUs and workloads can differ.

## Long countdowns

A follow-up to `0216486` computes the shortest and longest countdowns once per gang for strips with long loops. Lanes that finish early retain their last active value. On a Ryzen 9 5900X, the following medians compare the updated kernels with `ab8ce9e` using 11 alternating samples, seed 42, .NET 10.0.10 and a single pinned CPU. Each probe checked the results against horizontal traversal. Both columns use x64 hardware. The four-lane run disabled AVX2.

| Workload | Eight lanes (µs before → after) | Four lanes (µs before → after) |
|---|---:|---:|
| Mixed 0–96 steps | 3,704 → 2,575 | 6,354 → 4,959 |
| One long lane | 1,987 → 1,423 | 3,842 → 2,832 |
| Uniform 96 steps | 2,983 → 2,140 | 6,374 → 4,040 |
| Mixed 0–2 steps | 79.4 → 79.6 | 229.3 → 222.0 |
| Stripes | 1,783 → 1,787 | 3,682 → 3,710 |

## Regression checks for `0216486` against `ab8ce9e`

We ran all 141 BenchmarkDotNet cases on a Ryzen 9 5900X running Linux x64 with .NET 10.0.10 and AVX2. The table shows elapsed time for the affected methods. Each build used the same 51 configurations and a single job per configuration, including RMQ. We removed the redundant RMQ job attributes from the baseline for this comparison.

| Workload | Before (µs) | Updated (µs) | Time change | Paired time change |
|---|---:|---:|---:|---:|
| GatherRead SIMD | 1,622.6 | 748.8 | −53.9% | −47.2% |
| DoubleTonemap SIMD | 2,252.1 | 1,443.2 | −35.9% | −39.1% |
| RmqQuery SIMD | 4,721.0 | 3,859.0 | −18.3% | −17.3% |
| Coherent lookup, 0% shared | 621.0 | 424.5 | −31.6% | −25.2% |
| Coherent lookup, 50% shared | 608.3 | 405.4 | −33.4% | −24.3% |
| Coherent lookup, 100% shared | 244.7 | 200.2 | −18.2% | −6.0% |
| Compact tiles, 96 uniform steps | 3,642.9 | 2,071.3 | −43.1% | −28.8% |
| Compact tiles, stripes | 2,220.4 | 2,089.1 | −5.9% | +1.0% |
| Compact tiles, 0–2 steps | 84.4 | 83.2 | −1.3% | +2.0% |
| Packed filter, 1% selected | 147.7 | 144.0 | −2.5% | −1.4% |
| Packed filter, 50% selected | 902.3 | 868.4 | −3.8% | −0.1% |
| Packed filter, 99% selected | 468.8 | 455.5 | −2.8% | −0.8% |

The paired column compares medians from 15 alternating samples using the same arrays in one process, pinned to one CPU for serial kernels and four CPUs for parallel kernels. Cross-launch timings moved even for unchanged methods. Parallel Newton square root, Mandelbrot, byte saturating add and short saturating mix took 8–22% longer in separate launches. All four were within 1.2% in the paired check. The unchanged 1% mask walk still measured 4.6% slower. Treat small differences as inconclusive.

On the updated build, compact stripes and uniform tiles both ran about 2.1× faster than row traversal. Compact traversal took 4% longer than rows on mixed 0–96 steps and 8% longer with one long lane. The coherent hint cost up to 7% over ordinary gathers on mixed inputs. Both lookup paths improved against their previous implementations. These local results do not establish performance on Intel or Apple Silicon.

Run the full suite from a Release build with BenchmarkDotNet 0.15.8 using the same CPU affinity for both revisions.

```sh
DOTNET_TieredCompilation=0 taskset -c 2-5 dotnet benchmarks/IspcSharp.Benchmarks/bin/Release/net10.0/IspcSharp.Benchmarks.dll --filter '*' --inProcess --warmupCount 2 --iterationCount 6 --iterationTime 90 --launchCount 1
```

## Earlier comparison against `049edfe`

In a paired comparison with `049edfe`, 50% shared lookups ran 2.57× faster and 75% shared lookups ran 1.17× faster. The 0–2 step spatial workload improved 7.72×. Moving 32 matches to the front of a sparse filter no longer cost 2.7×. Grouped branches improved 1.31×. A separate check against `ee5266d` with seed 42 put 75% shared lookups at 546 µs versus 713 µs on that earlier revision.

**How to read the two runs.** Use the [paired measurements](#paired-cross-check) for changes between revisions and the BenchmarkDotNet results below for comparisons with other methods in the same launch. Absolute times varied substantially between launches. For example, the unchanged grouped branch reference took 292 µs in the original 25-case baseline, 551 µs in the expanded baseline and 311 µs in the updated run. The expanded runs alone suggest slower random and fully shared lookups and slower branches. Those slowdowns did not repeat when alternating revisions in one process.

**Remaining differences.** The 0–2 step case trailed rows by 4% in BenchmarkDotNet and beat rows by 13% in the paired check. Paired timings for the 99% filter, the dense-last filter and the filters selecting every eighth or sixteenth item were 0.7–2.7% slower than the previous revision. They all retained their lead over the bit walk. The uniform 96-step case was essentially unchanged in paired timings. In BenchmarkDotNet, stripes remained 2.05× faster than rows and uniform work remained 1.28× faster.

## BenchmarkDotNet

These are BenchmarkDotNet 0.15.8 means from one Linux x64 machine running .NET 10.0.10 on a Ryzen 9 5900X. The process used one pinned CPU, AVX2 with eight float lanes, FMA, and disabled tiered compilation. The run used one in-process launch, three warmups and nine measurement iterations targeting 120 ms each. Each input contains 1,048,576 elements except for the 512×512 spatial workloads.

Both runs used the same 43 [benchmark cases](IspcSharp.Benchmarks/FeatureBenchmarks.cs), including the original 25. The baseline used the runtime and generator at `049edfe` with the expanded benchmark file. The after run used the updated runtime and generator. All timings are means in microseconds. The last column divides the reference time by the feature time in the after run.

| Workload | Reference | Feature | Reference before | Feature before | Reference after | Feature after | Speedup vs reference |
|---|---|---|---:|---:|---:|---:|---:|
| Filter, 1% pass | Scalar | Packed | 786.1 | 133.0 | 786.9 | 136.4 | 5.77× |
| Filter, 50% pass | Scalar | Packed | 4029.1 | 807.6 | 4028.0 | 865.3 | 4.66× |
| Filter, 99% pass | Scalar | Packed | 814.0 | 435.2 | 831.6 | 457.3 | 1.82× |
| Filter, 1% pass | MaskWalk | Packed | 176.6 | 133.0 | 179.3 | 136.4 | 1.31× |
| Filter, 50% pass | MaskWalk | Packed | 1354.5 | 807.6 | 1417.8 | 865.3 | 1.64× |
| Filter, 99% pass | MaskWalk | Packed | 948.0 | 435.2 | 1017.4 | 457.3 | 2.22× |
| Filter, 32 consecutive hits | DenseLast | DenseFirst | 148.4 | 389.4 | 150.4 | 147.2 | 1.02× |
| Lookup, 0% shared | Gather | Coherent | 1356.4 | 711.6 | 1026.6 | 838.9 | 1.22× |
| Lookup, 10% shared | Gather | Coherent | 1350.7 | 815.6 | 1023.6 | 825.3 | 1.24× |
| Lookup, 25% shared | Gather | Coherent | 1336.4 | 1008.9 | 1024.6 | 807.9 | 1.27× |
| Lookup, 50% shared | Gather | Coherent | 1314.9 | 1381.2 | 1015.6 | 794.0 | 1.28× |
| Lookup, 75% shared | Gather | Coherent | 1302.2 | 830.3 | 985.8 | 771.3 | 1.28× |
| Lookup, 90% shared | Gather | Coherent | 1286.5 | 464.1 | 983.9 | 613.8 | 1.60× |
| Lookup, 100% shared | Gather | Coherent | 1302.8 | 248.4 | 983.8 | 438.8 | 2.24× |
| Spatial, 0–2 steps | Rows | Compact | 151.6 | 631.3 | 104.0 | 108.0 | 0.96× |
| Spatial, 0–96 steps | Rows | Compact | 4479.1 | 5060.8 | 4008.0 | 4021.0 | 1.00× |
| Spatial, one long pixel per tile | Rows | Compact | 2402.7 | 5464.7 | 2175.7 | 2094.1 | 1.04× |
| Spatial, vertical stripes | Rows | Compact | 4502.6 | 2031.3 | 4131.5 | 2017.3 | 2.05× |
| Spatial, 96 uniform steps | Rows | Compact | 4501.7 | 3165.0 | 4104.1 | 3217.6 | 1.28× |
| Branch, random signs | AnyGuards | FullBranches | 686.6 | 206.4 | 773.8 | 299.3 | 2.59× |
| Branch, groups of 256 | AnyGuards | FullBranches | 551.0 | 164.2 | 310.9 | 306.2 | 1.02× |
| Sine × cosine | Separate | Paired | 1008.0 | 1446.0 | 1300.0 | 1075.0 | 1.21× |
| Unsigned compare, shift and multiply | Scalar | UnsignedSimd | 3672.3 | 306.8 | 3812.2 | 313.1 | 12.18× |

## Workloads

- The filter emits selected values in input order. The mask walk visits each gang separately. The burst test rotates the same 32 matches from the end of a 1% filter to the front, so its ideal ratio is 1.
- Lookup percentages are the probability that all eight lanes share one index into a 16,384-float table. Other groups use independent random keys.
- Spatial tests use 512×512 countdowns. Stripes alternate 2 and 96 steps every four columns. The one-long-pixel case assigns 96 steps to the first pixel of each 4×2 tile and one step to each neighbor.
- The branch reference uses two masked `Any()` guards. The generated kernel can blend these two short arithmetic arms into a single store. The trig reference uses two SIMD calls. The unsigned scalar reference takes its branch about half the time.

## Paired cross-check

The 33 additional workload combinations plus two branch cases, trig and unsigned arithmetic ran in a separate timing harness. The two builds ran in the same .NET process using separate assembly load contexts and the same input arrays. Each case rotated the old kernel, new kernel and a reference through 11 timed batches per seed. The table gives the median of the three per-seed medians in microseconds. Seeds were 42, 77 and 911. Output checks ran before timing. Compare times within each table. The branch inputs use the same seed 42 in all three runs.

| Workload | Input | Before | After | Reference | Before ÷ after |
|---|---|---:|---:|---:|---:|
| Lookup | 0% shared | 561.4 | 429.8 | 849.6 | 1.31× |
| Lookup | 10% shared | 660.1 | 426.8 | 845.3 | 1.55× |
| Lookup | 25% shared | 837.0 | 421.8 | 833.5 | 1.98× |
| Lookup | 50% shared | 1374.7 | 535.0 | 818.8 | 2.57× |
| Lookup | 75% shared | 648.8 | 556.0 | 837.3 | 1.17× |
| Lookup | 90% shared | 343.2 | 305.2 | 1087.2 | 1.12× |
| Lookup | 100% shared | 171.4 | 143.6 | 787.6 | 1.19× |
| Tile | 0 steps | 514.3 | 27.4 | 49.1 | 18.74× |
| Tile | 1 step | 529.8 | 40.9 | 58.8 | 12.96× |
| Tile | 4 steps | 536.5 | 108.9 | 128.9 | 4.93× |
| Tile | 16 steps | 852.6 | 507.6 | 532.4 | 1.68× |
| Tile | 96 steps | 3010.0 | 3004.2 | 3982.9 | 1.00× |
| Tile | Mixed 0-2 | 579.4 | 75.0 | 86.5 | 7.72× |
| Tile | Mixed 1-3 | 591.1 | 99.2 | 110.2 | 5.96× |
| Tile | Mixed 0-96 | 5008.1 | 3711.2 | 3732.4 | 1.35× |
| Tile | Mixed 1-96 | 4978.3 | 3705.3 | 3734.0 | 1.34× |
| Tile | One long pixel | 5439.2 | 1997.1 | 2018.0 | 2.72× |
| Tile | One zero pixel | 5015.2 | 3945.6 | 3976.6 | 1.27× |
| Filter | 1% hits | 140.9 | 139.2 | 228.4 | 1.01× |
| Filter | 3% hits | 275.6 | 270.5 | 452.7 | 1.02× |
| Filter | 5% hits | 327.8 | 325.0 | 677.1 | 1.01× |
| Filter | 10% hits | 1063.5 | 597.8 | 1038.8 | 1.78× |
| Filter | 25% hits | 1007.0 | 974.6 | 1292.7 | 1.03× |
| Filter | 50% hits | 861.4 | 825.3 | 1492.7 | 1.04× |
| Filter | 99% hits | 423.2 | 429.1 | 1170.0 | 0.99× |
| Filter | Dense first | 395.0 | 147.8 | 228.3 | 2.67× |
| Filter | Dense last | 146.8 | 147.8 | 232.0 | 0.99× |
| Filter | Every 16th | 89.7 | 92.1 | 168.3 | 0.97× |
| Filter | Every 8th | 142.8 | 144.7 | 231.8 | 0.99× |
| Filter | Every 4th | 241.4 | 233.4 | 352.3 | 1.03× |
| Filter | N = 32 | 0.0467 | 0.0184 | 0.0190 | 2.54× |
| Filter | N = 128 | 0.1704 | 0.0589 | 0.0768 | 2.89× |
| Filter | N = 512 | 0.5474 | 0.2157 | 0.2887 | 2.54× |
| Branch | Random signs | 157.1 | 99.4 | 371.1 | 1.58× |
| Branch | Groups of 256 | 134.4 | 102.6 | 257.7 | 1.31× |
| Trig | Sine × cosine | 765.4 | 773.9 | 804.8 | 0.99× |
| Unsigned | Unsigned arithmetic | 308.4 | 276.6 | 3741.0 | 1.11× |

The references are plain gathers, row traversal, a per-gang bit walk, two branch guards, separate trig functions and scalar unsigned arithmetic. The small filters use 50% random matches. The periodic filters select one item every 4, 8 or 16 elements. In spatial cases with a single outlier, each 4×2 tile has either one 96-step pixel among one-step neighbors or one zero-step pixel among 96-step neighbors.

## Reproduce the BenchmarkDotNet run

Run from the repository root and select an available CPU for `taskset`.

```sh
dotnet build -c Release -m:1 benchmarks/IspcSharp.Benchmarks
DOTNET_TieredCompilation=0 taskset -c 2 dotnet benchmarks/IspcSharp.Benchmarks/bin/Release/net10.0/IspcSharp.Benchmarks.dll \
  --filter '*PackedFilterBench*' '*CoherentLookupBench*' '*CoherentBranchBench*' '*PairedTrigBench*' '*UnsignedBench*' '*SpatialWorkBench*' \
  --inProcess --warmupCount 3 --iterationCount 9 --iterationTime 120 --launchCount 1
```

These short single-core measurements cover the generated hot paths. Parallel scaling, other architectures, half conversion, profiling overhead and individual runtime helpers were outside this run.
