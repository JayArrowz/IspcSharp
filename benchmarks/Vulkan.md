# Vulkan compute benchmarks

At 262,144 elements, batching eight dependent Tonemap calls cut wall time from 404 µs to 87 µs on an RTX 3080. Parallel SIMD took 364 µs. At 4,096 elements, CPU SIMD was faster even with batching. Both float reductions favored parallel SIMD at the three sizes below. The [dedicated reduction benchmark](Reductions.md) also measures 16,777,216 elements, where resident GPU reductions won.

## Public API comparison

Run `dotnet run -c Release --project benchmarks/IspcSharp.Benchmarks -- --gpu-api`. The [benchmark](IspcSharp.Benchmarks/GpuApiBenchmarks.cs) checks the four outputs against a scalar reference before measurement. These are median microseconds across 11 rotating samples after warmup on .NET 10, Ryzen 9 5900X (AVX2, 24 logical threads) and GeForce RTX 3080. GPU times include submission and completion with resident buffers. The same inputs work at both widths because the equality test uses blocks of 32 identical or strictly increasing integers.

| Operation | Elements | SIMD | Parallel SIMD | GPU, 8 lanes | GPU, 32 lanes |
|---|---:|---:|---:|---:|---:|
| Widen, transform and store ushort | 262,144 | 875.626 | 173.814 | 41.100 | **38.404** |
| Masked equality with shared value | 262,144 | 194.438 | **41.588** | 60.521 | 46.961 |
| Three-component dot | 262,144 | 145.173 | **34.216** | 50.922 | 52.369 |
| Widen, transform and store ushort | 1,048,576 | 1,781.933 | 308.634 | **77.228** | 79.429 |
| Masked equality with shared value | 1,048,576 | 788.531 | 115.378 | 152.033 | **89.391** |
| Three-component dot | 1,048,576 | 576.983 | 92.299 | 68.404 | **65.399** |

At the larger size, choosing 32 lanes reduced equality time by 41%. The ushort operation was slightly faster with eight lanes. The CPU won two of the three smaller comparisons.

### CPU comparison against d37aa59

All 57 generated benchmark CPU sources remained byte-for-byte identical. Each .NET 10 Release run loaded both builds into separate assembly load contexts in one process on the Ryzen 9 5900X. Each pair alternated on the same 262,144 elements for five warmups and 21 measured samples of at least 22 ms each. Run 2 reversed the build order. The first four parallel kernels used a minimum chunk size of 16,384. The last three used the default manual drivers.

Each entry shows the percentage change in median time per call relative to the parent build. Negative values mean less elapsed time. The median columns summarize three separate processes.

| Kernel | SIMD 1 | SIMD 2 | SIMD 3 | SIMD median | Parallel 1 | Parallel 2 | Parallel 3 | Parallel median |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| VectorAdd | -0.49% | +0.21% | -0.07% | -0.07% | -0.17% | -53.46% | +118.76% | -0.17% |
| DotProduct | +0.05% | -0.01% | -0.12% | -0.01% | -0.63% | +1.12% | -1.61% | -0.63% |
| Tonemap | -0.40% | -0.35% | -0.17% | -0.35% | -0.29% | -0.66% | +0.96% | -0.29% |
| IntMix | -0.18% | +1.05% | +0.04% | +0.04% | -2.02% | +2.19% | +0.93% | +0.93% |
| LaneMath | +0.58% | +1.10% | -1.08% | +0.58% | +0.02% | +0.14% | -0.78% | +0.02% |
| LaneRotate | -14.93% | -0.24% | +1.90% | -0.24% | -16.26% | +3.18% | -2.80% | -2.80% |
| LaneScan | -1.62% | +0.34% | +0.14% | +0.14% | -5.25% | +1.84% | -0.08% | -0.08% |

The .NET 10 `IspcSharp.dll` and `IspcSharp.Benchmarks.dll` binaries also matched their respective baseline SHA-256 hashes. In runs 2 and 3 the first assembly loaded completed parallel VectorAdd in about 22 µs and the second in 48–49 µs, regardless of build. The large differences in those runs reflect timing variability. The largest median slowdown was 0.58% for SIMD and 0.93% for parallel SIMD.

### CPU comparison against 9ca46a5

All 51 pre-existing generated benchmark CPU sources were byte-for-byte identical. The paired run loaded both Release builds in separate assembly load contexts in one .NET 10 process and alternated them on the same 262,144 elements. Each timing is the median of 21 samples after five warmups. A sample repeated the call for at least 22 ms. The first four parallel kernels used a minimum chunk size of 16,384 and manual kernels used their default drivers.

| Kernel | SIMD before (µs) | SIMD after (µs) | Change | Parallel before (µs) | Parallel after (µs) | Change |
|---|---:|---:|---:|---:|---:|---:|
| VectorAdd | 31.874 | 31.871 | −0.01% | 50.122 | 49.945 | −0.35% |
| DotProduct | 17.959 | 17.843 | −0.64% | 9.912 | 10.005 | +0.94% |
| Tonemap | 169.719 | 167.660 | −1.21% | 37.095 | 37.453 | +0.97% |
| IntMix | 26.852 | 26.985 | +0.50% | 19.220 | 19.682 | +2.40% |
| LaneMath | 96.494 | 98.174 | +1.74% | 28.806 | 29.108 | +1.05% |
| LaneRotate | 119.191 | 117.574 | −1.36% | 31.296 | 32.202 | +2.90% |
| LaneScan | 202.572 | 205.156 | +1.28% | 44.305 | 44.386 | +0.18% |

These are observations from one local run. Small changes can reflect JIT compilation, scheduling and cache effects.

## Manual SIMD kernels and GPU lane count

Run `dotnet run -c Release --project benchmarks/IspcSharp.Benchmarks -- --gpu-manual`. The [harness](IspcSharp.Benchmarks/GpuManualBenchmarks.cs) checks all four paths against scalar references before timing them. The table gives median microseconds over 11 rotating samples after warmup on .NET 10, a Ryzen 9 5900X with AVX2 and 24 logical threads, and a GeForce RTX 3080 with subgroup shuffles enabled. GPU times include submission and waiting for completion. Inputs and outputs stay on the device.

| Kernel | Elements | SIMD | Parallel SIMD | GPU, 8 lanes | GPU, 32 lanes |
|---|---:|---:|---:|---:|---:|
| Math and select | 262,144 | 112.083 | **32.539** | 37.755 | 38.318 |
| Rotate | 262,144 | 132.569 | **32.022** | 37.319 | 39.301 |
| Exclusive scan | 262,144 | 250.465 | **43.857** | 52.388 | 44.846 |
| Math and select | 1,048,576 | 490.041 | 87.880 | **68.891** | 70.373 |
| Rotate | 1,048,576 | 563.906 | 89.464 | 57.661 | **56.666** |
| Exclusive scan | 1,048,576 | 1,068.195 | 135.448 | **63.988** | **63.988** |

The default logical width follows the host, eight lanes here. With `GpuLaneCount = 32`, the smaller scan took 14.4% less time on the GPU. At the larger size the scan tied, rotation improved by about 1 µs and math took about 1.5 µs longer. Rotation wraps and the scan restarts at each group boundary, so changing the width changes their results. The reference uses the selected width for each comparison.

### CPU regression check

For the same Release configuration, the generated CPU sources matched byte for byte for all 45 existing benchmark kernels against `d307802`. A separate paired run loaded both revisions in the same process and alternated them on identical inputs of 262,144 elements. These are median microseconds from 21 samples after five warmups, with a minimum parallel chunk size of 16,384.

| Kernel | SIMD before | SIMD after | Change | Parallel before | Parallel after | Change |
|---|---:|---:|---:|---:|---:|---:|
| VectorAdd | 32.888 | 32.913 | +0.08% | 48.369 | 50.087 | +3.55% |
| DotProduct | 18.132 | 18.146 | +0.08% | 10.037 | 10.137 | +1.00% |
| Tonemap | 169.468 | 169.259 | −0.12% | 37.798 | 37.363 | −1.15% |
| IntMix | 28.665 | 28.800 | +0.47% | 18.969 | 19.326 | +1.88% |

Single-threaded timings changed by less than 0.5%. Parallel timings varied more, with the largest increase of 1.718 µs on VectorAdd. These measurements describe one machine and run. CPU scheduling can affect small parallel jobs.

## Shared kernel plan

Run `dotnet run -c Release --project benchmarks/IspcSharp.Benchmarks -- --gpu-parity`. The [harness](IspcSharp.Benchmarks/GpuParityBenchmarks.cs) compares 1,048,576 elements on .NET 10 with AVX2, 24 CPU threads and a GeForce RTX 3080. Times are median microseconds over 11 rotating samples after warmup. GPU timings include submission and waiting for completion. Inputs and outputs stay resident, including the single reduction result.

| Kernel | SIMD | Parallel SIMD | Resident GPU |
|---|---:|---:|---:|
| Quadratic with fixed-array coefficients | 193.021 | 74.788 | **49.897** |
| Sum with final offset | 73.654 | **19.897** | 44.976 |
| Double precision power | 4,730.760 | **618.600** | 819.996 |
| Scatter permutation | 1,902.755 | — | **252.119** |

The GPU ran the quadratic 1.50× faster than parallel SIMD. Parallel SIMD won on the sum and double power at this size. The permutation uses an odd stride of 257 modulo the array length. Generated scatter still pays for clearing scratch and two dispatches to handle duplicate indices deterministically. Its CPU comparison uses sequential SIMD because parallel stores could race for arbitrary indices.

Before timing, the harness checks GPU output against scalar C#. Integer-valued floats keep the sum exact. The quadratic and permutation also require exact agreement. Double power uses positive inputs and a relative tolerance of `1e-11`.

## Additional kernels on SPIR-V 1.6

Run `dotnet run -c Release --project benchmarks/IspcSharp.Benchmarks -- --gpu-features` for the extended comparison. These are median wall times in microseconds across 11 rotating samples after warmup on .NET 10, 256-bit SIMD, 24 CPU threads and an NVIDIA GeForce RTX 3080. GPU times include submission and completion.

| Kernel | Problem size | SIMD | Parallel SIMD | GPU |
|---|---:|---:|---:|---:|
| Transposed matrix product | 128 × 128 | 156.17 | 41.07 | 42.03 |
| Transposed matrix product | 512 × 512 | 7,811.83 | 939.47 | 201.00 |
| Widening int sum | 4,194,304 | 484.50 | 71.21 | 80.65 |
| Stable float filter | 4,194,304 | 1,068.58 | unavailable | 2,994.19 |
| Forward FFT with transfers | 65,536 | 1,320.97 | 742.83 | 2,061.25 |

The matrix rows use resident buffers and 16×16 shared-memory tiles. The 8×8 variant took 45.09 and 214.04 µs respectively. Parallel SIMD distributes rows across CPU threads. The matrix check uses small integer-valued floats so the results can be compared exactly.

The sum and filter also keep inputs and results resident. Filter time includes allocating temporary buffers, evaluating the predicate, scanning flags and packing selected values. The CPU generator emits a single-threaded filter. The FFT resets its inputs every iteration, including two uploads and two downloads on Vulkan. The relative L2 error against the scalar transform was 2.71 × 10⁻⁷. The parallel CPU variant distributes groups within each stage.

## Reproduce

From the repository root, with a Vulkan 1.3 or newer driver installed, run

```sh
dotnet run -c Release --project benchmarks/IspcSharp.Benchmarks -- --gpu
```

Check the device name and software flag in the banner. The ordinary BenchmarkDotNet suite runs independently of this opt-in comparison.

The tables below record the shared-memory baseline at `a0e8d61`, before the SPIR-V 1.6 upgrade. See the [subgroup measurements](Reductions.md) for the current reduction path. These are medians in microseconds from one local Release run on CachyOS x64, .NET 10, a Ryzen 9 5900X with 24 logical threads and 256-bit SIMD, and a GeForce RTX 3080 with NVIDIA driver 620.85.02. Results depend on driver, power state, memory bandwidth and CPU scheduling.

## Eight dependent Tonemap calls

Each call reads the previous result. The CPU paths alternate between two output arrays. The GPU paths keep both intermediate buffers resident, with either eight submissions and waits or one submission and wait. The batch includes enqueue time and automatic barriers. Both paths run with timestamp queries disabled.

| Elements | SIMD | Parallel SIMD | GPU immediate | GPU batched | Speedup vs immediate |
|---:|---:|---:|---:|---:|---:|
| 4,096 | 23.535 | 23.842 | 357.559 | 63.008 | 5.67× |
| 262,144 | 1529.879 | 364.109 | 403.572 | 86.868 | 4.65× |
| 4,194,304 | 23649.400 | 5021.400 | 855.721 | 583.323 | 1.47× |

The harness checks that immediate and batched results match exactly and compares the chain with SIMD using an absolute tolerance of 0.00001.

## Single kernels

GPU resident time includes host submission and waiting for completion. The last column also includes uploading each input and reading back results into preallocated arrays. For Mandelbrot the only transfer is the output. For reductions the output is one float.

| Kernel | Elements or image size | SIMD | Parallel SIMD | GPU resident | GPU with transfers |
|---|---:|---:|---:|---:|---:|
| VectorAdd | 4,096 | 0.456 | 0.503 | 42.208 | 151.602 |
| Tonemap | 4,096 | 2.863 | 2.882 | 39.176 | 108.531 |
| Saxpy | 4,096 | 0.281 | 0.292 | 39.884 | 158.102 |
| IntMix | 4,096 | 0.930 | 0.950 | 53.270 | 146.498 |
| GatherRead | 4,096 | 1.344 | 1.348 | 64.452 | 295.578 |
| SumOfSquares | 4,096 | 0.160 | 0.167 | 64.539 | 174.144 |
| DotProduct | 4,096 | 0.224 | 0.236 | 59.828 | 197.086 |
| VectorAdd | 262,144 | 33.711 | 46.424 | 68.596 | 496.946 |
| Tonemap | 262,144 | 186.806 | 37.934 | 61.343 | 343.269 |
| Saxpy | 262,144 | 25.202 | 19.327 | 56.376 | 540.789 |
| IntMix | 262,144 | 32.319 | 20.186 | 52.726 | 314.177 |
| GatherRead | 262,144 | 207.515 | 46.884 | 75.855 | 504.282 |
| SumOfSquares | 262,144 | 10.879 | 8.344 | 53.056 | 209.460 |
| DotProduct | 262,144 | 18.775 | 10.257 | 62.244 | 339.042 |
| VectorAdd | 4,194,304 | 897.983 | 627.309 | 150.626 | 6219.125 |
| Tonemap | 4,194,304 | 2944.257 | 490.049 | 110.231 | 4045.740 |
| Saxpy | 4,194,304 | 611.773 | 234.637 | 136.502 | 5568.225 |
| IntMix | 4,194,304 | 689.723 | 230.087 | 106.148 | 4045.160 |
| GatherRead | 4,194,304 | 6490.575 | 1041.985 | 733.064 | 6727.333 |
| SumOfSquares | 4,194,304 | 170.631 | 35.987 | 81.212 | 1853.391 |
| DotProduct | 4,194,304 | 478.140 | 69.345 | 117.942 | 3525.000 |
| Mandelbrot | 512² | 6422.775 | 708.010 | 72.637 | 192.699 |
| Mandelbrot | 1024² | 24622.800 | 1821.300 | 171.626 | 509.930 |

The [harness](IspcSharp.Benchmarks/GpuBenchmarks.cs) calls the generated variants of the [same C# methods](IspcSharp.Benchmarks/Benchmarks.cs). Before timing each single kernel, it checks the GPU result against the scalar method using an absolute tolerance of 0.000001 for Tonemap and exact comparisons elsewhere. The reduction inputs are small integers chosen so all partial sums are exactly representable in FP32. GatherRead uses a deterministic permutation. Mandelbrot runs up to 256 iterations. SAXPY accumulates in the CPU and resident cases and resets the destination from the original input on each transfer-inclusive call.

For both comparisons, each variant warms up for two batches and runs 11 timed batches of at least 20 ms each. The harness rotates the order and reports the median batch time per invocation. It excludes startup, pipeline creation and buffer allocation.

## Timestamp profiles

The harness separately profiles each operation 101 times after ten warmups. These runs execute back-to-back without rotating among variants, so clocks and cache conditions can differ from the wall-clock comparisons. The profiled dot product reuses the chain input and an intermediate buffer.

| Operation | Elements | Host total | Queue submit | Fence wait | GPU interval |
|---|---:|---:|---:|---:|---:|
| Tonemap×8 | 4,096 | 63.300 | 2.800 | 39.100 | 10.272 |
| Upload | 4,096 | 34.700 | 2.100 | 28.200 | 1.696 |
| Download | 4,096 | 34.000 | 2.100 | 27.400 | 0.608 |
| DotProduct | 4,096 | 48.400 | 2.500 | 32.700 | 4.000 |
| Tonemap×8 | 262,144 | 83.300 | 3.000 | 58.000 | 26.624 |
| Upload | 262,144 | 98.900 | 2.300 | 70.400 | 43.488 |
| Download | 262,144 | 108.400 | 2.300 | 67.400 | 38.336 |
| DotProduct | 262,144 | 49.100 | 2.200 | 35.900 | 8.096 |
| Tonemap×8 | 4,194,304 | 459.100 | 3.000 | 432.800 | 398.464 |
| Upload | 4,194,304 | 1428.400 | 3.700 | 679.000 | 641.824 |
| Download | 4,194,304 | 1435.300 | 4.500 | 654.300 | 619.328 |
| DotProduct | 4,194,304 | 88.200 | 2.200 | 78.800 | 53.792 |

Host total covers the whole call, including enqueueing, recording, reading timestamps and any host-side staging copies. Submit includes resetting the fence and submitting to the queue. Wait measures the host wait on that fence. The GPU interval spans the first top-of-pipe timestamp through the last bottom-of-pipe timestamp on the same queue. It includes barriers between dependent operations and all internal reduction passes. Host and GPU measurements overlap, so adding them would double-count work.
