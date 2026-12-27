# Vulkan subgroup reductions and parallel SIMD

At 16,777,216 elements on an RTX 3080, resident subgroup reductions beat parallel SIMD on a Ryzen 9 5900X by **4.34× for sum of squares** and **9.35× for dot product**. The shared-memory shader also won at that size. Uploading the inputs for each call made parallel SIMD faster at every tested size.

Switching from seven workgroup barriers to one gave **no consistent speedup** over the shared-memory tree. At both large sizes the GPU timestamps for the two shaders differed by less than 0.4 µs. The memory traffic and the number of dispatches stayed the same.

## Wall time in microseconds per reduction

| Kernel | Elements | SIMD | Parallel SIMD | Shared | Subgroup | Subgroup batch of 16 | Subgroup with transfers |
|---|---:|---:|---:|---:|---:|---:|---:|
| SumOfSquares | 4,096 | 0.162 | 0.172 | 45.982 | 42.227 | 7.919 | 128.473 |
| DotProduct | 4,096 | 0.262 | 0.267 | 47.337 | 62.150 | 9.771 | 185.911 |
| SumOfSquares | 262,144 | 11.731 | 10.056 | 63.751 | 65.152 | 13.239 | 244.347 |
| DotProduct | 262,144 | 19.182 | 10.524 | 51.957 | 59.725 | 12.706 | 357.893 |
| SumOfSquares | 4,194,304 | 165.743 | 36.380 | 99.692 | 88.730 | 42.544 | 2098.470 |
| DotProduct | 4,194,304 | 998.419 | 142.320 | 117.426 | 134.798 | 71.178 | 5770.150 |
| SumOfSquares | 16,777,216 | 1667.825 | 914.259 | 189.906 | 210.785 | 126.797 | 6917.000 |
| DotProduct | 16,777,216 | 2956.814 | 2716.262 | 293.507 | 290.393 | 230.235 | 12973.550 |

Shared and Subgroup measure one synchronous call with inputs and output resident on the GPU. The batch column gives the time per reduction for 16 calls on the same buffers with one wait. The transfer column includes uploading every input and reading one float back. The CPU columns come from the runs paired with the subgroup shader.

### Spread across runs

The ranges below show the smallest and largest run medians in microseconds. At 4,194,304 elements the parallel SIMD dot product was faster in one run and slower in two. The small difference between the medians at that size is inconclusive.

| Kernel | Elements | Parallel SIMD | Shared | Subgroup |
|---|---:|---:|---:|---:|
| SumOfSquares | 4,194,304 | 35.1–40.0 | 95.3–149.8 | 87.5–102.9 |
| DotProduct | 4,194,304 | 94.5–197.2 | 111.3–117.4 | 129.3–146.4 |
| SumOfSquares | 16,777,216 | 902.5–1303.4 | 174.6–215.3 | 177.1–216.1 |
| DotProduct | 16,777,216 | 2636.8–2874.6 | 284.8–293.5 | 290.4–303.9 |

## Timestamp profiles in microseconds

| Kernel | Elements | Shared GPU | Subgroup GPU | Subgroup host total | Submit | Wait |
|---|---:|---:|---:|---:|---:|---:|
| SumOfSquares | 4,096 | 3.680 | 3.872 | 38.800 | 2.100 | 32.700 |
| DotProduct | 4,096 | 4.160 | 4.320 | 58.400 | 2.800 | 38.100 |
| SumOfSquares | 262,144 | 6.176 | 6.240 | 49.300 | 2.400 | 35.600 |
| DotProduct | 262,144 | 6.336 | 6.400 | 48.500 | 2.200 | 35.600 |
| SumOfSquares | 4,194,304 | 32.352 | 32.000 | 74.800 | 2.200 | 61.600 |
| DotProduct | 4,194,304 | 53.696 | 53.728 | 100.000 | 2.500 | 84.500 |
| SumOfSquares | 16,777,216 | 99.840 | 99.936 | 146.700 | 2.900 | 130.000 |
| DotProduct | 16,777,216 | 189.568 | 189.728 | 234.300 | 2.800 | 220.500 |

Each run separately profiles 101 calls after ten warmups. GPU timestamps span all passes and their barriers. Host total includes command recording and collecting the timestamps. The wait overlaps GPU execution. These profiles use back-to-back calls, so clocks and cache state can differ from the rotating wall-clock comparison.

## How the reductions work

The two shaders have the same dispatch sizes, data layout and number of passes. Each workgroup has 128 lanes. A lane accumulates up to 16 terms from the input before combining its sum with the other lanes. At 4,194,304 elements the first pass writes 2,048 partials and the second pass writes the result.

- The shared-memory tree exchanges values at seven workgroup barriers.
- The subgroup shader runs `OpGroupNonUniformFAdd` with the `Reduce` operation. One lane per subgroup publishes a partial sum, then all lanes cross one workgroup barrier. Subgroup zero combines the partials using a second subgroup addition. It uses the shader's subgroup size and subgroup count so that narrow subgroups can read multiple partials per lane.

This change only affects the final combination of values within each workgroup. Both paths still read all the inputs, four bytes per element for sum of squares and eight for dot product. Each term needs one multiply and one addition. Repeated CPU calls can benefit from caching. GPU wall times also include recording, submission and waiting for a fence.

## Reproduce

```sh
dotnet run -c Release --project benchmarks/IspcSharp.Benchmarks -- --gpu-reductions --shared
dotnet run -c Release --project benchmarks/IspcSharp.Benchmarks -- --gpu-reductions
```

Check the device name, software flag and reduction path in the banner. The default uses subgroups when the compute stage supports basic and arithmetic operations. Both paths use SPIR-V 1.6 and require Vulkan 1.3 or newer.

These measurements used .NET 10 Release on CachyOS x64 with a Ryzen 9 5900X (24 logical threads, 256-bit SIMD) and a GeForce RTX 3080 (NVIDIA 620.85.02, 32 lanes per subgroup). We alternated three runs of each path. Each cell is the median of the three run medians. Each run warms up each variant with two batches, rotates the order over 11 timed batches of at least 20 ms each and reports the median per call. Startup, pipeline compilation and allocation are excluded. Driver clocks, cache state and other host activity can affect the results.

The [harness](IspcSharp.Benchmarks/GpuBenchmarks.cs) checks SIMD, parallel SIMD, immediate and batched GPU results against the scalar implementation before measuring. Fixed-seed inputs drawn from −1, 0 and 1 keep partial sums exactly representable in FP32. Other inputs can round differently when the addition order changes. The [tests](../tests/IspcSharp.Tests/VulkanTests.cs) also compare fractional inputs with double-precision references.
