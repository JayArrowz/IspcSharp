# Vulkan transfers and scheduling

A command list can upload a snapshot, execute kernels and download just the valid elements of a reusable array. The two offsets and the count are in elements. Keep the output array available until submission completes.

```csharp
using var commands = gpu.CreateCommandList();
commands.Upload(input, values.AsSpan(0, count));
Scale_Gpu(commands, input, output, gain, count);
commands.Download(output, results, sourceOffset: 0, destinationOffset: 8, count: count);
await commands.SubmitAsync();
```

Use `SubmitAndWait()` for a synchronous dependency. The device handles up to three pending command lists on one ordered Vulkan queue. A fourth submission can block until a slot is free. Each slot owns a command pool, fence, descriptor sets and timestamp queries. One background thread per device using async work delivers readbacks in order. Dispose the device to release it. Independent host work can overlap the GPU. Queue order and barriers still apply, and immediate calls and disposal wait for outstanding work.

Host-coherent transfer buffers stay mapped until freed. Each device retains up to 64 idle staging allocations totalling at most 32 MiB of requested storage in addition to the immediate path's staging buffer. The pool uses the smallest fit. Only the requested bytes move. Each submission owns its snapshots until the fence signals and the readbacks finish.

Repeated direct kernels and lists up to 256 commands automatically reuse recordings when kernel identity, bound buffers, dimensions, uniforms, profiling mode and copy regions match. A new host destination can consume the same recording. The runtime releases cached bindings when a referenced resource is freed. Replay skips command recording. It still submits the GPU work.

## Automatic selection

`GpuWorkload` is opt-in. Pass equivalent CPU and GPU operations, including all transfers and synchronization. A call performs exactly one operation. Passing a null GPU delegate always selects CPU.

```csharp
var choice = new GpuWorkload();  // Keep across calls for this operation.
bool usedGpu = choice.Run(count, cpu: RunSimd, gpu: RunGpuAndWait);
```

A single producer can also use `ChooseGpu(items)` and `Record(items, usedGpu, elapsed)` across a native boundary. Sizes are grouped by powers of two. For each size group, two samples per path warm up the runtime. Nine more per path measure the medians in alternating pair order. GPU must reduce elapsed time by more than 5% to win. Keep separate instances for operations with different costs or data residency. Call `Reset()` to recalibrate when conditions change. Avoid calibration on live operations that cannot tolerate a slow first call.

## Matched comparison with 2.0.0

Ryzen 9 5900X, GeForce RTX 3080, Linux x64 and .NET 10 Release. Times are microseconds per operation, including host waits. Each pair uses the same executable and CPU assemblies. Only `IspcSharp.Vulkan.dll` changes between [d20b546](https://github.com/JayArrowz/IspcSharp/commit/d20b546) and this build. Each cell is the median of three process medians. The async column reports throughput per operation with three queued calls. It cannot predict the latency of a single request.

| Elements | Library | Scalar | SIMD | Immediate round trip | List round trip | Async ×3 | Resident list |
|---:|---|---:|---:|---:|---:|---:|---:|
| 4,096 | 2.0.0 | 3.640 | 2.157 | 101.553 | 756.980 | 768.787 | 35.343 |
| 4,096 | Updated | 3.627 | 2.350 | 99.997 | 41.590 | 25.503 | 31.077 |
| 131,072 | 2.0.0 | 120.093 | 63.857 | 184.150 | 1,027.723 | 1,044.470 | 38.990 |
| 131,072 | Updated | 119.760 | 67.560 | 178.090 | 119.560 | 79.810 | 28.380 |

The command-list round trip improved **18.2×** and **8.6×**. The immediate path improved 1.5% and 3.3%. The unchanged CPU SIMD path varied by 0.19 and 3.70 µs across the paired medians. CPU still won both round trips. In the separate `--gpu-api` control all twelve resident GPU medians decreased, by 2.3–31.5%. These observations cover one GPU and driver.

[Raw results](SubmissionResults.csv) include every process median. Build the benchmark project and make two copies of its Release output. In the baseline copy replace only the Vulkan assembly with the one built at d20b546. Run the following in each directory in order A, B, B, A, A, B. Disabling tiered compilation keeps short CPU loops from switching JIT tiers at different times in the two builds.

```sh
DOTNET_TieredCompilation=0 dotnet IspcSharp.Benchmarks.dll --gpu-submissions
DOTNET_TieredCompilation=0 dotnet IspcSharp.Benchmarks.dll --gpu-api
```

[The submissions benchmark](IspcSharp.Benchmarks/GpuSubmissionBenchmarks.cs) runs five warm-up rounds then 15 measured rounds of 30 operations with rotating order and scalar output checks. The [resident comparison](Vulkan.md#public-api-comparison) uses its existing 11-sample protocol.
