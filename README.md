# IspcSharp

[![Build Status](https://github.com/jayarrowz/IspcSharp/workflows/CI/badge.svg)](https://github.com/jayarrowz/IspcSharp/actions)
[![NuGet](https://img.shields.io/nuget/v/IspcSharp.svg)](https://www.nuget.org/packages/IspcSharp)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Buy Me A Coffee](https://img.shields.io/badge/Buy%20Me%20A%20Coffee-support-yellow.svg)](https://buymeacoffee.com/jayarrowz)

Write a C# loop once and run it as scalar C#, SIMD, parallel SIMD or Vulkan GPU compute. IspcSharp generates CPU code for x64 and Arm64 and emits SPIR-V 1.6 directly for Vulkan 1.3.

**[Documentation](https://github.com/JayArrowz/IspcSharp/wiki)** · **[38 runnable examples](https://raw.githubusercontent.com/wiki/JayArrowz/IspcSharp/assets/Cookbook.zip)** · **[Coming from ISPC?](https://github.com/JayArrowz/IspcSharp/wiki/ISPC-concept-map)**

## Quickstart

Add both packages to your `.csproj` inside `<Project>`. The [installation guide](https://github.com/JayArrowz/IspcSharp/wiki/Getting-started) uses the .NET 11 SDK and targets .NET 10.

```xml
<ItemGroup>
  <PackageReference Include="IspcSharp" Version="2.0.0" />
  <PackageReference Include="IspcSharp.Generators" Version="2.0.0"
                    OutputItemType="Analyzer" ReferenceOutputAssembly="false" PrivateAssets="all" />
</ItemGroup>
```

Replace `Program.cs` in a console project with this example and run `dotnet run -c Release`.

```csharp
using System;
using IspcSharp;

float[] input = [-2, 0, 1, 3, 5, 8, 13, 21, 34];
float[] output = new float[input.Length];
Kernels.Scale_Simd(input, output, 2f, input.Length);
Console.WriteLine(string.Join(", ", output));

public static partial class Kernels
{
    [Spmd]
    public static void Scale(float[] src, float[] dst, float gain, int count)
    {
        foreach (int i in Spmd.Range(count))
            dst[i] = src[i] * gain;
    }
}
```

The result is `-4, 0, 2, 6, 10, 16, 26, 42, 68`. Use `Scale` to debug the scalar loop, `Scale_Simd` for one thread or `Scale_ParallelSimd` for larger independent batches.

## GPU compute

[Transfer buffers, command replay and automatic CPU/GPU selection](benchmarks/SubmissionResults.md) describes the current source build, with an RTX 3080 comparison against 2.0.0.

[Segmented scans, compaction, top-K, bit packing and mapped buffers](benchmarks/StreamResults.md) includes scalar comparisons and regression checks.

On .NET 10 or later, add `IspcSharp.Vulkan` 2.0.0 and change the attribute to `[Spmd(GenerateGpu = true)]`. The generated `Scale_Gpu` accepts device buffers you can reuse across calls. See the [Vulkan quickstart](https://github.com/JayArrowz/IspcSharp/wiki/GPU-compute) for a runnable example.

## Performance

Across 24 single-threaded AVX2 cases on a Ryzen 9 5900X, IspcSharp delivered **1.15× the throughput of Google Highway**, **1.31× that of native ISPC with unrolled reductions** and **11.71× that of scalar C#**. These geometric means cover the tested implementations on one CPU. The [comparison and benchmark harness](https://github.com/JayArrowz/IspcSharp/wiki/SIMD-library-comparison) show where each implementation led.

The [latest CI benchmark report] compares generated kernels with scalar C# and earlier revisions on Linux, Windows, Intel macOS and Apple Silicon. GPU runs also compare resident and transfer costs with SIMD on the same machine. See [how to read the results](https://github.com/JayArrowz/IspcSharp/wiki/Benchmark-results).

[latest CI benchmark report]: https://github.com/JayArrowz/IspcSharp/actions/runs/52002912191/attempts/1#summary-160804375674

### RSProt player and NPC updates

With **2,000 players and 10,000 NPCs** moving and speaking every tick, joint GPU submission with four workers produced 4,000 packets in **2.175 ms** at the median on a Ryzen 9 5900X and RTX 3080. Stock RSProt took **50.866 ms** with the same worker count. A separate one-worker Vulkan profile measured **0.685 ms on the GPU alone** with joint submission.

![Player and NPC updates in milliseconds per tick, with median and p95 for one and four workers](benchmarks/Rsprot/results/resident/full-ms.svg)

[Timings for all five workloads](benchmarks/Rsprot/README.md#player-and-npc-timings) · [RSProt maintainer handoff](benchmarks/Rsprot/README.md#how-gpu-execution-fell-below-1-ms) · [Scope, byte parity and reproduction](benchmarks/Rsprot/Resident.md)

## Explore the wiki

- [GPU kernels and lanes](https://github.com/JayArrowz/IspcSharp/wiki/GPU-kernels) · [Buffers and batching](https://github.com/JayArrowz/IspcSharp/wiki/GPU-buffers) · [GPU benchmarks](https://github.com/JayArrowz/IspcSharp/wiki/GPU-benchmarks)
- [Writing kernels](https://github.com/JayArrowz/IspcSharp/wiki/Writing-kernels) · [Control flow](https://github.com/JayArrowz/IspcSharp/wiki/Control-flow) · [Runtime API](https://github.com/JayArrowz/IspcSharp/wiki/Runtime-API)
- [Filtering and lookups](https://github.com/JayArrowz/IspcSharp/wiki/Filtering-and-lookups) · [Spatial kernels](https://github.com/JayArrowz/IspcSharp/wiki/Spatial-kernels) · [Structs and layout](https://github.com/JayArrowz/IspcSharp/wiki/Structs-and-layout)
- [Integer and bit operations](https://github.com/JayArrowz/IspcSharp/wiki/Integer-and-bit-operations) · [Vector math](https://github.com/JayArrowz/IspcSharp/wiki/Vector-math) · [Tasks and atomics](https://github.com/JayArrowz/IspcSharp/wiki/Tasks-and-atomics)
- [Native acceleration](https://github.com/JayArrowz/IspcSharp/wiki/Native-acceleration) · [Performance tuning](https://github.com/JayArrowz/IspcSharp/wiki/Performance-tuning) · [Diagnostics and testing](https://github.com/JayArrowz/IspcSharp/wiki/Diagnostics-and-testing)
- [Generator reference](https://github.com/JayArrowz/IspcSharp/wiki/Generator-reference) · [Building and benchmarking](https://github.com/JayArrowz/IspcSharp/wiki/Building-and-benchmarking)

[MIT license](https://github.com/JayArrowz/IspcSharp/blob/main/LICENSE)
