# IspcSharp

[![Build Status](https://github.com/jayarrowz/IspcSharp/workflows/CI/badge.svg)](https://github.com/jayarrowz/IspcSharp/actions)
[![NuGet](https://img.shields.io/nuget/v/IspcSharp.svg)](https://www.nuget.org/packages/IspcSharp)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Buy Me A Coffee](https://img.shields.io/badge/Buy%20Me%20A%20Coffee-support-yellow.svg)](https://buymeacoffee.com/jayarrowz)

IspcSharp generates SIMD code from C# loops. Write a kernel for one element, then choose the original scalar method, single-threaded SIMD or parallel SIMD. The managed runtime uses `System.Numerics.Vector<T>` and hardware intrinsics on x64 and Arm64.

**[Documentation](https://github.com/JayArrowz/IspcSharp/wiki)** · **[38 runnable examples](https://raw.githubusercontent.com/wiki/JayArrowz/IspcSharp/assets/Cookbook.zip)** · **[Coming from ISPC?](https://github.com/JayArrowz/IspcSharp/wiki/ISPC-concept-map)**

## Quickstart

Add both packages to your `.csproj` inside `<Project>`. The [installation guide](https://github.com/JayArrowz/IspcSharp/wiki/Getting-started) uses the .NET 11 SDK and targets .NET 10.

```xml
<ItemGroup>
  <PackageReference Include="IspcSharp" Version="1.3.1" />
  <PackageReference Include="IspcSharp.Generators" Version="1.3.1"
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

## Performance

Across 24 single-threaded AVX2 cases on a Ryzen 9 5900X, IspcSharp delivered **9.22× scalar C# throughput** and came **within 1% of native ISPC** with unrolled reductions. **Google Highway was 1.13× as fast as IspcSharp** overall. These geometric means cover the tested implementations on one CPU. The [comparison and benchmark harness](https://github.com/JayArrowz/IspcSharp/wiki/SIMD-library-comparison) show where each implementation led.

The [latest CI benchmark report] compares generated kernels with scalar C# and earlier revisions on Linux, Windows, Intel macOS and Apple Silicon. See [how to read the results](https://github.com/JayArrowz/IspcSharp/wiki/Benchmark-results).

[latest CI benchmark report]: https://github.com/JayArrowz/IspcSharp/actions/runs/51099008624/attempts/1#summary-157815805836

## Explore the wiki

- [Writing kernels](https://github.com/JayArrowz/IspcSharp/wiki/Writing-kernels) · [Control flow](https://github.com/JayArrowz/IspcSharp/wiki/Control-flow) · [Runtime API](https://github.com/JayArrowz/IspcSharp/wiki/Runtime-API)
- [Filtering and lookups](https://github.com/JayArrowz/IspcSharp/wiki/Filtering-and-lookups) · [Spatial kernels](https://github.com/JayArrowz/IspcSharp/wiki/Spatial-kernels) · [Structs and layout](https://github.com/JayArrowz/IspcSharp/wiki/Structs-and-layout)
- [Integer and bit operations](https://github.com/JayArrowz/IspcSharp/wiki/Integer-and-bit-operations) · [Vector math](https://github.com/JayArrowz/IspcSharp/wiki/Vector-math) · [Tasks and atomics](https://github.com/JayArrowz/IspcSharp/wiki/Tasks-and-atomics)
- [Native acceleration](https://github.com/JayArrowz/IspcSharp/wiki/Native-acceleration) · [Performance tuning](https://github.com/JayArrowz/IspcSharp/wiki/Performance-tuning) · [Diagnostics and testing](https://github.com/JayArrowz/IspcSharp/wiki/Diagnostics-and-testing)
- [Generator reference](https://github.com/JayArrowz/IspcSharp/wiki/Generator-reference) · [Building and benchmarking](https://github.com/JayArrowz/IspcSharp/wiki/Building-and-benchmarking)

[MIT license](https://github.com/JayArrowz/IspcSharp/blob/main/LICENSE)
