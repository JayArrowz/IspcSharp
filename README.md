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

### SIMD width

For independent contiguous operations, generated CPU loops can process several gangs together. They check hardware acceleration for 512 bits first, then 256 bits, and use the ordinary gang loop and scalar tail for the remainder. The runtime can accelerate these fixed widths even when `System.Numerics.Vector<T>` is narrower. The runtime and generated code share [SimdDispatch](src/IspcSharp/CompilerServices/SimdDispatch.cs) for CPU feature checks. Use matching versions of the runtime and source generator.

Bulk operations retain their tuned dispatch, including the 256-bit preference for bandwidth-bound float and short streams on Zen 4.

`Spmd.LaneCount` and the manual SIMD types still follow `Vector<T>`. Operations that depend on gang boundaries, such as lane indexing, masked control flow, shifted overlaps and floating-point sums, keep their existing grouping.

CPU kernels select instructions by operation. For example, packed dots use VNNI, ARM dot products or WebAssembly SIMD where applicable. `PackedMath.Dot(ReadOnlySpan<ushort>, ReadOnlySpan<short>)` multiplies unsigned samples by signed coefficients with wrapping 32-bit accumulation. Signed Q15 loops of the form `dst[i] = (short)Math.Clamp(acc[i] + (((x[i] * y[i]) + 16384) >> 15), short.MinValue, short.MaxValue)` round before saturating the final sum.

On .NET 10 and later, experimental ARM SVE and SVE2 paths require the active vector length to match the gang. Other widths keep the existing fallbacks. Run `dotnet run -c Release --project benchmarks/IspcSharp.Benchmarks -- --filter '*InstructionSetBench*'` to check these kernels on a target machine. The benchmark banner reports available CPU features.

### Manual SIMD loops

In a static `[Spmd]` method, keep your existing inline callback and call the generated companion for the optimized loop.

```csharp
[Spmd]
public static void Ramp(int[] output, int count) => Spmd.Foreach(count, (in ctx) =>
    ctx.Index.StoreMasked(output, ctx.Base, ctx.Active));
```

In this source build, `Ramp_Simd` and `Ramp_ParallelSimd` call the body directly for each group of lanes. The JIT can inline it and remove unused context fields. Calling `Ramp` still uses the runtime delegate. This applies to synchronous callbacks in single-call kernels using `Foreach`, `ParallelForeach`, `Foreach2D`, `ParallelForeach2D` and `Foreach2DCompact`. Compact and scatter kernels generate only the sequential CPU companion.

Run `dotnet run -c Release --project benchmarks/IspcSharp.Benchmarks -- --foreach` to compare the original and generated paths. The [paired benchmark](benchmarks/IspcSharp.Benchmarks/ForeachBenchmarks.cs) checks equal output, then alternates execution order for 31 measured rounds after warmup. The 1D cases scan 1 MiB for JSON escapes. The 2D cases write a 1024 × 256 index grid. Set `DOTNET_TieredCompilation=0` to match the CI benchmark settings.

### Ordered byte streams

[Complete CPU and Vulkan examples](https://github.com/JayArrowz/IspcSharp/wiki/Byte-streams) cover filtering, quote handling, ASCII conversion and integer formatting.

Use `Spmd.Range` for independent filters with an integer cursor. The generated byte path uses full-width comparisons and stable packed stores. Parallel workers count matches, scan the counts and write disjoint intervals. In-place calls use the sequential driver. A pointwise `dst[i] = LaneBits.PrefixXor(src[i])` on `ulong[]` computes inclusive bit parity independently for each element.

```csharp
[Spmd(GenerateGpu = true)]
public static int Filter(byte[] src, byte[] dst, int n)
{
    int written = 0;
    foreach (int i in Spmd.Range(n))
    {
        if (src[i] > 32)
            dst[written++] = src[i];
    }
    return written;
}

[Spmd(GenerateGpu = true)]
public static int OutsideQuotes(ReadOnlySpan<byte> src, Span<byte> dst)
    => ByteStreams.FilterQuoted(src, dst, 34, 92, 32, 9, 10, 13);

[Spmd(GenerateGpu = true)]
public static int AsciiPrefix(ReadOnlySpan<short> src, Span<byte> dst)
    => ByteStreams.CopyAscii(src, dst, 32, 34, 92);
```

Use constant settings and pass the two buffers in parameter order. For the quoted filter, the first two bytes designate quote and escape. The remaining four are removed outside quotes. Provide a destination at least as long as the input. By default the unused suffix is preserved. Set `exact: false` to allow scratch writes. The SIMD loop combines two 32-byte vectors per mask when available. `OutsideQuotes_ParallelSimd` accepts `ReadOnlyMemory<byte>` and `Memory<byte>`. It computes both possible starting states per chunk, resolves their prefix and writes the result in order. Vulkan uses a prefix maximum to find escape runs and two scans for quote parity and output positions. `AsciiPrefix_Simd` and `AsciiPrefix_Gpu` stop before the first non-ASCII code unit, either excluded byte or a value below the minimum.

The generator can carry booleans across iterations of a single `Spmd.Range`. Write the scalar reference once. Here the quote test reads the previous escape state, while the output condition reads the updated quote state.

```csharp
[Spmd(GenerateGpu = true)]
public static int CompactRange(ReadOnlySpan<byte> input, Span<byte> output)
{
    bool inside = false, escaped = false;
    int written = 0;
    foreach (int i in Spmd.Range(input.Length))
    {
        byte b = input[i];
        inside ^= b == '"' && !escaped;
        escaped = b == '\\' && !escaped;
        if (inside || (b != ' ' && b != '\t' && b != '\n' && b != '\r'))
            output[written++] = b;
    }
    return written;
}
```

Use `CompactRange_Simd` to preserve the output suffix, `CompactRange_ScratchSimd` when the unused suffix may be overwritten, or `CompactRange_ParallelSimd` for disjoint memory buffers. Provide space for the entire input. Exact in-place compaction is supported and uses a sequential CPU loop. `CompactRange_Gpu` accepts resident buffers and either returns the count or writes it to another device buffer.

The same generator supports a prefix copy with a conditional `break` and variable-length integer expansion with a `do` loop, constant remainder and division, optional reversal and one end offset per input. The [ordered range tests](tests/IspcSharp.Tests/OrderedRangeTests.cs) include non-JSON examples. See the [supported loop forms](https://github.com/JayArrowz/IspcSharp/wiki/Byte-streams#supported-forms) for restrictions.

For a custom ordered stream, declare scalar locals before a single synchronous `Spmd.Foreach` and return an `int` after it. The generated CPU driver preserves the captures and their order. Vulkan processes the gangs in one workgroup so that carry state is available before the next gang starts. These arbitrary dependencies preclude an automatic parallel CPU driver. Use the recognized filters above for parallel compaction. `[Spmd(Unroll = 2)]` through `Unroll = 4` repeat full gangs in manual 1D loops and noncompact 2D rows, leaving the masked tail intact. See [the CPU and Vulkan tests](tests/IspcSharp.Tests/StreamTests.cs).

## Integer formatting and byte packing

In this source build, `DecimalUtf8.Format` writes signed or unsigned 32-bit and 64-bit integers into caller-owned UTF-8 storage. It returns the total byte count and records where each value ends. For example, the second value below occupies `bytes[ends[0]..ends[1]]`.

```csharp
long[] values = [-42, 0, 123];
Span<byte> bytes = stackalloc byte[20 * values.Length];
Span<int> ends = stackalloc int[values.Length];
int written = DecimalUtf8.Format(values, bytes, ends);
// bytes[..written] contains "-420123" and ends contains [3, 4, 7].
```

The formatter adds no separators. Use the offsets to place numbers in your own output format. [CPU and Vulkan examples, hardware requirements and timings](benchmarks/DecimalResults.md) also cover `Memory.PackedStoreActive` for bytes and the two `VLong.MultiplyAdd52` operations.

### Working directly with byte masks

Use `LaneBits.PrefixXor(bits)` to compute inclusive parity over a 64-bit mask. For example, if bit *i* marks an unescaped quote, bit *i* of the result tells you whether you are inside a string after that byte. XOR the result with all ones when a block starts inside a string.

```csharp
VByte block = VByte.Load(input, offset);
ulong keep = (block < 128).ToBitmask();
int count = Memory.PackedStoreBits(output, written, block, keep);
written += count;
```

Bit zero selects the first byte. The default store touches only the selected prefix. For private streaming output, passing `allowScratch: true` permits overlapping stores within one full vector at the destination. Advance by the returned count and keep the remaining capacity free for scratch. On AVX2 this uses a shared 512 KiB shuffle table initialized on first use. On .NET 10+ with VBMI2 support for the vector width it uses hardware byte compression. Generated Vulkan stores are exact in either mode. A 64-bit mask selects at most the first 64 byte lanes, even in a wider GPU group.

## GPU compute

[Transfer buffers, command replay and automatic CPU/GPU selection](benchmarks/SubmissionResults.md) describes the current source build, with an RTX 3080 comparison against 2.0.0.

[Segmented scans, compaction, top-K, bit packing and mapped buffers](benchmarks/StreamResults.md) includes scalar comparisons and regression checks.

On .NET 10 or later, add `IspcSharp.Vulkan` 2.0.0 and change the attribute to `[Spmd(GenerateGpu = true)]`. The generated `Scale_Gpu` accepts device buffers you can reuse across calls. See the [Vulkan quickstart](https://github.com/JayArrowz/IspcSharp/wiki/GPU-compute) for a runnable example.

## Performance

Across 24 single-threaded AVX2 cases on a Ryzen 9 5900X, IspcSharp delivered **1.15× the throughput of Google Highway**, **1.31× that of native ISPC with unrolled reductions** and **11.71× that of scalar C#**. These geometric means cover the tested implementations on one CPU. The [comparison and benchmark harness](https://github.com/JayArrowz/IspcSharp/wiki/SIMD-library-comparison) show where each implementation led.

The [latest CI benchmark report] compares generated kernels with scalar C# and earlier revisions on Linux, Windows, Intel macOS and Apple Silicon. GPU runs also compare resident and transfer costs with SIMD on the same machine. See [how to read the results](https://github.com/JayArrowz/IspcSharp/wiki/Benchmark-results).

[latest CI benchmark report]: https://github.com/JayArrowz/IspcSharp/actions/runs/52002912191/attempts/1#summary-160804375674

## Explore the wiki

- [GPU kernels and lanes](https://github.com/JayArrowz/IspcSharp/wiki/GPU-kernels) · [Buffers and batching](https://github.com/JayArrowz/IspcSharp/wiki/GPU-buffers) · [GPU benchmarks](https://github.com/JayArrowz/IspcSharp/wiki/GPU-benchmarks)
- [Writing kernels](https://github.com/JayArrowz/IspcSharp/wiki/Writing-kernels) · [Control flow](https://github.com/JayArrowz/IspcSharp/wiki/Control-flow) · [Runtime API](https://github.com/JayArrowz/IspcSharp/wiki/Runtime-API)
- [Filtering and lookups](https://github.com/JayArrowz/IspcSharp/wiki/Filtering-and-lookups) · [Spatial kernels](https://github.com/JayArrowz/IspcSharp/wiki/Spatial-kernels) · [Structs and layout](https://github.com/JayArrowz/IspcSharp/wiki/Structs-and-layout)
- [Integer and bit operations](https://github.com/JayArrowz/IspcSharp/wiki/Integer-and-bit-operations) · [Vector math](https://github.com/JayArrowz/IspcSharp/wiki/Vector-math) · [Tasks and atomics](https://github.com/JayArrowz/IspcSharp/wiki/Tasks-and-atomics)
- [Native acceleration](https://github.com/JayArrowz/IspcSharp/wiki/Native-acceleration) · [Performance tuning](https://github.com/JayArrowz/IspcSharp/wiki/Performance-tuning) · [Diagnostics and testing](https://github.com/JayArrowz/IspcSharp/wiki/Diagnostics-and-testing)
- [Generator reference](https://github.com/JayArrowz/IspcSharp/wiki/Generator-reference) · [Building and benchmarking](https://github.com/JayArrowz/IspcSharp/wiki/Building-and-benchmarking)

[MIT license](https://github.com/JayArrowz/IspcSharp/blob/main/LICENSE)
