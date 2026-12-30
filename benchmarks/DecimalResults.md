# Integer formatting, byte compression and 52-bit multiply-add

A Ryzen 9 5900X and an RTX 3080 ran the [same checked workloads](IspcSharp.Benchmarks/DecimalBenchmarks.cs) on Linux x64 with .NET 10. Times are median microseconds per batch, after eight warmup rounds and 31 measured rounds of eight calls. Lower is better.

| Workload | Reference | IspcSharp CPU | GPU resident | GPU round trip |
|---|---:|---:|---:|---:|
| Format 65,536 signed 64-bit integers | 1,038.53 | 755.85 | 107.12 | 1,431.96 |
| Select bytes below 128 from 512 KiB | 1,567.28 | 597.98 | 56.21 | 734.89 |
| Compute both MADD52 halves for 65,536 triples | 123.22 | 50.50 | 29.31 | 331.99 |

The CPU formatted integers 1.37× as fast as the loop over `Utf8Formatter.TryFormat`. With device buffers already populated, the GPU formatted them 7.06× as fast as the IspcSharp CPU path. Including transfers made the CPU faster in all three cases. Resident timings include command recording, submission and waiting. Round trips also include uploads, downloads and the Vulkan runtime's conversion between host bytes and device words. Both reuse the caller's buffers.

Inputs use a fixed seed and full-width random bits. The reference loops emit the same outputs, including end offsets for formatting, counts and untouched tails for each 32-byte block of the scalar filter, and both halves of each `UInt128` product plus the accumulator. Each implementation is checked against those outputs outside the timed loop.

This CPU supports SSE2, AVX2 and BMI2. **The table contains no AVX-512 measurements.** On supported CI runners the benchmark job also repeats the CPU measurements with AVX-512 disabled.

## Running the benchmark

```sh
export DOTNET_TieredCompilation=0
dotnet run -c Release --project benchmarks/IspcSharp.Benchmarks -p:IspcSharpNative=true -- --gpu-decimal
```

Use `--decimal` for CPU only. Omit `-p:IspcSharpNative=true` for a managed-only build. The benchmark prints the active IFMA backend and CPU instruction support.

## CPU and Vulkan APIs

```csharp
[Spmd(GenerateGpu = true)]
public static int FormatIds(long[] ids, byte[] bytes, int[] ends)
    => DecimalUtf8.Format(ids, bytes, ends);
```

Place the method in a partial class. Call `FormatIds_Simd(ids, bytes, ends)` on the CPU. With Vulkan buffers, `FormatIds_Gpu(gpu, ids, bytes, ends)` returns the byte count after readback. To keep that count on the device, pass a fifth argument of type `GpuBuffer<int>` with one element. The resident overload also accepts a command list. The GPU computes lengths, performs a prefix sum and writes each value into its own range.

- **Formatting.** Use disjoint buffers and one exclusive end per value. Budget 11 bytes per `int`, 10 per `uint`, and 20 per `long` or `ulong` to skip the CPU capacity pass. An exact-size buffer also works. If the byte buffer is too short, the CPU and synchronous GPU wrapper throw `ArgumentException`. The resident GPU overload sets the written count to −1. Both output buffers remain untouched.
- **Byte compression.** `Memory.PackedStoreActive(destination, offset, data, mask)` writes selected `VByte` lanes in order and returns the count. On .NET 10+ it uses VPCOMPRESSB where AVX-512 VBMI2 supports the current vector width. Other CPUs use BMI2 bit extraction or an active-lane loop. Vulkan computes each active lane's position with a workgroup scan supporting up to 128 byte lanes.
- **Multiply-add.** `VLong.MultiplyAdd52Low(acc, x, y)` and `VLong.MultiplyAdd52High(acc, x, y)` multiply the unsigned low 52 bits of each operand and add product bits 0–51 or 52–103 to the full accumulator, wrapping at 64 bits. The portable and Vulkan high-half paths combine four 26-bit products. For contiguous 64-bit vectors in a full-gang `Spmd.Foreach` loop use `ctx.Base / 2` and twice the element count as the loop bound.

On Linux x64, the optional native library enables IFMA when the CPU and runtime support it. Check `DecimalUtf8.IsIfmaSupported` at runtime. The native formatter applies [Gareau and Lemire's reciprocal technique](https://lemire.me/blog/2026/05/18/simd-accelerated-integer-to-string-conversion/) to groups of eight digits. The managed path uses SSE2 multiply-high and shifts or a portable digit-pair table.
