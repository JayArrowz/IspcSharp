using System;
using System.Linq;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using IspcSharp.CompilerServices;
using Xunit;

namespace IspcSharp.Tests;

internal static partial class WideKernels
{
    [Spmd]
    public static void Exposure(double[] input, double[] output, double exposure, int start, int end)
    {
        foreach (int i in Spmd.Range(start, end))
            output[i] = 1.0 - Math.Exp(-input[i] * exposure);
    }

    [Spmd]
    public static void SaturateRange(short[] x, short[] y, short[] z, int start, int end)
    {
        foreach (int i in Spmd.Range(start, end))
            z[i] = (short)Math.Clamp(x[i] + y[i], short.MinValue, short.MaxValue);
    }

    [Spmd]
    public static void ProductChain(uint[] input, uint[] output, int start, int end)
    {
        foreach (int i in Spmd.Range(start, end))
        {
            uint x = input[i];
            x ^= x >> 13;
            x *= 1234567u;
            x ^= x >> 11;
            x *= 7654321u;
            output[i] = x ^ (x >> 16);
        }
    }

    [Spmd]
    public static void OffsetMin(int[] input, int[] output, int distance, int start, int end)
    {
        foreach (int i in Spmd.Range(start, end))
            output[i] = Math.Min(input[i], input[i + distance]);
    }

    [Spmd]
    public static void ShiftPairs(long[] input, long[] counts, long[] output, int start, int end)
    {
        foreach (int i in Spmd.Range(start, end))
            output[i] = (input[i] << (int)counts[i]) ^ (input[i] >> (int)counts[i]);
    }

    [Spmd]
    public static void LogicalRight(ReadOnlySpan<long> input, ReadOnlySpan<long> counts, Span<long> output, int end)
    {
        foreach (int i in Spmd.Range(end))
            output[i] = input[i] >>> (int)counts[i];
    }

    [Spmd]
    public static void SignedChain(int[] input, int[] output, int start, int end, int factor)
    {
        foreach (int i in Spmd.Range(start, end))
        {
            int x = input[i];
            x ^= x >> 16;
            x *= factor;
            x ^= x >> 16;
            x *= 0x45d9f3b;
            output[i] = x ^ (x >> 16);
        }
    }

    [Spmd]
    public static void Mix(ReadOnlySpan<int> input, Span<int> output, int start, int end)
    {
        foreach (int i in Spmd.Range(start, end))
        {
            int x = input[i];
            output[i] = (x ^ (x >> 3)) + 29;
        }
    }
}

public class WideDispatchTests
{
    [Fact]
    public void DispatchRequiresAccelerationAndRoomForMultipleGangs()
    {
        Assert.Equal(Vector512.IsHardwareAccelerated, SimdDispatch.CanWiden512<float>(8));
        Assert.Equal(Vector256.IsHardwareAccelerated, SimdDispatch.CanWiden256<byte>(16));
        Assert.False(SimdDispatch.CanWiden512<float>(16));
        Assert.False(SimdDispatch.CanWiden256<int>(8));
        Assert.False(SimdDispatch.CanWiden256<int>(16));
        Assert.False(SimdDispatch.UseUnsignedProducts256(16));
        Assert.Equal(Vector256.IsHardwareAccelerated, SimdDispatch.UseUnsignedProducts256(4));
        Assert.Equal(Vector256.IsHardwareAccelerated && SimdDispatch.CanWidenStream512<uint>(8), SimdDispatch.UseUnsignedProducts256(8));
        Assert.False(SimdDispatch.CanWidenShifts512(8));
        Assert.Equal(Vector512.IsHardwareAccelerated && Avx512F.IsSupported, SimdDispatch.CanWidenShifts512(4));
        Assert.False(SimdDispatch.CanWiden512<decimal>(1));
        Assert.False(SimdDispatch.CanWiden256<decimal>(1));
        Assert.Equal(Sse2.IsSupported, SimdDispatch.CanExpandDigits());
    }

    [Fact]
    public void StreamCostModelDoesNotDisableUnrelatedWideOperations()
    {
        bool prefer256 = false;
        bool intel = false;
        bool zen5 = false;
        if (Avx512F.IsSupported)
        {
            var (_, ebx, ecx, edx) = X86Base.CpuId(0, 0);
            intel = ebx == 0x756e6547 && edx == 0x49656e69 && ecx == 0x6c65746e;
            int signature = X86Base.CpuId(1, 0).Eax;
            int family = ((signature >> 8) & 15) + ((signature >> 20) & 255);
            bool amd = ebx == 0x68747541 && edx == 0x69746e65 && ecx == 0x444d4163;
            prefer256 = amd && family == 0x19;
            zen5 = amd && family == 0x1a;
        }

        bool wide = Vector512.IsHardwareAccelerated;
        Assert.Equal(wide && !prefer256, SimdDispatch.CanWidenStream512<float>(8));
        Assert.Equal(wide && !prefer256 && !intel, SimdDispatch.CanWidenOffset512(8));
        Assert.Equal(wide && !prefer256, SimdDispatch.CanWidenOffset512(4));
        Assert.False(SimdDispatch.CanWidenOffset512(16));
        Assert.Equal(wide && !prefer256 && !intel, SimdDispatch.CanWidenClamp512(8));
        Assert.Equal(wide && !prefer256, SimdDispatch.CanWidenClamp512(4));
        Assert.False(SimdDispatch.CanWidenClamp512(16));
        Assert.Equal(wide && !prefer256 && !zen5, SimdDispatch.CanWidenUpdate512<float>(8));
        Assert.Equal(wide && !prefer256 && !zen5, SimdDispatch.CanWidenUpdate512<short>(16));
        Assert.Equal(wide && !prefer256, SimdDispatch.CanWidenUpdate512<float>(4));
        Assert.False(SimdDispatch.CanWidenUpdate512<float>(16));
        Assert.Equal(wide && !prefer256, SimdDispatch.CanWidenStream512<byte>(32));
        Assert.Equal(wide && !prefer256, SimdDispatch.CanWidenStream512<short>(16));
        Assert.Equal(wide && !prefer256, SimdDispatch.CanWidenStream512<uint>(8));
        Assert.Equal(wide, SimdDispatch.CanWidenStream512<long>(4));
        Assert.Equal(wide, SimdDispatch.CanWiden512<short>(16));
        Assert.False(SimdDispatch.CanWidenStream512<int>(16));
    }

    [Fact]
    public void SaturatingStoresRespectChunkOffsetsTailsAndInPlaceInputs()
    {
        int w = VShort.LaneCount;
        int chunk = 5 * w;
        foreach (int count in new[] { (4 * w) - 1, 4 * w, (4 * w) + 1, (33 * w) + 3 })
        {
            const int Start = 3;
            int end = Start + count;
            short[] a = [.. Enumerable.Range(0, end + 5).Select(i => (short)((i * 7919 % 65536) - 32768))];
            short[] b = [.. Enumerable.Range(0, a.Length).Select(i => (short)(i % 2 == 0 ? 24000 : -24000))];
            short[] expected = [.. a];
            WideKernels.SaturateRange(a, b, expected, Start, end);
            short[] actual = [.. a];
            WideKernels.SaturateRange_Simd(a, b, actual, Start, end);
            Assert.Equal(expected, actual);
            WideKernels.SaturateRange_ParallelSimd(a, b, a, Start, end, chunk);
            Assert.Equal(expected, a);
        }
    }

    [Fact]
    public void DoubleExponentialPreservesChunkBoundsAndTail()
    {
        const int Start = 3, End = 65542;
        double[] input = [.. Enumerable.Range(0, End + 5).Select(i => (i % 129 - 64) / 16.0)];
        double[] expected = [.. input], actual = [.. input], parallel = [.. input];
        WideKernels.Exposure(input, expected, 0.75, Start, End);
        WideKernels.Exposure_Simd(actual, actual, 0.75, Start, End);
        WideKernels.Exposure_ParallelSimd(input, parallel, 0.75, Start, End, 4 * VDouble.LaneCount);
        for (int i = 0; i < input.Length; i++)
        {
            double tolerance = i is >= Start and < End ? 1e-12 : 0;
            Assert.Equal(expected[i], actual[i], tolerance);
            Assert.Equal(expected[i], parallel[i], tolerance);
        }
    }

    [Fact]
    public void OrderedClampRetainsInputBitsOnTiesAndUnorderedLanes()
    {
        float nan = BitConverter.Int32BitsToSingle(unchecked((int)0xffc12345));
        float[] values = [nan, -0f, 0f, 1f, float.NegativeInfinity, float.PositiveInfinity, -2f, 0.5f];
        var x = Vector256.Create(values);
        var mid = SimdDispatch.ClampOrdered(x, Vector256<float>.Zero, Vector256<float>.One);
        var wide = SimdDispatch.ClampOrdered(Vector512.Create(x, x), Vector512<float>.Zero, Vector512<float>.One);
        for (int i = 0; i < values.Length; i++)
        {
            float v = values[i];
            int expected = BitConverter.SingleToInt32Bits(v < 0f ? 0f : v > 1f ? 1f : v);
            var native = VectorMath.ClampOrdered(new VFloat(v), new VFloat(0f), new VFloat(1f));
            Assert.Equal(expected, BitConverter.SingleToInt32Bits(native.V[0]));
            Assert.Equal(expected, mid.AsInt32().GetElement(i));
            Assert.Equal(expected, wide.AsInt32().GetElement(i));
            Assert.Equal(expected, wide.AsInt32().GetElement(i + values.Length));
        }
    }

    [Fact]
    public void GeneratorWidensOnlyIndependentGangs()
    {
        var compilation = GeneratorCachingTests.CreateCompilationFor("""
            using System;
            using IspcSharp;
            public static partial class K
            {
                [Spmd]
                public static void Map(ReadOnlySpan<float> x, Span<float> y, int n)
                {
                    foreach (int i in Spmd.Range(n))
                        y[i] = (x[i] + 1f) * 2f;
                }

                [Spmd]
                public static void Offset(float[] x, float[] y, int n)
                {
                    foreach (int i in Spmd.Range(n))
                        y[i] = x[i] + 1f;
                }

                [Spmd]
                public static void Sum(float[] x, float[] y, float[] z, int n)
                {
                    foreach (int i in Spmd.Range(n))
                        z[i] = x[i] + y[i];
                }

                [Spmd]
                public static void Products(int[] x, int[] y, int n)
                {
                    foreach (int i in Spmd.Range(n))
                    {
                        int v = x[i] * 173;
                        v ^= v >> 15;
                        y[i] = v * 509;
                    }
                }

                [Spmd]
                public static void UnsignedProducts(uint[] x, uint[] y, int n)
                {
                    foreach (int i in Spmd.Range(n))
                    {
                        uint v = x[i] * 173u;
                        v ^= v >> 15;
                        y[i] = v * 509u;
                    }
                }

                [Spmd]
                public static void Shifts(ReadOnlySpan<long> x, ReadOnlySpan<long> counts, Span<long> y, int n)
                {
                    foreach (int i in Spmd.Range(n))
                        y[i] = (x[i] << (int)counts[i]) ^ (x[i] >> (int)counts[i]);
                }

                [Spmd]
                public static void Scale(float[] x, float[] y, float scale, int n)
                {
                    foreach (int i in Spmd.Range(n))
                    {
                        float v = x[i];
                        if (v < 0f) v = 0f;
                        else if (v > 1f) v = 1f;
                        y[i] = v * scale;
                    }
                }

                [Spmd]
                public static void Update(float[] x, float[] y, float scale, int n)
                {
                    foreach (int i in Spmd.Range(n))
                        y[i] = scale * x[i] + y[i];
                }

                [Spmd]
                public static void Saturate(short[] x, short[] y, short[] z, int n)
                {
                    foreach (int i in Spmd.Range(n))
                        z[i] = (short)Math.Clamp(x[i] + y[i], short.MinValue, short.MaxValue);
                }

                [Spmd]
                public static float Fold(float[] x, int n)
                {
                    float sum = 0f;
                    foreach (int i in Spmd.Range(n))
                        sum += x[i];
                    return sum;
                }
            }
            """);
        var generated = GeneratorCachingTests.CreateDriverFor().RunGenerators(compilation)
            .GetRunResult().Results.Single().GeneratedSources;
        string Kernel(string name) => generated.Single(s =>
            s.HintName.EndsWith("." + name + "_Spmd.g.cs", StringComparison.Ordinal)).SourceText.ToString();

        string map = Kernel("Map");
        int wide = map.IndexOf("Vector512.IsHardwareAccelerated && global::IspcSharp.CompilerServices.SimdDispatch.CanWidenStream512<float>(__w)", StringComparison.Ordinal);
        int mid = map.IndexOf("Vector256.IsHardwareAccelerated && global::IspcSharp.CompilerServices.SimdDispatch.CanWiden256<float>(__w)", StringComparison.Ordinal);
        int gang = map.IndexOf("Numerics.Vector.LoadUnsafe", StringComparison.Ordinal);
        Assert.True(wide >= 0 && mid > wide && gang > mid);
        Assert.Contains("Vector512.LoadUnsafe", map);
        Assert.Contains("Vector256.LoadUnsafe", map);
        Assert.Contains("!global::System.MemoryExtensions.Overlaps<float>", map);
        Assert.Contains("CanWidenOffset512(__w)", Kernel("Offset"));
        Assert.DoesNotContain("CanWidenOffset512", map);
        Assert.Contains("Vector256.LoadUnsafe", Kernel("Offset"));
        Assert.Contains("Memory.AddBlocks", Kernel("Sum"));
        Assert.DoesNotContain("CanWiden", Kernel("Sum"));
        Assert.DoesNotContain("CanWiden", Kernel("Fold"));
        Assert.Contains("Vector512.IsHardwareAccelerated && global::IspcSharp.CompilerServices.SimdDispatch.CanWidenProducts512<int>(__w)", Kernel("Products"));
        Assert.Contains("Vector256.IsHardwareAccelerated && global::IspcSharp.CompilerServices.SimdDispatch.CanWiden256<int>(__w)", Kernel("Products"));
        Assert.Contains("__i = __WideProducts512(__i, __end, ref __base0, ref __base1)", Kernel("Products"));
        Assert.Contains("__i = __WideProducts256(__i, __end, ref __base0, ref __base1)", Kernel("Products"));
        string products = Kernel("UnsignedProducts");
        Assert.Contains("CanWidenProducts512<uint>(__w)", products);
        Assert.Contains("UseUnsignedProducts256(__w) && __i <= __end -", products);
        Assert.DoesNotContain("UseUnsignedProducts256", Kernel("Products"));
        string shifts = Kernel("Shifts");
        Assert.Contains("CanWidenShifts512(__w)", shifts);
        Assert.DoesNotContain("__end - 4 * __w", shifts);
        Assert.Contains("SimdDispatch.ClampOrdered(v, global::System.Runtime.Intrinsics.Vector512.Create", Kernel("Scale"));
        Assert.DoesNotContain("Vector512.ConditionalSelect", Kernel("Scale"));
        Assert.DoesNotContain("__end - 4 * global::System.Runtime.Intrinsics.Vector", Kernel("Scale"));
        Assert.Contains("CanWidenUpdate512<float>(__w)", Kernel("Update"));
        Assert.Contains("CanWidenUpdate512<short>(__w)", Kernel("Saturate"));
        Assert.Contains("CanWidenClamp512(__w)", Kernel("Scale"));
        Assert.Contains("SimdDispatch.ClampOrdered(v, __broadcast0.V", Kernel("Scale"));
        Assert.DoesNotContain("Unsafe.Add(ref __base", Kernel("Scale"));
        Assert.Contains("Unsafe.Add(ref __base", Kernel("Saturate"));
        Assert.Contains("Vector256.IsHardwareAccelerated ? 0u : (uint)__i", Kernel("Saturate"));
        Assert.Contains("Vector256.IsHardwareAccelerated ? (nuint)(uint)__i + 3 * (nuint)__w : 3 * (nuint)__w", Kernel("Saturate"));

        Assert.Contains("!global::System.MemoryExtensions.Overlaps<long>", shifts);
        Assert.Contains("Avx512F.ShiftLeftLogicalVariable", shifts);
        Assert.Contains("Avx512F.ShiftRightArithmeticVariable", shifts);
        Assert.Contains("Vector512.Create(63UL)", shifts);
        Assert.Contains("VLong.ShiftRightArithmeticVariable", shifts);
        Assert.DoesNotContain("Vector256.LoadUnsafe", shifts);
        Assert.DoesNotContain("__WideProducts", map);
        Assert.DoesNotContain("CanWidenProducts", map);
    }

    [Theory]
    [InlineData(7)]
    [InlineData(32)]
    [InlineData(65)]
    [InlineData(65539)]
    public void SignedChainsPreserveUniformFactorsAndWorkerRanges(int count)
    {
        int[] input = [.. Enumerable.Range(0, count + 9).Select(i => unchecked(i * -123456789))];
        int[] expected = [.. input], actual = [.. input], parallel = [.. input];
        WideKernels.SignedChain(input, expected, 3, count + 3, -721);
        WideKernels.SignedChain_Simd(actual, actual, 3, count + 3, -721);
        WideKernels.SignedChain_ParallelSimd(parallel, parallel, 3, count + 3, -721, 128);
        Assert.Equal(expected, actual);
        Assert.Equal(expected, parallel);
    }

    [Theory]
    [InlineData(7)]
    [InlineData(8)]
    [InlineData(15)]
    [InlineData(65)]
    [InlineData(65539)]
    public void VariableShiftCountsWrapAcrossGangsAndTails(int count)
    {
        long[] edge = [long.MinValue, -129, -65, -64, -1, 0, 1, 31, 63, 64, 65, 128, long.MaxValue];
        long[] counts = [.. Enumerable.Range(0, count + 9).Select(i => edge[i % edge.Length])];
        long[] input = [.. Enumerable.Range(0, counts.Length).Select(i => unchecked(i * -6148914691236517205L))];
        long[] expected = [.. input], actual = [.. input], parallel = [.. input];
        WideKernels.ShiftPairs(input, counts, expected, 3, count + 3);
        WideKernels.ShiftPairs_Simd(actual, counts, actual, 3, count + 3);
        WideKernels.ShiftPairs_ParallelSimd(parallel, counts, parallel, 3, count + 3, 128);
        Assert.Equal(expected, actual);
        Assert.Equal(expected, parallel);

        WideKernels.LogicalRight(input, counts, expected, count);
        WideKernels.LogicalRight_Simd(input, counts, actual, count);
        Assert.Equal(expected, actual);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(1)]
    [InlineData(17)]
    [InlineData(1024)]
    public void OffsetMinPreservesEdgesAndMatchesScalar(int distance)
    {
        const int start = 3, end = 65542;
        int[] input = [.. Enumerable.Range(0, end + distance).Select(i => unchecked(i * 837981))];
        int[] expected = new int[end + 2], actual = new int[end + 2], parallel = new int[end + 2];
        WideKernels.OffsetMin(input, expected, distance, start, end);
        WideKernels.OffsetMin_Simd(input, actual, distance, start, end);
        WideKernels.OffsetMin_ParallelSimd(input, parallel, distance, start, end, 128);
        Assert.Equal(expected, actual);
        Assert.Equal(expected, parallel);
    }

    [Fact]
    public void UnrolledShiftsRespectAliasedGangOrder()
    {
        int w = VLong.LaneCount;
        int n = (9 * w) + 1;
        long[] counts = [.. Enumerable.Range(0, n).Select(i => (long)(i - 13))];
        long[] expected = [.. Enumerable.Range(0, n + 1).Select(i => -10001L * (i + 1))];
        long[] actual = [.. expected];
        int i = 0;
        for (; i <= n - w; i += w)
        {
            long[] group = expected[i..(i + w)];
            WideKernels.LogicalRight(group, counts.AsSpan(i), expected.AsSpan(i + 1), w);
        }

        WideKernels.LogicalRight(expected.AsSpan(i), counts.AsSpan(i), expected.AsSpan(i + 1), n - i);
        WideKernels.LogicalRight_Simd(actual, counts, actual.AsSpan(1), n);
        Assert.Equal(expected, actual);
    }

    [Fact]
    public void ProductChainsKeepOffsetsAndTailsInPlace()
    {
        uint[] input = [.. Enumerable.Range(0, 263).Select(i => (uint)i * 0xf13767u)];
        foreach (int length in new[] { 0, 7, 15, 31, 32, 33, 63, 64, 65, 79, 80, 129, 257 })
        {
            uint[] expected = [.. input], actual = [.. input];
            WideKernels.ProductChain(input, expected, 3, 3 + length);
            WideKernels.ProductChain_Simd(actual, actual, 3, 3 + length);
            Assert.Equal(expected, actual);
            uint[] parallel = [.. input];
            WideKernels.ProductChain_ParallelSimd(parallel, parallel, 3, 3 + length, 32);
            Assert.Equal(expected, parallel);
        }
    }

    [Fact]
    public void OffsetRangesAndShiftedAliasesKeepGangBoundaries()
    {
        int w = VInt.LaneCount;
        int[] input = [.. Enumerable.Range(0, 160).Select(i => (i * 177) - 2000)];
        foreach (int count in new[] { 0, 3, 7, 8, 15, 16, 17, 31, 32, 33, 127 })
        {
            int end = 3 + count;
            int[] expected = new int[input.Length], actual = new int[input.Length];
            WideKernels.Mix(input, expected, 3, end);
            WideKernels.Mix_Simd(input, actual, 3, end);
            Assert.Equal(expected, actual);

            Array.Copy(input, expected, input.Length);
            Array.Copy(input, actual, input.Length);
            int i = 3;
            for (; i <= end - w; i += w)
            {
                int[] batch = expected[i..(i + w)];
                WideKernels.Mix(batch, expected.AsSpan(i + 1), 0, w);
            }

            WideKernels.Mix(expected, expected.AsSpan(1), i, end);
            WideKernels.Mix_Simd(actual, actual.AsSpan(1), 3, end);
            Assert.Equal(expected, actual);
        }
    }

    [Theory]
    [InlineData(0)]
    [InlineData(64)]
    [InlineData(8192)]
    public void PackedFiltersRecheckSparseBlocksAfterDenseBursts(int burst)
    {
        float[] input = [.. Enumerable.Range(0, 8267).Select(i =>
            (uint)(i - burst) < 64 || i % 67 == 0 ? i + 1f : -1f)];
        float[] inplace = [.. input];
        var (next, written) = Memory.PackGreaterThan(inplace, inplace, 0f, 0, input.Length, 0);
        int block = SimdDispatch.CanWidenStream512<float>(8) && Avx512F.IsSupported ? 16 :
            Vector256.IsHardwareAccelerated && Avx2.IsSupported ? 8 : 0;
        Assert.Equal(block == 0 ? 0 : input.Length - (input.Length % block), next);
        Assert.Equal(input[..next].Where(v => v > 0f), inplace[..written]);
        Assert.Equal(input[written..], inplace[written..]);
    }

    [Fact]
    public void SparseFilterKeepsEveryMaskBitInOrderAcrossBothHalves()
    {
        if (!Avx2.IsSupported && !Avx512F.IsSupported)
            return;

        const int Start = 3, Length = 64 * 64;
        float[] input = [.. Enumerable.Repeat(float.NaN, Start + Length + 5)];
        for (int block = 0; block < 64; block++)
        {
            int start = Start + block * 64;
            // Exercise every position, with more than one bit set so
            // accidentally swapping 128-bit halves cannot pass.
            foreach (int lane in new[] { block, (block + 13) % 64, (block + 41) % 64 })
                input[start + lane] = start + lane;
        }

        float[] expected = [.. input.Where(x => x > 0f)];
        float[] output = [.. Enumerable.Repeat(-1f, Length + 2)];
        var (next, written) = Memory.PackGreaterThan(input, output, 0f, Start, Start + Length, 1);
        Assert.Equal(Start + Length, next);
        Assert.Equal(expected.Length + 1, written);
        Assert.Equal(expected, output[1..written]);
        Assert.Equal(-1f, output[0]);
        Assert.All(output.Skip(written), x => Assert.Equal(-1f, x));
    }

    [Fact]
    public void NearlyFullPackedBatchesPreserveTheUnwrittenSuffix()
    {
        for (int missing = 0; missing < 16; missing++)
        {
            float[] input = [.. Enumerable.Range(1, 155).Select(i => (float)i)];
            input[2 + missing] = float.NaN;
            input[2 + 64 + missing] = -1;
            float[] output = [.. input];
            var (next, written) = Memory.PackGreaterThan(output, output, 0f, 2, 154, 2);
            Assert.Equal(input[..next].Where(v => v > 0f), output[..written]);
            Assert.Equal(input[written..], output[written..]);
        }
    }

    [Fact]
    public void BulkOperationsUseFullBlocksIndependentOfGangSize()
    {
        float[] input = [.. Enumerable.Range(0, 155).Select(i => (float)(i - 70))];
        float[] output = new float[input.Length];
        var (next, written) = Memory.PackGreaterThan(input, output, 0, 2, 154, 1);
        int block = SimdDispatch.CanWidenStream512<float>(8) && Avx512F.IsSupported ? 16 :
            Vector256.IsHardwareAccelerated && Avx2.IsSupported ? 8 : 0;
        Assert.Equal(block == 0 ? 2 : 154 - (152 % block), next);
        Assert.Equal(input[2..next].Where(x => x > 0), output[1..written]);

        if (!Vector256.IsHardwareAccelerated || !Avx.IsSupported)
            return;
        float max = -1;
        input[129] = 500;
        Assert.Equal(130, Reduce.Extremum(input, 2, 154, true, ref max));
        Assert.Equal(500f, max);
        input[17] = float.NaN;
        max = -1;
        Assert.Equal(2, Reduce.Extremum(input, 2, 154, true, ref max));
        Assert.Equal(-1f, max);
    }
}
