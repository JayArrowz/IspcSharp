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
        Assert.False(SimdDispatch.CanWiden512<decimal>(1));
        Assert.False(SimdDispatch.CanWiden256<decimal>(1));
        Assert.Equal(Sse2.IsSupported, SimdDispatch.CanExpandDigits());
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
                        y[i] = x[i] * 2f;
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
        int wide = map.IndexOf("SimdDispatch.CanWiden512<float>(__w)", StringComparison.Ordinal);
        int mid = map.IndexOf("SimdDispatch.CanWiden256<float>(__w)", StringComparison.Ordinal);
        int gang = map.IndexOf("Numerics.Vector.LoadUnsafe", StringComparison.Ordinal);
        Assert.True(wide >= 0 && mid > wide && gang > mid);
        Assert.Contains("Vector512.LoadUnsafe", map);
        Assert.Contains("Vector256.LoadUnsafe", map);
        Assert.Contains("!global::System.MemoryExtensions.Overlaps<float>", map);
        Assert.Contains("Memory.AddBlocks", Kernel("Sum"));
        Assert.DoesNotContain("CanWiden", Kernel("Sum"));
        Assert.DoesNotContain("CanWiden", Kernel("Fold"));
        Assert.Contains("SimdDispatch.CanWidenProducts512<int>(__w)", Kernel("Products"));
        Assert.Contains("SimdDispatch.CanWiden256<int>(__w)", Kernel("Products"));
        Assert.DoesNotContain("CanWidenProducts", map);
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
        int block = Vector512.IsHardwareAccelerated && Avx512F.IsSupported ? 16 :
            Vector256.IsHardwareAccelerated && Avx2.IsSupported ? 8 : 0;
        Assert.Equal(block == 0 ? 0 : input.Length - (input.Length % block), next);
        Assert.Equal(input[..next].Where(v => v > 0f), inplace[..written]);
        Assert.Equal(input[written..], inplace[written..]);
    }

    [Fact]
    public void BulkOperationsUseFullBlocksIndependentOfGangSize()
    {
        float[] input = [.. Enumerable.Range(0, 155).Select(i => (float)(i - 70))];
        float[] output = new float[input.Length];
        var (next, written) = Memory.PackGreaterThan(input, output, 0, 2, 154, 1);
        int block = Vector512.IsHardwareAccelerated && Avx512F.IsSupported ? 16 :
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
