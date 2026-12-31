using System;
using System.Linq;
using System.Numerics;
using Xunit;

namespace IspcSharp.Tests;

internal static partial class FastPathKernels
{
    [Spmd]
    public static int Keep(float[] input, float[] output, float threshold, int start, int end)
    {
        int written = 2;
        foreach (int i in Spmd.Range(start, end))
        {
            if (input[i] > threshold)
                output[written++] = input[i];
        }

        return written;
    }

    [Spmd]
    public static void ClampScale(float[] input, float[] output, float scale, int start, int end)
    {
        foreach (int i in Spmd.Range(start, end))
        {
            float x = input[i];
            if (x < 0f)
                x = 0f;
            else if (x > 1f)
                x = 1f;
            output[i] = x * scale;
        }
    }

    [Spmd(GenerateGpu = true)]
    public static float Max(float[] input, float seed, int start, int end)
    {
        float result = seed;
        foreach (int i in Spmd.Range(start, end))
            result = MathF.Max(result, input[i]);
        return result;
    }

    [Spmd(GenerateParallel = false)]
    public static float Min(ReadOnlySpan<float> input, int start, int end)
    {
        float result = float.PositiveInfinity;
        foreach (int i in Spmd.Range(start, end))
            result = MathF.Min(input[i], result);
        return result;
    }

    [Spmd(GenerateParallel = false)]
    public static void Mix(ReadOnlySpan<uint> input, Span<uint> output, int start, int end)
    {
        foreach (int i in Spmd.Range(start, end))
        {
            uint x = input[i];
            x ^= x >> 16;
            x *= 0x7feb352du;
            output[i] = x ^ (x >> 15);
        }
    }

    [Spmd]
    public static void Brighten(byte[] input, byte[] output, byte amount, int start, int end)
    {
        foreach (int i in Spmd.Range(start, end))
            output[i] = (byte)Math.Min(input[i] + amount, 255);
    }

    [Spmd]
    public static void RangeMin(int[] table, int[] levels, int[] left, int[] right, int[] output,
        int stride, int start, int end)
    {
#pragma warning disable ISPC101
        foreach (int i in Spmd.Range(start, end))
        {
            int lo = left[i];
            int hi = right[i];
            int level = levels[hi - lo + 1];
            int width = 1 << level;
            output[i] = Math.Min(table[(level * stride) + lo], table[(level * stride) + hi - width + 1]);
        }
#pragma warning restore ISPC101
    }

    [Spmd]
    public static void Counted(int[] limits, int[] output, int n)
    {
        foreach (int i in Spmd.Range(n))
        {
            int state = 3;
            for (int k = 2; Spmd.Coherent(k < limits[i]); k++)
                state = (state * 31) ^ k;
            output[i] = state;
        }
    }

    [Spmd]
    public static void SignedMix(int[] input, int[] output, int start, int end)
    {
        foreach (int i in Spmd.Range(start, end))
        {
            int x = input[i];
            x ^= x >> 16;
            x *= 0x45d9f3b;
            x ^= x >> 16;
            x *= 0x45d9f3b;
            x ^= x >> 16;
            output[i] = x;
        }
    }
}

public class SimdFastPathTests
{
    [Fact]
    public void DenseAndSparseBatchesPreserveOffsetsOrderAndUnusedSlots()
    {
        const int N = 65543;
        var rng = new Random(418);
        float[] input = Enumerable.Range(0, N).Select(i => i % 8192 < 4096
            ? rng.NextSingle() : i % 131 == 0 ? 1f : float.NaN).ToArray();
        foreach (float threshold in new[] { -1f, 0.49f, 0.99f, float.NaN })
        {
            float[] expected = Enumerable.Repeat(-9f, N + 8).ToArray();
            int count = FastPathKernels.Keep(input, expected, threshold, 3, N - 2);
            foreach (int length in new[] { count, expected.Length })
            {
                float[] output = Enumerable.Repeat(-9f, length).ToArray();
                Assert.Equal(count, FastPathKernels.Keep_Simd(input, output, threshold, 3, N - 2));
                Assert.Equal(expected[..length], output);
                Array.Fill(output, -9f);
                Assert.Equal(count, FastPathKernels.Keep_ParallelSimd(input, output, threshold, 3, N - 2, 2048));
                Assert.Equal(expected[..length], output);
            }

            var inplace = (float[])input.Clone();
            Assert.Equal(count, FastPathKernels.Keep_Simd(inplace, inplace, threshold, 3, N - 2));
            Assert.Equal(expected[2..count], inplace[2..count]);
            Assert.Equal(input[count..], inplace[count..]);
        }
    }

    [Fact]
    public void PackedBatchesCoverEveryEightLaneMask()
    {
        if (VFloat.LaneCount != 8 || !System.Runtime.Intrinsics.X86.Avx2.IsSupported)
            return;
        float[] input = new float[256 * 8];
        for (int i = 0; i < input.Length; i++)
            input[i] = ((i / 8) & (1 << (i % 8))) != 0 ? i + 1 : -1;

        var output = Enumerable.Repeat(-7f, input.Length + 1).ToArray();
        var (next, written) = Memory.PackGreaterThan(input, output, 0f, 0, input.Length, 1);
        Assert.Equal(input.Length, next);
        Assert.Equal(input.Where(x => x > 0), output[1..written]);
        Assert.Equal(-7f, output[0]);
        Assert.All(output[written..], x => Assert.Equal(-7f, x));
    }

    [Fact]
    public void ClampMatchesScalarIncludingNaNsAndNegativeZero()
    {
        float[] values = [float.NaN, -0f, 0f, -0.25f, 0.5f, 1f, 1.1f, float.NegativeInfinity, float.PositiveInfinity];
        float[] input = Enumerable.Range(0, 1029).Select(i => values[i % values.Length]).ToArray();
        var expected = (float[])input.Clone();
        FastPathKernels.ClampScale(input, expected, -2f, 1, input.Length - 1);
        FastPathKernels.ClampScale_ParallelSimd(input, input, -2f, 1, input.Length - 1, 128);
        Assert.Equal(expected.Select(BitConverter.SingleToInt32Bits), input.Select(BitConverter.SingleToInt32Bits));
    }

    [Fact]
    public void ExtremesHandleSeedTailsSignedZeroAndNaNs()
    {
        var input = new float[2060];
        void Check(int end)
        {
            foreach (float seed in new[] { float.NegativeInfinity, 42f })
            {
                float expected = FastPathKernels.Max(input, seed, 3, end);
                float actual = FastPathKernels.Max_Simd(input, seed, 3, end);
                Assert.Equal(BitConverter.SingleToInt32Bits(expected), BitConverter.SingleToInt32Bits(actual));
                Assert.Equal(expected, FastPathKernels.Max_ParallelSimd(input, seed, 3, end, 256));
            }

            float min = FastPathKernels.Min(input, 3, end);
            Assert.Equal(BitConverter.SingleToInt32Bits(min), BitConverter.SingleToInt32Bits(FastPathKernels.Min_Simd(input, 3, end)));
        }

        Array.Fill(input, -0f);
        input[6] = +0f;
        Check(2056);
        for (int i = 0; i < input.Length; i++)
            input[i] = (i % 99) - 51;
        input[1] = float.NaN;
        input[2055] = -500f;
        input[2056] = 500f;
        foreach (int end in new[] { 3, 130, 131, 132, 162, 163, 164, 2056, 2057 })
            Check(end);
        foreach (int index in new[] { 3, 11, 25, 30, 40, 61, 1025, 2054 })
        {
            input[index] = float.NaN;
            Check(2057);
            input[index] = 0;
        }
    }

    [Fact]
    public void ExactWidthStoresSupportInPlaceSlicesAndCheckedFallback()
    {
        uint[] input = Enumerable.Range(0, 1031).Select(i => (uint)~i).ToArray();
        var expected = (uint[])input.Clone();
        FastPathKernels.Mix(input.AsSpan(1), expected.AsSpan(1), 3, 1027);
        FastPathKernels.Mix_Simd(input.AsSpan(1), input.AsSpan(1), 3, 1027);
        Assert.Equal(expected, input);
        _ = Assert.Throws<ArgumentException>(() =>
            FastPathKernels.Mix_Simd(input, new uint[Vector<uint>.Count - 1], 0, input.Length));

        byte[] bytes = input.Select(x => (byte)x).ToArray();
        var bright = (byte[])bytes.Clone();
        FastPathKernels.Brighten(bytes, bright, 149, 1, 1028);
        FastPathKernels.Brighten_ParallelSimd(bytes, bytes, 149, 1, 1028, 256);
        Assert.Equal(bright, bytes);
        _ = Assert.Throws<ArgumentOutOfRangeException>(() =>
            FastPathKernels.Brighten_Simd(bytes, new byte[VByte.LaneCount - 1], 1, 0, bytes.Length));
    }

    [Fact]
    public void FullGatherRejectsAnyInvalidLane()
    {
        int[] table = [12, 13, 14];
        int[] indices = new int[VInt.LaneCount];
        foreach (int index in new[] { -1, int.MinValue, table.Length, int.MaxValue })
        {
            indices[^1] = index;
            _ = Assert.Throws<IndexOutOfRangeException>(() => Memory.Gather(table, VInt.Load(indices)));
        }

        _ = Assert.Throws<IndexOutOfRangeException>(() => Memory.Gather(Array.Empty<int>(), VInt.Zero));
    }

    [Fact]
    public void RangeQueriesRespectTheWholeTableAndRecheckItBetweenBatches()
    {
        const int Size = 321, N = 8197;
        int[] levels = Enumerable.Range(0, Size + 1).Select(x => BitOperations.Log2((uint)x)).ToArray();
        int[] table = Enumerable.Range(0, Size * 9).Select(x => (x * 53) % 127).ToArray();
        int[] left = Enumerable.Range(0, N).Select(i => i % 17).ToArray();
        int[] right = Enumerable.Range(0, N).Select(i => left[i] + (i % (Size - left[i]))).ToArray();
        int[] expected = new int[N];
        int[] actual = new int[N];
        for (int pass = 0; pass < 2; pass++)
        {
            FastPathKernels.RangeMin(table, levels, left, right, expected, Size, 3, N - 1);
            FastPathKernels.RangeMin_Simd(table, levels, left, right, actual, Size, 3, N - 1);
            Assert.Equal(expected, actual);
            Array.Fill(actual, 0);
            FastPathKernels.RangeMin_ParallelSimd(table, levels, left, right, actual, Size, 3, N - 1, 1024);
            Assert.Equal(expected, actual);
            levels[253] = 3;
        }

        right[9] = Size + left[9];
        _ = Assert.Throws<IndexOutOfRangeException>(() =>
            FastPathKernels.RangeMin_Simd(table, levels, left, right, actual, Size, 3, N - 1));
    }

    [Fact]
    public void CheckedLookupsHandleAliasesZeroAndInvalidIndices()
    {
        int[] levels = Enumerable.Range(0, 1025).Select(x => BitOperations.Log2((uint)x)).ToArray();
        int[] keys = Enumerable.Range(0, VInt.LaneCount).ToArray();
        keys[^1] = 1024;
        var lookup = new Memory.IntLookup(levels, new int[2048], 2048);
        var values = lookup.Gather(VInt.Load(keys));
        for (int i = 0; i < keys.Length; i++)
            Assert.Equal(levels[keys[i]], values.V[i]);

        var aliased = new Memory.IntLookup(levels, levels.AsSpan(1), 2048);
        levels[1] = -8;
        Assert.Equal(-8, aliased.Gather(VInt.Load(keys)).V[1]);
        levels[1] = 0;

        foreach (int bad in new[] { -1, levels.Length, int.MinValue, int.MaxValue })
        {
            keys[^1] = bad;
            VInt index = VInt.Load(keys);
            _ = Assert.Throws<IndexOutOfRangeException>(() => new Memory.IntLookup(levels, new int[2048], 2048).Gather(index));
            _ = Assert.Throws<IndexOutOfRangeException>(() => Memory.GatherExtremum(levels, VInt.Zero, index, true));
            _ = Assert.Throws<IndexOutOfRangeException>(() => Memory.GatherExtremum(levels, index, VInt.Zero, false));
        }
    }

    [Fact]
    public void PairedIterationsRetireLanesIndependentlyAndPreserveTails()
    {
        int w = VFloat.LaneCount;
        float[] values = [1f, 0f, -0f, 1e-8f, float.NaN, float.PositiveInfinity, 9f, 1024f];
        float[] input = Enumerable.Range(0, (9 * w) + 3)
            .Select(i => i < w ? 1f : i < 2 * w ? 4096f : values[i % values.Length]).ToArray();
        var expected = new float[input.Length];
        TestKernels.NewtonSqrt(input, expected, input.Length);
        TestKernels.NewtonSqrt_Simd(input, input, input.Length);
        Assert.Equal(expected.Select(BitConverter.SingleToInt32Bits), input.Select(BitConverter.SingleToInt32Bits));
    }

    [Fact]
    public void CountedAndUnrolledIntegerLoopsHandleUnevenLimitsAndOffsets()
    {
        int w = VInt.LaneCount;
        int[] input = Enumerable.Range(0, (15 * w) + 3).Select(i => i < w ? -1 : i < 3 * w ? 32 : (i % 81) - 2).ToArray();
        var actual = new int[input.Length];
        var expected = new int[input.Length];
        FastPathKernels.Counted(input, expected, input.Length);
        FastPathKernels.Counted_Simd(input, actual, input.Length);
        Assert.Equal(expected, actual);
        FastPathKernels.SignedMix(expected, expected, 1, expected.Length - 1);
        FastPathKernels.SignedMix_Simd(actual, actual, 1, actual.Length - 1);
        Assert.Equal(expected, actual);
    }
}
