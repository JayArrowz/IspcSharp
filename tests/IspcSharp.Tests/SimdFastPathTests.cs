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

    [Spmd]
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
        foreach (int end in new[] { 3, 130, 131, 132, 2056, 2057 })
            Check(end);
        foreach (int index in new[] { 3, 11, 25, 30, 1025, 2054 })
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
}
