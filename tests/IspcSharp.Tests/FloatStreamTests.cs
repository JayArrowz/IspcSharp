using System;
using System.Numerics;
using Xunit;

namespace IspcSharp.Tests;

internal static partial class StreamKernels
{
    [Spmd]
    public static void Mix(float[] x, float gain, float[] y, float[] result, int start, int end)
    {
        foreach (int i in Spmd.Range(start, end))
            result[i] = x[i] * gain + y[i];
    }

    [Spmd]
    public static void MixSpan(ReadOnlySpan<float> x, float gain, ReadOnlySpan<float> y, Span<float> result, int count)
    {
        foreach (int i in Spmd.Range(count))
            result[i] = (gain * x[i]) + y[i];
    }
}

public class FloatStreamTests
{
    [Fact]
    public void MulAddPreservesHardwareRoundingForBothPrecisions()
    {
        // A separately rounded product becomes exactly one.
        float ef = MathF.BitIncrement(1f) - 1f;
        double ed = Math.BitIncrement(1d) - 1d;
        bool fused = System.Runtime.Intrinsics.X86.Fma.IsSupported ||
            System.Runtime.Intrinsics.Arm.AdvSimd.Arm64.IsSupported;
        var floats = VFloat.MulAdd(1f + ef, 1f - ef, -1f);
        var doubles = VDouble.MulAdd(1d + ed, 1d - ed, -1d);
        Assert.Equal(new Vector<float>(fused ? -ef * ef : 0f), floats.V);
        Assert.Equal(new Vector<double>(fused ? -ed * ed : 0d), doubles.V);
    }

    [Theory]
    [InlineData(31)]
    [InlineData(32)]
    [InlineData(33)]
    [InlineData(1024)]
    [InlineData(1057)]
    [InlineData(2047)]
    [InlineData(2048)]
    [InlineData(2049)]
    public void CachedBlocksPreserveBothEdges(int length)
    {
        const int start = 3;
        int end = start + length;
        float[] a = new float[end + 3], b = new float[end + 3], result = new float[end + 3];
        for (int i = 0; i < a.Length; i++)
        {
            a[i] = i + 1;
            b[i] = 2 * i;
        }

        foreach (bool scale in new[] { false, true })
        {
            Array.Fill(result, -1f);
            int next = scale ? Memory.MultiplyAddBlocks(a, 2f, b, result, start, end)
                : Memory.AddBlocks(a, b, result, start, end);
            Assert.InRange(next, start, end);
            if (System.Runtime.Intrinsics.Arm.AdvSimd.Arm64.IsSupported && VFloat.LaneCount == 4)
                Assert.Equal(end - (length % 32), next);
            for (int i = 0; i < result.Length; i++)
            {
                float expected = i >= start && i < next ? (a[i] * (scale ? 2f : 1f)) + b[i] : -1f;
                Assert.Equal(expected, result[i]);
            }
        }
    }

    [Fact]
    public void StreamingStoresWriteExactlyOneVectorAtEveryAlignment()
    {
        var floats = new float[3 * VFloat.LaneCount];
        var doubles = new double[3 * VDouble.LaneCount];
        for (int offset = 1; offset <= VFloat.LaneCount; offset++)
        {
            Array.Fill(floats, -1f);
            Array.Fill(doubles, -1d);
            VInt.ProgramIndex.ToFloat().StoreNonTemporal(floats, offset);
            VDouble.One.StoreNonTemporal(doubles, offset);
            Memory.StoreFence();
            for (int i = 0; i < floats.Length; i++)
                Assert.Equal((uint)(i - offset) < VFloat.LaneCount ? i - offset : -1f, floats[i]);
            for (int i = 0; i < doubles.Length; i++)
                Assert.Equal((uint)(i - offset) < VDouble.LaneCount ? 1d : -1d, doubles[i]);
        }
    }

    [Theory]
    [InlineData(1024)]
    [InlineData(65536)]
    [InlineData(1 << 21)]
    public void PreserveFusedLanesAndScalarTailAtEveryCacheLineOffset(int size)
    {
        // The product rounds to 1 before subtraction unless it is fused.
        float gain = MathF.BitIncrement(1f);
        float value = 1f - (gain - 1f);
        float vectorResult = VFloat.MulAdd(new(value), new(gain), new(-1f)).V[0];
        int w = VFloat.LaneCount;
        float[] a = new float[size], b = new float[size], dst = new float[size];
        Array.Fill(a, value);
        Array.Fill(b, -1f);
        int length = size >= 1 << 21 ? 32768 : size;
        for (int start = 0; start < 16; start++)
        {
            int end = length - 1;
            int tail = end - (end - start) % w;
            Array.Fill(dst, 3f, 0, length);
            StreamKernels.Mix_Simd(a, gain, b, dst, start, end);
            Assert.False(dst.AsSpan(0, start).ContainsAnyExcept(3f));
            Assert.False(dst.AsSpan(start, tail - start).ContainsAnyExcept(vectorResult));
            Assert.False(dst.AsSpan(tail, end - tail).ContainsAnyExcept(0f));
            Assert.Equal(3f, dst[end]);
        }
    }

    [Fact]
    public void StreamingSumPreservesPeelPairsAndTail()
    {
        const int end = 32767;
        float[] a = new float[end], b = new float[end], expected = new float[end], dst = new float[1 << 21];
        for (int i = 0; i < end; i++)
        {
            a[i] = i;
            b[i] = i * 2;
            expected[i] = i * 3;
        }

        for (int start = 0; start < 16; start++)
        {
            Array.Fill(dst, -1f, 0, end + 1);
            int next = Memory.AddBlocks(a, b, dst, start, end);
            if (System.Runtime.Intrinsics.Arm.AdvSimd.Arm64.IsSupported)
                Assert.Equal(end - ((end - start) % VFloat.LaneCount), next);
            Assert.False(dst.AsSpan(0, start).ContainsAnyExcept(-1f));
            Assert.True(dst.AsSpan(start, next - start).SequenceEqual(expected.AsSpan(start, next - start)));
            Assert.False(dst.AsSpan(next, end + 1 - next).ContainsAnyExcept(-1f));
        }
    }

    [Fact]
    public void ShiftedOverlapRetainsOriginalVectorBoundaries()
    {
        const int N = 1027;
        float[] x = new float[N + 1], y = new float[N], expected = new float[N + 1];
        for (int i = 0; i < N; i++)
            x[i] = expected[i] = y[i] = i % 23;
        Assert.Equal(0, Memory.MultiplyAddBlocks(x, 1f, y, x.AsSpan(1), 0, N));
        Assert.Equal(0, Memory.AddBlocks(y, x.AsSpan(1), x, 0, N));
        Assert.Equal(0, Memory.MultiplyAddBlocks(x, 1f, y, x, 0, N + 1));

        int w = VFloat.LaneCount;
        int j = 0;
        for (; j <= N - w; j += w)
            (new Vector<float>(expected, j) + new Vector<float>(y, j)).CopyTo(expected, j + 1);
        for (; j < N; j++)
            expected[j + 1] = expected[j] + y[j];

        StreamKernels.MixSpan_Simd(x.AsSpan(0, N), 1f, y, x.AsSpan(1), N);
        Assert.Equal(expected, x);
    }

    [Fact]
    public void CachedAndParallelBlocksRespectRangeAndTail()
    {
        const int N = (1 << 21) + 97;
        float[] x = new float[N], y = new float[N], dst = new float[N], expected = new float[N];
        for (int i = 0; i < N; i++)
        {
            x[i] = i % 41;
            y[i] = i % 71;
        }

        int w = VFloat.LaneCount;
        foreach (int n in new[] { 0, 8 * w - 1, 8 * w, 8 * w + 1, 1027, 16383, 16384, 16385 })
        {
            for (int i = 0; i < n; i++)
                expected[i] = x[i] * 1.5f + y[i];
            StreamKernels.MixSpan_Simd(x, 1.5f, y, dst.AsSpan(0, n), n);
            Assert.True(dst.AsSpan(0, n).SequenceEqual(expected.AsSpan(0, n)));
            Assert.Equal(0f, dst[n]);
        }

        Array.Clear(dst);
        Array.Clear(expected);
        StreamKernels.Mix(x, 1.5f, y, expected, 3, N - 5);
        StreamKernels.Mix_ParallelSimd(x, 1.5f, y, dst, 3, N - 5);
        Assert.True(expected.AsSpan().SequenceEqual(dst));
    }
}
