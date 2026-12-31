using System;
using System.Linq;
using Xunit;

namespace IspcSharp.Tests;

internal static partial class OptimizedKernels
{
    [Spmd(AggressiveOptimization = true)]
    public static void SkipZero(int[] input, int[] output, int n)
    {
        foreach (int i in Spmd.Range(n))
        {
            if (input[i] == 0)
                continue;
            int q = 100 / input[i];
            output[i] = q;
        }
    }

    [Spmd]
    public static void SkipInvalid(int[] indices, int[] table, int[] output, int n)
    {
        foreach (int i in Spmd.Range(n))
        {
            if (indices[i] < 0)
                continue;
            int value = table[indices[i]];
            output[i] = value;
        }
    }

    [Spmd]
    public static void LoopExits(int[] input, int[] output, int n)
    {
        foreach (int i in Spmd.Range(n))
        {
            int divisor = input[i];
            int total = 0;
            while (100 / divisor > 0)
            {
                divisor--;
                if (divisor == 0)
                    break;
                if (divisor == 1)
                    continue;
                int q = 100 / (divisor - 1);
                total += q;
            }

            output[i] = total;
        }
    }

    [Spmd]
    public static void Evolve(int[] input, int[] output, int n)
    {
        foreach (int i in Spmd.Range(n))
        {
            int left = input[i];
            int state = 2;
            int result = 0;
            while (left > 0)
            {
                int next = state + 3;
                state = next;
                result += state;
                left--;
            }

            output[i] = result;
        }
    }

    [Spmd]
    public static void Mix(short[] a, short[] b, short[] output, int start, int end)
    {
        foreach (int i in Spmd.Range(start, end))
            output[i] = (short)Math.Clamp(a[i] + b[i], short.MinValue, short.MaxValue);
    }

    [Spmd(GenerateParallel = false)]
    public static void Q16(ReadOnlySpan<short> a, ReadOnlySpan<short> b, Span<short> output, int n)
    {
        foreach (int i in Spmd.Range(n))
            output[i] = (short)((a[i] * b[i]) >> 16);
    }

    [Spmd]
    public static void Choose(byte[] a, byte[] b, byte[] output, int n)
    {
        foreach (int i in Spmd.Range(n))
            output[i] = a[i] > b[i] ? a[i] : b[i];
    }

    [Spmd(GenerateGpu = true)]
    public static long Sum(byte[] a, int start, int end)
    {
        long sum = 17;
        foreach (int i in Spmd.Range(start, end))
            sum += a[i];

        return sum;
    }

    [Spmd(GenerateParallel = false)]
    public static void AddSpan(ReadOnlySpan<float> a, Span<float> b, int start, int end)
    {
        foreach (int i in Spmd.Range(start, end))
            b[i] += a[i];
    }

    [Spmd]
    public static void Copy(int[] a, int[] b, int start, int end)
    {
        foreach (int i in Spmd.Range(start, end))
            b[i] = a[i];
    }
}

public class KernelOptimizationTests
{
    [Theory]
    [InlineData(15)]
    [InlineData(63)]
    [InlineData(64)]
    [InlineData(95)]
    [InlineData(96)]
    [InlineData(127)]
    [InlineData(128)]
    [InlineData(129)]
    [InlineData(8191)]
    [InlineData(8192)]
    [InlineData(8193)]
    [InlineData(16447)]
    public void ByteSumsWidenBeforeOverflow(int length)
    {
        byte[] bytes = new byte[length + 2];
        Array.Fill(bytes, byte.MaxValue, 1, length);
        Assert.Equal(255L * length, Reduce.SumBytes(bytes.AsSpan(1, length)));
        for (int i = 1; i <= length; i++)
            bytes[i] = (byte)(i * 31);
        Assert.Equal(bytes.Sum(b => (long)b), Reduce.SumBytes(bytes.AsSpan(1, length)));
    }

    [Fact]
    public void SkippedLanes_DoNotDivideOrGather()
    {
        int n = (VInt.LaneCount * 13) + 3;
        int[] input = Enumerable.Range(0, n).Select(i => i % 4).ToArray();
        int[] expected = Enumerable.Repeat(-1, n).ToArray();
        int[] actual = (int[])expected.Clone();
        OptimizedKernels.SkipZero(input, expected, n);
        OptimizedKernels.SkipZero_Simd(input, actual, n);
        Assert.Equal(expected, actual);
        Array.Fill(actual, -1);
        OptimizedKernels.SkipZero_ParallelSimd(input, actual, n, VInt.LaneCount);
        Assert.Equal(expected, actual);

        int[] indices = input.Select(v => v - 1).ToArray();
        int[] table = [9, 11, 12];
        OptimizedKernels.SkipInvalid(indices, table, expected, n);
        OptimizedKernels.SkipInvalid_Simd(indices, table, actual, n);
        Assert.Equal(expected, actual);
        indices[1] = table.Length;
        _ = Assert.Throws<IndexOutOfRangeException>(() => OptimizedKernels.SkipInvalid_Simd(indices, table, actual, n));
    }

    [Fact]
    public void DivergentLoops_PreserveLiveValuesAndMaskExits()
    {
        int n = (VInt.LaneCount * 3) + 1;
        int[] input = Enumerable.Range(0, n).Select(i => (i % 7) + 1).ToArray();
        int[] expected = new int[n], actual = new int[n];
        OptimizedKernels.LoopExits(input, expected, n);
        OptimizedKernels.LoopExits_Simd(input, actual, n);
        Assert.Equal(expected, actual);
        input[0] = 0;
        OptimizedKernels.Evolve(input, expected, n);
        OptimizedKernels.Evolve_Simd(input, actual, n);
        Assert.Equal(expected, actual);
    }

    [Fact]
    public void NativeShortArithmetic_HandlesSignsSaturationAndTails()
    {
        int n = (VShort.LaneCount * 9) + 3;
        short[] values = [short.MinValue, short.MaxValue, -1, 0, 1, -12345, 20333];
        short[] a = Enumerable.Range(0, n).Select(i => values[i % values.Length]).ToArray();
        short[] b = Enumerable.Range(0, n).Select(i => values[(i / values.Length) % values.Length]).ToArray();
        short[] expected = new short[n], actual = new short[n];
        OptimizedKernels.Mix(a, b, expected, 1, n - 1);
        OptimizedKernels.Mix_ParallelSimd(a, b, actual, 1, n - 1, VShort.LaneCount);
        Assert.Equal(expected, actual);
        OptimizedKernels.Q16(a, b, expected, n);
        OptimizedKernels.Q16_Simd(a, b, actual, n);
        Assert.Equal(expected, actual);
    }

    [Fact]
    public void NativeByteComparison_IsUnsignedAndSupportsInPlace()
    {
        int n = (VByte.LaneCount * 2) + 1;
        byte[] a = new byte[n], b = new byte[n], expected = new byte[n];
        var rng = new Random(42);
        rng.NextBytes(a);
        rng.NextBytes(b);
        OptimizedKernels.Choose(a, b, expected, n);
        OptimizedKernels.Choose_Simd(a, b, a, n);
        Assert.Equal(expected, a);
    }

    [Fact]
    public void ByteReduction_HandlesSlicesSeedsEmptyRangesAndOverflow()
    {
        int n = (VByte.LaneCount * 11) + 3;
        byte[] a = new byte[n];
        new Random(7).NextBytes(a);
        foreach (int end in new[] { 0, 1, 2, VByte.LaneCount, VByte.LaneCount + 1, n })
        {
            long expected = OptimizedKernels.Sum(a, 1, end);
            Assert.Equal(expected, OptimizedKernels.Sum_Simd(a, 1, end));
            Assert.Equal(expected, OptimizedKernels.Sum_ParallelSimd(a, 1, end, VByte.LaneCount));
            Assert.Equal(expected - 17, Reduce.SumBytes(a.AsSpan(1, Math.Max(0, end - 1))));
        }

        a = new byte[(int.MaxValue / 255) + 10];
        Array.Fill(a, (byte)255);
        Assert.Equal(255L * a.Length, Reduce.SumBytes(a));
        int[] result = [0];
        ByteShortKernels.SumBytes_Simd(a, result, a.Length);
        Assert.Equal(unchecked(255 * a.Length), result[0]);
    }

    [Fact]
    public void ContiguousRanges_RespectOffsetsTailsAndInvalidBuffers()
    {
        int w = VInt.LaneCount;
        int n = (w * 8) + 3;
        int[] input = Enumerable.Range(1, n).ToArray();
        int[] actual = new int[n], expected = new int[n];
        OptimizedKernels.Copy(input, expected, 1, n - 1);
        OptimizedKernels.Copy_ParallelSimd(input, actual, 1, n - 1, w);
        Assert.Equal(expected, actual);
        OptimizedKernels.Copy_Simd(null!, null!, 1, 1);
        _ = Assert.Throws<ArgumentOutOfRangeException>(() => OptimizedKernels.Copy_Simd(input, actual, -1, n));
        _ = Assert.Throws<ArgumentOutOfRangeException>(() => OptimizedKernels.Copy_Simd(input, new int[w - 1], 0, w));
        _ = Assert.Throws<IndexOutOfRangeException>(() => OptimizedKernels.Copy_Simd(new int[w], actual, 0, w + 1));

        float[] data = input.Select(x => (float)x).ToArray();
        float[] reference = (float[])data.Clone();
        OptimizedKernels.AddSpan(reference.AsSpan(1), reference.AsSpan(1), 2, n - 2);
        OptimizedKernels.AddSpan_Simd(data.AsSpan(1), data.AsSpan(1), 2, n - 2);
        Assert.Equal(reference, data);
    }

    [Fact]
    public void AggressiveOptimization_IsOptIn()
    {
        var flags = typeof(OptimizedKernels).GetMethod(nameof(OptimizedKernels.SkipZero_Simd))!.GetMethodImplementationFlags();
        Assert.True(flags.HasFlag(System.Reflection.MethodImplAttributes.AggressiveOptimization));
        Assert.True(flags.HasFlag(System.Reflection.MethodImplAttributes.NoInlining));
        var normal = typeof(OptimizedKernels).GetMethod(nameof(OptimizedKernels.Copy_Simd))!.GetMethodImplementationFlags();
        Assert.False(normal.HasFlag(System.Reflection.MethodImplAttributes.AggressiveOptimization));
    }
}
