using System;
using System.Linq;
using IspcSharp.Vulkan;
using Xunit;

namespace IspcSharp.Tests;

internal static partial class OrderedKernels
{
    [Spmd(GenerateGpu = true)]
    public static int Transitions(byte[] data, byte[] dest, int n)
    {
        int size = 0;
        bool odd = false, enabled = false;
        foreach (int t in Spmd.Range(n))
        {
            var x = data[t];
            bool before = enabled;
            odd = (x < 4 || x == 7) && !odd;
            enabled ^= odd && x != 1;
            if (before ^ (enabled && x <= 8))
                dest[size++] = x;
        }

        return size;
    }

    [Spmd(GenerateGpu = true)]
    public static int Alternate(ReadOnlySpan<byte> input, Span<byte> destination)
    {
        bool selected = false;
        int count = 0;
        foreach (int i in Spmd.Range(input.Length))
        {
            selected = input[i] >= 7 && !selected;
            if (selected)
                destination[count++] = input[i];
        }

        return count;
    }

    [Spmd(GenerateGpu = true)]
    public static int BeforeSentinel(ReadOnlySpan<short> data, Span<byte> output)
    {
        int end = 0;
        foreach (int j in Spmd.Range(data.Length))
        {
            bool below = data[j] < -300;
            if (below || data[j] == 17)
                break;
            output[end++] = (byte)data[j];
        }

        return end;
    }

    [Spmd(GenerateGpu = true)]
    public static int Octal(ReadOnlySpan<ulong> input, Span<byte> output, Span<int> positions)
    {
        int count = 0;
        foreach (int j in Spmd.Range(input.Length))
        {
            ulong x = input[j];
            int from = count;
            do
            {
                output[count++] = (byte)(65 + (x % 8));
                x /= 8;
            } while (x != 0);
            output.Slice(from, count - from).Reverse();
            positions[j] = count;
        }

        return count;
    }

    [Spmd(GenerateGpu = true)]
    public static int LowFirst(ReadOnlySpan<uint> input, Span<byte> output, Span<int> positions)
    {
        int n = 0;
        foreach (int j in Spmd.Range(input.Length))
        {
            ulong x = input[j];
            do
            {
                output[n++] = (byte)(x % 23);
                x /= 23;
            } while (x != 0);
            positions[j] = n;
        }

        return n;
    }
}

public partial class VulkanTests
{
    private static byte[] TransitionsData()
    {
        var data = new byte[262175];
        new Random(121).NextBytes(data);
        for (int i = 0; i < data.Length; i++)
            data[i] %= 11;
        data.AsSpan(65529, 65547).Fill(7);
        return data;
    }

    [Fact]
    public void OrderedRangeCpu()
    {
        var input = TransitionsData();
        foreach (int n in new[] { 0, 1, 15, 16, 31, 32, 63, 64, 65, 4097, 65537, input.Length - 1 })
        {
            var expected = Enumerable.Repeat((byte)215, n + 3).ToArray();
            var actual = expected.ToArray();
            int size = OrderedKernels.Transitions(input, expected, n);
            Assert.Equal(size, OrderedKernels.Transitions_Simd(input, actual, n));
            Assert.Equal(expected, actual);
            Array.Fill(actual, (byte)215);
            Assert.Equal(size, OrderedKernels.Transitions_ParallelSimd(input, actual, n));
            Assert.Equal(expected, actual);
            var copy = input.ToArray();
            Assert.Equal(size, OrderedKernels.Transitions_ScratchSimd(copy, copy, n));
            Assert.Equal(expected[..size], copy[..size]);
            int count = OrderedKernels.Alternate(input.AsSpan(0, n), expected);
            Assert.Equal(count, OrderedKernels.Alternate_ParallelSimd(input.AsMemory(0, n), actual));
            Assert.Equal(expected[..count], actual[..count]);
        }

        for (int stop = 0; stop <= 75; stop++)
        {
            short[] words = Enumerable.Repeat((short)-255, 75).ToArray();
            if (stop < words.Length)
                words[stop] = 17;
            var dst = new byte[words.Length];
            Assert.Equal(stop, OrderedKernels.BeforeSentinel_Simd(words, dst));
            Assert.All(dst[..stop], x => Assert.Equal(1, x));
            Assert.All(dst[stop..], x => Assert.Equal(0, x));
        }
    }

    [Fact]
    public void OrderedRangeExpansion()
    {
        ulong[] data = [0, 1, 7, 8, 4096, 1UL << 63, ulong.MaxValue];
        byte[] expected = new byte[200], actual = new byte[200];
        int[] ends = new int[data.Length], result = new int[data.Length];
        int n = OrderedKernels.Octal(data, expected, ends);
        Assert.Equal(n, OrderedKernels.Octal_Simd(data, actual.AsSpan(0, n), result));
        Assert.Equal(expected, actual);
        Assert.Equal(ends, result);
        _ = Assert.Throws<ArgumentException>(() => OrderedKernels.Octal_Simd(data, actual.AsSpan(0, n - 1), result));
        uint[] small = [0, 22, 23, 1000, uint.MaxValue];
        Assert.Equal(OrderedKernels.LowFirst(small, expected, ends), OrderedKernels.LowFirst_Simd(small, actual, result));
        Assert.Equal(expected, actual);
        Assert.Equal(ends, result);
    }

    [Requires("ISPCSHARP_VULKAN")]
    public void OrderedRangeGpu()
    {
        using var gpu = GpuDevice.Create();
        var data = TransitionsData();
        using var x = gpu.Upload(data);
        using var dst = gpu.Upload(data);
        var expected = data.ToArray();
        int n = OrderedKernels.Transitions(data, expected, data.Length - 1);
        Assert.Equal(n, OrderedKernels.Transitions_Gpu(gpu, x, dst, data.Length - 1));
        Assert.Equal(expected, dst.Download());
        n = OrderedKernels.Alternate(data, expected);
        Assert.Equal(n, OrderedKernels.Alternate_Gpu(gpu, x, x));
        Assert.Equal(expected[..n], x.Download()[..n]);
        short[] w = [-255, 256, 511, -301, 1];
        using var words = gpu.Upload(w);
        Assert.Equal(3, OrderedKernels.BeforeSentinel_Gpu(gpu, words, dst));
        Assert.Equal(new byte[] { 1, 0, 255 }, dst.Download()[..3]);
        ulong[] values = [0, 4, 77, 10000, ulong.MaxValue];
        using var wide = gpu.Upload(values);
        using var pos = gpu.Allocate<int>(values.Length);
        var ends = new int[values.Length];
        n = OrderedKernels.Octal(values, expected, ends);
        Assert.Equal(n, OrderedKernels.Octal_Gpu(gpu, wide, dst, pos));
        Assert.Equal(expected[..n], dst.Download()[..n]);
        Assert.Equal(ends, pos.Download());
        using var tiny = gpu.Upload(new byte[] { 127 });
        _ = Assert.Throws<ArgumentException>(() => OrderedKernels.Octal_Gpu(gpu, wide, tiny, pos));
        Assert.Equal(127, tiny.Download()[0]);
        uint[] small = [0, 22, 23, 1000, uint.MaxValue];
        using var raw = gpu.Upload(small);
        n = OrderedKernels.LowFirst(small, expected, ends);
        Assert.Equal(n, OrderedKernels.LowFirst_Gpu(gpu, raw, dst, pos));
        Assert.Equal(expected[..n], dst.Download()[..n]);
        Assert.Equal(ends, pos.Download());
    }
}
