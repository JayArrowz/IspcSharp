using System;
using System.Globalization;
using System.Linq;
using System.Text;
using IspcSharp.Vulkan;
using Xunit;

namespace IspcSharp.Tests;

internal static partial class DecimalKernels
{
    [Spmd(GenerateGpu = true)]
    internal static int Ints(int[] x, byte[] output, int[] ends) => DecimalUtf8.Format(x, output, ends);

    [Spmd(GenerateGpu = true)]
    internal static int UInts(uint[] x, byte[] output, int[] ends) => DecimalUtf8.Format(x, output, ends);

    [Spmd(GenerateGpu = true)]
    internal static int Longs(long[] x, byte[] output, int[] ends) => DecimalUtf8.Format(x, output, ends);

    [Spmd(GenerateGpu = true)]
    internal static int ULongs(ulong[] x, byte[] output, int[] ends) => DecimalUtf8.Format(x, output, ends);

    [Spmd(GenerateGpu = true, GpuLaneCount = 32)]
    internal static void Pack(byte[] input, byte[] output, int[] counts, int n) => Spmd.Foreach(n, (in c) =>
    {
        var data = VByte.Load(input, c.Base * 4);
        counts[c.Base / Spmd.LaneCount] = Memory.PackedStoreActive(output, c.Base * 4, data, data < 128);
    });

    [Spmd(GenerateGpu = true)]
    internal static void Parts(long[] acc, long[] x, long[] y, long[] low, long[] high, int n) => Spmd.Foreach(n, (in c) =>
    {
        var a = VLong.Load(acc, c.Base / 2);
        var b = VLong.Load(x, c.Base / 2);
        var d = VLong.Load(y, c.Base / 2);
        VLong.MultiplyAdd52Low(a, b, d).Store(low, c.Base / 2);
        VLong.MultiplyAdd52High(a, b, d).Store(high, c.Base / 2);
    });
}

public partial class VulkanTests
{
    private static ulong[] DecimalValues()
    {
        var random = new Random(932);
        ulong[] powers = [.. Enumerable.Range(0, 20).Select(i => ulong.Parse("1" + new string('0', i), CultureInfo.InvariantCulture))];
        return [0, 1, int.MaxValue, uint.MaxValue, long.MaxValue, 1UL << 63, ulong.MaxValue,
            .. powers.SelectMany(p => new[] { p - 1, p, p + 1, unchecked(0UL - p) }),
            .. Enumerable.Range(0, 20003).Select(_ => ((ulong)random.NextInt64() << 1) | (uint)random.Next(2))];
    }

    [Fact]
    public void ExactCapacityAndAllWidths()
    {
        ulong[] data = DecimalValues();
        Check(data, DecimalKernels.ULongs_Simd);
        Check(data.Select(x => (long)x).ToArray(), DecimalKernels.Longs_Simd);
        Check(data.Select(x => (uint)x).ToArray(), DecimalKernels.UInts_Simd);
        Check(data.Select(x => (int)x).ToArray(), DecimalKernels.Ints_Simd);
        Check(Array.Empty<long>(), DecimalKernels.Longs_Simd);
        long[] blocks = [.. Enumerable.Range(0, 10000).Select(i => 100000000L + (i * 10001))];
        Check(blocks, DecimalKernels.Longs_Simd);

        static void Check<T>(T[] values, Func<T[], byte[], int[], int> format) where T : IFormattable
        {
            string[] expected = [.. values.Select(x => x.ToString(null, CultureInfo.InvariantCulture))];
            byte[] bytes = Encoding.UTF8.GetBytes(string.Concat(expected));
            byte[] actual = new byte[bytes.Length];
            int[] ends = new int[values.Length];
            Assert.Equal(bytes.Length, format(values, actual, ends));
            Assert.True(actual.AsSpan().SequenceEqual(bytes));
            int pos = 0;
            for (int i = 0; i < ends.Length; i++)
                Assert.Equal(pos += expected[i].Length, ends[i]);
        }
    }

    [Fact]
    public void InvalidBuffersDoNotPartiallyWrite()
    {
        long[] input = [12, long.MinValue];
        byte[] bytes = [3, 4];
        int[] ends = [5, 6];
        _ = Assert.Throws<ArgumentException>(() => DecimalUtf8.Format(input, bytes, ends));
        Assert.Equal(new byte[] { 3, 4 }, bytes);
        Assert.Equal(new[] { 5, 6 }, ends);
        _ = Assert.Throws<ArgumentException>(() => DecimalUtf8.Format(input, new byte[40], new int[1]));
        _ = Assert.Throws<ArgumentException>(() => DecimalUtf8.Format(ends, new byte[40], ends));
    }

    [Fact]
    public void ByteCompressionIsStableAndExact()
    {
        int width = VByte.LaneCount;
        var random = new Random(13);
        var data = new byte[width];
        var output = new byte[width + 2];
        var flags = new byte[width];
        random.NextBytes(data);
        for (int trial = 0; trial < 1024; trial++)
        {
            random.NextBytes(flags);
            var mask = trial <= width ? VMaskB.FirstN(trial) : VByte.Load(flags) < 128;
            byte[] expected = [.. data.Where((_, i) => mask.IsLaneActive(i))];
            Array.Fill(output, (byte)91);
            int n = Memory.PackedStoreActive(output.AsSpan(0, expected.Length + 1), 1, VByte.Load(data), mask);
            Assert.Equal(expected.Length, n);
            Assert.True(expected.AsSpan().SequenceEqual(output.AsSpan(1, n)));
            Assert.Equal(91, output[0]);
            Assert.True(output.AsSpan(n + 1).IndexOfAnyExcept((byte)91) < 0);
        }

        _ = Assert.Throws<ArgumentOutOfRangeException>(() => Memory.PackedStoreActive(output, 3, VByte.One, VMaskB.All));
    }

    [Fact]
    public void MultiplyAddIgnoresUpperBitsAndPropagatesCarries()
    {
        const ulong Mask = (1UL << 52) - 1;
        ulong[] v = DecimalValues();
        for (int i = 0; i < v.Length - 2; i++)
        {
            ulong a = v[i], x = v[i + 1], y = v[i + 2];
            UInt128 product = (UInt128)(x & Mask) * (y & Mask);
            var acc = new VLong((long)a);
            var left = new VLong((long)x);
            var right = new VLong((long)y);
            Assert.Equal(unchecked((long)(a + ((ulong)product & Mask))), VLong.MultiplyAdd52Low(acc, left, right).GetLane(0));
            Assert.Equal(unchecked((long)(a + (ulong)(product >> 52))), VLong.MultiplyAdd52High(acc, left, right).GetLane(0));
        }
    }

    [Requires("ISPCSHARP_VULKAN")]
    public void ResidentDecimalOutputAndShortBuffer()
    {
        using var gpu = GpuDevice.Create();
        long[] values = [.. DecimalValues().Select(x => (long)x)];
        byte[] expected = new byte[values.Length * 20];
        int[] ends = new int[values.Length];
        int length = DecimalKernels.Longs_Simd(values, expected, ends);
        using var input = gpu.Upload(values);
        using var result = gpu.Allocate<byte>(length);
        using var offsets = gpu.Allocate<int>(values.Length);
        using var written = gpu.Allocate<int>(1);
        using var commands = gpu.CreateCommandList();
        DecimalKernels.Longs_Gpu(commands, input, result, offsets, written);
        _ = commands.SubmitAndWait();
        Assert.Equal(length, written.Download()[0]);
        Assert.True(result.Download().AsSpan().SequenceEqual(expected.AsSpan(0, length)));
        Assert.True(offsets.Download().AsSpan().SequenceEqual(ends));
        using var small = gpu.Upload(new byte[] { 42 });
        offsets.Upload(new int[values.Length]);
        DecimalKernels.Longs_Gpu(gpu, input, small, offsets, written);
        Assert.Equal(-1, written.Download()[0]);
        _ = Assert.Throws<ArgumentException>(() => DecimalKernels.Longs_Gpu(gpu, input, small, offsets));
        _ = Assert.Throws<ArgumentException>(() => gpu.FormatDecimal(input, result, offsets, offsets));
        Assert.Equal(42, small.Download()[0]);
        Assert.True(offsets.Download().AsSpan().IndexOfAnyExcept(0) < 0);
        using var empty = gpu.Allocate<long>(0);
        Assert.Equal(0, DecimalKernels.Longs_Gpu(gpu, empty, small, offsets));
    }

    [Requires("ISPCSHARP_VULKAN")]
    public void FullByteGangAndMultiplyAdd()
    {
        using var gpu = GpuDevice.Create();
        byte[] data = new byte[128 * 5];
        new Random(5).NextBytes(data);
        Array.Fill(data, (byte)0, 0, 128);
        Array.Fill(data, (byte)255, 128, 128);
        using var input = gpu.Upload(data);
        using var result = gpu.Upload(Enumerable.Repeat((byte)91, data.Length).ToArray());
        using var counts = gpu.Allocate<int>(5);
        DecimalKernels.Pack_Gpu(gpu, input, result, counts, data.Length / 4);
        byte[] packed = result.Download();
        int[] lengths = counts.Download();
        for (int i = 0; i < 5; i++)
        {
            byte[] expected = [.. data.Skip(i * 128).Take(128).Where(b => b < 128)];
            Assert.Equal(expected.Length, lengths[i]);
            Assert.True(packed.AsSpan(i * 128, expected.Length).SequenceEqual(expected));
            Assert.True(packed.AsSpan((i * 128) + expected.Length, 128 - expected.Length).IndexOfAnyExcept((byte)91) < 0);
        }

        const int N = 4096;
        long[] a = [.. DecimalValues().Take(N).Select(x => (long)x)];
        long[] b = [.. a.Reverse()], c = [.. a.Skip(1), a[0]];
        long[] low = new long[N], high = new long[N];
        DecimalKernels.Parts_Simd(a, b, c, low, high, N * 2);
        using var acc = gpu.Upload(a);
        using var x = gpu.Upload(b);
        using var y = gpu.Upload(c);
        using var lo = gpu.Upload(new long[N]);
        using var hi = gpu.Upload(new long[N]);
        DecimalKernels.Parts_Gpu(gpu, acc, x, y, lo, hi, N * 2);
        Assert.True(lo.Download().AsSpan().SequenceEqual(low));
        Assert.True(hi.Download().AsSpan().SequenceEqual(high));
    }
}
