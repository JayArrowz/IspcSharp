using System;
using System.Linq;
using System.Numerics;
using IspcSharp.Vulkan;
using Xunit;

namespace IspcSharp.Tests;

public static partial class ByteStreamKernels
{
    [Spmd(GenerateGpu = true)]
    public static int Quoted(ReadOnlySpan<byte> input, Span<byte> output)
        => ByteStreams.FilterQuoted(input, output, 39, 92, 32, 9, 10, 13);

    [Spmd(GenerateGpu = true)]
    public static int Ascii(short[] input, byte[] output)
        => ByteStreams.CopyAscii(input, output, 32, 34, 92);

    [Spmd(GenerateGpu = true)]
    public static int Above(byte[] x, byte[] dst, int n, byte threshold)
    {
        int at = 0;
        foreach (int i in Spmd.Range(n))
        {
            if (x[i] > threshold)
                dst[at++] = x[i];
        }

        return at;
    }

    [Spmd(GenerateGpu = true)]
    public static void Parity(ulong[] x, ulong[] dst, int n)
    {
        foreach (int i in Spmd.Range(n))
            dst[i] = LaneBits.PrefixXor(x[i]);
    }

    [Spmd(GenerateGpu = true)]
    public static void VectorParity(long[] input, long[] output, int n) => Spmd.Foreach(n, (in ctx) =>
    {
        var values = VLong.Load(input, ctx.Base / 2);
        var bits = LaneBits.PrefixXor(Vector.AsVectorUInt64(values.V));
        new VLong(Vector.AsVectorInt64(bits)).Store(output, ctx.Base / 2);
    });

    [Spmd(GenerateGpu = true, Unroll = 3)]
    public static int Ordered(byte[] x, byte[] dst, int n)
    {
        int written = 0;
        ulong inside = 0;
        Spmd.Foreach(n, (in c) =>
        {
            var data = VByte.Load(x, c.Base * 4);
            inside ^= LaneBits.PrefixXor(VByte.Eq(data, 34).ToBitmask());
            written += Memory.PackedStoreBits(dst, written, data, inside, true);
            inside = 0UL - ((inside >> (VByte.LaneCount - 1)) & 1UL);
        });
        return written;
    }
}

public partial class VulkanTests
{
    [Fact]
    public void StreamCpu()
    {
        foreach (int n in new[] { 0, 1, 31, 32, 33, 100003 })
        {
            var x = new byte[n];
            new Random(n).NextBytes(x);
            var expected = new byte[n];
            int count = ByteStreamKernels.Above(x, expected, n, 32);
            var actual = new byte[n];
            Assert.Equal(count, ByteStreamKernels.Above_Simd(x, actual, n, 32));
            Assert.Equal(expected, actual);
            Array.Clear(actual);
            Assert.Equal(count, ByteStreamKernels.Above_ParallelSimd(x, actual, n, 32, 128));
            Assert.Equal(expected, actual);
            Assert.Equal(count, ByteStreamKernels.Above_ParallelSimd(x, x, n, 32, 128));
            Assert.Equal(expected[..count], x[..count]);
        }

        var bits = Enumerable.Range(0, 319).Select(i => unchecked((ulong)i * 0x8932217bea0e93UL)).ToArray();
        var parity = new ulong[bits.Length];
        ByteStreamKernels.Parity_Simd(bits, parity, bits.Length);
        Assert.Equal(bits.Select(LaneBits.PrefixXor), parity);
        var bytes = StreamInput();
        var a = new byte[bytes.Length];
        var b = new byte[bytes.Length];
        int size = ByteStreamKernels.Ordered(bytes, a, bytes.Length / 4);
        Assert.Equal(size, ByteStreamKernels.Ordered_Simd(bytes, b, bytes.Length / 4));
        Assert.Equal(a[..size], b[..size]);
        bool inside = false;
        Assert.Equal(bytes.Where(value => inside ^= value == 34), b[..size]);
    }

    private static byte[] StreamInput()
        => Enumerable.Range(0, 19 * VByte.LaneCount).Select(i => i % 13 == 0 ? (byte)34 : (byte)i).ToArray();

    [Requires("ISPCSHARP_VULKAN")]
    public void StreamGpu()
    {
        using var gpu = GpuDevice.Create();
        var bytes = StreamInput();
        using var input = gpu.Upload(bytes);
        using var result = gpu.Allocate<byte>(bytes.Length);
        var expected = new byte[bytes.Length];
        int n = ByteStreamKernels.Ordered(bytes, expected, bytes.Length / 4);
        Assert.Equal(n, ByteStreamKernels.Ordered_Gpu(gpu, input, result, bytes.Length / 4));
        Assert.Equal(expected[..n], result.Download()[..n]);
        using var empty = gpu.Allocate<byte>(0);
        using var emptyResult = gpu.Allocate<byte>(0);
        Assert.Equal(0, ByteStreamKernels.Ordered_Gpu(gpu, empty, emptyResult, 0));
        n = ByteStreamKernels.Above(bytes, expected, bytes.Length - 1, 32);
        Assert.Equal(n, ByteStreamKernels.Above_Gpu(gpu, input, result, bytes.Length - 1, 32));
        Assert.Equal(expected[..n], result.Download()[..n]);
        var bits = Enumerable.Range(0, 319).Select(i => unchecked((ulong)i * 0x8932217bea0e93UL)).ToArray();
        using var masks = gpu.Upload(bits);
        using var parity = gpu.Allocate<ulong>(bits.Length);
        ByteStreamKernels.Parity_Gpu(gpu, masks, parity, bits.Length);
        Assert.Equal(bits.Select(LaneBits.PrefixXor), parity.Download());
        long[] signed = bits.Take(Vector<long>.Count * 5).Select(v => (long)v).ToArray();
        using var raw = gpu.Upload(signed);
        using var vectorResult = gpu.Allocate<long>(signed.Length);
        ByteStreamKernels.VectorParity_Gpu(gpu, raw, vectorResult, signed.Length * 2);
        Assert.Equal(signed.Select(v => (long)LaneBits.PrefixXor((ulong)v)), vectorResult.Download());
    }
}

public partial class VulkanTests
{
    private static byte[] QuotedInput(int length)
    {
        var random = new Random(length);
        var data = new byte[length];
        ReadOnlySpan<byte> alphabet = "abc  '\t\r\n\\\\\\\0"u8;
        for (int i = 0; i < length; i++)
            data[i] = alphabet[random.Next(alphabet.Length)];
        if (length > 131075)
        {
            data[65534] = (byte)'a';
            data.AsSpan(65535, 65537).Fill(92);
            data[131072] = 39;
            data[131073] = 32;
        }

        return data;
    }

    [Fact]
    public void StreamCpuChunks()
    {
        foreach (int n in new[] { 0, 1, 15, 31, 32, 63, 64, 65, 1025, 65536, 65537, 131072, 262159 })
        {
            var input = QuotedInput(n);
            var expected = Enumerable.Repeat((byte)0xcb, n + 1).ToArray();
            var actual = expected.ToArray();
            int count = ByteStreamKernels.Quoted(input, expected);
            Assert.Equal(count, ByteStreamKernels.Quoted_ParallelSimd(input, actual));
            Assert.Equal(expected, actual);
            Assert.Equal(count, ByteStreamKernels.Quoted_Simd(input, input));
            Assert.Equal(expected[..count], input[..count]);
        }

        _ = Assert.Throws<ArgumentException>(() => ByteStreamKernels.Quoted_Simd(new byte[5], new byte[4]));
        _ = Assert.Throws<ArgumentException>(() => ByteStreams.FilterQuoted([], [], 1, 1, 2, 3, 4, 5));
    }

    [Requires("ISPCSHARP_VULKAN")]
    public void StreamGpuChunks()
    {
        using var gpu = GpuDevice.Create();
        foreach (int n in new[] { 0, 1, 127, 128, 129, 262159 })
        {
            var x = QuotedInput(n);
            var expected = x.ToArray();
            int count = ByteStreamKernels.Quoted(x, expected);
            using var data = gpu.Upload(x);
            using var result = gpu.Allocate<int>(1);
            using var commands = gpu.CreateCommandList();
            ByteStreamKernels.Quoted_Gpu(commands, data, data, result);
            _ = commands.SubmitAndWait();
            Assert.Equal(count, result.Download()[0]);
            Assert.Equal(expected, data.Download());

            short[] words = Enumerable.Repeat((short)65, n).ToArray();
            if (n > 128)
                words[128] = -1;
            using var text = gpu.Upload(words);
            count = ByteStreamKernels.Ascii(words, expected);
            Assert.Equal(count, ByteStreamKernels.Ascii_Gpu(gpu, text, data));
            Assert.Equal(expected, data.Download());
        }
    }
}
