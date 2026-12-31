using System;
using System.Linq;
using System.Numerics;
using System.Runtime.InteropServices;
using Xunit;

namespace IspcSharp.Tests;

internal static partial class PackingKernels
{
    [Spmd]
    public static void SignedShifts(long[] values, long[] counts, long[] result, int n)
    {
        foreach (int i in Spmd.Range(n))
            result[i] = (values[i] << (int)counts[i]) ^ (values[i] >> (int)counts[i]);
    }

    [Spmd]
    public static void LongShift(long[] a, long[] counts, long[] result, int n)
    {
        foreach (int i in Spmd.Range(n))
            result[i] = (a[i] << (int)counts[i]) ^ (a[i] >> (int)counts[i]) ^ (a[i] >>> (int)counts[i]);
    }

    [Spmd]
    public static void WideShift(int[] a, int[] counts, int[] result, int n)
    {
        foreach (int i in Spmd.Range(n))
        {
            long x = a[i];
            result[i] = (int)((x << counts[i]) ^ (x >> counts[i]) ^ (x >>> counts[i]));
        }
    }
}

public class PackingTests
{
    [Fact]
    public void GeneratedShiftsAndConversions()
    {
        long[] shifts = [-65, -64, -1, 0, 1, 32, 63, 64, 65, long.MaxValue, long.MinValue];
        var a = Enumerable.Range(0, 109).Select(i => (i % 2 == 0 ? long.MinValue : 0) + i * 377777779L).ToArray();
        var counts = a.Select((_, i) => shifts[i % shifts.Length]).ToArray();
        var result = new long[a.Length];
        var reference = new long[a.Length];
        PackingKernels.SignedShifts(a, counts, reference, a.Length);
        PackingKernels.SignedShifts_Simd(a, counts, result, a.Length);
        Assert.Equal(reference, result);

        PackingKernels.LongShift_Simd(a, counts, result, a.Length);
        for (int i = 0; i < a.Length; i++)
        {
            int n = (int)counts[i];
            Assert.Equal((a[i] << n) ^ (a[i] >> n) ^ (a[i] >>> n), result[i]);
        }

        var b = a.Select(x => (int)x).ToArray();
        var c = counts.Select(x => (int)x).ToArray();
        var expected = new int[a.Length];
        var actual = new int[a.Length];
        PackingKernels.WideShift(b, c, expected, b.Length);
        PackingKernels.WideShift_Simd(b, c, actual, b.Length);
        Assert.Equal(expected, actual);
        var input = VInt.Load(b, 3);
        var extended = VLong2.FromUInt(input);
        for (int i = 0; i < VInt.LaneCount; i++)
            Assert.Equal((uint)b[i + 3], extended.GetLane(i));
        Assert.Equal(Vector.AsVectorUInt32(input.V), extended.ToUInt());
    }

    [Fact]
    public void PartialStoresPreserveSurroundingLanes()
    {
        int w = VInt.LaneCount;
        var values = VInt.ProgramIndex + 17;
        for (int bits = 0; bits < 16; bits++)
        {
            int[] lanes = [.. Enumerable.Range(0, w).Select(i => (bits & (1 << i)) == 0 ? 0 : -1)];
            var mask = new VMask(new Vector<int>(lanes));
            int[] expected = [.. Enumerable.Range(0, w).Where(i => lanes[i] != 0).Select(i => i + 17)];
            int[] output = [.. Enumerable.Repeat(-1, expected.Length + 2)];
            Assert.Equal(expected.Length, Memory.PackedStoreActive(output.AsSpan(0, expected.Length + 1), 1, values, mask));
            Assert.Equal(expected, output[1..^1]);
            Assert.Equal(-1, output[0]);
            Assert.Equal(-1, output[^1]);
        }
    }

    [Fact]
    public void ArrayAccessRejectsNegativeAndOverflowingOffsets()
    {
        long[] longs = new long[VLong.LaneCount];
        short[] shorts = new short[VShort.LaneCount];
        foreach (int i in new[] { int.MinValue, -1, 1, int.MaxValue })
        {
            _ = Assert.Throws<ArgumentOutOfRangeException>(() => VLong.Load(longs, i));
            _ = Assert.Throws<ArgumentOutOfRangeException>(() => VLong.One.Store(longs, i));
            _ = Assert.Throws<ArgumentOutOfRangeException>(() => VShort.Load(shorts, i));
            _ = Assert.Throws<ArgumentOutOfRangeException>(() => VShort.Zero.Store(shorts, i));
        }
    }

    [Fact]
    public void PermutesAndVariableShifts()
    {
        int lanes = VLong.LaneCount;
        var values = Enumerable.Range(0, lanes).Select(i => (i + 1) * -0x123456789L).ToArray();
        var v = VLong.Load(values, 0);
        long[] counts = [long.MinValue, -65, -1, 0, 1, 32, 63, 64, 65, 1L << 32, long.MaxValue];
        for (int t = 0; t < counts.Length; t++)
        {
            var indices = VLong.Load(Enumerable.Range(t, lanes).Select(i => counts[i % counts.Length]).ToArray(), 0);
            var shuffled = Lanes.Shuffle(v, indices);
            for (int i = 0; i < lanes; i++)
            {
                long j = indices.GetLane(i);
                Assert.Equal((ulong)j < (ulong)lanes ? values[j] : 0, shuffled.GetLane(i));
                Assert.Equal(values[i] << (int)j, VLong.ShiftLeftVariable(v, indices).GetLane(i));
                Assert.Equal(values[i] >> (int)j, VLong.ShiftRightArithmeticVariable(v, indices).GetLane(i));
                Assert.Equal(values[i] >>> (int)j, VLong.ShiftRightLogicalVariable(v, indices).GetLane(i));
                Assert.Equal(values[(i + t) % lanes], Lanes.Rotate(v, t).GetLane(i));
                Assert.Equal(i + t >= lanes ? 0 : values[i + t], Lanes.ShiftLanes(v, t).GetLane(i));
                Assert.Equal(i < t ? 0 : values[i - t], Lanes.ShiftLanes(v, -t).GetLane(i));
            }
        }

        var wide = VLong2.FromInt(VInt.ProgramIndex + 1);
        for (int i = 0; i < VInt.LaneCount; i++)
            Assert.Equal((i + 3) % VInt.LaneCount + 1, Lanes.Rotate(wide, 3).GetLane(i));
    }

    [Fact]
    public void StableSelectionAndScans()
    {
        var rng = new Random(123);
        for (int len = 0; len <= 100; len++)
        {
            var scores = Enumerable.Range(0, len).Select(i => rng.Next(-3, 4)).ToArray();
            var sorted = Enumerable.Range(0, len).OrderByDescending(i => scores[i]).ToArray();
            foreach (int k in new[] { 0, 1, 5, len, len + 1 })
            {
                var indices = new int[k];
                Assert.Equal(Math.Min(k, len), Reduce.TopK(scores, indices));
                Assert.Equal(sorted.Take(k), indices.Take(len));
            }

            if (len < VInt.LaneCount)
                continue;
            scores[0] = int.MaxValue;
            scores[1] = int.MinValue;
            var v = VInt.Load(scores, 0);
            var mask = VMask.FirstN(len % (VInt.LaneCount + 1));
            int n = mask.CountActive();
            Assert.Equal(n == 0 ? -1 : 0, Reduce.ArgMax(v, mask));
            Assert.Equal(n == 0 ? -1 : Math.Min(1, n - 1), Reduce.ArgMin(v, mask));
            var scan = Lanes.ExclusiveScanAdd(v, mask);
            int sum = 0;
            for (int i = 0; i < VInt.LaneCount; i++)
            {
                Assert.Equal(sum, scan.GetLane(i));
                if (i < n)
                    sum = unchecked(sum + scores[i]);
            }
        }
    }

    [Theory]
    [InlineData(BitOrder.MostSignificantFirst)]
    [InlineData(BitOrder.LeastSignificantFirst)]
    public void MatchesIndependentBitWriter(BitOrder order)
    {
        var rng = new Random(56);
        foreach (int limit in new[] { 32, 64 })
        {
            for (int n = 0; n <= 150; n++)
            {
                var values = new ulong[n];
                rng.NextBytes(MemoryMarshal.AsBytes(values.AsSpan()));
                var widths = Enumerable.Range(0, n).Select(i => (byte)(i % 5 == 0 ? limit : rng.Next(limit + 1))).ToArray();
                var bytes = new byte[(widths.Sum(w => w) + 7) / 8];
                int pos = 0;
                bool high = order == BitOrder.MostSignificantFirst;
                for (int i = 0; i < n; i++)
                {
                    for (int j = 0; j < widths[i]; j++, pos++)
                    {
                        int bit = (int)(values[i] >> (high ? widths[i] - 1 - j : j)) & 1;
                        bytes[pos / 8] |= (byte)(bit << (high ? 7 - pos % 8 : pos % 8));
                    }
                }

                foreach (bool simd in new[] { false, true })
                {
                    var dst = Enumerable.Repeat((byte)0xff, bytes.Length + 1).ToArray();
                    int written = limit == 64 ? BitPacking.Pack(values, widths, dst, order, simd)
                        : BitPacking.Pack(values.Select(x => (uint)x).ToArray(), widths, dst, order, simd);
                    Assert.Equal(bytes.Length, written);
                    Assert.Equal(bytes, dst[..written]);
                    Assert.Equal(255, dst[written]);
                    if (limit == 32)
                    {
                        Array.Fill(dst, (byte)255);
                        Assert.Equal(bytes.Length, BitPacking.Pack(values, widths, dst, order, simd));
                        Assert.Equal(bytes, dst[..written]);
                    }
                }
            }
        }
    }

    [Theory]
    [InlineData(BitOrder.MostSignificantFirst)]
    [InlineData(BitOrder.LeastSignificantFirst)]
    public void FullWidthAndOverlap(BitOrder order)
    {
        var values = Enumerable.Range(0, 33).Select(i => (ulong)i * 0x123456789abcdefUL).ToArray();
        var widths = Enumerable.Repeat((byte)64, values.Length).ToArray();
        var output = new byte[values.Length * 8 + 1];
        var expected = new byte[values.Length * 8];
        Assert.Equal(expected.Length, BitPacking.Pack(values, widths, expected, order, false));
        Assert.Equal(expected.Length, BitPacking.Pack(values, widths, output.AsSpan(1), order));
        Assert.Equal(expected, output[1..]);
        _ = Assert.Throws<ArgumentException>(() =>
            BitPacking.Pack(values, widths, MemoryMarshal.AsBytes(values.AsSpan()), order));
        _ = Assert.Throws<ArgumentException>(() => BitPacking.Pack(values, widths, widths, order));
    }

    [Fact]
    public void InvalidInputsLeaveDestinationIntact()
    {
        byte[] dest = [255];
        _ = Assert.Throws<ArgumentException>(() => BitPacking.Pack(new uint[2], new byte[1], dest));
        _ = Assert.Throws<ArgumentException>(() => BitPacking.Pack(new ulong[1], new byte[] { 9 }, dest));
        _ = Assert.Throws<ArgumentOutOfRangeException>(() => BitPacking.Pack(new uint[1], new byte[] { 33 }, dest));
        _ = Assert.Throws<ArgumentOutOfRangeException>(() => BitPacking.Pack(new ulong[1], new byte[] { 65 }, dest));
        _ = Assert.Throws<ArgumentException>(() => BitPacking.Pack(new uint[1], new byte[] { 8 }, dest.AsSpan(0, 0)));
        Assert.Equal(255, dest[0]);
    }
}
