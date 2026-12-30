using System;
using System.Linq;
using System.Numerics;
using System.Threading;
using Xunit;

namespace IspcSharp.Tests;

internal static partial class PerformanceKernels
{
    [Spmd]
    public static void Bits(int[] input, int[] output, int n)
    {
        foreach (int i in Spmd.Range(n))
        {
            int x = input[i];
            output[i] = LaneBits.PopCount(x) + (100 * LaneBits.TrailingZeros(x)) + (10000 * LaneBits.LeadingZeros(x));
        }
    }

    [Spmd]
    public static void Arithmetic(uint[] input, uint[] divisor, uint[] output, int n)
    {
        foreach (int i in Spmd.Range(n))
        {
            uint x = input[i];
            uint d = divisor[i];
            uint v = d != 0u ? x / d : x;
            if (d > 0u)
                v ^= x % d;
            else
                v += 7u;
            v = v >> (int)x;
            output[i] = LaneBits.Deposit(LaneBits.Extract(v, 0x55555555u), 0x55555555u);
        }
    }

    [Spmd]
    public static void UnsignedLoop(uint[] input, uint[] output, uint limit, int n)
    {
        foreach (int i in Spmd.Range(n))
        {
            if ((uint)i < limit)
            {
                uint x = input[i];
                uint bits = 0u;
                while (x != 0u)
                {
                    bits += x & 1u;
                    x >>= 1;
                }

                output[i] = bits;
            }
        }
    }

    [Spmd(GenerateGpu = true)]
    public static void Lookup(ulong[] source, ulong[] indices, ulong[] output, int n)
    {
#pragma warning disable ISPC210, ISPC211 // Intentional GPU coverage of varying lanes.
        foreach (int i in Spmd.Range(n))
        {
            ulong k = indices[i];
            if (k != ulong.MaxValue)
                output[k] = Math.Max(source[k], 7UL) ^ (k * 3UL);
        }
#pragma warning restore ISPC210, ISPC211
    }

    [Spmd]
    public static void Narrow(ushort[] input, ushort[] output, int n)
    {
        foreach (int i in Spmd.Range(n))
        {
            ushort x = input[i];
            output[i] = (ushort)(x + 17 > 65535 ? x >> 1 : x * 2 % 13);
        }
    }

    [Spmd]
    public static void Product(Half[] left, Half[] right, Half[] output, int n)
    {
        foreach (int i in Spmd.Range(n))
            output[i] = left[i] * right[i];
    }

    [Spmd]
    public static void CoherentLoops(int[] limits, int[] output, int n)
    {
        foreach (int i in Spmd.Range(n))
        {
            int j = 0;
            int x = 0;
            while (Spmd.Coherent(j < limits[i]))
            {
                x += j;
                j++;
            }

            for (int k = 0; Spmd.Coherent(k < limits[i]); k++)
                x += k;
            output[i] = x;
        }
    }

    [Spmd]
    public static void Unmasked(int[] input, int[] output, int n)
    {
        foreach (int i in Spmd.Range(n))
        {
            int x = 0;
            if (input[i] > 0)
            {
                if (Spmd.Unmasked())
                    x = 10;
                x++;
            }

            output[i] = x;
        }
    }
}

public class PerformanceFeatureTests
{
    [Fact]
    public void CountsMatchScalarIncludingZeroAndSignBit()
    {
        int[] x = [0, 1, -1, int.MinValue, int.MaxValue, .. Enumerable.Range(0, 1003).Select(i => (i * 11239) ^ ~i)];
        int[] y = new int[x.Length];
        PerformanceKernels.Bits_Simd(x, y, x.Length);
        for (int i = 0; i < x.Length; i++)
        {
            uint v = (uint)x[i];
            Assert.Equal(BitOperations.PopCount(v) + (100 * BitOperations.TrailingZeroCount(v)) +
                (10000 * BitOperations.LeadingZeroCount(v)), y[i]);
        }
    }

    [Fact]
    public void UnsignedMasksZeroDivisorsAndWraps()
    {
        const int N = 65539;
        uint[] x = [.. Enumerable.Range(0, N).Select(i => i * 31971431u).Select(t => (uint)t)];
        uint[] d = [.. Enumerable.Range(0, N).Select(i => (uint)(i % 13))];
        uint[] y = new uint[N];
        PerformanceKernels.Arithmetic_ParallelSimd(x, d, y, N, 2048);
        for (int i = 0; i < N; i++)
        {
            uint v = d[i] == 0 ? unchecked(x[i] + 7u) : (x[i] / d[i]) ^ (x[i] % d[i]);
            Assert.Equal((v >> (int)x[i]) & 0x55555555u, y[i]);
        }

        Assert.Equal(0x55u, LaneBits.Deposit(15u, 0x55u));
        Assert.Equal(3UL, LaneBits.Extract(ulong.MaxValue, 0x8000000000000001UL));
        Assert.Equal(ulong.MaxValue, LaneBits.Deposit(ulong.MaxValue, ulong.MaxValue));
        Assert.Equal(0UL, LaneBits.Extract(ulong.MaxValue, 0UL));
    }

    [Fact]
    public void UnsignedLoopHandlesGuardedShortBuffers()
    {
        uint[] input = [0, 1, 2, uint.MaxValue, 0x80000000u, 0x8421u, 0x55555555u];
        uint[] output = new uint[input.Length];
        PerformanceKernels.UnsignedLoop_Simd(input, output, (uint)input.Length, 39);
        Assert.Equal(input.Select(x => (uint)BitOperations.PopCount(x)), output);
        var lanes = UnsignedLanes.Index<ulong>(3);
        Assert.Equal(3UL, UnsignedLanes.Min(lanes));
        Assert.Equal((ulong)Vector<ulong>.Count + 2UL, UnsignedLanes.Max(lanes));
        Assert.Equal(Vector.Sum(lanes), UnsignedLanes.Sum(lanes));
        var shifted = UnsignedLanes.Shift(lanes, new Vector<ulong>(65), true);
        Assert.Equal(lanes << 1, shifted);
    }

    [Fact]
    public void InactiveAddressesAreIgnored()
    {
        ulong[] x = [.. Enumerable.Range(0, 103).Select(i => ulong.MaxValue - (ulong)i)];
        ulong[] k = [.. Enumerable.Range(0, x.Length).Select(i => i % 3 == 0 ? ulong.MaxValue : (ulong)(x.Length - 1 - i))];
        ulong[] expected = new ulong[x.Length], actual = new ulong[x.Length];
        PerformanceKernels.Lookup(x, k, expected, x.Length);
        PerformanceKernels.Lookup_Simd(x, k, actual, x.Length);
        Assert.Equal(expected, actual);
    }

    [Fact]
    public void ShortIntermediatesRetainHighBits()
    {
        ushort[] x = [.. Enumerable.Range(0, 65536).Select(i => (ushort)i)];
        ushort[] expected = new ushort[x.Length], actual = new ushort[x.Length];
        PerformanceKernels.Narrow(x, expected, x.Length);
        PerformanceKernels.Narrow_Simd(x, actual, x.Length);
        Assert.Equal(expected, actual);
    }

    [Fact]
    public void CoherentLoopsHandoffWithoutRepeatingWork()
    {
        int[] limits = [.. Enumerable.Range(0, 191).Select(i => i < 32 ? 8 : i % 11)];
        int[] y = new int[limits.Length];
        PerformanceKernels.CoherentLoops_Simd(limits, y, limits.Length);
        Assert.Equal(limits.Select(k => k * (k - 1)), y);
    }

    [Fact]
    public void UnmaskedRunsForWholeNonemptyGangAndRestoresOuterMask()
    {
        int w = VInt.LaneCount;
        int[] x = new int[(2 * w) + 1], y = new int[x.Length];
        x[0] = x[^1] = 1;
        PerformanceKernels.Unmasked_Simd(x, y, y.Length);
        for (int i = 0; i < y.Length; i++)
            Assert.Equal(x[i] == 1 ? 11 : i < w ? 10 : 0, y[i]);
    }

    [Fact]
    public void PackedDotsHandleTailsExtremesAndOverflow()
    {
        var rng = new Random(124);
        foreach (int n in new[] { 0, 1, 7, 8, 15, 16, 17, 31, 32, 33, 35, 47, 48, 63, 64, 65, 95, 96, 111, 127, 129, 131079 })
        {
            byte[] a = new byte[n];
            rng.NextBytes(a);
            sbyte[] b = [.. a.Select((v, i) => i < 40 ? sbyte.MinValue : (sbyte)v)];
            short[] c = [.. a.Select((v, i) => i < 40 ? short.MinValue : (short)(v * 251))];
            Array.Fill(a, byte.MaxValue, 0, Math.Min(n, 40));
            ushort[] d = [.. a.Select(v => (ushort)(v * 257))];
            sbyte[] reversed = [.. b.Reverse()];
            int unsigned = 0, signed = 0, wide = 0, mixed = 0, cross = 0;
            for (int i = 0; i < n; i++)
            {
                unsigned += a[i] * b[i];
                signed += b[i] * b[i];
                cross = unchecked(cross + (b[i] * reversed[i]));
                wide += c[i] * c[i];
                mixed = unchecked(mixed + (d[i] * c[i]));
            }

            Assert.Equal(unsigned, PackedMath.Dot(a, b));
            Assert.Equal(signed, PackedMath.Dot(b, b));
            Assert.Equal(cross, PackedMath.Dot(b, reversed));
            Assert.Equal(wide, PackedMath.Dot(c, c));
            Assert.Equal(mixed, PackedMath.Dot(d, c));
        }

        _ = Assert.Throws<ArgumentException>(() => PackedMath.Dot(new ushort[1], new short[2]));
        _ = Assert.Throws<ArgumentException>(() => PackedMath.Dot(new short[1], new short[2]));
    }

    [Fact]
    public void HalfOperationsMatchPerOperationRounding()
    {
        Half[] a = [.. Enumerable.Range(0, 32779).Select(i => (Half)((i - 24) * 0.0011f))];
        Half[] b = [.. Enumerable.Range(0, a.Length).Select(i => (Half)((i % 251) - 25.75f))];
        a[0] = Half.Epsilon;
        a[1] = Half.PositiveInfinity;
        a[2] = Half.NaN;
        a[3] = Half.MaxValue;
        Half[] result = new Half[a.Length];
        foreach (HalfOperation op in Enum.GetValues<HalfOperation>())
        {
            HalfMath.Apply(a, b, result, op);
            for (int i = 0; i < a.Length; i++)
            {
                Half expected = op switch
                {
                    HalfOperation.Add => a[i] + b[i],
                    HalfOperation.Subtract => a[i] - b[i],
                    HalfOperation.Multiply => a[i] * b[i],
                    _ => a[i] / b[i]
                };
                Assert.Equal(expected, result[i]);
            }
        }

        PerformanceKernels.Product_ParallelSimd(a, b, result, a.Length, 1024);
        Assert.Equal(a.Zip(b, (x, y) => x * y), result);
        HalfMath.Apply(a, b, a, HalfOperation.Multiply);
        Assert.Equal(result, a);
        Array.Fill(a, (Half)1);
        HalfMath.Apply(a.AsSpan(0, 100), a.AsSpan(0, 100), a.AsSpan(1), HalfOperation.Add);
        Assert.Equal((Half)1024, a[10]);
        if (Environment.GetEnvironmentVariable("ISPCSHARP_REQUIRE_FP16") == "1" && Vector.IsHardwareAccelerated)
            Assert.True(HalfMath.IsAccelerated);
    }

    [Fact]
    public void SignedTileProductMatchesScalar()
    {
        var a = new sbyte[1024];
        var b = new sbyte[1024];
        var dst = new int[256];
        for (int i = 0; i < a.Length; i++)
        {
            a[i] = (sbyte)(i * 251);
            b[i] = (sbyte)((i * i) >> 3);
        }

        MatrixTile.MultiplyTransposed(a, b, dst);
        for (int i = 0; i < 256; i++)
        {
            int sum = 0;
            for (int k = 0; k < 64; k++)
                sum += a[(i / 16 * 64) + k] * b[(i % 16 * 64) + k];
            Assert.Equal(sum, dst[i]);
        }

        _ = Assert.Throws<ArgumentException>(() => MatrixTile.MultiplyTransposed(a, b, new int[255]));
    }

    [Fact]
    public void StreamingAlignmentAndLookaheadAreSafe()
    {
        int[] x = [.. Enumerable.Range(1, 128)];
        foreach (PrefetchHint h in Enum.GetValues<PrefetchHint>())
        {
            Memory.Prefetch(x, -1, h);
            Memory.Prefetch(x, x.Length, h);
            Memory.Prefetch(x, VInt.ProgramIndex, VMask.All, h);
            Memory.Prefetch(x, new VInt(int.MaxValue), VMask.None, h);
        }

        for (int i = 0; i <= x.Length - Vector<int>.Count; i++)
            Assert.Equal(new Vector<int>(x, i), Memory.LoadStreaming(x, i));
        _ = Assert.Throws<ArgumentOutOfRangeException>(() => Memory.LoadStreaming(x, x.Length - 1));
    }

    [Fact]
    public void TasksJoinAllPhasesAndPropagateFailures()
    {
        int[] visits = new int[3 * 4 * 5];
        using var group = new SpmdTaskGroup();
        group.Launch(3, 4, 5, p =>
        {
            Assert.Equal(visits.Length, p.Count);
            _ = Interlocked.Increment(ref visits[p.X + (3 * p.Y) + (12 * p.Z)]);
        });
        group.Launch(visits.Length, p => Interlocked.Increment(ref visits[p.Index]));
        group.Sync();
        Assert.All(visits, x => Assert.Equal(2, x));
        group.Launch(1, _ => throw new InvalidOperationException());
        _ = Assert.Throws<AggregateException>(group.Sync);
        group.Launch(3, 4, p => visits[p.Index]++);
        group.Dispose();
        Assert.Equal(3, visits[11]);
        _ = Assert.Throws<ObjectDisposedException>(() => group.Launch(1, _ => { }));
    }
}
