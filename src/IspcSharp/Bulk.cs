using System;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace IspcSharp;

public static partial class Memory
{
    // The generated loop handles short, aliased and invalid ranges. In
    // particular, shifted aliases must keep the original gang boundaries.
    private static bool CanProcess<T>(ReadOnlySpan<T> a, ReadOnlySpan<T> b, Span<T> output,
        int start, int end, int minimum) where T : unmanaged
        => start >= 0 && end > start && end - start >= minimum &&
           end <= a.Length && end <= b.Length && end <= output.Length &&
           !a.Overlaps(output) && !b.Overlaps(output);

    /// <summary>Add large disjoint float streams and return the first unprocessed index.</summary>
    public static unsafe int AddStreaming(ReadOnlySpan<float> a, ReadOnlySpan<float> b,
        Span<float> output, int start, int end)
    {
        // Avoid a read for ownership on large, write-only destinations.
        // Parallel workers receive smaller slices of the iteration range
        // over the same buffers. Gate on the stream size as well as the chunk.
        if (!Avx.IsSupported || output.Length < 1 << 21 || !CanProcess(a, b, output, start, end, 16384))
            return start;

        int i = start;
        fixed (float* x = a, y = b, dst = output)
        {
            // Only stream whole cache lines. Keep the destination pinned
            // from the alignment check through the last aligned store.
            if (((nuint)(dst + i) & 3) != 0)
                return start;
            for (; ((nuint)(dst + i) & 63) != 0; i++)
                dst[i] = x[i] + y[i];

            if (Avx512F.IsSupported && !ProcessorPolicy.Settings.Prefer256BitStreams)
            {
                for (; i <= end - 16; i += 16)
                    Avx512F.StoreAlignedNonTemporal(dst + i, Vector512.Load(x + i) + Vector512.Load(y + i));
            }
            else
            {
                for (; i <= end - 16; i += 16)
                {
                    Avx.StoreAlignedNonTemporal(dst + i, Vector256.Load(x + i) + Vector256.Load(y + i));
                    Avx.StoreAlignedNonTemporal(dst + i + 8, Vector256.Load(x + i + 8) + Vector256.Load(y + i + 8));
                }
            }

            StoreFence();
        }

        return i;
    }

    /// <summary>Multiply signed short streams, keeping the high halves, and return the first unprocessed index.</summary>
    public static unsafe int MultiplyHigh(ReadOnlySpan<short> a, ReadOnlySpan<short> b,
        Span<short> output, int start, int end)
    {
        if ((!Avx2.IsSupported && !System.Runtime.Intrinsics.Arm.AdvSimd.IsSupported) ||
            !CanProcess(a, b, output, start, end, 4096))
        {
            return start;
        }

        int i = start;
        fixed (short* x = a, y = b, dst = output)
        {
            if (Avx512BW.IsSupported && !ProcessorPolicy.Settings.Prefer256BitStreams)
            {
                for (; i <= end - 32; i += 32)
                    Avx512BW.MultiplyHigh(Vector512.Load(x + i), Vector512.Load(y + i)).Store(dst + i);
            }
            else if (Avx2.IsSupported)
            {
                for (; i <= end - 16; i += 16)
                    Avx2.MultiplyHigh(Vector256.Load(x + i), Vector256.Load(y + i)).Store(dst + i);
            }
            else
            {
                for (; i <= end - 8; i += 8)
                {
                    var left = new VShort(Vector128.Load(x + i).AsVector());
                    var right = new VShort(Vector128.Load(y + i).AsVector());
                    VShort.MultiplyHigh(left, right).V.AsVector128().Store(dst + i);
                }
            }
        }

        return i;
    }
}

public static partial class Reduce
{
    /// <summary>Fold full blocks of a float minimum or maximum. Returns the first unprocessed index.</summary>
    public static int Extremum(ReadOnlySpan<float> source, int start, int end, bool maximum, ref float result)
    {
        if (!Avx.IsSupported || VFloat.LaneCount != 8 || start < 0 || end <= start || end > source.Length || end - start < 128)
            return start;

        var a = Vector256.Create(maximum ? float.NegativeInfinity : float.PositiveInfinity);
        var b = a;
        var c = a;
        var d = a;
        var unordered = Vector256<float>.Zero;
        ref float first = ref MemoryMarshal.GetReference(source);
        nuint i = (uint)start;
        for (; i <= (uint)(end - 32); i += 32)
        {
            var x = Vector256.LoadUnsafe(ref first, i);
            var y = Vector256.LoadUnsafe(ref first, i + 8);
            var z = Vector256.LoadUnsafe(ref first, i + 16);
            var w = Vector256.LoadUnsafe(ref first, i + 24);
            unordered |= Avx.CompareUnordered(x, y) | Avx.CompareUnordered(z, w);
            if (maximum)
            {
                a = Avx.Max(a, x);
                b = Avx.Max(b, y);
                c = Avx.Max(c, z);
                d = Avx.Max(d, w);
            }
            else
            {
                a = Avx.Min(a, x);
                b = Avx.Min(b, y);
                c = Avx.Min(c, z);
                d = Avx.Min(d, w);
            }
        }

        // Native min/max can drop NaNs. Leave the ordinary reduction in
        // charge of propagation if any pair was unordered.
        if (Avx.MoveMask(unordered) != 0)
            return start;
        var lanes = maximum ? Avx.Max(Avx.Max(a, b), Avx.Max(c, d)) : Avx.Min(Avx.Min(a, b), Avx.Min(c, d));
        var values = new VFloat(lanes.AsVector());
        float value = maximum ? Max(values) : Min(values);
        if (value == 0f)
        {
            // A zero tie returns the second operand on x86. Resolve the sign
            // once for the whole prefix using an exact bitwise search.
            int preferred = maximum ? 0 : int.MinValue;
            var bits = MemoryMarshal.Cast<float, int>(source[start..(int)i]);
            if (bits.Contains(preferred))
                value = BitConverter.Int32BitsToSingle(preferred);
        }

        result = maximum ? MathF.Max(result, value) : MathF.Min(result, value);
        return (int)i;
    }
}
