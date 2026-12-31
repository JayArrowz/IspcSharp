using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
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

    /// <summary>Add disjoint float streams and return the first unprocessed index.</summary>
    public static int AddBlocks(ReadOnlySpan<float> a, ReadOnlySpan<float> b,
        Span<float> output, int start, int end)
        => FloatBlocks<Sum>(a, b, output, start, end, 0);

    /// <summary>Compute a * gain + b for disjoint streams. Returns the first unprocessed index.</summary>
    public static int MultiplyAddBlocks(ReadOnlySpan<float> a, float gain, ReadOnlySpan<float> b,
        Span<float> output, int start, int end)
        => FloatBlocks<ScaledSum>(a, b, output, start, end, gain);

    // Value-type specialization lets the JIT inline the arithmetic without
    // branching on the operation or invoking delegates in the inner loop.
    private interface IFloatOperation
    {
        static abstract Vector<float> Apply(Vector<float> a, Vector<float> gain, Vector<float> b);
        static abstract Vector256<float> Apply(Vector256<float> a, Vector256<float> gain, Vector256<float> b);
        static abstract Vector512<float> Apply(Vector512<float> a, Vector512<float> gain, Vector512<float> b);
    }

    private readonly struct Sum : IFloatOperation
    {
        public static Vector<float> Apply(Vector<float> a, Vector<float> gain, Vector<float> b) => a + b;
        public static Vector256<float> Apply(Vector256<float> a, Vector256<float> gain, Vector256<float> b) => a + b;
        public static Vector512<float> Apply(Vector512<float> a, Vector512<float> gain, Vector512<float> b) => a + b;
    }

    private readonly struct ScaledSum : IFloatOperation
    {
        public static Vector<float> Apply(Vector<float> a, Vector<float> gain, Vector<float> b)
            => VFloat.MulAdd(new(a), new(gain), new(b)).V;
        public static Vector256<float> Apply(Vector256<float> a, Vector256<float> gain, Vector256<float> b)
            => SimdDispatch.HasFma() ? Fma.MultiplyAdd(a, gain, b) : (a * gain) + b;
        public static Vector512<float> Apply(Vector512<float> a, Vector512<float> gain, Vector512<float> b)
            // Match the rounding of the ordinary gang, even when FMA is disabled.
            => SimdDispatch.HasFma() || VFloat.LaneCount == 16
                ? Avx512F.FusedMultiplyAdd(a, gain, b)
                : (a * gain) + b;
    }

    // All three slices start at the same index and have equal byte lengths.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool OverlapsRange(ref float source, ref float destination, nuint bytes)
    {
        nint delta = Unsafe.ByteOffset(ref source, ref destination);
        return (nuint)delta < bytes || (nuint)(-delta) < bytes;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int FloatBlocks<TOp>(ReadOnlySpan<float> a, ReadOnlySpan<float> b,
        Span<float> output, int start, int end, float gain) where TOp : struct, IFloatOperation
    {
        int w = Vector<float>.Count;
        // For short SSE sums the simple vector loop was faster in testing.
        // Avoid the extra alias checks and unrolled loop setup.
        if (SimdDispatch.HasSse() && !SimdDispatch.AcceleratesVector256() && w == 4 && typeof(TOp) == typeof(Sum) && end - start < 2048)
            return start;
        if (!SimdDispatch.AcceleratesVector() || start < 0 || end <= start || end - start < 8 * w ||
            end > a.Length || end > b.Length || end > output.Length)
        {
            return start;
        }

        ref float x = ref MemoryMarshal.GetReference(a);
        ref float y = ref MemoryMarshal.GetReference(b);
        ref float dst = ref MemoryMarshal.GetReference(output);
        nuint bytes = (nuint)(end - start) * sizeof(float);
        if (OverlapsRange(ref x, ref dst, bytes) || OverlapsRange(ref y, ref dst, bytes))
            return start;

        // A parallel worker may own just one chunk of a much larger output.
        bool stream = output.Length >= 1 << 21 && end - start >= 16384 && SimdDispatch.CanStream();
        // Vector<float> can stay at 256 bits even when the CPU supports AVX-512.
        // Use whole cache lines for cached output as well on wide targets.
        if (stream || SimdDispatch.UseWideStreams() || (SimdDispatch.AcceleratesVector256() && w != 8))
            return AlignedBlocks<TOp>(a, b, output, start, end, gain, stream);

        if (SimdDispatch.AdvSimdArm64Gang())
            return CachedPairs<TOp>(a, b, output, start, end, gain);
        return CachedBlocks<TOp>(ref x, ref y, ref dst, start, end, gain);
    }

    // The caller has checked all three ranges and excluded shifted aliases.
    // LDP/STP move two NEON registers per address. Leave partial blocks for
    // the generated loop, which owns the separately rounded scalar tail.
    private static unsafe int CachedPairs<TOp>(ReadOnlySpan<float> a, ReadOnlySpan<float> b,
        Span<float> output, int start, int end, float gain) where TOp : struct, IFloatOperation
    {
        int i = start;
        var scale = new Vector<float>(gain);
        fixed (float* x = a, y = b, dst = output)
        {
            for (; i <= end - 32; i += 32)
            {
                StorePairs<TOp>(x + i, y + i, dst + i, scale);
                StorePairs<TOp>(x + i + 16, y + i + 16, dst + i + 16, scale);
            }
        }

        return i;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void StorePairs<TOp>(float* x, float* y, float* dst, Vector<float> scale)
        where TOp : struct, IFloatOperation
    {
        var (a0, a1) = AdvSimd.Arm64.LoadPairVector128(x);
        var (a2, a3) = AdvSimd.Arm64.LoadPairVector128(x + 8);
        var (b0, b1) = AdvSimd.Arm64.LoadPairVector128(y);
        var (b2, b3) = AdvSimd.Arm64.LoadPairVector128(y + 8);
        var v0 = TOp.Apply(a0.AsVector(), scale, b0.AsVector());
        var v1 = TOp.Apply(a1.AsVector(), scale, b1.AsVector());
        var v2 = TOp.Apply(a2.AsVector(), scale, b2.AsVector());
        var v3 = TOp.Apply(a3.AsVector(), scale, b3.AsVector());
        AdvSimd.Arm64.StorePair(dst, v0.AsVector128(), v1.AsVector128());
        AdvSimd.Arm64.StorePair(dst + 8, v2.AsVector128(), v3.AsVector128());
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int CachedBlocks<TOp>(ref float x, ref float y, ref float dst, int start, int end, float gain)
        where TOp : struct, IFloatOperation
    {
        int w = Vector<float>.Count;
        var scale = new Vector<float>(gain);
        x = ref Unsafe.Add(ref x, start);
        y = ref Unsafe.Add(ref y, start);
        dst = ref Unsafe.Add(ref dst, start);
        // Advance the three bases together so the unrolled loads and stores
        // use constant offsets on 128-, 256- and 512-bit targets.
        int remaining = end - start;
        nuint width = (uint)w;
        do
        {
            StoreFour<TOp>(ref x, ref y, ref dst, scale);
            StoreFour<TOp>(ref Unsafe.Add(ref x, 4 * width), ref Unsafe.Add(ref y, 4 * width),
                ref Unsafe.Add(ref dst, 4 * width), scale);
            x = ref Unsafe.Add(ref x, 8 * width);
            y = ref Unsafe.Add(ref y, 8 * width);
            dst = ref Unsafe.Add(ref dst, 8 * width);
            remaining -= 8 * w;
        } while (remaining >= 8 * w);

        return end - remaining;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void StoreFour<TOp>(ref float x, ref float y, ref float dst, Vector<float> gain)
        where TOp : struct, IFloatOperation
    {
        nuint w = (uint)Vector<float>.Count;
        var v0 = TOp.Apply(Vector.LoadUnsafe(ref x), gain, Vector.LoadUnsafe(ref y));
        var v1 = TOp.Apply(Vector.LoadUnsafe(ref x, w), gain, Vector.LoadUnsafe(ref y, w));
        var v2 = TOp.Apply(Vector.LoadUnsafe(ref x, 2 * w), gain, Vector.LoadUnsafe(ref y, 2 * w));
        var v3 = TOp.Apply(Vector.LoadUnsafe(ref x, 3 * w), gain, Vector.LoadUnsafe(ref y, 3 * w));
        v0.StoreUnsafe(ref dst);
        v1.StoreUnsafe(ref dst, w);
        v2.StoreUnsafe(ref dst, 2 * w);
        v3.StoreUnsafe(ref dst, 3 * w);
    }

    /// <summary>Add large disjoint float streams and return the first unprocessed index.</summary>
    public static int AddStreaming(ReadOnlySpan<float> a, ReadOnlySpan<float> b,
        Span<float> output, int start, int end)
    {
        if (!SimdDispatch.CanStream() || output.Length < 1 << 21 ||
            !CanProcess(a, b, output, start, end, 16384))
        {
            return start;
        }

        return AlignedBlocks<Sum>(a, b, output, start, end, 0, stream: true);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe void WideBlock<TOp>(float* x, float* y, float* dst, Vector512<float> scale, bool stream)
        where TOp : struct, IFloatOperation
    {
        var v0 = TOp.Apply(Vector512.Load(x), scale, Vector512.Load(y));
        var v1 = TOp.Apply(Vector512.Load(x + 16), scale, Vector512.Load(y + 16));
        var v2 = TOp.Apply(Vector512.Load(x + 32), scale, Vector512.Load(y + 32));
        var v3 = TOp.Apply(Vector512.Load(x + 48), scale, Vector512.Load(y + 48));
        if (stream)
        {
            v0.StoreAlignedNonTemporal(dst);
            v1.StoreAlignedNonTemporal(dst + 16);
            v2.StoreAlignedNonTemporal(dst + 32);
            v3.StoreAlignedNonTemporal(dst + 48);
        }
        else
        {
            v0.StoreAligned(dst);
            v1.StoreAligned(dst + 16);
            v2.StoreAligned(dst + 32);
            v3.StoreAligned(dst + 48);
        }
    }

    private static unsafe int AlignedBlocks<TOp>(ReadOnlySpan<float> a, ReadOnlySpan<float> b,
        Span<float> output, int start, int end, float gain, bool stream) where TOp : struct, IFloatOperation
    {
        int w = Vector<float>.Count;
        var scale = new Vector<float>(gain);
        // Preserve the generated loop's scalar tail, including its separate rounding.
        int stop = end - ((end - start) % w);
        fixed (float* x = a, y = b, dst = output)
        {
            if (((nuint)(dst + start) & 3) != 0)
                return start;
            int i = start + ((int)((0 - (nuint)(dst + start)) & 63) / sizeof(float));
            // Inputs are disjoint, so partial boundary vectors can overlap the aligned
            // interior. Use the same vector operation for all lanes, including the peel.
            for (int j = start; j < i; j += w)
                TOp.Apply(Vector.Load(x + j), scale, Vector.Load(y + j)).Store(dst + j);

            if (SimdDispatch.UseWideStreams())
            {
                var wide = Vector512.Create(gain);
                if (stream)
                {
                    for (; i <= stop - 64; i += 64)
                        WideBlock<TOp>(x + i, y + i, dst + i, wide, stream: true);
                }
                else
                {
                    for (; i <= stop - 64; i += 64)
                        WideBlock<TOp>(x + i, y + i, dst + i, wide, stream: false);
                    for (; i <= stop - 16; i += 16)
                        TOp.Apply(Vector512.Load(x + i), wide, Vector512.Load(y + i)).StoreAligned(dst + i);
                }
            }
            else if (SimdDispatch.AcceleratesVector256() && w != 8)
            {
                // Also honor the Zen 4 stream policy if Vector<T> was set to 512 bits.
                var mid = Vector256.Create(gain);
                for (; i <= stop - 8; i += 8)
                {
                    var value = TOp.Apply(Vector256.Load(x + i), mid, Vector256.Load(y + i));
                    if (stream)
                        value.StoreAlignedNonTemporal(dst + i);
                    else
                        value.StoreAligned(dst + i);
                }
            }
            else
            {
                for (; i <= stop - (4 * w); i += 4 * w)
                {
                    var v0 = TOp.Apply(Vector.Load(x + i), scale, Vector.Load(y + i));
                    var v1 = TOp.Apply(Vector.Load(x + i + w), scale, Vector.Load(y + i + w));
                    var v2 = TOp.Apply(Vector.Load(x + i + (2 * w)), scale, Vector.Load(y + i + (2 * w)));
                    var v3 = TOp.Apply(Vector.Load(x + i + (3 * w)), scale, Vector.Load(y + i + (3 * w)));
                    if (SimdDispatch.AdvSimdArm64Gang())
                    {
                        AdvSimd.Arm64.StorePairNonTemporal(dst + i, v0.AsVector128(), v1.AsVector128());
                        AdvSimd.Arm64.StorePairNonTemporal(dst + i + 8, v2.AsVector128(), v3.AsVector128());
                    }
                    else
                    {
                        v0.StoreAlignedNonTemporal(dst + i);
                        v1.StoreAlignedNonTemporal(dst + i + w);
                        v2.StoreAlignedNonTemporal(dst + i + (2 * w));
                        v3.StoreAlignedNonTemporal(dst + i + (3 * w));
                    }
                }
            }

            if (stream)
                StoreFence();
            for (; i <= stop - w; i += w)
                TOp.Apply(Vector.Load(x + i), scale, Vector.Load(y + i)).Store(dst + i);
            if (i < stop)
            {
                int last = stop - w;
                TOp.Apply(Vector.Load(x + last), scale, Vector.Load(y + last)).Store(dst + last);
            }
        }

        return stop;
    }

    /// <summary>Multiply signed short streams, keeping the high halves, and return the first unprocessed index.</summary>
    public static unsafe int MultiplyHigh(ReadOnlySpan<short> a, ReadOnlySpan<short> b,
        Span<short> output, int start, int end)
    {
        if ((!SimdDispatch.HasAvx2() && !SimdDispatch.HasAdvSimd()) ||
            !CanProcess(a, b, output, start, end, 4096))
        {
            return start;
        }

        int i = start;
        fixed (short* x = a, y = b, dst = output)
        {
            if (SimdDispatch.UseWideStreams() && SimdDispatch.HasAvx512BW())
            {
                for (; i <= end - 32; i += 32)
                    Avx512BW.MultiplyHigh(Vector512.Load(x + i), Vector512.Load(y + i)).Store(dst + i);
            }
            else if (SimdDispatch.HasAvx2())
            {
                // The spans are disjoint. Issue four independent PMULHW
                // operations per iteration, then finish the last full vectors.
                for (; i <= end - 64; i += 64)
                {
                    var p0 = Avx2.MultiplyHigh(Vector256.Load(x + i), Vector256.Load(y + i));
                    var p1 = Avx2.MultiplyHigh(Vector256.Load(x + i + 16), Vector256.Load(y + i + 16));
                    var p2 = Avx2.MultiplyHigh(Vector256.Load(x + i + 32), Vector256.Load(y + i + 32));
                    var p3 = Avx2.MultiplyHigh(Vector256.Load(x + i + 48), Vector256.Load(y + i + 48));
                    p0.Store(dst + i);
                    p1.Store(dst + i + 16);
                    p2.Store(dst + i + 32);
                    p3.Store(dst + i + 48);
                }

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
        if (start < 0 || end <= start || end > source.Length || end - start < 128)
            return start;

        if (SimdDispatch.CanUseAvx512F())
            return Extremum512(source, start, end, maximum, ref result);
        if (!SimdDispatch.CanUseAvx())
            return start;

        // AVX10.2 MINMAX propagates NaNs and keeps the result sign with
        // controls 0x04 (min) and 0x05 (max). Earlier ISAs track NaNs separately.
        // In both cases leave a NaN prefix to the ordinary reduction.
#if NET9_0_OR_GREATER
        static Vector256<float> MinNative(Vector256<float> a, Vector256<float> b)
        {
#if NET10_0_OR_GREATER
            if (SimdDispatch.HasAvx10v2())
                return Avx10v2.MinMax(a, b, 0x04);
#endif
            return Vector256.MinNative(a, b);
        }

        static Vector256<float> MaxNative(Vector256<float> a, Vector256<float> b)
        {
#if NET10_0_OR_GREATER
            if (SimdDispatch.HasAvx10v2())
                return Avx10v2.MinMax(a, b, 0x05);
#endif
            return Vector256.MaxNative(a, b);
        }
#else
        static Vector256<float> MinNative(Vector256<float> a, Vector256<float> b) => Avx.Min(a, b);
        static Vector256<float> MaxNative(Vector256<float> a, Vector256<float> b) => Avx.Max(a, b);
#endif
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
            if (!SimdDispatch.HasAvx10v2())
                unordered |= Avx.CompareUnordered(x, y) | Avx.CompareUnordered(z, w);
            if (maximum)
            {
                a = MaxNative(a, x);
                b = MaxNative(b, y);
                c = MaxNative(c, z);
                d = MaxNative(d, w);
            }
            else
            {
                a = MinNative(a, x);
                b = MinNative(b, y);
                c = MinNative(c, z);
                d = MinNative(d, w);
            }
        }

        // Native min/max can drop NaNs. Leave the ordinary reduction in
        // charge of propagation if any pair was unordered.
        if (unordered.ExtractMostSignificantBits() != 0)
            return start;
        var lanes = maximum ? MaxNative(MaxNative(a, b), MaxNative(c, d)) : MinNative(MinNative(a, b), MinNative(c, d));
        if (SimdDispatch.HasAvx10v2() && !Vector256.EqualsAll(lanes, lanes))
            return start;
        float value;
        if (VFloat.LaneCount == 8)
        {
            var values = new VFloat(lanes.AsVector());
            value = maximum ? Max(values) : Min(values);
        }
        else
        {
            value = lanes[0];
            for (int lane = 1; lane < Vector256<float>.Count; lane++)
                value = maximum ? MathF.Max(value, lanes[lane]) : MathF.Min(value, lanes[lane]);
        }

        return FinishExtremum(source, start, (int)i, maximum, value, ref result);
    }

    // The same 32-element prefix as the AVX kernel, independent of Vector<float>.Count.
    private static int Extremum512(ReadOnlySpan<float> source, int start, int end, bool maximum, ref float result)
    {
#if NET9_0_OR_GREATER
        static Vector512<float> MinNative(Vector512<float> a, Vector512<float> b)
        {
#if NET10_0_OR_GREATER
            if (SimdDispatch.HasAvx10v2V512())
                return Avx10v2.V512.MinMax(a, b, 0x04);
#endif
            return Vector512.MinNative(a, b);
        }

        static Vector512<float> MaxNative(Vector512<float> a, Vector512<float> b)
        {
#if NET10_0_OR_GREATER
            if (SimdDispatch.HasAvx10v2V512())
                return Avx10v2.V512.MinMax(a, b, 0x05);
#endif
            return Vector512.MaxNative(a, b);
        }
#else
        static Vector512<float> MinNative(Vector512<float> a, Vector512<float> b) => Avx512F.Min(a, b);
        static Vector512<float> MaxNative(Vector512<float> a, Vector512<float> b) => Avx512F.Max(a, b);
#endif
        var a = Vector512.Create(maximum ? float.NegativeInfinity : float.PositiveInfinity);
        var b = a;
        var c = a;
        var d = a;
        var unordered = Vector512<float>.Zero;
        ref float first = ref MemoryMarshal.GetReference(source);
        int i = start;
        // Match the four independent dependency chains of the AVX kernel.
        for (; i <= end - 64; i += 64)
        {
            var x = Vector512.LoadUnsafe(ref first, (uint)i);
            var y = Vector512.LoadUnsafe(ref first, (uint)(i + 16));
            var z = Vector512.LoadUnsafe(ref first, (uint)(i + 32));
            var w = Vector512.LoadUnsafe(ref first, (uint)(i + 48));
            if (!SimdDispatch.HasAvx10v2V512())
                unordered |= Avx512F.CompareUnordered(x, y) | Avx512F.CompareUnordered(z, w);
            a = maximum ? MaxNative(a, x) : MinNative(a, x);
            b = maximum ? MaxNative(b, y) : MinNative(b, y);
            c = maximum ? MaxNative(c, z) : MinNative(c, z);
            d = maximum ? MaxNative(d, w) : MinNative(d, w);
        }

        if (i <= end - 32)
        {
            var x = Vector512.LoadUnsafe(ref first, (uint)i);
            var y = Vector512.LoadUnsafe(ref first, (uint)(i + 16));
            if (!SimdDispatch.HasAvx10v2V512())
                unordered |= Avx512F.CompareUnordered(x, y);
            a = maximum ? MaxNative(a, x) : MinNative(a, x);
            b = maximum ? MaxNative(b, y) : MinNative(b, y);
            i += 32;
        }

        if (unordered.ExtractMostSignificantBits() != 0)
            return start;
        var lanes = maximum ? MaxNative(MaxNative(a, b), MaxNative(c, d)) : MinNative(MinNative(a, b), MinNative(c, d));
        if (SimdDispatch.HasAvx10v2V512() && !Vector512.EqualsAll(lanes, lanes))
            return start;
        float value = lanes[0];
        for (int lane = 1; lane < Vector512<float>.Count; lane++)
            value = maximum ? MathF.Max(value, lanes[lane]) : MathF.Min(value, lanes[lane]);
        return FinishExtremum(source, start, i, maximum, value, ref result);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int FinishExtremum(ReadOnlySpan<float> source, int start, int i, bool maximum,
        float value, ref float result)
    {
        if (value == 0f)
        {
            // A zero tie returns the second operand on x86. Resolve the sign
            // once for the whole prefix using an exact bitwise search.
            int preferred = maximum ? 0 : int.MinValue;
            var bits = MemoryMarshal.Cast<float, int>(source[start..i]);
            if (bits.Contains(preferred))
                value = BitConverter.Int32BitsToSingle(preferred);
        }

        result = maximum ? MathF.Max(result, value) : MathF.Min(result, value);
        return i;
    }
}
