using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;

namespace IspcSharp;

/// <summary>
/// A "varying long", one 64-bit integer per SIMD lane, the same width as <see cref="VDouble"/>
/// (AVX2 = 4 lanes, AVX-512 = 8, SSE/NEON = 2). A full integer lane type: arithmetic, bitwise,
/// shifts, comparisons, gather/scatter, and reductions. Masks are <see cref="VMaskD"/>.
/// Note: 64-bit packed multiply needs AVX-512DQ (else a JIT sequence), and integer divide is
/// scalar on all ISAs, so multiply/divide-heavy long kernels accelerate only partially.
/// </summary>
public readonly struct VLong : IEquatable<VLong>
{
    public readonly Vector<long> V;

    public static int LaneCount => Vector<long>.Count;
    public static VLong Zero => new(Vector<long>.Zero);
    public static VLong One => new(Vector<long>.One);

#if !NET9_0_OR_GREATER
    private static readonly Vector<long> LaneIndex = CreateLaneIndex();
    private static Vector<long> CreateLaneIndex()
    {
        Span<long> tmp = stackalloc long[Vector<long>.Count];
        for (int i = 0; i < tmp.Length; i++)
            tmp[i] = i;
        return new Vector<long>(tmp);
    }
#endif

    /// <summary>
    /// {0, 1, 2, ... LaneCount-1}, ISPC's <c>programIndex</c> for 64-bit gangs.
    /// </summary>
    public static VLong ProgramIndex
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
#if NET9_0_OR_GREATER
        get => new(Vector<long>.Indices);
#else
        get => new(LaneIndex);
#endif
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public VLong(Vector<long> v) => V = v;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public VLong(long uniform) => V = new Vector<long>(uniform);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static VLong Load(ReadOnlySpan<long> source, int offset = 0)
        => new(LaneIO.Load(source, offset));

    /// <summary>
    /// Contiguous load of LaneCount elements from an array (same as the span overload, without
    /// rebuilding a span on every call).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static VLong Load(long[] source, int offset) => new(LaneIO.Load(source, offset));

    /// <summary>
    /// Contiguous store of LaneCount elements into an array.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public void Store(long[] destination, int offset) => LaneIO.Store(V, destination, offset);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public void Store(Span<long> destination, int offset = 0) => LaneIO.Store(V, destination, offset);

    /// <summary>
    /// Masked load: inactive lanes receive <paramref name="fallback"/>. Safe at buffer tails.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static VLong LoadMasked(ReadOnlySpan<long> source, int offset, VMaskD mask, long fallback = 0L)
        // A full gang that fits is one plain load; the per-lane path is only for real tails.
        => mask.AllActive() && LaneIO.Fits<long>(source.Length, offset)
            ? new(LaneIO.LoadUnchecked(source, offset))
            : new(LaneIO.LoadMaskedSlow(source, offset, mask.ToBitmask(), fallback));

    /// <summary>
    /// Masked store: only active lanes write. Safe at buffer tails.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public void StoreMasked(Span<long> destination, int offset, VMaskD mask)
    {
        // A full gang that fits is one plain store; the per-lane path is only for real tails.
        if (mask.AllActive() && LaneIO.Fits<long>(destination.Length, offset))
            LaneIO.StoreUnchecked(V, destination, offset);
        else
            LaneIO.StoreMaskedSlow(V, destination, offset, mask.ToBitmask());
    }

    public long GetLane(int lane) => V[lane];

    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static VLong operator +(VLong a, VLong b) => new(a.V + b.V);
    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static VLong operator -(VLong a, VLong b) => new(a.V - b.V);
    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static VLong operator *(VLong a, VLong b) => new(a.V * b.V);
    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static VLong operator +(VLong a, long b) => new(a.V + new Vector<long>(b));
    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static VLong operator -(VLong a, long b) => new(a.V - new Vector<long>(b));
    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static VLong operator *(VLong a, long b) => new(a.V * b);
    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static VLong operator -(VLong a) => new(-a.V);

    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static VLong operator &(VLong a, VLong b) => new(a.V & b.V);
    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static VLong operator |(VLong a, VLong b) => new(a.V | b.V);
    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static VLong operator ^(VLong a, VLong b) => new(a.V ^ b.V);
    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static VLong operator ~(VLong a) => new(~a.V);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static implicit operator VLong(long uniform) => new(uniform);

    public static VLong operator /(VLong a, VLong b) => Divide(a, b);
    public static VLong operator %(VLong a, VLong b) => Remainder(a, b);

    /// <summary>Add the low 52 product bits of unsigned 52-bit operands to each 64-bit accumulator, wrapping.</summary>
    public static VLong MultiplyAdd52Low(VLong accumulator, VLong left, VLong right)
        => MultiplyAdd52(accumulator, left, right, false);

    /// <summary>Like MultiplyAdd52Low, adding product bits 52 through 103. Operand bits above 51 are ignored.</summary>
    public static VLong MultiplyAdd52High(VLong accumulator, VLong left, VLong right)
        => MultiplyAdd52(accumulator, left, right, true);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe VLong MultiplyAdd52(VLong accumulator, VLong left, VLong right, bool high)
    {
        if (SimdDispatch.HasAvx512F() && NativeKernels.Decimal.Madd52 != null)
        {
            NativeKernels.Decimal.Madd52((long*)&accumulator, (long*)&left, (long*)&right, LaneCount, high ? 1 : 0);
            return accumulator;
        }

        if (!high)
            return accumulator + ((left * right) & ((1L << 52) - 1));

        // Four 26-bit limb products fit in 64 bits, including the cross-term carry.
        const long LimbMask = (1L << 26) - 1;
        VLong a = left & LimbMask, b = (left >> 26) & LimbMask;
        VLong c = right & LimbMask, d = (right >> 26) & LimbMask;
        var middle = Product(a, d) + Product(b, c) + (Product(a, c) >> 26);
        return accumulator + Product(b, d) + (middle >> 26);

        static VLong Product(VLong x, VLong y)
        {
            if (SimdDispatch.Avx2Gang())
                return new VLong(Avx2.Multiply(x.V.AsVector256().AsInt32(), y.V.AsVector256().AsInt32()).AsVector());
            return x * y;
        }
    }

    public static VLong Divide(VLong a, VLong b)
    {
        Span<long> tmp = stackalloc long[LaneCount];
        for (int l = 0; l < LaneCount; l++)
            tmp[l] = a.V[l] / b.V[l];
        return new VLong(new Vector<long>(tmp));
    }

    public static VLong Remainder(VLong a, VLong b)
    {
        Span<long> tmp = stackalloc long[LaneCount];
        for (int l = 0; l < LaneCount; l++)
            tmp[l] = a.V[l] % b.V[l];
        return new VLong(new Vector<long>(tmp));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static VLong operator <<(VLong a, int count)
    {
#if NET8_0_OR_GREATER
        return new VLong(Vector.ShiftLeft(a.V, count));
#else
        Span<long> tmp = stackalloc long[LaneCount];
        for (int l = 0; l < LaneCount; l++) tmp[l] = a.V[l] << count;
        return new VLong(new Vector<long>(tmp));
#endif
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static VLong operator >>(VLong a, int count)
    {
#if NET8_0_OR_GREATER
        return new VLong(SimdDispatch.ShiftRightInt64(a.V, count));
#else
        Span<long> tmp = stackalloc long[LaneCount];
        for (int l = 0; l < LaneCount; l++) tmp[l] = a.V[l] >> count;
        return new VLong(new Vector<long>(tmp));
#endif
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static VLong ShiftRightLogical(VLong a, int count)
    {
#if NET8_0_OR_GREATER
        return new VLong(Vector.AsVectorInt64(Vector.ShiftRightLogical(Vector.AsVectorUInt64(a.V), count)));
#else
        Span<long> tmp = stackalloc long[LaneCount];
        for (int l = 0; l < LaneCount; l++) tmp[l] = (long)((ulong)a.V[l] >> count);
        return new VLong(new Vector<long>(tmp));
#endif
    }

    /// <summary>Shift each lane left by its own count, modulo 64.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static VLong ShiftLeftVariable(VLong value, VLong counts)
        => LogicalShift(value, counts, true);

    /// <summary>Zero-filling right shift with independent counts, modulo 64.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static VLong ShiftRightLogicalVariable(VLong value, VLong counts)
        => LogicalShift(value, counts, false);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static VLong LogicalShift(VLong value, VLong counts, bool left)
    {
        return new(Vector.AsVectorInt64(SimdDispatch.ShiftUInt64(
            Vector.AsVectorUInt64(value.V), Vector.AsVectorUInt64(counts.V), left)));
    }

    /// <summary>Sign-filling right shift with independent counts, modulo 64.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static VLong ShiftRightArithmeticVariable(VLong value, VLong counts)
    {
        if (Vector<long>.Count == 8 && SimdDispatch.HasAvx512F())
        {
            return new(Avx512F.ShiftRightArithmeticVariable(value.V.AsVector512(),
                (counts & 63).V.AsVector512().AsUInt64()).AsVector());
        }

        if (Vector<long>.Count == 4 && SimdDispatch.HasAvx512FVL())
        {
            return new(Avx512F.VL.ShiftRightArithmeticVariable(value.V.AsVector256(),
                counts.V.AsVector256().AsUInt64() & Vector256.Create(63UL)).AsVector());
        }

        if (Vector<long>.Count == 2 && SimdDispatch.HasAdvSimdArm64())
            return new(AdvSimd.ShiftArithmetic(value.V.AsVector128(), -(counts & 63).V.AsVector128()).AsVector());

        // AVX2 has no VPSRAVQ. Keep the sign mask and the logical shift
        // in the same vector expression, without another shift dispatch.
        if (SimdDispatch.Avx2Gang())
        {
            var x = value.V.AsVector256();
            var negative = Avx2.CompareGreaterThan(Vector256<long>.Zero, x);
            var n = counts.V.AsVector256().AsUInt64() & Vector256.Create(63UL);
            return new((negative ^ Avx2.ShiftRightLogicalVariable(negative ^ x, n)).AsVector());
        }

        // Negative values become positive before the logical shift. Complement
        // them again afterwards to restore the replicated sign bits.
        var sign = new VLong(Vector.LessThan(value.V, Vector<long>.Zero));
        return ShiftRightLogicalVariable(value ^ sign, counts) ^ sign;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static VLong Min(VLong a, VLong b) => new(Vector.Min(a.V, b.V));
    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static VLong Max(VLong a, VLong b) => new(Vector.Max(a.V, b.V));
    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static VLong Abs(VLong a) => new(Vector.Abs(a.V));

    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static VMaskD operator <(VLong a, VLong b) => new(Vector.LessThan(a.V, b.V));
    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static VMaskD operator >(VLong a, VLong b) => new(Vector.GreaterThan(a.V, b.V));
    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static VMaskD operator <=(VLong a, VLong b) => new(Vector.LessThanOrEqual(a.V, b.V));
    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static VMaskD operator >=(VLong a, VLong b) => new(Vector.GreaterThanOrEqual(a.V, b.V));
    public static VMaskD Eq(VLong a, VLong b) => new(Vector.Equals(a.V, b.V));
    public static VMaskD Neq(VLong a, VLong b) => new(~Vector.Equals(a.V, b.V));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static VLong Select(VMaskD mask, VLong ifTrue, VLong ifFalse)
        => new(Vector.ConditionalSelect(mask.Bits, ifTrue.V, ifFalse.V));

    /// <summary>
    /// Masked assignment: returns <c>mask ? newValue : current</c>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public VLong Blend(VMaskD mask, VLong newValue) => Select(mask, newValue, this);

    /// <summary>
    /// Per-lane truncation of doubles to 64-bit indices.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static VLong FromDoubleTruncate(VDouble d) => new(Vector.ConvertToInt64(d.V));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public VDouble ToDouble() => new(Vector.ConvertToDouble(V));

    public bool Equals(VLong other) => V.Equals(other.V);
    public override bool Equals(object? obj) => obj is VLong l && Equals(l);
    public override int GetHashCode() => V.GetHashCode();
    public override string ToString() => V.ToString();

    public static bool operator ==(VLong left, VLong right)
    {
        return left.Equals(right);
    }

    public static bool operator !=(VLong left, VLong right)
    {
        return !(left == right);
    }
}
