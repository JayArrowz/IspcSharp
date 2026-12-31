using System;
using System.Numerics;
using System.Runtime.CompilerServices;
#if !NET9_0_OR_GREATER
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;
#endif

namespace IspcSharp;

/// <summary>
/// 64-bit-lane execution mask for <see cref="VDouble"/> (lanes are long: -1 active, 0 inactive).
/// </summary>
[method: MethodImpl(MethodImplOptions.AggressiveInlining)]
public readonly struct VMaskD(Vector<long> bits) : IEquatable<VMaskD>
{
    public readonly Vector<long> Bits = bits;

    public static int LaneCount => Vector<long>.Count;
    public static VMaskD All => new(Vector.Equals(Vector<long>.Zero, Vector<long>.Zero));
    public static VMaskD None => new(Vector<long>.Zero);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static VMaskD FirstN(int count)
        => new(Vector.LessThan(VLong.ProgramIndex.V, new Vector<long>(count)));   // lane l active iff l < count

    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static VMaskD operator &(VMaskD a, VMaskD b) => new(a.Bits & b.Bits);
    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static VMaskD operator |(VMaskD a, VMaskD b) => new(a.Bits | b.Bits);
    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static VMaskD operator !(VMaskD a) => new(~a.Bits);
    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static VMaskD operator ~(VMaskD a) => new(~a.Bits);
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static VMaskD AndNot(VMaskD a, VMaskD b) => new(Vector.AndNot(a.Bits, b.Bits));

    /// <summary>
    /// Widen a float-gang mask into its two double-gang halves (cross-gang-width bridge).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static (VMaskD Lower, VMaskD Upper) Widen(VMask mask)
    {
        Vector.Widen(mask.Bits, out var lo, out var hi);
        return (new VMaskD(lo), new VMaskD(hi));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public bool Any() => !Vector.EqualsAll(Bits, Vector<long>.Zero);
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public bool AllActive() => !Vector.EqualsAny(Bits, Vector<long>.Zero);
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public bool NoneActive() => Vector.EqualsAll(Bits, Vector<long>.Zero);

    /// <summary>
    /// ISPC's <c>lanemask()</c>: bit <c>l</c> is set when lane <c>l</c> is active. One
    /// <c>movmsk</c>-class instruction. Mirrors <see cref="VMask.ToBitmask"/> at 64-bit-lane width.
    ///
    /// Once the mask is an integer you can <c>TrailingZeroCount</c> it to walk active lanes one
    /// at a time, <c>PopCount</c> it for a compaction offset, or test it against a constant.
    /// Prefer <see cref="Any"/>/<see cref="AllActive"/> for a plain branch; reach for this when
    /// you need lane <i>positions</i>.
    /// </summary>
    /// <summary>
    /// Number of active lanes, ISPC's popcnt(lanemask()).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public int CountActive() => System.Numerics.BitOperations.PopCount(ToBitmask());

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public ulong ToBitmask() => LaneBits.ToBitmask(Bits);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public bool IsLaneActive(int lane) => Bits[lane] != 0;

    public bool Equals(VMaskD other) => Bits.Equals(other.Bits);
    public override bool Equals(object? obj) => obj is VMaskD m && Equals(m);
    public override int GetHashCode() => Bits.GetHashCode();

    public static bool operator ==(VMaskD left, VMaskD right)
    {
        return left.Equals(right);
    }

    public static bool operator !=(VMaskD left, VMaskD right)
    {
        return !(left == right);
    }
}

/// <summary>
/// A "varying double", one double per SIMD lane (half the lane count of <see cref="VFloat"/>:
/// AVX2 = 4 doubles, AVX-512 = 8). Use for kernels where float precision drifts (long
/// accumulations, geometric predicates). Sqrt/Abs/Min/Max are hardware ops; transcendentals
/// (Sin/Cos/Exp/Log/Pow/Tanh/...) live in <see cref="VectorMath"/> as VDouble overloads.
/// </summary>
public readonly struct VDouble : IEquatable<VDouble>
{
    public readonly Vector<double> V;

    public static int LaneCount => Vector<double>.Count;
    public static VDouble Zero => new(Vector<double>.Zero);
    public static VDouble One => new(Vector<double>.One);

    private static readonly Vector<double> LaneIndex = CreateLaneIndex();
    private static Vector<double> CreateLaneIndex()
    {
        Span<double> tmp = stackalloc double[Vector<double>.Count];
        for (int i = 0; i < tmp.Length; i++)
            tmp[i] = i;
        return new Vector<double>(tmp);
    }

    /// <summary>
    /// {0, 1, 2, ... LaneCount-1}, ISPC's <c>programIndex</c> for double gangs.
    /// </summary>
    public static VDouble ProgramIndex => new(LaneIndex);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public VDouble(Vector<double> v) => V = v;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public VDouble(double uniform) => V = new Vector<double>(uniform);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static VDouble Load(ReadOnlySpan<double> source, int offset = 0)
        => new(LaneIO.Load(source, offset));

    /// <summary>
    /// Contiguous load of LaneCount elements from an array (same as the span overload, without
    /// rebuilding a span on every call).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static VDouble Load(double[] source, int offset) => new(LaneIO.Load(source, offset));

    /// <summary>
    /// Contiguous store of LaneCount elements into an array.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public void Store(double[] destination, int offset) => LaneIO.Store(V, destination, offset);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static VDouble LoadMasked(ReadOnlySpan<double> source, int offset, VMaskD mask, double fallback = 0d)
        // A full gang that fits is one plain load; the per-lane path is only for real tails.
        => mask.AllActive() && LaneIO.Fits<double>(source.Length, offset)
            ? new(LaneIO.LoadUnchecked(source, offset))
            : new(LaneIO.LoadMaskedSlow(source, offset, mask.ToBitmask(), fallback));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public void Store(Span<double> destination, int offset = 0) => LaneIO.Store(V, destination, offset);

    /// <summary>
    /// Non-temporal (streaming) store when the target is aligned, else an ordinary store.
    /// Weakly ordered, pair with <see cref="Memory.StoreFence"/>. See <see cref="SpmdAttribute.Streaming"/>.
    /// </summary>
    public void StoreNonTemporal(Span<double> destination, int offset = 0)
        => LaneIO.StoreNonTemporal(V, destination, offset);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public void StoreMasked(Span<double> destination, int offset, VMaskD mask)
    {
        // A full gang that fits is one plain store; the per-lane path is only for real tails.
        if (mask.AllActive() && LaneIO.Fits<double>(destination.Length, offset))
            LaneIO.StoreUnchecked(V, destination, offset);
        else
            LaneIO.StoreMaskedSlow(V, destination, offset, mask.ToBitmask());
    }

    public double GetLane(int lane) => V[lane];

    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static VDouble operator +(VDouble a, VDouble b) => new(a.V + b.V);
    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static VDouble operator -(VDouble a, VDouble b) => new(a.V - b.V);
    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static VDouble operator *(VDouble a, VDouble b) => new(a.V * b.V);
    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static VDouble operator /(VDouble a, VDouble b) => new(a.V / b.V);
    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static VDouble operator -(VDouble a) => new(-a.V);
    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static VDouble operator *(VDouble a, double b) => new(a.V * b);
    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static VDouble operator *(double a, VDouble b) => b * a;
    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static VDouble operator +(VDouble a, double b) => new(a.V + new Vector<double>(b));
    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static VDouble operator -(VDouble a, double b) => new(a.V - new Vector<double>(b));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static implicit operator VDouble(double uniform) => new(uniform);

    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static VMaskD operator <(VDouble a, VDouble b) => new(Vector.LessThan(a.V, b.V));
    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static VMaskD operator >(VDouble a, VDouble b) => new(Vector.GreaterThan(a.V, b.V));
    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static VMaskD operator <=(VDouble a, VDouble b) => new(Vector.LessThanOrEqual(a.V, b.V));
    [MethodImpl(MethodImplOptions.AggressiveInlining)] public static VMaskD operator >=(VDouble a, VDouble b) => new(Vector.GreaterThanOrEqual(a.V, b.V));
    public static VMaskD Eq(VDouble a, VDouble b) => new(Vector.Equals(a.V, b.V));
    public static VMaskD Neq(VDouble a, VDouble b) => new(~Vector.Equals(a.V, b.V));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static VDouble Select(VMaskD mask, VDouble ifTrue, VDouble ifFalse)
        => new(Vector.ConditionalSelect(mask.Bits, ifTrue.V, ifFalse.V));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public VDouble Blend(VMaskD mask, VDouble newValue) => Select(mask, newValue, this);

    /// <summary>
    /// Fused multiply-add: a*b + c. Uses hardware FMA (one instruction, one rounding)
    /// on net8.0+ when available (x86 FMA3 or ARM NEON); falls back to mul+add elsewhere.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static VDouble MulAdd(VDouble a, VDouble b, VDouble c)
#if NET9_0_OR_GREATER
        // On ARM64 even the software MultiplyAddEstimate can fuse the scalar lanes.
        => SimdDispatch.AcceleratesVector()
            ? new(Vector.MultiplyAddEstimate(a.V, b.V, c.V))
            : (a * b) + c;
#else
    {
        if (SimdDispatch.Avx512FGang())
            return new(Avx512F.FusedMultiplyAdd(a.V.AsVector512(), b.V.AsVector512(), c.V.AsVector512()).AsVector());
        if (SimdDispatch.FmaGang256())
            return new(Fma.MultiplyAdd(a.V.AsVector256(), b.V.AsVector256(), c.V.AsVector256()).AsVector());
        if (SimdDispatch.FmaGang128())
            return new(Fma.MultiplyAdd(a.V.AsVector128(), b.V.AsVector128(), c.V.AsVector128()).AsVector());
        if (SimdDispatch.AdvSimdArm64Gang())
            return new(AdvSimd.Arm64.FusedMultiplyAdd(c.V.AsVector128(), a.V.AsVector128(), b.V.AsVector128()).AsVector());
        return (a * b) + c;
    }
#endif

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static VDouble Sqrt(VDouble x) => new(Vector.SquareRoot(x.V));
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static VDouble Abs(VDouble x) => new(Vector.Abs(x.V));
#if NET9_0_OR_GREATER
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static VDouble Min(VDouble a, VDouble b) => new(Vector.Min(a.V, b.V));
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static VDouble Max(VDouble a, VDouble b) => new(Vector.Max(a.V, b.V));
#else
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static VDouble Min(VDouble a, VDouble b) => new(VectorMath.FloatingExtremum(a.V, b.V, false));
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static VDouble Max(VDouble a, VDouble b) => new(VectorMath.FloatingExtremum(a.V, b.V, true));
#endif

    /// <summary>
    /// Sum of all lanes.
    /// </summary>
    public static double ReduceAdd(VDouble v) => Vector.Dot(v.V, Vector<double>.One);

    /// <summary>
    /// Sum of active lanes only.
    /// </summary>
    public static double ReduceAdd(VDouble v, VMaskD mask) => ReduceAdd(Select(mask, v, Zero));

    public bool Equals(VDouble other) => V.Equals(other.V);
    public override bool Equals(object? obj) => obj is VDouble d && Equals(d);
    public override int GetHashCode() => V.GetHashCode();
    public override string ToString() => V.ToString();

    public static bool operator ==(VDouble left, VDouble right)
    {
        return left.Equals(right);
    }

    public static bool operator !=(VDouble left, VDouble right)
    {
        return !(left == right);
    }
}
