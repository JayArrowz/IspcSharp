using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;

namespace IspcSharp;

/// <summary>Integer lane operations used by generated unsigned kernels.</summary>
public static class UnsignedLanes
{
    public static Vector<T> Index<T>(int start) where T : unmanaged, IBinaryInteger<T>
    {
#if NET9_0_OR_GREATER
        return Vector<T>.Indices + new Vector<T>(T.CreateTruncating(start));
#else
        Span<T> lanes = stackalloc T[Vector<T>.Count];
        for (int i = 0; i < lanes.Length; i++)
            lanes[i] = T.CreateTruncating(start + i);
        return new(lanes);
#endif
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<T> Load<T>(ReadOnlySpan<T> source, int start, Vector<T> active)
        where T : unmanaged, IBinaryInteger<T>
    {
        if (start >= 0 && start <= source.Length - Vector<T>.Count)
            return new Vector<T>(source[start..]);
        return Gather(source, Index<T>(start), active);
    }

    public static Vector<T> Gather<T>(ReadOnlySpan<T> source, Vector<T> indices, Vector<T> active)
        where T : unmanaged, IBinaryInteger<T>
    {
        Span<T> lanes = stackalloc T[Vector<T>.Count];
        for (int i = 0; i < lanes.Length; i++)
            lanes[i] = active[i] == T.Zero ? T.Zero : source[int.CreateChecked(indices[i])];
        return new(lanes);
    }

    public static void Scatter<T>(Span<T> destination, Vector<T> indices, Vector<T> values, Vector<T> active)
        where T : unmanaged, IBinaryInteger<T>
    {
        for (int i = 0; i < Vector<T>.Count; i++)
        {
            if (active[i] != T.Zero)
                destination[int.CreateChecked(indices[i])] = values[i];
        }
    }

    // C# promotes ushort intermediates to int. Access only one int-width group
    // so evaluating a comparison or division never drops the high bits.
    public static Vector<int> Load16(ReadOnlySpan<ushort> source, int index, Vector<int> active)
    {
        if (index >= 0 && index <= source.Length - Vector<int>.Count)
            return Load16(source, index);
        Span<int> values = stackalloc int[Vector<int>.Count];
        for (int i = 0; i < values.Length; i++)
            values[i] = active[i] == 0 ? 0 : source[index + i];
        return new(values);
    }

    public static void Store16(Span<ushort> output, int index, Vector<int> values, Vector<int> active)
    {
        for (int i = 0; i < Vector<int>.Count; i++)
        {
            if (active[i] != 0)
                output[index + i] = (ushort)values[i];
        }
    }

    public static Vector<int> Load16(ReadOnlySpan<ushort> source, int index)
    {
        var data = source.Slice(index, Vector<int>.Count);
        Vector<ushort> packed = default;
        data.CopyTo(MemoryMarshal.Cast<Vector<ushort>, ushort>(
            MemoryMarshal.CreateSpan(ref packed, 1)));
        return Vector.AsVectorInt32(Vector.WidenLower(packed));
    }

    public static void Store16(Span<ushort> output, int index, Vector<int> values)
    {
        var packed = Vector.Narrow(Vector.AsVectorUInt32(values), Vector<uint>.Zero);
        MemoryMarshal.Cast<Vector<ushort>, ushort>(
            MemoryMarshal.CreateSpan(ref packed, 1))[..Vector<int>.Count].CopyTo(output[index..]);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<T> Shift<T>(Vector<T> value, Vector<T> amount, bool left) where T : unmanaged, IBinaryInteger<T>
    {
        // C# reduces shift counts modulo the bit width, including negative counts.
        if (Avx2.IsSupported && Vector<byte>.Count == 32)
        {
            if (typeof(T) == typeof(uint))
            {
                var x = value.AsVector256().AsUInt32();
                var n = amount.AsVector256().AsUInt32() & Vector256.Create(31u);
                return Vector.As<uint, T>((left ? Avx2.ShiftLeftLogicalVariable(x, n) : Avx2.ShiftRightLogicalVariable(x, n)).AsVector());
            }

            if (typeof(T) == typeof(ulong))
            {
                var x = value.AsVector256().AsUInt64();
                var n = amount.AsVector256().AsUInt64() & Vector256.Create(63UL);
                return Vector.As<ulong, T>((left ? Avx2.ShiftLeftLogicalVariable(x, n) : Avx2.ShiftRightLogicalVariable(x, n)).AsVector());
            }
        }

        if (typeof(T) == typeof(ulong))
        {
            if (Avx512F.IsSupported && Vector<ulong>.Count == 8)
            {
                var x = value.AsVector512().AsUInt64();
                var n = amount.AsVector512().AsUInt64() & Vector512.Create(63UL);
                return Vector.As<ulong, T>((left ? Avx512F.ShiftLeftLogicalVariable(x, n) : Avx512F.ShiftRightLogicalVariable(x, n)).AsVector());
            }

            if (Vector<ulong>.Count == 2)
            {
                var x = value.AsVector128().AsUInt64();
                var n = amount.AsVector128().AsUInt64() & Vector128.Create(63UL);
                if (AdvSimd.Arm64.IsSupported)
                    return Vector.As<ulong, T>(AdvSimd.ShiftLogical(x, left ? n.AsInt64() : -n.AsInt64()).AsVector());
                if (Avx2.IsSupported)
                    return Vector.As<ulong, T>((left ? Avx2.ShiftLeftLogicalVariable(x, n) : Avx2.ShiftRightLogicalVariable(x, n)).AsVector());
            }
        }

        Span<T> result = stackalloc T[Vector<T>.Count];
        for (int i = 0; i < result.Length; i++)
        {
            int n = int.CreateTruncating(amount[i]);
            result[i] = left ? value[i] << n : value[i] >> n;
        }

        return new(result);
    }

    public static T Sum<T>(Vector<T> values) where T : unmanaged, IBinaryInteger<T> => Vector.Sum(values);

    public static T Min<T>(Vector<T> values) where T : unmanaged, IBinaryInteger<T>
    {
        var result = values[0];
        for (int i = 1; i < Vector<T>.Count; i++)
            result = T.Min(result, values[i]);
        return result;
    }

    public static T Max<T>(Vector<T> values) where T : unmanaged, IBinaryInteger<T>
    {
        var result = values[0];
        for (int i = 1; i < Vector<T>.Count; i++)
            result = T.Max(result, values[i]);
        return result;
    }
}
