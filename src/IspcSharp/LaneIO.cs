using System;
using System.Diagnostics.CodeAnalysis;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace IspcSharp;

/// <summary>
/// Shared contiguous load/store plumbing for the lane types. A gang access is validated with
/// one range check (does a whole gang fit at this offset?) and then read or written directly,
/// instead of slicing a span and letting the <see cref="Vector{T}"/> constructor check it again.
/// </summary>
internal static class LaneIO
{
    /// <summary>
    /// True when a full gang fits in a buffer of <paramref name="length"/> elements at
    /// <paramref name="offset"/>. A negative offset fails too (it becomes a huge unsigned value).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static bool Fits<T>(int length, int offset)
        where T : struct
        => (ulong)(uint)offset + (uint)Vector<T>.Count <= (uint)length;

    /// <summary>
    /// True when <paramref name="count"/> elements fit at <paramref name="offset"/> (for accesses
    /// whose element count is not the buffer type's own gang width, e.g. bytes at int-gang width).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static bool Fits(int length, int offset, int count)
        => (ulong)(uint)offset + (uint)count <= (uint)length;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static unsafe void StoreNonTemporal<T>(Vector<T> value, Span<T> destination, int offset)
        where T : unmanaged
    {
        if (!Fits<T>(destination.Length, offset))
            ThrowGangOutOfRange();

        // Check the actual address while pinned. A GC can move an aligned
        // buffer between the loop prologue and a later store.
        fixed (T* start = destination)
        {
            var address = start + offset;
            if (((nuint)address & (nuint)(Vector<byte>.Count - 1)) == 0)
                value.StoreAlignedNonTemporal(address);
            else
                value.Store(address);
        }
    }

    // Long shuffles and rotations use the same offset for both arrays. A
    // signed check lets the AVX2 JIT reuse the sign test across the accesses.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static bool LongArrayFits(int length, int offset)
        => SimdDispatch.Avx2Gang()
            ? offset >= 0 && offset <= length - Vector<long>.Count
            : Fits<long>(length, offset);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<long> Load(long[] source, int offset)
    {
        if (!LongArrayFits(source.Length, offset))
            ThrowGangOutOfRange();
        return Vector.LoadUnsafe(ref MemoryMarshal.GetArrayDataReference(source), (uint)offset);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void Store(Vector<long> value, long[] destination, int offset)
    {
        if (!LongArrayFits(destination.Length, offset))
            ThrowGangOutOfRange();
        value.StoreUnsafe(ref MemoryMarshal.GetArrayDataReference(destination), (uint)offset);
    }

    /// <summary>
    /// Array flavour of <see cref="Load{T}(ReadOnlySpan{T}, int)"/>: a kernel that was handed an
    /// array reads its length and data directly, instead of building a span (null test, pointer,
    /// length) again on every gang.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<T> Load<T>(T[] source, int offset)
        where T : struct
    {
        if (!Fits<T>(source.Length, offset))
            ThrowGangOutOfRange();
        return Vector.LoadUnsafe(ref MemoryMarshal.GetArrayDataReference(source), (uint)offset);
    }

    /// <inheritdoc cref="Load{T}(T[], int)"/>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void Store<T>(Vector<T> value, T[] destination, int offset)
        where T : struct
    {
        if (!Fits<T>(destination.Length, offset))
            ThrowGangOutOfRange();
        value.StoreUnsafe(ref MemoryMarshal.GetArrayDataReference(destination), (uint)offset);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<T> Load<T>(ReadOnlySpan<T> source, int offset)
        where T : struct
    {
        if (!Fits<T>(source.Length, offset))
            ThrowGangOutOfRange();
        return Vector.LoadUnsafe(ref MemoryMarshal.GetReference(source), (uint)offset);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void Store<T>(Vector<T> value, Span<T> destination, int offset)
        where T : struct
    {
        if (!Fits<T>(destination.Length, offset))
            ThrowGangOutOfRange();
        value.StoreUnsafe(ref MemoryMarshal.GetReference(destination), (uint)offset);
    }

    /// <summary>Caller has already established <see cref="Fits{T}"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<T> LoadUnchecked<T>(ReadOnlySpan<T> source, int offset)
        where T : struct
        => Vector.LoadUnsafe(ref MemoryMarshal.GetReference(source), (uint)offset);

    /// <summary>Caller has already established <see cref="Fits{T}"/>.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static void StoreUnchecked<T>(Vector<T> value, Span<T> destination, int offset)
        where T : struct
        => value.StoreUnsafe(ref MemoryMarshal.GetReference(destination), (uint)offset);

    /// <summary>
    /// Per-lane masked load for partial gangs: lanes in <paramref name="activeBits"/> that fall
    /// inside the buffer are read, every other lane takes <paramref name="fallback"/>.
    /// </summary>
    [MethodImpl(MethodImplOptions.NoInlining)]
    public static Vector<T> LoadMaskedSlow<T>(ReadOnlySpan<T> source, int offset, ulong activeBits, T fallback)
        where T : unmanaged
    {
        Span<T> tmp = stackalloc T[Vector<T>.Count];
        tmp.Fill(fallback);
        for (ulong bits = activeBits; bits != 0; bits &= bits - 1)
        {
            int l = BitOperations.TrailingZeroCount(bits);
            int idx = offset + l;
            if (idx < source.Length)
                tmp[l] = source[idx];
        }

        return new Vector<T>(tmp);
    }

    /// <summary>
    /// Per-lane masked store for partial gangs: lanes in <paramref name="activeBits"/> that fall
    /// inside the buffer are written, nothing else is touched.
    /// </summary>
    [MethodImpl(MethodImplOptions.NoInlining)]
    public static void StoreMaskedSlow<T>(Vector<T> value, Span<T> destination, int offset, ulong activeBits)
        where T : unmanaged
    {
        Span<T> tmp = stackalloc T[Vector<T>.Count];
        value.CopyTo(tmp);
        for (ulong bits = activeBits; bits != 0; bits &= bits - 1)
        {
            int l = BitOperations.TrailingZeroCount(bits);
            int idx = offset + l;
            if (idx < destination.Length)
                destination[idx] = tmp[l];
        }
    }

    [DoesNotReturn]
    public static void ThrowGangOutOfRange()
        => throw new ArgumentOutOfRangeException("offset", "A full gang does not fit in the buffer at this offset.");
}
