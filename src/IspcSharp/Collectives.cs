using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace IspcSharp;

public static partial class Reduce
{
    public static bool Equal(VInt value) => Equal(value, out _);
    public static bool Equal(VInt value, VMask mask) => Equal(value, mask, out _);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static bool Equal(VInt value, out int shared)
    {
        shared = value.V[0];
        return Vector.EqualsAll(value.V, new Vector<int>(shared));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static bool Equal(VInt value, VMask mask, out int shared)
    {
        ulong bits = mask.ToBitmask();
        shared = bits == 0 ? default : value.V[BitOperations.TrailingZeroCount(bits)];
        return bits != 0 && (VInt.Eq(value, shared) | !mask).AllActive();
    }

    public static bool Equal(VFloat value) => Equal(value, out _);
    public static bool Equal(VFloat value, VMask mask) => Equal(value, mask, out _);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static bool Equal(VFloat value, out float shared)
    {
        shared = value.V[0];
        return Vector.EqualsAll(value.V, new Vector<float>(shared));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static bool Equal(VFloat value, VMask mask, out float shared)
    {
        ulong bits = mask.ToBitmask();
        shared = bits == 0 ? default : value.V[BitOperations.TrailingZeroCount(bits)];
        return bits != 0 && (VFloat.Eq(value, shared) | !mask).AllActive();
    }

    public static bool Equal(VLong value) => Equal(value, out _);
    public static bool Equal(VLong value, VMaskD mask) => Equal(value, mask, out _);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static bool Equal(VLong value, out long shared)
    {
        shared = value.V[0];
        return Vector.EqualsAll(value.V, new Vector<long>(shared));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static bool Equal(VLong value, VMaskD mask, out long shared)
    {
        ulong bits = mask.ToBitmask();
        shared = bits == 0 ? default : value.V[BitOperations.TrailingZeroCount(bits)];
        return bits != 0 && (VLong.Eq(value, shared) | !mask).AllActive();
    }

    public static bool Equal(VDouble value) => Equal(value, out _);
    public static bool Equal(VDouble value, VMaskD mask) => Equal(value, mask, out _);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static bool Equal(VDouble value, out double shared)
    {
        shared = value.V[0];
        return Vector.EqualsAll(value.V, new Vector<double>(shared));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static bool Equal(VDouble value, VMaskD mask, out double shared)
    {
        ulong bits = mask.ToBitmask();
        shared = bits == 0 ? default : value.V[BitOperations.TrailingZeroCount(bits)];
        return bits != 0 && (VDouble.Eq(value, shared) | !mask).AllActive();
    }

    public static bool Equal(VByte value) => Equal(value, out _);
    public static bool Equal(VByte value, VMaskB mask) => Equal(value, mask, out _);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static bool Equal(VByte value, out byte shared)
    {
        shared = value.V[0];
        return Vector.EqualsAll(value.V, new Vector<byte>(shared));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static bool Equal(VByte value, VMaskB mask, out byte shared)
    {
        ulong bits = mask.ToBitmask();
        shared = bits == 0 ? default : value.V[BitOperations.TrailingZeroCount(bits)];
        return bits != 0 && (VByte.Eq(value, shared) | !mask).AllActive();
    }

    public static bool Equal(VShort value) => Equal(value, out _);
    public static bool Equal(VShort value, VMaskS mask) => Equal(value, mask, out _);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static bool Equal(VShort value, out short shared)
    {
        shared = value.V[0];
        return Vector.EqualsAll(value.V, new Vector<short>(shared));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static bool Equal(VShort value, VMaskS mask, out short shared)
    {
        ulong bits = mask.ToBitmask();
        shared = bits == 0 ? default : value.V[BitOperations.TrailingZeroCount(bits)];
        return bits != 0 && (VShort.Eq(value, shared) | !mask).AllActive();
    }
}

public static partial class Memory
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static unsafe VInt GatherCoherent(System.ReadOnlySpan<int> source, VInt indices)
    {
        if (Reduce.Equal(indices, out int index))
            return new VInt(source[index]);

        // This overload has no inactive lanes. Keep the checked full-width
        // gather inline so a failed coherence test doesn't spill the gang.
        if (Avx2.IsSupported && VInt.LaneCount == 8)
        {
            CheckGatherIndices(indices, VMask.All, source.Length);
            fixed (int* ptr = source)
                return new VInt(Avx2.GatherVector256(ptr, indices.V.AsVector256(), 4).AsVector());
        }

        return Gather(source, indices, VMask.All);
    }

    public static VInt GatherCoherent(System.ReadOnlySpan<int> source, VInt indices, VMask mask, int fallback = 0)
        => Reduce.Equal(indices, mask, out int index)
            ? VInt.Select(mask, source[index], fallback) : Gather(source, indices, mask, fallback);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static unsafe VFloat GatherCoherent(System.ReadOnlySpan<float> source, VInt indices)
    {
        if (Reduce.Equal(indices, out int index))
            return new VFloat(source[index]);

        // This overload has no inactive lanes. Keep the checked full-width
        // gather inline so a failed coherence test doesn't spill the gang.
        if (Avx2.IsSupported && VInt.LaneCount == 8)
        {
            CheckGatherIndices(indices, VMask.All, source.Length);
            fixed (float* ptr = source)
                return new VFloat(Avx2.GatherVector256(ptr, indices.V.AsVector256(), 4).AsVector());
        }

        return Gather(source, indices, VMask.All);
    }

    public static VFloat GatherCoherent(System.ReadOnlySpan<float> source, VInt indices, VMask mask, float fallback = 0)
        => Reduce.Equal(indices, mask, out int index)
            ? VFloat.Select(mask, source[index], fallback) : Gather(source, indices, mask, fallback);
}

public static partial class Lanes
{
    // The two shuffles have disjoint non-zero lanes, including for invalid indices.
    public static VInt Shuffle(VInt a, VInt b, VInt indices)
        => Shuffle(a, indices) | Shuffle(b, indices - VInt.LaneCount);

    public static VFloat Shuffle(VFloat a, VFloat b, VInt indices)
        => new(Vector.AsVectorSingle(Shuffle(new VInt(Vector.AsVectorInt32(a.V)),
            new VInt(Vector.AsVectorInt32(b.V)), indices).V));

    public static VShort Shuffle(VShort a, VShort b, VShort indices)
        => Shuffle(a, indices) | Shuffle(b, indices - (short)VShort.LaneCount);

    public static VByte Shuffle(VByte a, VByte b, VByte indices)
        => Shuffle(a, indices) | Shuffle(b, indices - (byte)VByte.LaneCount);

    public static VInt ExclusiveScanAdd(VInt value, VMask mask)
        => ExclusiveScanAdd(VInt.Select(mask, value, VInt.Zero));

    public static VInt ExclusiveScanAdd(VInt value)
    {
        for (int step = 1; step < VInt.LaneCount; step *= 2)
            value += ShiftLanes(value, -step);
        return ShiftLanes(value, -1);
    }

    public static VFloat ExclusiveScanAdd(VFloat value, VMask mask)
        => ExclusiveScanAdd(VFloat.Select(mask, value, VFloat.Zero));

    public static VFloat ExclusiveScanAdd(VFloat value)
    {
        for (int step = 1; step < VFloat.LaneCount; step *= 2)
            value += ShiftLanes(value, -step);
        return ShiftLanes(value, -1);
    }

    public static VInt ExclusiveScanOr(VInt value, VMask mask)
        => ExclusiveScanOr(VInt.Select(mask, value, VInt.Zero));

    public static VInt ExclusiveScanOr(VInt value)
    {
        for (int step = 1; step < VInt.LaneCount; step *= 2)
            value |= ShiftLanes(value, -step);
        return ShiftLanes(value, -1);
    }

    public static VInt ExclusiveScanAnd(VInt value, VMask mask)
        => ExclusiveScanAnd(VInt.Select(mask, value, -1));

    public static VInt ExclusiveScanAnd(VInt value)
    {
        for (int step = 1; step < VInt.LaneCount; step *= 2)
            value &= ~ShiftLanes(~value, -step);
        return ~ShiftLanes(~value, -1);
    }
}
