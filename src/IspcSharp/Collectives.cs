using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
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
    /// <summary>Process full gangs of a direct lookup and return the first unprocessed index.</summary>
    public static int Gather(ReadOnlySpan<float> source, ReadOnlySpan<int> keys, Span<float> output,
        int start, int end) => Lookup(MemoryMarshal.Cast<float, int>(source), keys,
            MemoryMarshal.Cast<float, int>(output), start, end, coherent: false);

    /// <inheritdoc cref="Gather(ReadOnlySpan{float}, ReadOnlySpan{int}, Span{float}, int, int)"/>
    public static int Gather(ReadOnlySpan<int> source, ReadOnlySpan<int> keys, Span<int> output,
        int start, int end) => Lookup(source, keys, output, start, end, coherent: false);

    /// <inheritdoc cref="Gather(ReadOnlySpan{float}, ReadOnlySpan{int}, Span{float}, int, int)"/>
    public static int GatherCoherent(ReadOnlySpan<float> source, ReadOnlySpan<int> keys, Span<float> output,
        int start, int end) => Lookup(MemoryMarshal.Cast<float, int>(source), keys,
            MemoryMarshal.Cast<float, int>(output), start, end, coherent: true);

    /// <inheritdoc cref="Gather(ReadOnlySpan{float}, ReadOnlySpan{int}, Span{float}, int, int)"/>
    public static int GatherCoherent(ReadOnlySpan<int> source, ReadOnlySpan<int> keys, Span<int> output,
        int start, int end) => Lookup(source, keys, output, start, end, coherent: true);

    private static unsafe int Lookup(ReadOnlySpan<int> source, ReadOnlySpan<int> keys, Span<int> output,
        int start, int end, bool coherent)
    {
        // The generated checked loop handles short, invalid and overlapping ranges.
        if (start < 0 || end <= start || end > keys.Length || end > output.Length ||
            end - start < 256 || keys.Overlaps(output) || source.Overlaps(output))
        {
            return start;
        }

        int width = VInt.LaneCount;
        end -= (end - start) % width;
        ref int input = ref MemoryMarshal.GetReference(keys);
        ref int dest = ref MemoryMarshal.GetReference(output);
        int i = start;
        while (i < end)
        {
            int stop = i + Math.Min(32768, end - i);
            if (coherent && MostlyShared(keys, i, stop))
            {
                fixed (int* ptr = source)
                {
                    for (; i < stop; i += width)
                    {
                        var k = new VInt(Vector.LoadUnsafe(ref input, (uint)i));
                        Vector<int> values;
                        if (Reduce.Equal(k, out int key))
                        {
                            values = new Vector<int>(source[key]);
                        }
                        else if (Avx2.IsSupported && width == 8)
                        {
                            CheckGatherIndices(k, VMask.All, source.Length);
                            values = Avx2.GatherVector256(ptr, k.V.AsVector256(), 4).AsVector();
                        }
                        else
                        {
                            values = Gather(source, k).V;
                        }

                        Vector.StoreUnsafe(values, ref dest, (uint)i);
                    }
                }
            }
            else
            {
                // Independent reads expose memory parallelism on large tables.
                // Only sequential accesses have been validated above. Every
                // indirect access still uses the span's own bounds check.
                for (; i < stop; i += 4)
                {
                    int a = source[Unsafe.Add(ref input, i)];
                    int b = source[Unsafe.Add(ref input, i + 1)];
                    int c = source[Unsafe.Add(ref input, i + 2)];
                    int d = source[Unsafe.Add(ref input, i + 3)];
                    Vector128.Create(a, b, c, d).StoreUnsafe(ref dest, (uint)i);
                }
            }
        }

        return i;
    }

    private static bool MostlyShared(ReadOnlySpan<int> keys, int start, int stop)
    {
        // Sampling only selects a loop. Every broadcast verifies every key.
        int width = VInt.LaneCount;
        int groups = Math.Min(128, (stop - start) / width);
        int changes = 0;
        for (int j = 0; j < groups; j++)
        {
            int i = start + (j * width);
            changes += keys[i] != keys[i + width - 1] ? 1 : 0;
        }

        // Four lanes save fewer loads per broadcast. Favor independent
        // reads unless virtually every group shares a key.
        return changes <= (width == 4 ? groups / 32 : groups / 6);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static VInt GatherCoherent(ReadOnlySpan<int> source, VInt indices)
        => Reduce.Equal(indices, out int index) ? new VInt(source[index]) : Gather(source, indices);

    public static VInt GatherCoherent(ReadOnlySpan<int> source, VInt indices, VMask mask, int fallback = 0)
        => Reduce.Equal(indices, mask, out int index)
            ? VInt.Select(mask, source[index], fallback) : Gather(source, indices, mask, fallback);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static VFloat GatherCoherent(ReadOnlySpan<float> source, VInt indices)
        => Reduce.Equal(indices, out int index) ? new VFloat(source[index]) : Gather(source, indices);

    public static VFloat GatherCoherent(ReadOnlySpan<float> source, VInt indices, VMask mask, float fallback = 0)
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
