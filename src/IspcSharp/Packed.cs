using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace IspcSharp;

public static partial class Memory
{
    // Build only on the eight-lane path. Pack permutes active values to the front,
    // expand maps each active lane back to its rank in that dense prefix.
    private static class Permutations
    {
        internal static readonly Vector256<int>[] Pack = Build(expand: false);
        internal static readonly Vector256<int>[] Expand = Build(expand: true);

        private static Vector256<int>[] Build(bool expand)
        {
            var table = new Vector256<int>[256];
            for (int bits = 1; bits < table.Length; bits++)
            {
                int rank = 0;
                foreach (int lane in new ActiveLanes((ulong)bits))
                {
                    table[bits] = expand ? table[bits].WithElement(lane, rank) : table[bits].WithElement(rank, lane);
                    rank++;
                }
            }

            return table;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<int> PrefixMask(int count)
        => Vector256.GreaterThan(Vector256.Create(count), Vector256.Create(0, 1, 2, 3, 4, 5, 6, 7));

    /// <summary>Write exactly the selected elements in lane order and return the count.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int PackedStoreActive(Span<float> destination, int offset, VFloat values, VMask mask)
        => PackedStoreActive(MemoryMarshal.Cast<float, int>(destination), offset, new VInt(Vector.AsVectorInt32(values.V)), mask);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static unsafe int PackedStoreActive(Span<int> destination, int offset, VInt values, VMask mask)
    {
        ulong bits = mask.ToBitmask();
        if (bits == (1UL << VInt.LaneCount) - 1)
        {
            values.V.CopyTo(destination.Slice(offset, VInt.LaneCount));
            return VInt.LaneCount;
        }

        if (bits == 0)
            return 0;

        int count = BitOperations.PopCount(bits);
        var prefix = destination.Slice(offset, count);
        if (count == 1)
        {
            prefix[0] = values.V[BitOperations.TrailingZeroCount(bits)];
        }
        else if (Avx2.IsSupported && VInt.LaneCount == 8)
        {
            var packed = Avx2.PermuteVar8x32(values.V.AsVector256(), Permutations.Pack[bits]);
            fixed (int* ptr = prefix)
                Avx2.MaskStore(ptr, PrefixMask(count), packed);
        }
        else
        {
            int i = 0;
            foreach (int lane in new ActiveLanes(bits))
                prefix[i++] = values.V[lane];
        }

        return count;
    }

    /// <summary>Read CountActive consecutive values into selected lanes. Inactive lanes are zero.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static VFloat PackedLoadActive(ReadOnlySpan<float> source, int offset, VMask mask)
        => new(Vector.AsVectorSingle(PackedLoadActive(MemoryMarshal.Cast<float, int>(source), offset, mask).V));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static unsafe VInt PackedLoadActive(ReadOnlySpan<int> source, int offset, VMask mask)
    {
        ulong bits = mask.ToBitmask();
        if (bits == 0)
            return VInt.Zero;
        int count = BitOperations.PopCount(bits);
        var prefix = source.Slice(offset, count);
        if (count == VInt.LaneCount)
            return new VInt(new Vector<int>(prefix));
        if (Avx2.IsSupported && VInt.LaneCount == 8)
        {
            fixed (int* ptr = prefix)
            {
                var packed = Avx2.MaskLoad(ptr, PrefixMask(count));
                return new VInt(Avx2.PermuteVar8x32(packed, Permutations.Expand[bits]).AsVector() & mask.Bits);
            }
        }

        Span<int> lanes = stackalloc int[VInt.LaneCount];
        lanes.Clear();
        int i = 0;
        foreach (int lane in new ActiveLanes(bits))
            lanes[lane] = prefix[i++];
        return new VInt(new Vector<int>(lanes));
    }
}
