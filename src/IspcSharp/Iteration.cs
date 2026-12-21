using System;
using System.Collections.Generic;
using System.Numerics;
using System.Threading;

namespace IspcSharp;

public static partial class Spmd
{
    public static ActiveLanes ForeachActive(VMask mask) => new(mask.ToBitmask());
    public static ActiveLanes ForeachActive(VMaskD mask) => new(mask.ToBitmask());
    public static ActiveLanes ForeachActive(VMaskB mask) => new(mask.ToBitmask());
    public static ActiveLanes ForeachActive(VMaskS mask) => new(mask.ToBitmask());

    public static UniqueKeys ForeachUnique(VInt keys, VMask mask) => new(keys, mask);
    public static UniqueKeys ForeachUnique(VInt keys) => new(keys, VMask.All);

    /// <summary>Opt into testing for a common index before a vector gather.</summary>
    public static int CoherentIndex(int index) => index;

    /// <summary>Scalar reference traversal for compact SIMD tiles. Iterations must be independent.</summary>
    public static IEnumerable<(int X, int Y)> Range2DCompact(int width, int height) => Range2D(width, height);

    /// <summary>Invoke a kernel once per rectangular gang, masking the right and bottom edges.</summary>
    public static void Foreach2DCompact(int width, int height, Action<VInt, VInt, VMask> kernel)
    {
        if (width <= 0 || height <= 0)
            return;
        int strips = 1 + ((height - 1) / CompactHeight);
        int tiles = 1 + ((width - 1) / CompactWidth);
        for (int row = 0; row < strips; row++)
        {
            var y = CompactY + (row * CompactHeight);
            for (int tile = 0; tile < tiles; tile++)
            {
                var x = CompactX + (tile * CompactWidth);
                kernel(x, y, (x < width) & (y < height));
            }
        }
    }

    /// <summary>Estimate whether a strip of independent countdown loops favors contiguous loads.</summary>
    public static bool PreferRows(ReadOnlySpan<int> counts, int start, int width, int rows)
    {
        // Short loops cannot amortize gathers and scatters. Long loops benefit
        // from compact traversal when nearby pixels have similar trip counts.
        // On NEON, indexed tile loads and stores cost more than
        // the extra work saved by grouping two adjacent pixels per row.
        if (System.Runtime.Intrinsics.Arm.AdvSimd.IsSupported || rows < CompactHeight || width < VInt.LaneCount)
            return true;

        int longest = 0;
        for (int column = 0; column < VInt.LaneCount; column += CompactWidth)
        {
            int first = counts[start + column];
            longest = Math.Max(longest, first);
            for (int row = 0; row < CompactHeight; row++)
            {
                int offset = start + (row * width) + column;
                if (counts[offset] != first || counts[offset + CompactWidth - 1] != first)
                    return true;
            }
        }

        return longest < 32 || counts[start] == counts[start + CompactWidth];
    }

    // Two rows for 128/256 bits, four for 512 bits.
    public static int CompactHeight => VInt.LaneCount == 16 ? 4 : 2;
    public static int CompactWidth => VInt.LaneCount / CompactHeight;
    public static VInt CompactX { get; } = VInt.ProgramIndex & (CompactWidth - 1);
    public static VInt CompactY { get; } = VInt.ProgramIndex >> BitOperations.Log2((uint)CompactWidth);
}

/// <summary>Allocation-free enumeration of set bits, in ascending lane order.</summary>
public struct ActiveLanes(ulong bits)
{
    private ulong _remaining = bits;
    public readonly ActiveLanes GetEnumerator() => this;
    public int Current { get; private set; }

    public bool MoveNext()
    {
        if (_remaining == 0)
            return false;
        Current = BitOperations.TrailingZeroCount(_remaining);
        _remaining &= _remaining - 1;
        return true;
    }
}

/// <summary>Visit each distinct active key once, in first occurrence order.</summary>
public struct UniqueKeys(VInt keys, VMask mask)
{
    private VMask _remaining = mask;
    public readonly UniqueKeys GetEnumerator() => this;
    public (int Key, VMask Mask) Current { get; private set; }

    public bool MoveNext()
    {
        ulong bits = _remaining.ToBitmask();
        if (bits == 0)
            return false;
        int key = keys.V[BitOperations.TrailingZeroCount(bits)];
        var group = VInt.Eq(keys, key) & _remaining;
        Current = (key, group);
        _remaining &= !group;
        return true;
    }
}

/// <summary>Atomic integer updates. Add, Min and Max return the new value, CompareExchange returns the original.</summary>
public static class Atomic
{
    public static int Add(int[] target, int index, int value) => Interlocked.Add(ref target[index], value);
    public static int CompareExchange(int[] target, int index, int value, int comparand)
        => Interlocked.CompareExchange(ref target[index], value, comparand);
    public static int Min(int[] target, int index, int value) => Update(ref target[index], value, true);
    public static int Max(int[] target, int index, int value) => Update(ref target[index], value, false);

    private static int Update(ref int slot, int value, bool min)
    {
        int old = Volatile.Read(ref slot);
        while (min ? value < old : value > old)
        {
            int observed = Interlocked.CompareExchange(ref slot, value, old);
            if (observed == old)
                return value;
            old = observed;
        }

        return old;
    }

    public static void Add(int[] target, VInt indices, VInt values, VMask mask)
    {
        foreach (int lane in Spmd.ForeachActive(mask))
            _ = Add(target, indices.V[lane], values.V[lane]);
    }

    public static void Min(int[] target, VInt indices, VInt values, VMask mask)
    {
        foreach (int lane in Spmd.ForeachActive(mask))
            _ = Min(target, indices.V[lane], values.V[lane]);
    }

    public static void Max(int[] target, VInt indices, VInt values, VMask mask)
    {
        foreach (int lane in Spmd.ForeachActive(mask))
            _ = Max(target, indices.V[lane], values.V[lane]);
    }

    public static void CompareExchange(int[] target, VInt indices, VInt values, VInt comparands, VMask mask)
    {
        foreach (int lane in Spmd.ForeachActive(mask))
            _ = CompareExchange(target, indices.V[lane], values.V[lane], comparands.V[lane]);
    }
}
