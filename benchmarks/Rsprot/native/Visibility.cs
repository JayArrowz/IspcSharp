using System;
using System.Runtime.InteropServices;
using IspcSharp;

// Synchronous calls from Batch.kt. Pointers refer to pinned JVM arrays and
// never survive the call. All ranges are inclusive tile coordinates.
internal static unsafe class Visibility
{
    private const int Slots = 2048;
    private const int Header = 11;

    [UnmanagedCallersOnly(EntryPoint = "lanes")]
    public static int Lanes() => VInt.LaneCount;

    [UnmanagedCallersOnly(EntryPoint = "players")]
    public static int Players(int* columns, int* view, ushort* order, byte* stationary, ulong* priority, int simd)
    {
        int count = view[9];
        if ((uint)count >= Slots)
            return -1;

        int x = view[0], z = view[1], plane = view[2], radius = view[7], preferred = view[8];
        var data = new ReadOnlySpan<int>(columns, Slots * 5);
        // The high-resolution pass consumes the same decisions on the JVM.
        var visible = new Span<int>(view + Header + 2 * Slots, Slots);
        int i = 0;
        // Use scalar deltas beyond the coordinate domain to avoid overflowing x + radius.
        if (simd != 0 && radius == preferred && (uint)radius <= 16384)
        {
            VInt left = Math.Max(x - radius, view[3]), right = Math.Min(x + radius, view[5]);
            VInt bottom = Math.Max(z - radius, view[4]), top = Math.Min(z + radius, view[6]);
            for (; i <= Slots - VInt.LaneCount; i += VInt.LaneCount)
            {
                VInt tx = VInt.Load(data, i), tz = VInt.Load(data, Slots + i);
                var hit = (tx >= left) & (tx <= right) & (tz >= bottom) & (tz <= top)
                    & VInt.Eq(VInt.Load(data, Slots * 2 + i), plane);
                new VInt(hit.Bits).Store(visible, i);
            }
        }
        else if (simd != 0 && (uint)radius <= 16384 && (uint)preferred <= 16384)
        {
            // A priority bit in the viewer's table OR the target's global
            // priority selects the preferred range even during crowd resizing.
            VInt lanes = VInt.ShiftLeftVariable(VInt.One, VInt.ProgramIndex);
            for (; i <= Slots - VInt.LaneCount; i += VInt.LaneCount)
            {
                int word = (int)(priority[i >> 6] >> (i & 63));
                VInt global = VInt.Load(data, 3 * Slots + i);
                var regular = VInt.Eq((lanes & word) | global, VInt.Zero);
                VInt range = VInt.Select(regular, radius, preferred);
                VInt tx = VInt.Load(data, i), tz = VInt.Load(data, Slots + i);
                VInt distance = VectorMath.Max(VectorMath.Abs(tx - x), VectorMath.Abs(tz - z));
                var hit = (distance <= range) & VInt.Eq(VInt.Load(data, 2 * Slots + i), plane)
                    & (tx >= view[3]) & (tx <= view[5]) & (tz >= view[4]) & (tz <= view[6]);
                new VInt(hit.Bits).Store(visible, i);
            }
        }

        for (; i < Slots; i++)
        {
            int tx = data[i], tz = data[Slots + i], level = data[Slots * 2 + i];
            bool important = data[Slots * 3 + i] != 0 || (priority[i >> 6] & (1UL << (i & 63))) != 0;
            int range = important ? preferred : radius;
            bool hit = level >= 0 && (range == int.MaxValue ||
                (level == plane && Math.Abs(tx - x) <= range && Math.Abs(tz - z) <= range &&
                 tx >= view[3] && tx <= view[5] && tz >= view[4] && tz <= view[6]));
            visible[i] = hit ? -1 : 0;
        }

        visible[view[10]] = 0;
        // Each pass is a sequence of (skip length, wire index, promotion bit)
        // ending in a final skip with index zero. Preserve order within passes.
        Span<int> runs = stackalloc int[2];
        runs.Clear();
        Span<int> cursors = stackalloc int[2] { Header, Header + Slots };
        var packed = new ReadOnlySpan<short>(order, count);
        var flags = new Span<byte>(stationary, Slots);
        // Slot zero of the movement column holds the tick's change count.
        // With frequent changes, checking whole groups seldom pays off.
        bool groupQuiet = simd != 0 && data[4 * Slots] < Slots / VInt.LaneCount;
        for (i = 0; i < count;)
        {
            int end = groupQuiet ? Math.Min(i + VInt.LaneCount, count) : count;
            if (groupQuiet && end - i == VInt.LaneCount)
            {
                // Consecutive, entirely quiet groups need two counts and a single
                // flag write. Gaps, movement and promotions keep wire order below.
                int start = order[i] & 0x7fff;
                VInt entries = VInt.LoadSignExtend(packed, i);
                if (start <= Slots - VInt.LaneCount &&
                    VInt.Eq(entries & 0x7fff, VInt.ProgramIndex + start).AllActive() &&
                    VInt.Eq(VInt.Load(visible, start) | VInt.Load(data, 4 * Slots + start), VInt.Zero).AllActive())
                {
                    int first = (entries < VInt.Zero).CountActive();
                    runs[0] += first;
                    runs[1] += VInt.LaneCount - first;
                    (VInt.LoadZeroExtend(flags, start) | 2).StoreNarrow(flags, start);
                    i = end;
                    continue;
                }
            }

            for (; i < end; i++)
            {
                int entry = order[i], id = entry & 0x7fff;
                int pass = 1 - (entry >> 15);
                bool promote = visible[id] != 0;
                if (!promote && data[Slots * 4 + id] == 0)
                {
                    runs[pass]++;
                    stationary[id] |= 2;
                    continue;
                }

                view[cursors[pass]++] = (runs[pass] << 12) | (promote ? 2048 : 0) | id;
                runs[pass] = 0;
            }
        }

        view[cursors[0]] = runs[0] << 12;
        view[cursors[1]] = runs[1] << 12;
        return count;
    }

    // Rotate the two stationary bits and rebuild the packed resolution
    // lists. The JVM uses bit 15 of each short for the next tick's pass.
    [UnmanagedCallersOnly(EntryPoint = "rebuild")]
    public static int Rebuild(byte* stationary, ulong* members, short* low, short* high, int simd)
    {
        var flags = new Span<byte>(stationary, Slots);
        var locals = new Span<short>(high, Slots);
        var others = new Span<short>(low, Slots);
        int n = 0, m = 0;
        for (int i = 0; i < Slots; i += VInt.LaneCount)
        {
            const int wordBits = 64;
            ulong mask = (1UL << VInt.LaneCount) - 1;
            ulong group = (members[i / wordBits] >> (i % wordBits)) & mask;
            // Index zero is reserved. Most groups are entirely low resolution.
            if (simd != 0 && i != 0 && (group == 0 || group == mask))
            {
                VInt state = VInt.LoadZeroExtend(flags, i) >> 1;
                state.StoreNarrow(flags, i);
                VInt ids = (VInt.ProgramIndex + i) | (state << 15);
                if (group == 0)
                {
                    ids.StoreNarrow(others, m);
                    m += VInt.LaneCount;
                }
                else
                {
                    ids.StoreNarrow(locals, n);
                    n += VInt.LaneCount;
                }

                continue;
            }

            for (int j = i == 0 ? 1 : 0; j < VInt.LaneCount; j++)
            {
                int id = i + j;
                flags[id] >>= 1;
                short value = (short)(id | (flags[id] << 15));
                if ((group & (1UL << j)) == 0)
                    others[m++] = value;
                else
                    locals[n++] = value;
            }
        }

        return n;
    }

    [UnmanagedCallersOnly(EntryPoint = "npcs")]
    public static int Npcs(int* columns, int* view, int* previous, int simd)
    {
        int count = view[9], epoch = view[10];
        if ((uint)count > Slots || epoch <= 0)
            return -1;

        var data = new ReadOnlySpan<int>(columns, Slots * 5);
        var result = new Span<int>(view + Header, count);
        var tracked = new ReadOnlySpan<int>(previous, 65536);
        int x = view[0], z = view[1], plane = view[2], radius = view[7];
        int i = 0;
        if (simd != 0)
        {
            for (; i <= count - VInt.LaneCount; i += VInt.LaneCount)
            {
                VInt tx = VInt.Load(data, i), tz = VInt.Load(data, Slots + i);
                VInt dx = new VInt(x) - tx, dz = new VInt(z) - tz;
                VInt range = VectorMath.Max(radius, VInt.Load(data, Slots * 3 + i));
                var hit = VInt.Eq(VInt.Load(data, Slots * 2 + i), plane)
                    & (VectorMath.Abs(dx) <= range) & (VectorMath.Abs(dz) <= range)
                    & (tx >= view[3]) & (tx <= view[5]) & (tz >= view[4]) & (tz <= view[6]);
                VInt seen = Memory.Gather(tracked, VInt.Load(data, Slots * 4 + i));
                VInt weight = VInt.Select(VInt.Eq(seen, epoch), 2, 1);
                VInt.Select(hit, weight, VInt.Zero).Store(result, i);
            }
        }

        for (; i < count; i++)
        {
            int tx = data[i], tz = data[Slots + i], dx = x - tx, dz = z - tz;
            int range = Math.Max(radius, data[Slots * 3 + i]);
            bool hit = data[Slots * 2 + i] == plane && Math.Abs(dx) <= range && Math.Abs(dz) <= range
                && tx >= view[3] && tx <= view[5] && tz >= view[4] && tz <= view[6];
            result[i] = !hit ? 0 : tracked[data[Slots * 4 + i]] == epoch ? 2 : 1;
        }

        return count;
    }
}
