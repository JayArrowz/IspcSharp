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

    // Layout shared with Batch.kt. One visibility mask and priority word per
    // 64 players, followed by the last view key and tick. The change set is
    // shared read-only across all viewers during a tick.
    private const int Words = Slots / 64;
    private const int Key = 2 * Words;

    private static void Classify(ReadOnlySpan<int> data, int* view, ulong* priority,
        ulong* state, long* changes, bool simd)
    {
        int x = view[0], z = view[1], plane = view[2], radius = view[7], preferred = view[8];
        bool reuse = state[Key + 10] != 0 && state[Key + 10] + 1 == (ulong)changes[0];
        for (int k = 0; k < 9; k++)
        {
            reuse &= state[Key + k] == (uint)view[k];
            state[Key + k] = (uint)view[k];
        }

        reuse &= state[Key + 9] == (uint)view[10];
        state[Key + 9] = (uint)view[10];
        state[Key + 10] = (ulong)changes[0];

        int maxRange = Math.Max(radius, preferred);
        bool bounded = (uint)radius <= 16384 && (uint)preferred <= 16384;
        VInt lanes = VInt.ShiftLeftVariable(VInt.One, VInt.ProgramIndex);
        for (int w = 0; w < Words; w++)
        {
            ulong important = priority[w];
            ulong overrides = important ^ state[Words + w];
            state[Words + w] = important;
            ulong dirty = reuse ? (ulong)changes[1 + w] | overrides : ulong.MaxValue;
            if (dirty == 0)
                continue;

            // If no changed player was visible, and none can enter the
            // horizontal range, the whole word remains correct.
            if (reuse && bounded && overrides == 0 && (state[w] & dirty) == 0 &&
                (changes[1 + Words + w] > x + maxRange || changes[1 + 2 * Words + w] < x - maxRange))
            {
                continue;
            }

            int start = w * 64;
            ulong hits = state[w] & ~dirty;
            if (simd && bounded && System.Numerics.BitOperations.PopCount(dirty) >= VInt.LaneCount)
            {
                // Dense changes are cheaper as a full vector sweep of this word.
                hits = 0;
                for (int j = 0; j < 64; j += VInt.LaneCount)
                {
                    int i = start + j;
                    VInt range = radius;
                    if (radius != preferred)
                    {
                        VInt flags = (lanes & (int)(important >> j)) | VInt.Load(data, 3 * Slots + i);
                        range = VInt.Select(VInt.Eq(flags, VInt.Zero), radius, preferred);
                    }

                    VInt tx = VInt.Load(data, i), tz = VInt.Load(data, Slots + i);
                    VInt distance = VectorMath.Max(VectorMath.Abs(tx - x), VectorMath.Abs(tz - z));
                    var hit = (distance <= range) & VInt.Eq(VInt.Load(data, 2 * Slots + i), plane)
                        & (tx >= view[3]) & (tx <= view[5]) & (tz >= view[4]) & (tz <= view[6]);
                    hits |= hit.ToBitmask() << j;
                }
            }
            else
            {
                while (dirty != 0)
                {
                    int j = System.Numerics.BitOperations.TrailingZeroCount(dirty);
                    dirty &= dirty - 1;
                    int i = start + j;
                    int tx = data[i], tz = data[Slots + i], level = data[2 * Slots + i];
                    int range = data[3 * Slots + i] != 0 || (important & (1UL << j)) != 0 ? preferred : radius;
                    if (level >= 0 && (range == int.MaxValue ||
                        (level == plane && Math.Abs(tx - x) <= range && Math.Abs(tz - z) <= range &&
                         tx >= view[3] && tx <= view[5] && tz >= view[4] && tz <= view[6])))
                    {
                        hits |= 1UL << j;
                    }
                }
            }

            state[w] = hits;
        }

        state[view[10] >> 6] &= ~(1UL << (view[10] & 63));
    }

    private static bool Quiet(ulong* state, int start)
    {
        int shift = start & 63;
        ulong bits = state[start >> 6] >> shift;
        if (shift + VInt.LaneCount > 64)
            bits |= state[(start >> 6) + 1] << (64 - shift);
        return (bits & ((1UL << VInt.LaneCount) - 1)) == 0;
    }

    [UnmanagedCallersOnly(EntryPoint = "plan_players")]
    public static int Players(int* columns, int* view, ushort* order, byte* stationary, ulong* priority, ulong* state, long* changes, int simd)
    {
        int count = view[9];
        if ((uint)count >= Slots)
            return -1;

        var data = new ReadOnlySpan<int>(columns, Slots * 5);
        Classify(data, view, priority, state, changes, simd != 0);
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
        for (int i = 0; i < count;)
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
                    Quiet(state, start) && VInt.Eq(VInt.Load(data, 4 * Slots + start), VInt.Zero).AllActive())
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
                bool promote = (state[id >> 6] & (1UL << (id & 63))) != 0;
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

    // Normal-priority only, with no prior offers. For small overflows the
    // stock selector replaces the earliest newcomers with retained NPCs
    // from the tail. Reproduce those slots, including their exact order.
    private static void SelectOverflow(ReadOnlySpan<int> ids, Span<int> weights, int cap, bool simd)
    {
        var first = weights[..cap];
        Span<int> slots = stackalloc int[weights.Length - cap];
        int n = 0;
        if (simd)
        {
            Span<int> scores = stackalloc int[cap];
            int i = 0;
            for (; i <= cap - VInt.LaneCount; i += VInt.LaneCount)
                (new VInt(2) - VInt.Load(first, i)).Store(scores, i);
            for (; i < cap; i++)
                scores[i] = 2 - first[i];
            n = Reduce.TopK(scores, slots);
        }
        else
        {
            for (int i = 0; i < cap && n < slots.Length; i++)
            {
                if (first[i] == 1)
                    slots[n++] = i;
            }
        }

        for (int i = 0; i < cap; i++)
            first[i] |= ids[i] << 2;
        int next = 0;
        for (int i = cap; i < weights.Length && next < n; i++)
        {
            if (weights[i] != 2)
                continue;
            int pos = slots[next++];
            if ((first[pos] & 3) != 1)
                break;
            first[pos] = (ids[i] << 2) | 2;
        }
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

        int cap = view[8];
        view[8] = 0;
        if (cap is > 0 and <= 149 && count > cap && count - cap <= 16 && !result[..cap].Contains(0))
        {
            SelectOverflow(data.Slice(4 * Slots, count), result, cap, simd != 0);
            view[8] = cap;
        }

        return count;
    }
}
