using System;
using System.Numerics;
using System.Runtime.Intrinsics;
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

            // Full-word bounds are shared by all viewers. This also works on
            // a cold cache or after a viewer moves. Include both priority ranges.
            if (bounded && (changes[1 + 4 * Words + w] > x + maxRange ||
                            changes[1 + 5 * Words + w] < x - maxRange ||
                            changes[1 + 6 * Words + w] > z + maxRange ||
                            changes[1 + 7 * Words + w] < z - maxRange))
            {
                state[w] = 0;
                continue;
            }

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

    // A byte of the skip mask expands to eight IS_STATIONARY flags.
    private static readonly ulong[] SkipFlags = MakeSkipFlags();

    private static ulong[] MakeSkipFlags()
    {
        var table = new ulong[256];
        for (int mask = 0; mask < table.Length; mask++)
        {
            for (int lane = 0; lane < 8; lane++)
                table[mask] |= (ulong)((mask >> lane) & 1) << (8 * lane + 1);
        }

        return table;
    }

    // Read last tick's pass bits and mark this tick's skips. All 64 slots
    // participate in the read, including holes that the caller masks out.
    private static ulong MarkSkips(byte* flags, ulong skipped, bool simd)
    {
        ulong prior = 0;
        if (simd && Vector256.IsHardwareAccelerated)
        {
            var a = Vector256.Load(flags);
            var b = Vector256.Load(flags + 32);
            prior = (a.AsUInt64() << 7).AsByte().ExtractMostSignificantBits() |
                ((ulong)(b.AsUInt64() << 7).AsByte().ExtractMostSignificantBits() << 32);
            if (skipped == ulong.MaxValue)
            {
                (a | Vector256.Create((byte)2)).Store(flags);
                (b | Vector256.Create((byte)2)).Store(flags + 32);
                return prior;
            }
        }
        else
        {
            for (int j = 0; j < 64; j++)
                prior |= (ulong)(flags[j] & 1) << j;
        }

        if (BitConverter.IsLittleEndian)
        {
            var words = new Span<ulong>(flags, 8);
            for (int i = 0; i < 8; i++, skipped >>= 8)
                words[i] |= SkipFlags[(byte)skipped];
        }
        else
        {
            for (int j = 0; j < 64; j++)
                flags[j] |= (byte)(((skipped >> j) & 1) << 1);
        }

        return prior;
    }

    private static void Emit(int* view, int start, ulong pass, ulong events, ulong visible,
        ref int cursor, ref int run)
    {
        // Only events need individual output. Count the skipped members of
        // this pass up to each event, carrying the final run into the next word.
        ulong pending = events & pass;
        while (pending != 0)
        {
            ulong bit = pending & (0UL - pending);
            run += BitOperations.PopCount(pass & (bit - 1));
            int id = start + BitOperations.TrailingZeroCount(bit);
            view[cursor++] = (run << 12) | ((visible & bit) != 0 ? 2048 : 0) | id;
            run = 0;
            pass &= ~(bit | (bit - 1));
            pending &= pending - 1;
        }

        run += BitOperations.PopCount(pass);
    }

    [UnmanagedCallersOnly(EntryPoint = "plan_players")]
    public static int Players(int* columns, int* view, ulong* members, byte* stationary, ulong* priority,
        ulong* state, long* changes, int simd)
    {
        if ((uint)view[9] >= Slots || (uint)view[10] >= Slots)
            return -1;
        if (simd == 2)
        {
            if (GpuVisibility.Stage != 0)
                return -1;

            int id = view[10];
            MemoryMarshal.Cast<int, ulong>(GpuVisibility.Visibility.AsSpan(id * 64, 64))
                .CopyTo(new Span<ulong>(state, Words));
            state[0] &= ~1UL;
            state[id >> 6] &= ~(1UL << (id & 63));
            state[Key + 10] = 0; // A later CPU classification must rebuild its cache.
        }
        else
        {
            Classify(new ReadOnlySpan<int>(columns, Slots * 4), view, priority, state, changes, simd != 0);
        }

        // Read membership before either high-resolution pass mutates it.
        int first = Header, second = Header + Slots, run0 = 0, run1 = 0, count = 0;
        for (int w = 0; w < Words; w++)
        {
            ulong low = ~members[w];
            if (w == 0)
                low &= ~1UL;
            if (low == 0)
                continue;
            count += BitOperations.PopCount(low);
            ulong events = low & (state[w] | (ulong)changes[1 + 3 * Words + w]);
            ulong prior = MarkSkips(stationary + w * 64, low & ~events, simd != 0);
            if (events == 0)
            {
                run0 += BitOperations.PopCount(low & prior);
                run1 += BitOperations.PopCount(low & ~prior);
                continue;
            }

            Emit(view, w * 64, low & prior, events, state[w], ref first, ref run0);
            Emit(view, w * 64, low & ~prior, events, state[w], ref second, ref run1);
        }

        view[first] = run0 << 12;
        view[second] = run1 << 12;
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
        VInt lanes = VInt.ShiftLeftVariable(VInt.One, VInt.ProgramIndex);
        for (int i = 0; i < Slots; i += VInt.LaneCount)
        {
            const int wordBits = 64;
            ulong mask = (1UL << VInt.LaneCount) - 1;
            ulong group = (members[i / wordBits] >> (i % wordBits)) & mask;
            // Index zero is reserved. Most groups are entirely low resolution.
            if (simd != 0 && i != 0)
            {
                VInt state = VInt.LoadZeroExtend(flags, i) >> 1;
                state.StoreNarrow(flags, i);
                VInt ids = (VInt.ProgramIndex + i) | (state << 15);
                if (group == 0)
                {
                    ids.StoreNarrow(others, m);
                    m += VInt.LaneCount;
                }
                else if (group == mask)
                {
                    ids.StoreNarrow(locals, n);
                    n += VInt.LaneCount;
                }
                else
                {
                    // The exclusive high rank and its complement give stable
                    // offsets into both resolution lists, even across holes.
                    var highMask = ~VInt.Eq(lanes & (int)group, VInt.Zero);
                    VInt rank = IspcSharp.Lanes.ExclusiveScanAdd(VInt.Select(highMask, 1, 0));
                    Memory.Scatter(locals, rank + n, ids, highMask);
                    Memory.Scatter(others, VInt.ProgramIndex - rank + m, ids, ~highMask);
                    int add = BitOperations.PopCount(group);
                    n += add;
                    m += VInt.LaneCount - add;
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
        // Two ballots encode invisible, new and retained. Only the valid
        // zone prefix participates, even when padding still holds stale IDs.
        if (simd >= 2)
        {
            int offset = simd - 2;
            if (GpuVisibility.Stage != 1 || offset > GpuVisibility.Available - ((count + 31) >> 5))
                return -1;
            var lanes = VInt.ShiftLeftVariable(VInt.One, VInt.ProgramIndex);
            for (; i <= count - VInt.LaneCount; i += VInt.LaneCount)
            {
                int word = offset + (i >> 5);
                int hits = GpuVisibility.Masks[word] >>> (i & 31);
                int kept = GpuVisibility.Retained[word] >>> (i & 31);
                var weight = VInt.Select(VInt.Eq(lanes & kept, VInt.Zero), 1, 2);
                VInt.Select(VInt.Eq(lanes & hits, VInt.Zero), VInt.Zero, weight).Store(result, i);
            }

            for (; i < count; i++)
            {
                int word = offset + (i >> 5);
                result[i] = ((GpuVisibility.Masks[word] >> (i & 31)) & 1)
                    + ((GpuVisibility.Retained[word] >> (i & 31)) & 1);
            }
        }
        else if (simd != 0)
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
