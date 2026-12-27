using System;
using System.Numerics;
using IspcSharp;

internal static partial class GpuVisibility
{
    private const int Slots = 2048;
    private const int Tiles = Slots / 32;
    private static readonly int[] queries = new int[PlayerData + PlayerWords];
    private static readonly ulong[] active = new ulong[Slots];
    internal static readonly int[] Visibility = new int[PlayerWords];
    private static long dispatched, batches, priorityUploads, skipped;

    // Compare with the last GPU snapshot, including across any intervening SIMD ticks.
    // Each bit represents one 32-player tile. A moved observer invalidates the row,
    // a changed target invalidates its column, a new override matrix invalidates both.
    private static int BuildQueries(ReadOnlySpan<int> source, bool refresh)
    {
        Span<int> bounds = stackalloc int[8 * Tiles];
        bool split = false;
        ulong dirty = 0;
        for (int t = 0; t < Tiles; t++)
        {
            int start = t * 32;
            for (int column = 0; column < 4; column++)
            {
                int offset = start + Slots * column;
                if (!source.Slice(offset, 32).SequenceEqual(queries.AsSpan(offset, 32)))
                {
                    dirty |= 1UL << t;
                    break;
                }
            }

            // A teleport can turn one tight cluster into two distant
            // clusters. Never discard a target between them. Instead split
            // a wide tile along its longest axis and test both boxes.
            int minX = int.MaxValue, minZ = int.MaxValue, maxX = int.MinValue, maxZ = int.MinValue;
            for (int i = start; i < start + 32; i++)
            {
                if (i == 0 || source[2 * Slots + i] < 0)
                    continue;
                minX = Math.Min(minX, source[i]);
                minZ = Math.Min(minZ, source[Slots + i]);
                maxX = Math.Max(maxX, source[i]);
                maxZ = Math.Max(maxZ, source[Slots + i]);
            }

            bounds[t] = minX;
            bounds[t + Tiles] = maxX;
            bounds[t + 2 * Tiles] = minZ;
            bounds[t + 3 * Tiles] = maxZ;
            bounds[t + 4 * Tiles] = bounds[t + 6 * Tiles] = int.MaxValue;
            bounds[t + 5 * Tiles] = bounds[t + 7 * Tiles] = int.MinValue;
            if (maxX < minX || Math.Max(maxX - minX, maxZ - minZ) <= 128)
                continue;
            split = true;
            int axis = maxX - minX >= maxZ - minZ ? 0 : 1;
            int mid = axis == 0 ? (minX + maxX) / 2 : (minZ + maxZ) / 2;
            int lo = t + axis * 2 * Tiles;
            bounds[lo + Tiles] = int.MinValue;
            for (int i = start; i < start + 32; i++)
            {
                if (i == 0 || source[2 * Slots + i] < 0)
                    continue;
                int value = source[axis * Slots + i];
                if (value <= mid)
                {
                    bounds[lo + Tiles] = Math.Max(bounds[lo + Tiles], value);
                }
                else
                {
                    int high = t + 4 * Tiles;
                    bounds[high] = Math.Min(bounds[high], source[i]);
                    bounds[high + Tiles] = Math.Max(bounds[high + Tiles], source[i]);
                    bounds[high + 2 * Tiles] = Math.Min(bounds[high + 2 * Tiles], source[Slots + i]);
                    bounds[high + 3 * Tiles] = Math.Max(bounds[high + 3 * Tiles], source[Slots + i]);
                }
            }
        }

        int count = 0;
        for (int id = 1; id < Slots; id++)
        {
            int offset = Slots * 4 + id * 9;
            var view = source.Slice(offset, 9);
            if (view[2] < 0)
            {
                if (active[id] != 0)
                    Visibility.AsSpan(id * Tiles, Tiles).Clear();
                active[id] = 0;
                continue;
            }

            bool moved = refresh || !view.SequenceEqual(queries.AsSpan(offset, 9));
            if (!moved && dirty == 0)
                continue;

            // Never cull an unbounded priority. The shader also checks plane,
            // build area and per-observer overrides before emitting a ballot.
            ulong near = ulong.MaxValue;
            int radius = Math.Max(view[7], view[8]);
            if ((uint)radius <= 16384)
            {
                near = 0;
                VInt left = Math.Max(view[3], view[0] - radius), right = Math.Min(view[5], view[0] + radius);
                VInt bottom = Math.Max(view[4], view[1] - radius), top = Math.Min(view[6], view[1] + radius);
                for (int t = 0; t < Tiles; t += VInt.LaneCount)
                {
                    var hit = (VInt.Load(bounds, t) <= right) & (VInt.Load(bounds, t + Tiles) >= left)
                        & (VInt.Load(bounds, t + 2 * Tiles) <= top) & (VInt.Load(bounds, t + 3 * Tiles) >= bottom);
                    if (split)
                    {
                        hit |= (VInt.Load(bounds, t + 4 * Tiles) <= right) & (VInt.Load(bounds, t + 5 * Tiles) >= left)
                            & (VInt.Load(bounds, t + 6 * Tiles) <= top) & (VInt.Load(bounds, t + 7 * Tiles) >= bottom);
                    }

                    near |= hit.ToBitmask() << t;
                }
            }

            ulong expired = active[id] & ~near;
            while (expired != 0)
            {
                Visibility[id * Tiles + BitOperations.TrailingZeroCount(expired)] = 0;
                expired &= expired - 1;
            }

            active[id] = near;
            ulong pending = moved ? near : near & dirty;
            while (pending != 0)
            {
                queries[PlayerData + count++] = id * Tiles + BitOperations.TrailingZeroCount(pending);
                pending &= pending - 1;
            }
        }

        source[..PlayerData].CopyTo(queries);
        return count;
    }

    private static void ApplyQueries(int count)
    {
        for (int i = 0; i < count; i++)
            Visibility[queries[PlayerData + i]] = Masks[i];
    }
}
