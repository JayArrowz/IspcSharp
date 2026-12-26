using System;
using System.Numerics;

namespace IspcSharp;

public static partial class Reduce
{
    /// <summary>First lane with the smallest value, or -1 for an empty mask.</summary>
    public static int ArgMin(VInt values, VMask active)
    {
        var matches = active & VInt.Eq(values, Min(values, active));
        return First(matches);
    }

    public static int ArgMin(VInt values) => ArgMin(values, VMask.All);

    /// <summary>First lane with the largest value, or -1 for an empty mask.</summary>
    public static int ArgMax(VInt values, VMask active)
    {
        var matches = active & VInt.Eq(values, Max(values, active));
        return First(matches);
    }

    public static int ArgMax(VInt values) => ArgMax(values, VMask.All);

    private static int First(VMask matches)
    {
        ulong bits = matches.ToBitmask();
        return bits == 0 ? -1 : BitOperations.TrailingZeroCount(bits);
    }

    /// <summary>
    /// Fill indices with up to K highest-scoring positions (K = indices.Length).
    /// Return the number written. Ties prefer earlier indices. Optimised for small K.
    /// </summary>
    public static int TopK(ReadOnlySpan<int> scores, Span<int> indices)
    {
        if (scores.Overlaps(indices))
            throw new ArgumentException("Scores and indices overlap.", nameof(indices));
        int k = Math.Min(scores.Length, indices.Length);
        if (k == 0)
            return 0;
        int n = 0, i = 0;
        for (; i <= scores.Length - VInt.LaneCount; i += VInt.LaneCount)
        {
            var group = VInt.Load(scores, i);
            var active = n < k ? VMask.All : group > scores[indices[k - 1]];
            for (ulong bits = active.ToBitmask(); bits != 0; bits &= bits - 1)
                Insert(scores, indices, k, ref n, i + BitOperations.TrailingZeroCount(bits));
        }

        for (; i < scores.Length; i++)
            Insert(scores, indices, k, ref n, i);
        return n;
    }

    private static void Insert(ReadOnlySpan<int> scores, Span<int> indices, int k, ref int count, int index)
    {
        int score = scores[index], pos = count;
        if (count == k)
        {
            if (score <= scores[indices[k - 1]])
                return;
            pos--;
        }
        else
        {
            count++;
        }

        while (pos > 0 && scores[indices[pos - 1]] < score)
        {
            indices[pos] = indices[pos - 1];
            pos--;
        }

        indices[pos] = index;
    }
}
