using System;
using System.Numerics;
using System.Runtime.CompilerServices;

namespace IspcSharp;

/// <summary>IEEE half precision storage with single precision arithmetic.</summary>
public static class HalfIO
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static VFloat Load(ReadOnlySpan<Half> source, int offset)
    {
        var input = source.Slice(offset, VFloat.LaneCount);
        Span<float> lanes = stackalloc float[VFloat.LaneCount];
        for (int i = 0; i < lanes.Length; i++)
            lanes[i] = (float)input[i];
        return new VFloat(new Vector<float>(lanes));
    }

    public static void Store(Span<Half> destination, int offset, VFloat value)
    {
        var output = destination.Slice(offset, VFloat.LaneCount);
        for (int i = 0; i < output.Length; i++)
            output[i] = (Half)value.V[i];
    }

    public static void Store(Span<Half> destination, int offset, VFloat value, VMask mask)
    {
        foreach (int lane in Spmd.ForeachActive(mask))
            destination[offset + lane] = (Half)value.V[lane];
    }

    public static VFloat Gather(ReadOnlySpan<Half> source, VInt indices, VMask mask)
    {
        Span<float> lanes = stackalloc float[VFloat.LaneCount];
        lanes.Clear();
        foreach (int lane in Spmd.ForeachActive(mask))
            lanes[lane] = (float)source[indices.V[lane]];
        return new VFloat(new Vector<float>(lanes));
    }

    public static void Scatter(Span<Half> destination, VInt indices, VFloat value, VMask mask)
    {
        foreach (int lane in Spmd.ForeachActive(mask))
            destination[indices.V[lane]] = (Half)value.V[lane];
    }
}
