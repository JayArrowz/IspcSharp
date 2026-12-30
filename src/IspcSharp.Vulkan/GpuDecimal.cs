using System;

namespace IspcSharp.Vulkan;

public static partial class GpuAlgorithms
{
    /// <summary>Write adjacent UTF-8 decimal integers and exclusive byte ends.
    /// An undersized byte destination leaves both outputs untouched and returns -1 in written.</summary>
    public static void FormatDecimal<T>(this IGpuDispatcher gpu, GpuBuffer<T> values,
        GpuBuffer<byte> destination, GpuBuffer<int> ends, GpuBuffer<int> written) where T : unmanaged
    {
        bool wide = typeof(T) == typeof(long) || typeof(T) == typeof(ulong);
        bool signed = typeof(T) == typeof(int) || typeof(T) == typeof(long);
        int n = values.Length;
        if ((!wide && typeof(T) != typeof(int) && typeof(T) != typeof(uint)) ||
            n > int.MaxValue / (wide ? 20 : signed ? 11 : 10) ||
            values == (GpuBuffer)ends || values == (GpuBuffer)written || ends == written)
        {
            throw new ArgumentException("Expected disjoint decimal buffers and 32- or 64-bit integers.");
        }

        Require(ends, n);
        Require(written, 1);
        if (gpu is GpuDevice device)
        {
            using var list = device.CreateCommandList();
            list.FormatDecimal(values, destination, ends, written);
            _ = list.SubmitAndWait();
            return;
        }

        if (gpu is not GpuCommandList batch)
            throw new NotSupportedException("Decimal formatting needs a Vulkan command list.");
        if (n == 0)
        {
            batch.Dispatch(ClearWords, 1, 1, [1], written);
            return;
        }

        var prefix = batch.Temporary<int>(n);
        ReadOnlySpan<uint> args = [(uint)n, signed ? 1u : 0u, (uint)destination.Length];
        batch.Dispatch(wide ? DecimalLength64 : DecimalLength32, n, 1, args, values, prefix);
        batch.PrefixSum(prefix, prefix, n);
        batch.Dispatch(wide ? DecimalWrite64 : DecimalWrite32, n, 1, args, values, prefix, destination, ends, written);
    }
}
