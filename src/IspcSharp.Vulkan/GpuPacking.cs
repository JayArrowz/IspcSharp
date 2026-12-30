using System;

namespace IspcSharp.Vulkan;

public static partial class GpuAlgorithms
{
    /// <summary>Compute a packed integer dot product with wrapping 32-bit accumulation.</summary>
    public static void PackedDot<T, U>(this IGpuDispatcher gpu, GpuBuffer<T> x, GpuBuffer<U> y,
        GpuBuffer<int> result) where T : unmanaged where U : unmanaged
    {
        if (x.Length != y.Length || !(((typeof(T) == typeof(byte) || typeof(T) == typeof(sbyte)) &&
            typeof(U) == typeof(sbyte)) ||
            ((typeof(T) == typeof(ushort) || typeof(T) == typeof(short)) && typeof(U) == typeof(short))))
        {
            throw new ArgumentException("Expected equal-length packed integer inputs.");
        }

        Require(result, 1);
        gpu.Dispatch(ClearWords, 1, 1, [1], result);
        gpu.Dispatch(PackedProducts, x.Length, 1, [(uint)x.Length], x, y, result);
    }

    /// <summary>Pack variable-width unsigned fields. Order zero is MSB-first,
    /// one is LSB-first. Invalid widths or capacity leave the output unchanged
    /// and set the resident byte count to -1.</summary>
    public static void PackBits<T>(this IGpuDispatcher gpu, GpuBuffer<T> values, GpuBuffer<byte> widths,
        GpuBuffer<byte> output, GpuBuffer<int> written, int order = 0) where T : unmanaged
    {
        int n = values.Length;
        int limit = typeof(T) == typeof(uint) ? 32 : typeof(T) == typeof(ulong) ? 64 : 0;
        if (limit == 0 || n != widths.Length || output == widths || order is not (0 or 1) || n > int.MaxValue / 255)
            throw new ArgumentException("Invalid bit packing arguments.");
        Require(written, 1);
        if (gpu is GpuDevice device)
        {
            using var commands = device.CreateCommandList();
            commands.PackBits(values, widths, output, written, order);
            _ = commands.SubmitAndWait();
            return;
        }

        if (gpu is not GpuCommandList batch)
            throw new NotSupportedException("Bit packing needs a Vulkan command list.");
        if (n == 0)
        {
            batch.Dispatch(ClearWords, 1, 1, [1], written);
            return;
        }

        var flags = batch.Temporary<int>(1);
        var prefix = batch.Temporary<int>(n);
        batch.Dispatch(ClearWords, 1, 1, [1], flags);
        batch.Dispatch(CheckWidths, n, 1, [(uint)n, (uint)limit], widths, flags);
        // Narrow buffers already contain one zero-extended word per element.
        int blocks = 1 + ((n - 1) / 128);
        var sums = batch.Temporary<int>(blocks);
        batch.Dispatch(ScanBlocks, n, 1, [(uint)n, 0], widths, prefix, sums);
        if (blocks > 1)
        {
            batch.PrefixSum(sums, sums, blocks);
            batch.Dispatch(AddOffsets, n, 1, [(uint)n], prefix, sums);
        }

        batch.Dispatch(PrepareBytes, 1, 1, [(uint)n, (uint)output.Length], prefix, written, flags);
        int maxBytes = Math.Min(output.Length, n * (limit / 8));
        batch.Dispatch(ClearPacked, maxBytes, 1, [(uint)maxBytes], output, written);
        batch.Dispatch(limit == 32 ? Pack32 : Pack64, n, 1, [(uint)n, (uint)order], values, widths, prefix, output, written);
    }
}
