using System;

namespace IspcSharp.Vulkan;

public static partial class GpuAlgorithms
{
    /// <summary>Execute generated ordered predicate passes. Each bit in maximum selects
    /// a prefix maximum instead of addition for the corresponding intermediate scan.</summary>
    public static void ScanRange<T>(IGpuDispatcher gpu, ReadOnlySpan<GpuKernel> passes, int maximum, bool stop,
        int n, GpuBuffer<T> input, GpuBuffer<byte> output, GpuBuffer<int> written) where T : unmanaged
    {
        if (gpu is GpuDevice device)
        {
            using var commands = device.CreateCommandList();
            ScanRange(commands, passes, maximum, stop, n, input, output, written);
            _ = commands.SubmitAndWait();
            return;
        }

        if (gpu is not GpuCommandList batch)
            throw new NotSupportedException("An ordered range requires a command list.");
        if (passes.Length is < 1 or > 9 || (typeof(T) != typeof(byte) && !(stop && typeof(T) == typeof(short))))
            throw new ArgumentException("Invalid range layout.");
        Require(input, n);
        Require(output, n);
        Require(written, 1);
        if (n == 0)
        {
            batch.Dispatch(ClearWords, 1, 1, [1], written);
            return;
        }

        if ((GpuBuffer)input == output)
        {
            var copy = batch.Temporary<T>(n);
            batch.Copy(input, copy, 0, 0, n);
            input = copy;
        }

        var bindings = new GpuBuffer[passes.Length + 1];
        bindings[0] = input;
        for (int i = 0; i < passes.Length; i++)
        {
            var values = batch.Temporary<int>(n);
            bindings[i + 1] = values;
            batch.Dispatch(passes[i], n, 1, [(uint)n], bindings.AsSpan(0, i + 2));
            if (i != passes.Length - 1 || stop)
                Scan(batch, values, values, n, false, (maximum & (1 << i)) != 0);
            else
                batch.Compact((GpuBuffer<byte>)(GpuBuffer)input, values, output, written, n);
        }

        if (stop)
            batch.Dispatch(CopyPrefix, n, 1, [(uint)n], input, bindings[^1], output, written);
    }

    /// <summary>Scan per-record lengths and scatter variable-size records in source order.
    /// The result is -1 when the destination cannot hold the complete expansion.</summary>
    public static void ExpandRange<T>(IGpuDispatcher gpu, ReadOnlySpan<GpuKernel> passes,
        GpuBuffer<T> input, GpuBuffer<byte> output, GpuBuffer<int> ends, GpuBuffer<int> written, int bound) where T : unmanaged
    {
        if (gpu is GpuDevice device)
        {
            using var commands = device.CreateCommandList();
            ExpandRange(commands, passes, input, output, ends, written, bound);
            _ = commands.SubmitAndWait();
            return;
        }

        if (gpu is not GpuCommandList batch)
            throw new NotSupportedException("An ordered range requires a command list.");
        int n = input.Length;
        if (passes.Length != 2 || bound < 1 || n > int.MaxValue / bound ||
            input == (GpuBuffer)ends || input == (GpuBuffer)written || ends == written)
        {
            throw new ArgumentException("Use disjoint buffers and a 32-bit output size.");
        }

        Require(ends, n);
        Require(written, 1);
        if (n == 0)
        {
            batch.Dispatch(ClearWords, 1, 1, [1], written);
            return;
        }

        var offsets = batch.Temporary<int>(n);
        ReadOnlySpan<uint> args = [(uint)n, (uint)output.Length];
        batch.Dispatch(passes[0], n, 1, args, input, offsets);
        batch.PrefixSum(offsets, offsets, n);
        // A full binding is needed for validation even when the size check
        // rejects the write before any destination access.
        var target = output.Length < n ? batch.Temporary<byte>(n) : output;
        batch.Dispatch(passes[1], n, 1, args, input, offsets, target, ends, written);
    }
}
