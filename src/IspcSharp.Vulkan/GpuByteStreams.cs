using System;

namespace IspcSharp.Vulkan;

public static partial class GpuAlgorithms
{
    /// <summary>Stable quoted byte filtering with resident escape, quote and output scans.</summary>
    public static void FilterQuoted(IGpuDispatcher gpu, GpuBuffer<byte> input, GpuBuffer<byte> output,
        GpuBuffer<int> written, byte quote, byte escape, byte a, byte b, byte c, byte d)
    {
        if (gpu is GpuDevice device)
        {
            using var commands = device.CreateCommandList();
            FilterQuoted(commands, input, output, written, quote, escape, a, b, c, d);
            _ = commands.SubmitAndWait();
            return;
        }

        if (gpu is not GpuCommandList batch)
            throw new NotSupportedException("Filtering requires temporary storage.");
        if (quote == escape || a == quote || b == quote || c == quote || d == quote ||
            a == escape || b == escape || c == escape || d == escape)
        {
            throw new ArgumentException("Use distinct delimiters outside the removal set.");
        }

        int n = input.Length;
        Require(output, n);
        Require(written, 1);
        if (input == output && n != 0)
        {
            input = batch.Temporary<byte>(n);
            batch.Copy(output, input, 0, 0, n);
        }

        var markers = batch.Temporary<int>(n);
        var quotes = batch.Temporary<int>(n);
        batch.Dispatch(MarkNonEscape, n, 1, [(uint)n, escape], input, markers);
        Scan(batch, markers, markers, n, false, true);
        batch.Dispatch(MarkQuotes, n, 1, [(uint)n, quote], input, markers, quotes);
        batch.PrefixSum(quotes, quotes, n);
        batch.Dispatch(MarkKept, n, 1, [(uint)n, a, b, c, d], input, quotes, markers);
        if (n == 0)
            batch.Dispatch(ScanCount, 1, 1, [0, 0], markers, written);
        else
            batch.Compact(input, markers, output, written, n);
    }

    /// <summary>Copy the contiguous prefix of allowed ASCII code units.</summary>
    public static void CopyAscii(IGpuDispatcher gpu, GpuBuffer<short> input, GpuBuffer<byte> output,
        GpuBuffer<int> written, byte minimum, byte exceptA, byte exceptB)
    {
        if (gpu is GpuDevice device)
        {
            using var commands = device.CreateCommandList();
            CopyAscii(commands, input, output, written, minimum, exceptA, exceptB);
            _ = commands.SubmitAndWait();
            return;
        }

        if (gpu is not GpuCommandList batch)
            throw new NotSupportedException("ASCII conversion requires temporary storage.");
        int n = input.Length;
        Require(output, n);
        Require(written, 1);
        var invalid = batch.Temporary<int>(n);
        batch.Dispatch(MarkInvalid, n, 1, [(uint)n, minimum, exceptA, exceptB], input, invalid);
        batch.PrefixSum(invalid, invalid, n);
        batch.Dispatch(CopyPrefix, Math.Max(n, 1), 1, [(uint)n], input, invalid, output, written);
    }
}
