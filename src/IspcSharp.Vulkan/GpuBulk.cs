using System;

namespace IspcSharp.Vulkan;

public static partial class GpuAlgorithms
{
    public static void Transpose<T>(IGpuDispatcher gpu, GpuBuffer<T> input, GpuBuffer<T> output, int rows, int columns)
        where T : unmanaged
    {
        ArgumentOutOfRangeException.ThrowIfNegative(rows);
        ArgumentOutOfRangeException.ThrowIfNegative(columns);
        int count = checked(rows * columns);
        if (input == output || count != input.Length || output.Length != count ||
            (typeof(T) != typeof(float) && typeof(T) != typeof(double) && typeof(T) != typeof(int) && typeof(T) != typeof(long)))
        {
            throw new ArgumentException("Transpose needs distinct matrices with matching dimensions.");
        }

        gpu.Dispatch(GpuLayout<T>.Stride == 4 ? Transpose32 : Transpose64, columns, rows, [(uint)columns, (uint)rows], input, output);
    }

    public static void MultiplyTile(IGpuDispatcher gpu, GpuBuffer<sbyte> left, GpuBuffer<sbyte> right, GpuBuffer<int> output)
    {
        Require(left, 1024);
        Require(right, 1024);
        Require(output, 256);
        gpu.Dispatch(SignedTile, 256, 1, [256], left, right, output);
    }

    public static void HalfApply(IGpuDispatcher gpu, GpuBuffer<Half> x, GpuBuffer<Half> y, GpuBuffer<Half> output,
        int operation)
    {
        if (x.Length != y.Length)
            throw new ArgumentException("Half input lengths must match.");
        HalfApply(gpu, x, y, output, 0, x.Length, operation);
    }

    public static void HalfApply(IGpuDispatcher gpu, GpuBuffer<Half> x, GpuBuffer<Half> y, GpuBuffer<Half> output,
        int start, int end, int operation)
    {
        if (end <= start)
            return;
        ArgumentOutOfRangeException.ThrowIfNegative(start);
        Require(x, end);
        Require(y, end);
        Require(output, end);
        GpuKernel kernel = operation switch
        {
            0 => HalfFAdd,
            1 => HalfFSub,
            2 => HalfFMul,
            3 => HalfFDiv,
            _ => throw new ArgumentOutOfRangeException(nameof(operation))
        };
        gpu.Dispatch(kernel, end - start, 1, [(uint)(end - start), (uint)start, 0], x, y, output);
    }

    // Prefix helpers report the first element left to the caller. Vulkan
    // can process the entire valid range without a CPU alignment prologue.
    private static int Stream(IGpuDispatcher gpu, GpuKernel kernel, GpuBuffer x, GpuBuffer y,
        GpuBuffer output, int start, int end, float gain = 0)
    {
        if (start < 0 || start >= end || end > y.Length || end > output.Length ||
            (kernel != LookupWords && end > x.Length) || output == x || output == y)
        {
            return start;
        }

        uint extra = kernel == StreamMultiplyAdd ? BitConverter.SingleToUInt32Bits(gain) : (uint)x.Length;
        gpu.Dispatch(kernel, end - start, 1, [(uint)(end - start), (uint)start, extra], x, y, output);
        return end;
    }

    public static int AddStreaming(IGpuDispatcher gpu, GpuBuffer<float> x, GpuBuffer<float> y, GpuBuffer<float> output,
        int start, int end) => Stream(gpu, StreamAdd, x, y, output, start, end);

    public static int MultiplyAddBlocks(IGpuDispatcher gpu, GpuBuffer<float> x, float gain, GpuBuffer<float> y,
        GpuBuffer<float> output, int start, int end) => Stream(gpu, StreamMultiplyAdd, x, y, output, start, end, gain);

    public static int MultiplyHigh(IGpuDispatcher gpu, GpuBuffer<short> x, GpuBuffer<short> y, GpuBuffer<short> output,
        int start, int end) => Stream(gpu, HighProduct, x, y, output, start, end);

    public static int Lookup<T>(IGpuDispatcher gpu, GpuBuffer<T> source, GpuBuffer<int> indices, GpuBuffer<T> output,
        int start, int end) where T : unmanaged
    {
        if (typeof(T) != typeof(int) && typeof(T) != typeof(float))
            throw new ArgumentException("Lookup requires int or float values.");
        if (start < 0 || end <= start || end - start < 256 || end > indices.Length || end > output.Length)
            return start;
        return Stream(gpu, LookupWords, source, indices, output, start, end - ((end - start) % System.Numerics.Vector<int>.Count));
    }

    public static int TopK(IGpuDispatcher gpu, GpuBuffer<int> scores, GpuBuffer<int> indices)
    {
        if (scores == indices)
            throw new ArgumentException("Scores and indices overlap.");
        int k = Math.Min(scores.Length, indices.Length);
        if (k != 0)
            gpu.Dispatch(RankScores, 128, 1, [(uint)scores.Length, (uint)k], scores, indices);
        return k;
    }

    public static int Extremum(IGpuDispatcher gpu, GpuBuffer<float> values, int start, int end, bool maximum, GpuBuffer<float> result)
    {
        if (start < 0 || end <= start || end > values.Length)
            return start;
        Require(result, 1);
        if (values == result)
            throw new ArgumentException("Use a separate extremum accumulator.");
        gpu.Dispatch(FloatExtremum, 128, 1, [(uint)start, (uint)end, maximum ? 1u : 0u], values, result);
        return end;
    }

    public static void SumBytes(IGpuDispatcher gpu, GpuBuffer<byte> input, GpuBuffer<long> result)
    {
        Require(result, 1);
        if (gpu is GpuDevice device)
        {
            using var commands = device.CreateCommandList();
            SumBytes(commands, input, result);
            _ = commands.SubmitAndWait();
            return;
        }

        if (gpu is not GpuCommandList batch)
            throw new NotSupportedException("Byte sums require a Vulkan command list.");
        int blocks = input.Length == 0 ? 0 : 1 + ((input.Length - 1) / 128);
        var totals = batch.Temporary<long>(Math.Max(1, blocks));
        if (blocks > 0)
            batch.Dispatch(ByteTotals, input.Length, 1, [(uint)input.Length], input, totals);
        batch.Dispatch(CombineTotals, 128, 1, [(uint)blocks], totals, result);
    }

    public static int PackGreaterThan(IGpuDispatcher gpu, GpuBuffer<float> input, GpuBuffer<float> output,
        float threshold, int start, int end, int written, GpuBuffer<int> count)
    {
        Require(count, 1);
        if (gpu is GpuDevice device)
        {
            using var commands = device.CreateCommandList();
            int next = PackGreaterThan(commands, input, output, threshold, start, end, written, count);
            _ = commands.SubmitAndWait();
            return next;
        }

        if (gpu is not GpuCommandList batch)
            throw new NotSupportedException("Packing requires a Vulkan command list.");
        if (start < 0 || end <= start || end > input.Length || (uint)written > (uint)output.Length ||
            end - start > output.Length - written || input == output)
        {
            batch.Dispatch(ScanCount, 1, 1, [0, (uint)written], count, count);
            return start;
        }

        var flags = batch.Temporary<int>(end);
        batch.Dispatch(ThresholdFlags, end, 1, [(uint)end, (uint)start, BitConverter.SingleToUInt32Bits(threshold)], input, flags);
        CompactCore(batch, input, flags, output, count, end, written, start);
        return end;
    }
}
