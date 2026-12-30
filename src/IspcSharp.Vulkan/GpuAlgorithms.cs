using System;
using System.Numerics;

namespace IspcSharp.Vulkan;

/// <summary>Resident multi-pass algorithms. Dimensions and offsets are in elements.</summary>
public static partial class GpuAlgorithms
{
    private static void Require(GpuBuffer buffer, int count)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(count);
        if (buffer.Length < count)
            throw new ArgumentException("Buffer is smaller than the requested domain.");
    }

    /// <summary>Inclusive integer scan. Input and output may be the same buffer.</summary>
    public static void PrefixSum(this GpuCommandList batch, GpuBuffer<int> input, GpuBuffer<int> output, int count, bool flags = false)
        => Scan(batch, input, output, count, flags, false);

    private static void Scan(GpuCommandList batch, GpuBuffer<int> input, GpuBuffer<int> output, int count, bool flags, bool maximum)
    {
        Require(input, count);
        Require(output, count);
        if (count == 0)
            return;
        int blocks = 1 + ((count - 1) / 128);
        var totals = batch.Temporary<int>(blocks);
        batch.Dispatch(maximum ? ScanMaxBlocks : ScanBlocks, count, 1, [(uint)count, flags ? 1u : 0u], input, output, totals);
        if (blocks > 1)
        {
            Scan(batch, totals, totals, blocks, false, maximum);
            batch.Dispatch(maximum ? MaxOffsets : AddOffsets, count, 1, [(uint)count], output, totals);
        }
    }

    /// <summary>Pack selected words in input order. Any nonzero flag selects the element.</summary>
    public static void Compact<T>(this GpuCommandList batch, GpuBuffer<T> input, GpuBuffer<int> flags,
        GpuBuffer<T> output, GpuBuffer<int> written, int count) where T : unmanaged
        => CompactCore(batch, input, flags, output, written, count, 0, 0);

    private static void CompactCore<T>(GpuCommandList batch, GpuBuffer<T> input, GpuBuffer<int> flags,
        GpuBuffer<T> output, GpuBuffer<int> written, int count, int offset, int skipped) where T : unmanaged
    {
        if (GpuLayout<T>.Stride != 4 || input == output || flags == (GpuBuffer)output || written == (GpuBuffer)output)
            throw new ArgumentException("Compaction requires one-word elements and a separate output.");
        Require(input, count);
        ArgumentOutOfRangeException.ThrowIfNegative(offset);
        Require(output, checked(count + offset - skipped));
        Require(flags, count);
        Require(written, 1);
        var prefix = batch.Temporary<int>(count);
        batch.PrefixSum(flags, prefix, count, flags: true);
        batch.Dispatch(CompactWords, count, 1, [(uint)count, (uint)offset], input, flags, prefix, output);
        batch.Dispatch(ScanCount, 1, 1, [(uint)count, (uint)offset], prefix, written);
    }

    /// <summary>Run a generated predicate, then pack its selected values in input order.</summary>
    public static void Filter<T>(IGpuDispatcher gpu, GpuKernel kernel, int count, int outputIndex, int offset, int start,
        GpuBuffer<T> output, GpuBuffer<int> written, ReadOnlySpan<uint> uniforms, params ReadOnlySpan<GpuBuffer> buffers)
        where T : unmanaged
    {
        Require(output, count);
        Require(written, 1);
        if (gpu is GpuDevice device)
        {
            using var commands = device.CreateCommandList();
            Filter(commands, kernel, count, outputIndex, offset, start, output, written, uniforms, buffers);
            _ = commands.SubmitAndWait();
            return;
        }

        if (gpu is not GpuCommandList batch)
            throw new NotSupportedException("A filter needs a Vulkan command list for temporary storage.");
        var values = batch.Temporary<T>(count);
        var flags = batch.Temporary<int>(count);
        GpuBuffer[] args = [.. buffers, flags];
        args[outputIndex] = values;
        batch.Dispatch(kernel, count, 1, uniforms, args);
        CompactCore(batch, values, flags, output, written, count, offset, Math.Min(start, count));
    }

    /// <summary>Atomic word scatter. Out-of-range indices are ignored. Duplicate indices have an unspecified winner.</summary>
    public static void Scatter<T>(this IGpuDispatcher gpu, GpuBuffer<T> values, GpuBuffer<int> indices,
        GpuBuffer<T> output, int count) where T : unmanaged
    {
        if (GpuLayout<T>.Stride != 4 || values == output || indices == (GpuBuffer)output)
            throw new ArgumentException("Scatter requires one-word elements and a separate output.");
        Require(values, count);
        Require(indices, count);
        gpu.Dispatch(ScatterWords, count, 1, [(uint)count, (uint)output.Length], values, indices, output);
    }

    /// <summary>In-place unnormalized forward radix-2 transform.</summary>
    public static void Fft(this IGpuDispatcher gpu, GpuBuffer<float> real, GpuBuffer<float> imaginary)
    {
        int n = real.Length;
        if (real == imaginary || imaginary.Length != n || !BitOperations.IsPow2(n))
            throw new ArgumentException("FFT requires separate buffers of the same power-of-two length.");
        if (n == 1)
            return;
        if (gpu is GpuDevice device)
        {
            using var batch = device.CreateCommandList();
            batch.Fft(real, imaginary);
            _ = batch.SubmitAndWait();
            return;
        }

        gpu.Dispatch(ReverseBits, n, 1, [(uint)n, 32u - (uint)BitOperations.Log2((uint)n)], real, imaginary);
        for (int half = 1; half < n; half *= 2)
        {
            gpu.Dispatch(Butterflies, n / 2, 1,
                [(uint)n / 2, (uint)half, 0, BitConverter.SingleToUInt32Bits(-MathF.PI / half)], real, imaginary);
        }
    }

    public static void Fft(this IGpuDispatcher gpu, GpuBuffer<float> real, GpuBuffer<float> imaginary, int count)
    {
        if (count != real.Length)
            throw new ArgumentException("FFT length must equal the buffer length.", nameof(count));
        gpu.Fft(real, imaginary);
    }

    public static void FftGroup(this IGpuDispatcher gpu, GpuBuffer<float> real, GpuBuffer<float> imaginary,
        int start, int half, float angle)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(start);
        ArgumentOutOfRangeException.ThrowIfNegative(half);
        if (real == imaginary)
            throw new ArgumentException("Butterflies require separate real and imaginary buffers.");
        int end = checked(start + (2 * half));
        Require(real, end);
        Require(imaginary, end);
        gpu.Dispatch(Butterflies, half, 1, [(uint)half, (uint)half, (uint)start, BitConverter.SingleToUInt32Bits(angle)], real, imaginary);
    }

    /// <summary>Benchmark valid shared-memory tile sizes on this problem and return the fastest.
    /// This performs real multiplications and overwrites the output. Reuse the returned size.</summary>
    public static int TuneMatMul<T>(this GpuDevice gpu, GpuBuffer<T> a, GpuBuffer<T> b, GpuBuffer<T> c,
        int rows, int inner, int columns, bool transposeRight = false) where T : unmanaged
    {
        using var batch = gpu.CreateCommandList(gpu.SupportsTimestamps);
        double Measure(int size)
        {
            long start = System.Diagnostics.Stopwatch.GetTimestamp();
            batch.MatMul(a, b, c, rows, inner, columns, transposeRight, tileSize: size);
            var profile = batch.SubmitAndWait();
            return profile?.GpuMicroseconds ?? System.Diagnostics.Stopwatch.GetElapsedTime(start).TotalMicroseconds;
        }

        _ = Measure(8);
        if (!gpu.SupportsLargeMatrixTiles)
            return 8;
        _ = Measure(16);
        double[] small = new double[7], large = new double[7];
        for (int i = 0; i < small.Length; i++)
        {
            bool reverse = (i & 1) != 0;
            (reverse ? large : small)[i] = Measure(reverse ? 16 : 8);
            (reverse ? small : large)[i] = Measure(reverse ? 8 : 16);
        }

        Array.Sort(small);
        Array.Sort(large);
        return large[3] < small[3] ? 16 : 8;
    }

    /// <summary>Row-major matrix product. Set transposeRight when the right operand is already transposed.</summary>
    public static void MatMul<T>(this IGpuDispatcher gpu, GpuBuffer<T> a, GpuBuffer<T> b, GpuBuffer<T> c,
        int rows, int inner, int columns, bool transposeRight = false, int firstRow = 0, int tileSize = 8) where T : unmanaged
    {
        ArgumentOutOfRangeException.ThrowIfNegative(rows);
        ArgumentOutOfRangeException.ThrowIfNegative(inner);
        ArgumentOutOfRangeException.ThrowIfNegative(columns);
        ArgumentOutOfRangeException.ThrowIfNegative(firstRow);
        if (a == c || b == c)
            throw new ArgumentException("Matrix output cannot alias an input.");
        Require(a, checked((firstRow + rows) * inner));
        Require(b, checked(inner * columns));
        Require(c, checked((firstRow + rows) * columns));
        if (tileSize is not (8 or 16))
            throw new ArgumentOutOfRangeException(nameof(tileSize));
        bool small = tileSize == 8;
        var kernel = typeof(T) == typeof(float) ? small ? MatrixF8 : MatrixF16
            : typeof(T) == typeof(int) ? small ? MatrixI8 : MatrixI16
            : typeof(T) == typeof(double) ? small ? MatrixD8 : MatrixD16
            : typeof(T) == typeof(long) ? small ? MatrixL8 : MatrixL16
            : throw new NotSupportedException("Matrix elements must be float, double, int or long.");
        gpu.Dispatch(kernel, columns, rows, [(uint)rows, (uint)inner, (uint)columns, (uint)firstRow, transposeRight ? 1u : 0u], a, b, c);
    }
}
