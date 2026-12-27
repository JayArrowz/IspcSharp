using System;
using System.Runtime.InteropServices;

namespace IspcSharp.Vulkan;

public static partial class GpuAlgorithms
{
    private static class SegmentPipeline
    {
        internal static readonly GpuKernel Kernel = Load();

        private static GpuKernel Load()
        {
            return new GpuKernel(Read("Segments"), 5, 5, false)
            {
                CustomBounds = true,
                FullSubgroupVariant = Read("Segments32")
            };
        }

        private static uint[] Read(string module)
        {
            using var stream = typeof(GpuAlgorithms).Assembly.GetManifestResourceStream(module + ".spv")!;
            var code = new byte[stream.Length];
            stream.ReadExactly(code);
            return MemoryMarshal.Cast<byte, uint>(code).ToArray();
        }
    }

    /// <summary>Inclusive wrapping sum per row. Offsets are nondecreasing element offsets with an end sentinel.
    /// Sizes receives the row lengths, or -1 for invalid bounds. Output uses the same offsets.</summary>
    public static void SegmentedScan(this GpuCommandList list, GpuBuffer<int> values, GpuBuffer<int> offsets,
        GpuBuffer<int> output, GpuBuffer<int> sizes)
        => Segments(list, values, values, offsets, output, sizes, 0, 0);

    /// <summary>Fused flag scan and stable compaction per row. Selected values start at the original
    /// row offset. Sizes receives selected counts. Unused elements are unspecified.</summary>
    public static void SegmentedCompact(this GpuCommandList list, GpuBuffer<int> values, GpuBuffer<int> flags,
        GpuBuffer<int> offsets, GpuBuffer<int> output, GpuBuffer<int> sizes)
        => Segments(list, values, flags, offsets, output, sizes, 1, 0);

    /// <summary>Fused MSB-first bit packing. Each row starts at a multiple of bytesPerRow (a positive
    /// multiple of four). Widths are 0..32. Sizes receives byte lengths, or -1 for an invalid row.
    /// Discard all bytes of an invalid row.</summary>
    public static void SegmentedPackBits(this GpuCommandList list, GpuBuffer<uint> values, GpuBuffer<int> widths,
        GpuBuffer<int> offsets, GpuPackedBytes output, int bytesPerRow, GpuBuffer<int> sizes)
    {
        if (bytesPerRow <= 0 || bytesPerRow % 4 != 0 || (long)bytesPerRow * (offsets.Length - 1) > output.Length ||
            bytesPerRow > int.MaxValue / 8 || values.Length > int.MaxValue / 32)
        {
            throw new ArgumentOutOfRangeException(nameof(bytesPerRow));
        }

        Segments(list, values, widths, offsets, output.Words, sizes, 2, bytesPerRow / 4);
    }

    /// <summary>Descending signed scores, breaking ties by smaller original index. Writes absolute indices
    /// at row * k, with sizes reporting the valid prefix. Rows over 1024 elements report -1.</summary>
    public static void SegmentedTopK(this GpuCommandList list, GpuBuffer<int> scores, GpuBuffer<int> offsets,
        int k, GpuBuffer<int> indices, GpuBuffer<int> sizes)
    {
        if (k is < 1 or > 1024)
            throw new ArgumentOutOfRangeException(nameof(k));
        Segments(list, scores, scores, offsets, indices, sizes, 3, k);
    }

    private static void Segments(GpuCommandList list, GpuBuffer values, GpuBuffer aux, GpuBuffer<int> offsets,
        GpuBuffer output, GpuBuffer<int> sizes, int mode, int stride)
    {
        int rows = offsets.Length - 1;
        if (rows < 0 || sizes.Length < rows || aux.Length < values.Length ||
            output.Length < (mode < 2 ? values.Length : (long)rows * stride) ||
            output == sizes || output == values || output == aux || output == offsets ||
            sizes == values || sizes == aux || sizes == offsets)
        {
            throw new ArgumentException("Expected compatible, independently writable segment buffers.");
        }

        if (rows > 0)
        {
            list.Dispatch(SegmentPipeline.Kernel, checked(rows * 128), 1,
                [(uint)rows, (uint)values.Length, (uint)mode, (uint)stride, (uint)stride],
                values, aux, offsets, output, sizes);
        }
    }
}
