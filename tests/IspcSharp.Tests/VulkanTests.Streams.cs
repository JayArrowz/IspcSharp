using System;
using System.Linq;
using System.Runtime.InteropServices;
using System.Threading.Tasks;
using IspcSharp.Vulkan;
using Xunit;

namespace IspcSharp.Tests;

public partial class VulkanTests
{
    [Requires("ISPCSHARP_VULKAN")]
    public async Task TransferQueueOrdersDependentComputeAndReadbacks()
    {
        using var gpu = GpuDevice.Create(enableSubgroupArithmetic: true, enableTransferQueue: true);
        using var input = gpu.Allocate<int>(257);
        using var cuts = gpu.Upload(new[] { 0, 257 });
        using var scan = gpu.Allocate<int>(257);
        using var copy = gpu.Allocate<int>(257);
        using var counts = gpu.Allocate<int>(1);
        using var list = gpu.CreateCommandList();
        for (int pass = 1; pass <= 5; pass++)
        {
            int[] output = new int[257];
            list.Upload(input, Enumerable.Repeat(pass, 257).ToArray());
            var upload = list.SubmitAsync();
            list.SegmentedScan(input, cuts, scan, counts);
            var first = list.SubmitAsync();
            list.Copy(scan, copy, 0, 0, 257);
            var transfer = list.SubmitAsync();
            list.SegmentedScan(copy, cuts, scan, counts);
            var second = list.SubmitAsync();
            list.Download(scan, output);
            _ = await Task.WhenAll(upload, first, transfer, second, list.SubmitAsync());
            Assert.Equal(Enumerable.Range(1, 257).Select(i => pass * i * (i + 1) / 2), output);
        }
    }

    [Requires("ISPCSHARP_VULKAN")]
    public void SegmentsRespectPartialTilesEmptyRowsStableTiesAndPacking()
    {
        CheckSegments(true);
        CheckSegments(false);
    }

    private static void CheckSegments(bool enableSubgroups)
    {
        using var gpu = GpuDevice.Create(enableSubgroups);
        Assert.True(gpu.MaxLinearGroupSize >= 128);
        if (!enableSubgroups)
            Assert.False(gpu.FullSubgroups32Enabled);
        int[] offsets = [0, 0, 1, 32, 161, 402, 1426];
        int[] data = [.. Enumerable.Range(0, offsets[^1]).Select(i => i % 17 == 0 ? int.MinValue : i % 7 - 3)];
        int[] flags = [.. data.Select(x => x == 1 ? 0 : x)];
        int[] widths = [.. Enumerable.Range(0, data.Length).Select(i => i % 33)];
        int rows = offsets.Length - 1;
        using var values = gpu.Upload(data);
        using var unsigned = gpu.Upload(data.Select(v => (uint)v).ToArray());
        using var mask = gpu.Upload(flags);
        using var bits = gpu.Upload(widths);
        using var cuts = gpu.Upload(offsets);
        using var scan = gpu.Allocate<int>(data.Length);
        using var compact = gpu.Allocate<int>(data.Length);
        using var top = gpu.Allocate<int>(rows * 12);
        using var packed = new GpuPackedBytes(gpu, rows * 4096, mapped: true);
        using var counts = gpu.Allocate<int>(rows);
        using var selected = gpu.Allocate<int>(rows);
        using var lengths = gpu.Allocate<int>(rows);
        using var sizes = gpu.Allocate<int>(rows);
        using var batch = gpu.CreateCommandList();
        batch.SegmentedScan(values, cuts, scan, counts);
        batch.SegmentedCompact(values, mask, cuts, compact, selected);
        batch.SegmentedTopK(values, cuts, 12, top, sizes);
        batch.SegmentedPackBits(unsigned, bits, cuts, packed, 4096, lengths);
        _ = batch.SubmitAndWait();
        var words = gpu.MapStorage(packed.Words).ToArray();
        var sums = scan.Download();
        var kept = compact.Download();
        var winners = top.Download();
        var n = counts.Download();
        var pick = selected.Download();
        var bytes = lengths.Download();
        var valid = sizes.Download();
        for (int row = 0; row < rows; row++)
        {
            int start = offsets[row], end = offsets[row + 1];
            var indices = Enumerable.Range(start, end - start);
            Assert.Equal(end - start, n[row]);
            Assert.Equal(indices.Where(i => flags[i] != 0).Select(i => data[i]), kept[start..(start + pick[row])]);
            Assert.Equal(indices.OrderByDescending(i => data[i]).Take(12), winners[(row * 12)..(row * 12 + valid[row])]);
            int sum = 0, pos = 0;
            for (int i = start; i < end; i++)
            {
                sum = unchecked(sum + data[i]);
                Assert.Equal(sum, sums[i]);
                for (int b = widths[i] - 1; b >= 0; b--, pos++)
                {
                    int shift = (pos & 24) + 7 - (pos & 7);
                    Assert.Equal((uint)((data[i] >> b) & 1), (words[row * 1024 + pos / 32] >> shift) & 1);
                }
            }

            Assert.Equal((pos + 7) / 8, bytes[row]);
        }

        _ = Assert.Throws<ArgumentException>(() => batch.SegmentedScan(values, cuts, values, counts));
        bits.Upload([33], 0);
        batch.SegmentedPackBits(unsigned, bits, cuts, packed, 4, lengths);
        _ = batch.SubmitAndWait();
        Assert.Equal([0, -1, -1, -1, -1, -1], lengths.Download());
    }

    [Requires("ISPCSHARP_VULKAN")]
    public void NativeReadbackUsesOnlyTheSelectedRange()
    {
        using var gpu = GpuDevice.Create();
        using var commands = gpu.CreateCommandList();
        using var buffer = gpu.Upload(new uint[] { 99, 10, 20, 30 });
        nint target = Marshal.AllocHGlobal(12);
        try
        {
            Marshal.WriteInt32(target, 8, 123);
            commands.DownloadNative(buffer, 1, target, 2);
            _ = commands.SubmitAndWait();
            Assert.Equal(10, Marshal.ReadInt32(target));
            Assert.Equal(20, Marshal.ReadInt32(target, 4));
            Assert.Equal(123, Marshal.ReadInt32(target, 8));
        }
        finally
        {
            Marshal.FreeHGlobal(target);
        }
    }

    [Requires("ISPCSHARP_VULKAN")]
    public void CopyTracksBothDependenciesAndReplaysOnlyMatchingRanges()
    {
        using var gpu = GpuDevice.Create();
        using var source = gpu.AllocateMapped<int>(8);
        using var local = gpu.Allocate<int>(6);
        using var result = gpu.AllocateMapped<int>(8);
        using var list = gpu.CreateCommandList();
        for (int n = 0; n < 6; n++)
        {
            int from = n % 3;
            int[] data = [.. Enumerable.Range(n * 10, 8)];
            data.CopyTo(gpu.MapStorage(source));
            gpu.MapStorage(result).Fill(-1);
            list.Copy(source, local, from, 2, 4);
            list.Copy(local, result, 2, 1, 4);
            list.Copy(source, local, 0, 0, 0);
            _ = list.SubmitAndWait();
            Assert.Equal([-1, data[from], data[from + 1], data[from + 2], data[from + 3], -1, -1, -1],
                gpu.MapStorage(result).ToArray());
        }

        _ = Assert.Throws<ArgumentException>(() => list.Copy(source, source, 0, 1, 1));
        _ = Assert.Throws<ArgumentOutOfRangeException>(() => list.Copy(source, result, 0, 0, -1));
        _ = Assert.Throws<ArgumentOutOfRangeException>(() => list.Copy(source, result, 7, 0, 2));
        _ = Assert.Throws<ArgumentOutOfRangeException>(() => list.Copy(source, result, 0, 8, 1));
    }

    private sealed class Indirect(GpuCommandList list, GpuBuffer<uint> counts) : IGpuDispatcher
    {
        public void Dispatch(GpuKernel kernel, int width, int height, ReadOnlySpan<uint> uniforms,
            params ReadOnlySpan<GpuBuffer> buffers)
            => list.DispatchIndirect(kernel, counts, 1, width, height, uniforms, buffers);
    }

    [Requires("ISPCSHARP_VULKAN")]
    public void IndirectReplayReadsFreshCountsAndScratchIsReused()
    {
        using var gpu = GpuDevice.Create();
        using var commands = gpu.CreateCommandList();
        using var groups = gpu.Allocate<uint>(4);
        using var data = gpu.AllocateMapped<int>(256);
        using var result = gpu.Allocate<int>(256);
        var indirect = new Indirect(commands, groups);
        foreach (int count in new[] { 1, 0, 2 })
        {
            var input = Enumerable.Range(1, 256).ToArray();
            input.CopyTo(gpu.MapStorage(data));
            commands.Upload(groups, [0u, (uint)count, 1u, 1u]);
            GpuKernels.Shift_Gpu(indirect, data, 1, 256);
            commands.PrefixSum(data, result, 256);
            _ = commands.SubmitAndWait();
            GpuKernels.Shift(input, 1, count * 128);
            Assert.Equal(input, gpu.MapStorage(data).ToArray());
            Assert.Equal(input.Sum(), result.Download()[^1]);
        }

        Assert.Equal(2, gpu.TemporaryAllocations);
        using var packed = new GpuPackedBytes(gpu, 5);
        byte[] expected = [1, 2, 3, 4, 5];
        packed.Upload(expected);
        var read = new byte[5];
        packed.Download(read);
        Assert.Equal(expected, read);
        Assert.Equal(2, packed.Words.Length);
    }
}
