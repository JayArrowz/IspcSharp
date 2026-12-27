using System;
using System.Collections.Generic;
using System.Linq;
using System.Threading.Tasks;
using IspcSharp.Vulkan;
using Xunit;

namespace IspcSharp.Tests;

public partial class VulkanTests
{
    [Fact]
    public void WorkloadLearnsPerSizeAndRunsExactlyOnePath()
    {
        var workload = new GpuWorkload();
        int calls = 0;
        for (int i = 0; i < 22; i++)
        {
            foreach (int n in new[] { 32, 1024 })
            {
                bool gpu = workload.ChooseGpu(n);
                int elapsed = gpu ? (n == 32 ? 98 : 50) : 100;
                workload.Record(n, gpu, TimeSpan.FromTicks(i < 4 ? 5000 : elapsed));
            }
        }

        Assert.False(workload.ChooseGpu(63));
        Assert.True(workload.ChooseGpu(1500));
        Assert.False(workload.ChooseGpu(2048));
        Assert.False(workload.ChooseGpu(1024, gpuAvailable: false));
        Assert.False(workload.Run(1024, () => calls++, null));
        Assert.True(workload.Run(1024, () => throw new InvalidOperationException(), () => calls++));
        Assert.Equal(2, calls);
        workload.Reset();
        Assert.False(workload.ChooseGpu(1024));
        _ = Assert.Throws<ArgumentOutOfRangeException>(() => workload.ChooseGpu(-1));
    }

    [Requires("ISPCSHARP_VULKAN")]
    public void ResidentReplayInvalidatesOnTransferAndUniformChange()
    {
        using var device = GpuDevice.Create();
        int[] expected = [.. Enumerable.Range(1, 513)];
        using var input = device.Upload(expected);
        foreach (int shift in new[] { 2, 2, 3, 3 })
        {
            GpuKernels.Shift_Gpu(device, input, shift, expected.Length);
            GpuKernels.Shift(expected, shift, expected.Length);
        }

        Assert.Equal(2, device.Replays);
        Assert.Equal(expected, input.Download());
        GpuKernels.Shift_Gpu(device, input, 3, expected.Length);
        GpuKernels.Shift(expected, 3, expected.Length);
        Assert.Equal(2, device.Replays);
        Assert.Equal(expected, input.Download());
    }

    [Requires("ISPCSHARP_VULKAN")]
    public void ReplaysRefreshHostDataAndReadbackTargets()
    {
        using var device = GpuDevice.Create();
        using var input = device.Allocate<int>(65);
        using var list = device.CreateCommandList(device.SupportsTimestamps);
        for (int round = 0; round < 12; round++)
        {
            int[] data = [.. Enumerable.Range(round, 65)];
            var expected = data.ToArray();
            int[] result = [.. Enumerable.Repeat(-1, 80)];
            int shift = round < 6 ? 3 : 5;
            int source = round < 9 ? 0 : 2;
            list.Upload(input, data);
            Array.Clear(data);
            GpuKernels.Shift_Gpu(list, input, shift, input.Length);
            list.Download(input, result, source, round, 60);
            var timing = list.SubmitAndWait();
            if (device.SupportsTimestamps)
                Assert.Equal(3, timing!.CommandMicroseconds.Count);
            GpuKernels.Shift(expected, shift, input.Length);
            Assert.Equal(expected[source..(source + 60)], result[round..(round + 60)]);
            Assert.All(result[..round], x => Assert.Equal(-1, x));
            Assert.All(result[(round + 60)..], x => Assert.Equal(-1, x));
        }

        Assert.Equal(2, device.StagingAllocations);
        Assert.Equal(9, device.Replays);
        Assert.Equal(500, device.IdleBytes);
        _ = Assert.Throws<ArgumentOutOfRangeException>(() => list.Download(input, new int[1], 0, 1, 1));
        _ = Assert.Throws<ArgumentOutOfRangeException>(() => list.Download(input, new int[1], 65, 0, 1));
        list.Download(input, [], 65, 0, 0);
        _ = list.SubmitAndWait();
    }

    [Requires("ISPCSHARP_VULKAN")]
    public void SmallerCopiesNeverUseThePooledCapacity()
    {
        using var device = GpuDevice.Create();
        using var buffer = device.Upload(new short[96]);
        using var list = device.CreateCommandList();
        list.Upload(buffer, Enumerable.Repeat((short)7, 96).ToArray());
        _ = list.SubmitAndWait();
        list.Upload(buffer, new short[] { 11, -3 }, 4);
        _ = list.SubmitAndWait();
        var read = new short[9];
        list.Download(buffer, read, 3, 2, 4);
        _ = list.SubmitAndWait();
        Assert.Equal(new short[] { 0, 0, 7, 11, -3, 7, 0, 0, 0 }, read);
        Assert.Equal(1, device.StagingAllocations);
        using (var discarded = device.CreateCommandList())
            discarded.Upload(buffer, new short[] { 42 });
        Assert.Equal(384, device.IdleBytes);
        Assert.Equal((short)7, buffer.Download()[0]);
    }

    [Requires("ISPCSHARP_VULKAN")]
    public async Task QueuedBatchesPreserveBindingsAndDrainBeforeDeviceDisposal()
    {
        var device = GpuDevice.Create();
        using var list = device.CreateCommandList(device.SupportsTimestamps);
        const int N = 131073;
        var input = device.Allocate<int>(N);
        var pending = new List<Task<GpuProfile?>>();
        var results = new int[24][];
        for (int i = 0; i < results.Length; i++)
        {
            var values = Enumerable.Repeat(i + 100, N).ToArray();
            list.Upload(input, values);
            GpuKernels.Shift_Gpu(list, input, i % 7 + 1, N);
            results[i] = new int[3];
            list.Download(input, results[i], N - 3);
            pending.Add(list.SubmitAsync());
        }

        device.Dispose();
        var profiles = await Task.WhenAll(pending);
        Assert.InRange(device.SlotCount, 1, 3);
        for (int i = 0; i < results.Length; i++)
        {
            var expected = Enumerable.Repeat(i + 100, N).ToArray();
            GpuKernels.Shift(expected, i % 7 + 1, N);
            Assert.Equal(expected[^3..], results[i]);
            if (device.SupportsTimestamps)
                Assert.Equal(3, profiles[i]!.CommandMicroseconds.Count);
        }
    }
}
