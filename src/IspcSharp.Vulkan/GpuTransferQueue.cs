using System;
using Silk.NET.Vulkan;

namespace IspcSharp.Vulkan;

public sealed unsafe partial class GpuDevice
{
    private int _transferFamily;
    private Queue _transferQueue;
    private Slot? _transferSlot;
    private Semaphore _ready, _copied;

    private void InitializeTransferQueue()
    {
        _vk.GetDeviceQueue(_device, (uint)_transferFamily, 0, out _transferQueue);
        _transferSlot = new Slot(0);
        InitializeSlot(_transferSlot);
        var info = new SemaphoreCreateInfo { SType = StructureType.SemaphoreCreateInfo };
        Check(_vk.CreateSemaphore(_device, in info, null, out _ready));
        Check(_vk.CreateSemaphore(_device, in info, null, out _copied));
    }

    private void DestroyTransferQueue()
    {
        if (_transferSlot == null)
            return;
        _vk.DestroySemaphore(_device, _ready, null);
        _vk.DestroySemaphore(_device, _copied, null);
        Destroy(_transferSlot);
    }

    private static bool CopiesOnly(ReadOnlySpan<PendingDispatch> batch)
    {
        foreach (ref readonly var call in batch)
        {
            if (call.Copy == null)
                return false;
        }

        return true;
    }

    // Preserve the public FIFO contract across queue families, including
    // compute -> copy -> compute dependencies. The return fence covers both
    // binary semaphore waits before the slot can be recycled.
    private void SubmitCopies(SubmitInfo copies, Fence fence)
    {
        var ready = _ready;
        var copied = _copied;
        var stages = PipelineStageFlags.AllCommandsBit;
        var release = new SubmitInfo
        {
            SType = StructureType.SubmitInfo,
            SignalSemaphoreCount = 1,
            PSignalSemaphores = &ready
        };
        copies.WaitSemaphoreCount = 1;
        copies.PWaitSemaphores = &ready;
        copies.PWaitDstStageMask = &stages;
        copies.SignalSemaphoreCount = 1;
        copies.PSignalSemaphores = &copied;
        var acquire = new SubmitInfo
        {
            SType = StructureType.SubmitInfo,
            WaitSemaphoreCount = 1,
            PWaitSemaphores = &copied,
            PWaitDstStageMask = &stages
        };
        Check(_vk.QueueSubmit(_queue, 1, &release, default));
        Check(_vk.QueueSubmit(_transferQueue, 1, &copies, default));
        Check(_vk.QueueSubmit(_queue, 1, &acquire, fence));
    }
}
