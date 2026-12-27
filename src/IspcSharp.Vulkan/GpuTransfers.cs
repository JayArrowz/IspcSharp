using System;
using System.Runtime.InteropServices;
using Silk.NET.Vulkan;

namespace IspcSharp.Vulkan;

public sealed unsafe partial class GpuDevice
{
    internal GpuBuffer CreateStaging(GpuBuffer target, int bytes)
    {
        lock (_gate)
        {
            Validate(target);
            var staging = new GpuBuffer<int>(this, AllocateStorage(bytes, staging: true), bytes / 4);
            _ = _buffers.Add(staging);
            return staging;
        }
    }

    private Span<byte> MapStaging(Allocation allocation)
    {
        void* address;
        Check(_vk.MapMemory(_device, allocation.Memory, 0, (ulong)allocation.Bytes, 0, &address));
        return new Span<byte>(address, allocation.Bytes);
    }

    internal void Stage<T>(GpuBuffer staging, ReadOnlySpan<T> data) where T : unmanaged
    {
        lock (_gate)
        {
            Validate(staging);
            var bytes = MapStaging(staging.Storage);
            try
            {
                if (GpuLayout<T>.RequiresPacking)
                    GpuLayout<T>.Expand(data, MemoryMarshal.Cast<byte, int>(bytes));
                else
                    MemoryMarshal.AsBytes(data).CopyTo(bytes);
            }
            finally { _vk.UnmapMemory(_device, staging.Storage.Memory); }
        }
    }

    private void ReadStaging(Transfer transfer)
    {
        var allocation = transfer.Staging.Storage;
        var bytes = MapStaging(allocation);
        try
        { transfer.Readback!(bytes); }
        finally { _vk.UnmapMemory(_device, allocation.Memory); }
    }

    private void RecordCopy(GpuBuffer buffer, Transfer transfer)
    {
        bool upload = transfer.Readback == null;
        var staging = transfer.Staging.Storage;
        var region = new BufferCopy
        {
            Size = (ulong)staging.Bytes,
            SrcOffset = upload ? 0 : (ulong)transfer.Offset,
            DstOffset = upload ? (ulong)transfer.Offset : 0
        };
        _vk.CmdCopyBuffer(_commands, upload ? staging.Buffer : buffer.Storage.Buffer,
            upload ? buffer.Storage.Buffer : staging.Buffer, 1, &region);
    }
}
