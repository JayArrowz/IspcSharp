using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using Silk.NET.Vulkan;

namespace IspcSharp.Vulkan;

public sealed unsafe partial class GpuDevice
{
    // Keep only completed transfers. Use the smallest fitting allocation so
    // variable-length readbacks don't create a pool entry per distinct size.
    private const int IdleLimit = 32 * 1024 * 1024;
    private readonly List<GpuBuffer> _idle = [];
    internal int StagingAllocations { get; private set; }
    internal int IdleBytes { get; private set; }

    internal GpuBuffer CreateStaging(GpuBuffer target, int bytes)
    {
        lock (_gate)
        {
            Validate(target);
            int best = -1;
            for (int i = _idle.Count - 1; i >= 0; i--)
            {
                int capacity = _idle[i].Storage.Bytes;
                if (capacity >= bytes && (best < 0 || capacity < _idle[best].Storage.Bytes))
                    best = i;
                if (capacity == bytes)
                    break;
            }

            if (best >= 0)
            {
                var reused = _idle[best];
                _idle.RemoveAt(best);
                IdleBytes -= reused.Storage.Bytes;
                return reused;
            }

            var staging = new GpuBuffer<int>(this, AllocateStorage(bytes, staging: true), bytes / 4);
            StagingAllocations++;
            _ = _buffers.Add(staging);
            return staging;
        }
    }

    // Only the list that rented these allocations can return them, after its
    // fence and all host readbacks, or when discarded before submission.
    internal void ReturnScratch(ReadOnlySpan<GpuBuffer> buffers)
    {
        if (buffers.IsEmpty)
            return;

        lock (_gate)
        {
            if (_disposed)
                return;
            for (int i = buffers.Length - 1; i >= 0; i--)
            {
                var buffer = buffers[i];
                if (buffer.Storage.Mapped == 0)
                {
                    if (_workspace.Count < 64 && buffer.Storage.Bytes <= IdleLimit - _workspaceBytes)
                    {
                        _workspace.Add(buffer);
                        _workspaceBytes += buffer.Storage.Bytes;
                    }
                    else
                    {
                        buffer.Dispose();
                    }

                    continue;
                }

                int bytes = buffer.Storage.Bytes;
                if (_idle.Count < 64 && bytes <= IdleLimit - IdleBytes)
                {
                    _idle.Add(buffer);
                    IdleBytes += bytes;
                }
                else
                {
                    InvalidateRecordings();
                    _ = _buffers.Remove(buffer);
                    Free(buffer.Storage);
                }
            }
        }
    }

    internal void Stage<T>(GpuBuffer staging, ReadOnlySpan<T> data) where T : unmanaged
    {
        lock (_gate)
        {
            Validate(staging);
            var bytes = new Span<byte>((void*)staging.Storage.Mapped, checked(data.Length * GpuLayout<T>.Stride));
            if (GpuLayout<T>.RequiresPacking)
                GpuLayout<T>.Expand(data, MemoryMarshal.Cast<byte, int>(bytes));
            else
                MemoryMarshal.AsBytes(data).CopyTo(bytes);
        }
    }

    private static void ReadStaging(Transfer transfer)
        => transfer.Readback!(new Span<byte>((void*)transfer.Staging.Storage.Mapped, transfer.Bytes));

    private void RecordCopy(GpuBuffer buffer, Transfer transfer)
    {
        bool upload = transfer.Readback == null;
        var staging = transfer.Staging.Storage;
        var region = new BufferCopy
        {
            Size = (ulong)transfer.Bytes,
            SrcOffset = upload ? (ulong)transfer.SourceOffset : (ulong)transfer.Offset,
            DstOffset = upload ? (ulong)transfer.Offset : 0
        };
        _vk.CmdCopyBuffer(Commands, upload ? staging.Buffer : buffer.Storage.Buffer,
            upload ? buffer.Storage.Buffer : staging.Buffer, 1, &region);
    }
}
