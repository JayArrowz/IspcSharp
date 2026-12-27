using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Diagnostics;
using System.Threading;
using System.Threading.Tasks;
using Silk.NET.Vulkan;

namespace IspcSharp.Vulkan;

public sealed unsafe partial class GpuDevice
{
    private const int MaxPending = 3;

    // Immediate work has a separate primary slot so it cannot invalidate
    // command lists cached for replay. A semaphore bridge orders optional transfer submissions.
    private sealed class Slot(int index)
    {
        internal readonly int Index = index;
        internal CommandPool _pool;
        internal CommandBuffer _commands;
        internal Fence _fence;
        internal QueryPool _queries;
        internal uint _queryCapacity;
        internal Task<GpuProfile?>? _pending;
        internal PendingDispatch[]? _recording;
        internal bool _profile;
    }

    private readonly Slot _primary = new(0);
    private Slot _current;
    private readonly List<Slot> _slots = [];
    private BlockingCollection<Action>? _completions;
    private Thread? _worker;
    internal int Replays { get; private set; }
    internal int SlotCount => _slots.Count;

    private void InitializeSlot(Slot slot)
    {
        var fenceInfo = new FenceCreateInfo { SType = StructureType.FenceCreateInfo };
        Check(_vk.CreateFence(_device, in fenceInfo, null, out slot._fence));
        var poolInfo = new CommandPoolCreateInfo { SType = StructureType.CommandPoolCreateInfo, QueueFamilyIndex = slot == _transferSlot ? (uint)_transferFamily : _family };
        Check(_vk.CreateCommandPool(_device, in poolInfo, null, out slot._pool));
        var allocate = new CommandBufferAllocateInfo
        {
            SType = StructureType.CommandBufferAllocateInfo,
            CommandPool = slot._pool,
            CommandBufferCount = 1,
            Level = CommandBufferLevel.Primary
        };
        Check(_vk.AllocateCommandBuffers(_device, in allocate, out slot._commands));
    }

    private void Destroy(Slot slot)
    {
        _vk.DestroyCommandPool(_device, slot._pool, null);
        _vk.DestroyQueryPool(_device, slot._queries, null);
        _vk.DestroyFence(_device, slot._fence, null);
    }

    private void InvalidateRecordings()
    {
        _resident = null;
        if (_transferSlot != null)
            _transferSlot._recording = null;
        Array.Clear(_bindings);
        foreach (var slot in _slots)
            slot._recording = null;
    }

    private static void Finish(Slot slot)
    {
        var task = slot._pending;
        slot._pending = null;
        _ = task?.GetAwaiter().GetResult();
    }

    private void Drain()
    {
        if (_transferSlot != null)
            Finish(_transferSlot);
        foreach (var slot in _slots)
            Finish(slot);
    }

    private static bool Matches(Slot slot, ReadOnlySpan<PendingDispatch> batch, bool profile)
    {
        if (slot._recording is not { } prior || prior.Length != batch.Length || profile != slot._profile)
            return false;

        for (int i = 0; i < prior.Length; i++)
        {
            ref readonly var a = ref prior[i];
            ref readonly var b = ref batch[i];
            if (a.Kernel != b.Kernel || a.Indirect != b.Indirect || a.WordOffset != b.WordOffset || a.Width != b.Width || a.Height != b.Height ||
                !a.Uniforms.AsSpan().SequenceEqual(b.Uniforms) || !a.Buffers.AsSpan().SequenceEqual(b.Buffers))
            {
                return false;
            }

            if (a.Copy is { } c && (b.Copy is not { } d || c.Staging != d.Staging ||
                c.Offset != d.Offset || c.SourceOffset != d.SourceOffset || c.Bytes != d.Bytes || (c.Readback == null) != (d.Readback == null)))
            {
                return false;
            }
        }

        return true;
    }

    private Slot Acquire(ReadOnlySpan<PendingDispatch> batch, bool profile)
    {
        Slot? available = null;
        foreach (var slot in _slots)
        {
            if (slot._pending is { IsCompleted: false })
                continue;
            if (Matches(slot, batch, profile))
            {
                available = slot;
                break;
            }

            available ??= slot;
        }

        if (_slots.Count < MaxPending && (available == null || !Matches(available, batch, profile)))
        {
            available = new Slot(_slots.Count + 1);
            try
            {
                InitializeSlot(available);
            }
            catch
            {
                Destroy(available);
                throw;
            }

            _slots.Add(available);
            return available;
        }

        // Oldest first when the bounded submission queue is full.
        available ??= _slots[0];
        Finish(available);
        _ = _slots.Remove(available);
        _slots.Add(available);
        return available;
    }

    private void RecordBatch(Slot slot, ReadOnlySpan<PendingDispatch> batch, bool profile)
    {
        _current = slot;
        if (Matches(slot, batch, profile))
        {
            Replays++;
            return;
        }

        bool cache = batch.Length <= 256;
        StartRecording(slot, cache);
        if (profile)
            StartQueries((uint)batch.Length + 1);
        var active = new HashSet<GpuBuffer>();
        bool reduction = false;
        for (int i = 0; i < batch.Length; i++)
        {
            ref readonly var call = ref batch[i];
            if ((reduction && call.Kernel?.Reduction != null) || active.Overlaps(call.Buffers) ||
                (call.Indirect != null && active.Contains(call.Indirect)))
            {
                BatchBarrier();
                active.Clear();
                reduction = false;
            }

            active.UnionWith(call.Buffers);
            reduction |= call.Kernel?.Reduction != null;
            if (call.Copy is { } copy)
            {
                RecordCopy(call.Buffers[0], copy);
            }
            else if (call.Indirect != null)
            {
                _ = active.Add(call.Indirect);
                RecordPass(call.Kernel!, 0, 0, call.Uniforms, call.Buffers, call.Indirect, call.WordOffset);
            }
            else
            {
                Record(call.Kernel!, call.Width, call.Height, call.Uniforms, call.Buffers);
            }

            if (profile)
                _vk.CmdWriteTimestamp(Commands, PipelineStageFlags.BottomOfPipeBit, Queries, (uint)i + 1);
        }

        EndRecording();
        if (!cache)
            return;
        // Cache bindings and copy direction only. Never retain the host target.
        var saved = batch.ToArray();
        for (int i = 0; i < saved.Length; i++)
        {
            if (saved[i].Copy is { Readback: not null } copy)
                saved[i] = saved[i] with { Copy = copy with { Readback = static _ => { } } };
        }

        slot._profile = profile;
        slot._recording = saved;
    }

    // A single ordered waiter publishes host reads in queue order. Completion
    // never takes _gate. Callers can submit another batch while it waits.
    private void EnsureWorker()
    {
        if (_worker != null)
            return;
        var queue = new BlockingCollection<Action>();
        var worker = new Thread(() =>
        {
            foreach (var complete in queue.GetConsumingEnumerable())
                complete();
        })
        { IsBackground = true, Name = "IspcSharp Vulkan completion" };
        worker.Start();
        _completions = queue;
        _worker = worker;
    }

    internal Task<GpuProfile?> Execute(ReadOnlySpan<PendingDispatch> batch, bool profile, bool background)
    {
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            int count = batch.Length;
            if (count == 0)
                return Task.FromResult(profile ? GpuProfile.Empty : null);

            long start = profile ? Stopwatch.GetTimestamp() : 0;
            List<Transfer>? downloads = null;
            foreach (ref readonly var call in batch)
            {
                if (call.Copy is { } copy)
                {
                    Validate(call.Buffers[0]);
                    Validate(copy.Staging);
                    if (copy.Readback != null)
                        (downloads ??= []).Add(copy);
                }
                else
                {
                    if (call.Indirect != null)
                        Validate(call.Indirect);
                    ValidateDispatch(call.Kernel!, call.Width, call.Height, call.Uniforms, call.Buffers);
                }
            }

            if (background)
                EnsureWorker();
            else
                Drain();

            Slot slot;
            if (background && !profile && _transferSlot != null && CopiesOnly(batch))
            {
                slot = _transferSlot;
                Finish(slot);
            }
            else
            {
                slot = Acquire(batch, profile);
            }

            RecordBatch(slot, batch, profile);
            var submitted = Enqueue(profile);
            GpuProfile? Complete()
            {
                var timing = Wait(slot, submitted);
                if (downloads != null)
                {
                    foreach (var transfer in downloads)
                        ReadStaging(transfer);
                }

                return profile ? ReadProfile(slot, start, count, timing) : null;
            }

            if (!background)
                return Task.FromResult(Complete());

            var result = new TaskCompletionSource<GpuProfile?>(TaskCreationOptions.RunContinuationsAsynchronously);
            slot._pending = result.Task;
            _completions!.Add(() =>
            {
                try
                { result.SetResult(Complete()); }
                catch (Exception e) { result.SetException(e); }
            });
            return result.Task;
        }
    }
}
