using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.Linq;
using System.Runtime.InteropServices;
using System.Threading.Tasks;
using Silk.NET.Vulkan;

namespace IspcSharp.Vulkan;

/// <summary>Target for generated GPU kernels. A device runs immediately and a command list defers work.</summary>
public interface IGpuDispatcher
{
    void Dispatch(GpuKernel kernel, int width, int height, ReadOnlySpan<uint> uniforms, params ReadOnlySpan<GpuBuffer> buffers);
}

/// <summary>GPU timestamp intervals include dependencies between kernels. Host time includes recording and waiting.</summary>
public sealed record GpuProfile(TimeSpan HostElapsed, TimeSpan SubmissionElapsed, TimeSpan WaitElapsed,
    IReadOnlyList<double> CommandMicroseconds)
{
    internal static GpuProfile Empty { get; } = new(TimeSpan.Zero, TimeSpan.Zero, TimeSpan.Zero, []);
    public double GpuMicroseconds => CommandMicroseconds.Sum();
}

internal sealed record Transfer(GpuBuffer Staging, int Offset, Action<Span<byte>>? Readback);
internal readonly record struct PendingDispatch(GpuKernel? Kernel, int Width, int Height, uint[] Uniforms,
    GpuBuffer[] Buffers, Transfer? Copy = null);

/// <summary>Single-producer batch. Each submit consumes the list. Dispose discards unsubmitted work.</summary>
public sealed class GpuCommandList : IGpuDispatcher, IDisposable
{
    private readonly List<PendingDispatch> _pending = [];
    private readonly List<GpuBuffer> _scratch = [];

    internal GpuBuffer<T> Temporary<T>(int count) where T : unmanaged
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var buffer = _device.Allocate<T>(count);
        _scratch.Add(buffer);
        return buffer;
    }

    private void Clear()
    {
        _pending.Clear();
        foreach (var buffer in _scratch)
            buffer.Dispose();
        _scratch.Clear();
    }

    private readonly GpuDevice _device;
    private readonly bool _profile;
    private bool _disposed;

    internal GpuCommandList(GpuDevice device, bool profile) => (_device, _profile) = (device, profile);

    public void Dispatch(GpuKernel kernel, int width, int height, ReadOnlySpan<uint> uniforms, params ReadOnlySpan<GpuBuffer> buffers)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        _pending.Add(new PendingDispatch(kernel, width, height, uniforms.ToArray(), [.. buffers]));
    }

    /// <summary>Snapshot host data now. The device copy is ordered with other commands in the batch.</summary>
    public void Upload<T>(GpuBuffer<T> destination, ReadOnlySpan<T> data, int offset = 0) where T : unmanaged
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        int start = destination.ByteOffset(offset, data.Length);
        if (data.IsEmpty)
            return;
        var staging = _device.CreateStaging(destination, checked(data.Length * GpuLayout<T>.Stride));
        _scratch.Add(staging);
        _device.Stage(staging, data);
        _pending.Add(new(null, 0, 0, [], [destination], new(staging, start, null)));
    }

    /// <summary>Copy into a host array after the GPU fence signals. Await submission before using the array.</summary>
    public void Download<T>(GpuBuffer<T> source, T[] destination, int offset = 0) where T : unmanaged
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(destination);
        int start = source.ByteOffset(offset, destination.Length);
        if (destination.Length == 0)
            return;
        var staging = _device.CreateStaging(source, checked(destination.Length * GpuLayout<T>.Stride));
        _scratch.Add(staging);
        _pending.Add(new(null, 0, 0, [], [source], new(staging, start, bytes =>
        {
            if (GpuLayout<T>.RequiresPacking)
                GpuLayout<T>.Pack(MemoryMarshal.Cast<byte, int>(bytes), destination);
            else
                bytes.CopyTo(MemoryMarshal.AsBytes(destination.AsSpan()));
        })));
    }

    /// <summary>Submit Vulkan work before returning. Completion includes all pending host readbacks.</summary>
    public async Task<GpuProfile?> SubmitAsync()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var batch = _pending.ToArray();
        var scratch = _scratch.ToArray();
        _pending.Clear();
        _scratch.Clear();
        try
        {
            return await _device.Execute(batch, _profile, background: true).ConfigureAwait(false);
        }
        finally
        {
            foreach (var buffer in scratch)
                buffer.Dispose();
        }
    }

    /// <summary>Submit once and wait. Returns timing data when profiling was requested.</summary>
    public GpuProfile? SubmitAndWait()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        try
        {
            return _device.Execute(CollectionsMarshal.AsSpan(_pending), _profile, background: false).GetAwaiter().GetResult();
        }
        finally
        {
            Clear();
        }
    }

    public void Dispose()
    {
        Clear();
        _disposed = true;
    }
}

public sealed unsafe partial class GpuDevice
{
    private uint _timestampBits;
    private QueryPool _queries;
    private uint _queryCapacity;

    public bool SupportsTimestamps => _timestampBits != 0 && _limits.TimestampPeriod > 0;

    public GpuCommandList CreateCommandList(bool profile = false)
    {
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (profile)
                RequireTimestamps();
            return new GpuCommandList(this, profile);
        }
    }

    private void RequireTimestamps()
    {
        if (!SupportsTimestamps)
            throw new NotSupportedException("The Vulkan compute queue does not support timestamps.");
    }

    private Task<GpuProfile?>? _inFlight;

    // One command pool, fence and timestamp pool. The completion worker never
    // acquires _gate, so queue reuse or disposal can safely wait under that lock.
    private void Drain()
    {
        var pending = _inFlight;
        _inFlight = null;
        _ = pending?.GetAwaiter().GetResult();
    }

    internal Task<GpuProfile?> Execute(ReadOnlySpan<PendingDispatch> batch, bool profile, bool background)
    {
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            Drain();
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
                    ValidateDispatch(call.Kernel!, call.Width, call.Height, call.Uniforms, call.Buffers);
                }
            }

            Begin();
            if (profile)
                StartQueries((uint)count + 1);
            var active = new HashSet<GpuBuffer>();
            bool reduction = false;
            for (int i = 0; i < count; i++)
            {
                ref readonly var call = ref batch[i];
                // Independent transfers and kernels can overlap. A repeated buffer
                // or shared reduction scratch requires execution and memory ordering.
                if ((reduction && call.Kernel?.Reduction != null) || call.Buffers.Any(active.Contains))
                {
                    BatchBarrier();
                    active.Clear();
                    reduction = false;
                }

                active.UnionWith(call.Buffers);
                reduction |= call.Kernel?.Reduction != null;
                if (call.Copy is { } copy)
                    RecordCopy(call.Buffers[0], copy);
                else
                    Record(call.Kernel!, call.Width, call.Height, call.Uniforms, call.Buffers);
                if (profile)
                    _vk.CmdWriteTimestamp(_commands, PipelineStageFlags.BottomOfPipeBit, _queries, (uint)i + 1);
            }

            var submitted = Enqueue(profile);
            GpuProfile? Complete()
            {
                var timing = Wait(submitted);
                if (downloads != null)
                {
                    foreach (var transfer in downloads)
                        ReadStaging(transfer);
                }

                return profile ? ReadProfile(start, count, timing) : null;
            }

            if (!background)
                return Task.FromResult(Complete());
            _inFlight = Task.Run(Complete);
            return _inFlight;
        }
    }

    private void BatchBarrier()
    {
        var barrier = new MemoryBarrier
        {
            SType = StructureType.MemoryBarrier,
            SrcAccessMask = AccessFlags.MemoryWriteBit,
            DstAccessMask = AccessFlags.MemoryReadBit | AccessFlags.MemoryWriteBit
        };
        _vk.CmdPipelineBarrier(_commands, PipelineStageFlags.AllCommandsBit,
            PipelineStageFlags.AllCommandsBit, 0, 1, &barrier, 0, null, 0, null);
    }

    private GpuProfile ReadProfile(long start, int count, (TimeSpan Submission, TimeSpan Wait) timing)
    {
        ulong[] ticks = new ulong[count + 1];
        fixed (ulong* results = ticks)
        {
            Check(_vk.GetQueryPoolResults(_device, _queries, 0, (uint)ticks.Length,
                (nuint)ticks.Length * sizeof(ulong), results, sizeof(ulong), QueryResultFlags.Result64Bit));
        }

        double[] durations = new double[count];
        for (int i = 0; i < durations.Length; i++)
            durations[i] = Microseconds(ticks[i], ticks[i + 1], _timestampBits, _limits.TimestampPeriod);
        return new GpuProfile(Stopwatch.GetElapsedTime(start), timing.Submission, timing.Wait, durations);
    }

    internal static double Microseconds(ulong start, ulong end, uint validBits, double period)
    {
        ulong mask = ulong.MaxValue >> (64 - (int)validBits);
        return (unchecked(end - start) & mask) * period / 1000;
    }

    private void StartQueries(uint count)
    {
        if (_queryCapacity < count)
        {
            var info = new QueryPoolCreateInfo
            {
                SType = StructureType.QueryPoolCreateInfo,
                QueryType = QueryType.Timestamp,
                QueryCount = count
            };
            Check(_vk.CreateQueryPool(_device, in info, null, out var pool));
            _vk.DestroyQueryPool(_device, _queries, null);
            _queries = pool;
            _queryCapacity = count;
        }

        _vk.CmdResetQueryPool(_commands, _queries, 0, count);
        _vk.CmdWriteTimestamp(_commands, PipelineStageFlags.TopOfPipeBit, _queries, 0);
    }

    private void ComputeBarrier()
    {
        var barrier = new MemoryBarrier
        {
            SType = StructureType.MemoryBarrier,
            SrcAccessMask = AccessFlags.ShaderWriteBit,
            DstAccessMask = AccessFlags.ShaderReadBit | AccessFlags.ShaderWriteBit
        };
        _vk.CmdPipelineBarrier(_commands, PipelineStageFlags.ComputeShaderBit,
            PipelineStageFlags.ComputeShaderBit, 0, 1, &barrier, 0, null, 0, null);
    }
}
