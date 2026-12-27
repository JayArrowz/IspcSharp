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

internal sealed record Transfer(GpuBuffer Staging, int Offset, int Bytes, Action<Span<byte>>? Readback,
    int SourceOffset = 0);
internal readonly record struct PendingDispatch(GpuKernel? Kernel, int Width, int Height, uint[] Uniforms,
    GpuBuffer[] Buffers, Transfer? Copy = null, GpuBuffer<uint>? Indirect = null, int WordOffset = 0);

/// <summary>Single-producer batch. Each submit consumes the list. Dispose discards unsubmitted work.</summary>
public sealed partial class GpuCommandList : IGpuDispatcher, IDisposable
{
    private readonly List<PendingDispatch> _pending = [];
    private readonly List<GpuBuffer> _scratch = [];

    internal GpuBuffer<T> Temporary<T>(int count) where T : unmanaged
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        var buffer = _device.RentTemporary<T>(count);
        _scratch.Add(buffer);
        return buffer;
    }

    private void Clear()
    {
        _pending.Clear();
        _device.ReturnScratch(CollectionsMarshal.AsSpan(_scratch));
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

    /// <summary>Copy a range between distinct GPU buffers in submission order, without a CPU snapshot.
    /// Offsets and count are in elements. Both buffers must remain alive through submission.
    /// Use mapped source storage for producer-written input and device-local storage for repeated reads.</summary>
    public void Copy<T>(GpuBuffer<T> source, GpuBuffer<T> destination, int sourceOffset, int destinationOffset, int count)
        where T : unmanaged
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(source);
        ArgumentNullException.ThrowIfNull(destination);
        ArgumentOutOfRangeException.ThrowIfNegative(count);
        if (source == destination)
            throw new ArgumentException("Use distinct buffers for a GPU copy.", nameof(destination));
        int from = source.ByteOffset(sourceOffset, count);
        int to = destination.ByteOffset(destinationOffset, count);
        if (count == 0)
            return;

        // Track both sides, including transfers with no intervening dispatch.
        _pending.Add(new(null, 0, 0, [], [destination, source],
            new(source, to, checked(count * GpuLayout<T>.Stride), null, from)));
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
        _pending.Add(new(null, 0, 0, [], [destination], new(staging, start, data.Length * GpuLayout<T>.Stride, null)));
    }

    /// <summary>Copy into a host array after the GPU fence signals. Await submission before using the array.</summary>
    public void Download<T>(GpuBuffer<T> source, T[] destination, int offset = 0) where T : unmanaged
    {
        ArgumentNullException.ThrowIfNull(destination);
        Download(source, destination, offset, 0, destination.Length);
    }

    /// <summary>Copy count elements into a slice of a reusable host array after completion.</summary>
    public void Download<T>(GpuBuffer<T> source, T[] destination, int sourceOffset, int destinationOffset, int count)
        where T : unmanaged
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(destination);
        _ = destination.AsSpan(destinationOffset, count);
        int start = source.ByteOffset(sourceOffset, count);
        if (count == 0)
            return;
        int length = checked(count * GpuLayout<T>.Stride);
        var staging = _device.CreateStaging(source, length);
        _scratch.Add(staging);
        _pending.Add(new(null, 0, 0, [], [source], new(staging, start, length, bytes =>
        {
            var target = destination.AsSpan(destinationOffset, count);
            if (GpuLayout<T>.RequiresPacking)
                GpuLayout<T>.Pack(MemoryMarshal.Cast<byte, int>(bytes), target);
            else
                bytes.CopyTo(MemoryMarshal.AsBytes(target));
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
            _device.ReturnScratch(scratch);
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
    private QueryPool Queries => _current._queries;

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

    private void BatchBarrier()
    {
        var barrier = new MemoryBarrier
        {
            SType = StructureType.MemoryBarrier,
            SrcAccessMask = AccessFlags.MemoryWriteBit,
            DstAccessMask = AccessFlags.MemoryReadBit | AccessFlags.MemoryWriteBit
        };
        _vk.CmdPipelineBarrier(Commands, PipelineStageFlags.AllCommandsBit,
            PipelineStageFlags.AllCommandsBit, 0, 1, &barrier, 0, null, 0, null);
    }

    private GpuProfile ReadProfile(Slot slot, long start, int count, (TimeSpan Submission, TimeSpan Wait) timing)
    {
        ulong[] ticks = new ulong[count + 1];
        fixed (ulong* results = ticks)
        {
            Check(_vk.GetQueryPoolResults(_device, slot._queries, 0, (uint)ticks.Length,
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
        if (_current._queryCapacity < count)
        {
            var info = new QueryPoolCreateInfo
            {
                SType = StructureType.QueryPoolCreateInfo,
                QueryType = QueryType.Timestamp,
                QueryCount = count
            };
            Check(_vk.CreateQueryPool(_device, in info, null, out var pool));
            _vk.DestroyQueryPool(_device, Queries, null);
            _current._queries = pool;
            _current._queryCapacity = count;
        }

        _vk.CmdResetQueryPool(Commands, Queries, 0, count);
        _vk.CmdWriteTimestamp(Commands, PipelineStageFlags.TopOfPipeBit, Queries, 0);
    }

    private void ComputeBarrier()
    {
        var barrier = new MemoryBarrier
        {
            SType = StructureType.MemoryBarrier,
            SrcAccessMask = AccessFlags.ShaderWriteBit,
            DstAccessMask = AccessFlags.ShaderReadBit | AccessFlags.ShaderWriteBit
        };
        _vk.CmdPipelineBarrier(Commands, PipelineStageFlags.ComputeShaderBit,
            PipelineStageFlags.ComputeShaderBit, 0, 1, &barrier, 0, null, 0, null);
    }
}
