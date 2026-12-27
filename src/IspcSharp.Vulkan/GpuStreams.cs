using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;

namespace IspcSharp.Vulkan;

public sealed unsafe partial class GpuDevice
{
    private readonly List<GpuBuffer> _workspace = [];
    private int _workspaceBytes;
    internal int TemporaryAllocations { get; private set; }

    internal GpuBuffer<T> RentTemporary<T>(int count) where T : unmanaged
    {
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            // Kernels may use the descriptor's array length. Only reuse exact shapes.
            for (int i = _workspace.Count - 1; i >= 0; i--)
            {
                if (_workspace[i] is GpuBuffer<T> buffer && buffer.Length == count)
                {
                    _workspace.RemoveAt(i);
                    _workspaceBytes -= buffer.Storage.Bytes;
                    return buffer;
                }
            }

            TemporaryAllocations++;
            return Allocate<T>(count);
        }
    }

    /// <summary>Host-coherent shader storage for direct native readback. Use device-local buffers for intermediate passes.</summary>
    public GpuBuffer<T> AllocateMapped<T>(int length) where T : unmanaged
    {
        lock (_gate)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (GpuLayout<T>.RequiresPacking)
                throw new NotSupportedException("Use word storage for packed bytes.");
            int bytes = checked(length * GpuLayout<T>.Stride);
            if (length <= 0 || (uint)bytes > _limits.MaxStorageBufferRange)
                throw new ArgumentOutOfRangeException(nameof(length));
            var buffer = new GpuBuffer<T>(this, AllocateStorage(bytes, true, mappedStorage: true), length);
            _ = _buffers.Add(buffer);
            return buffer;
        }
    }

    /// <summary>Wait for pending work and borrow mapped storage until the next submission or disposal.
    /// The caller must exclude concurrent access to the device for the duration of the borrow.</summary>
    public Span<T> MapStorage<T>(GpuBuffer<T> buffer) where T : unmanaged
    {
        lock (_gate)
        {
            Validate(buffer);
            if (buffer.Storage.Mapped == 0)
                throw new ArgumentException("Use AllocateMapped.", nameof(buffer));
            Drain();
            return new Span<T>((void*)buffer.Storage.Mapped, buffer.Length);
        }
    }
}

public sealed partial class GpuCommandList
{
    /// <summary>Dispatch a trusted single-pass kernel with three device-generated uint group counts.
    /// The producer must respect device group limits and the supplied logical bounds. Offset is in words.</summary>
    public void DispatchIndirect(GpuKernel kernel, GpuBuffer<uint> arguments, int wordOffset, int width, int height,
        ReadOnlySpan<uint> uniforms, params ReadOnlySpan<GpuBuffer> buffers)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(arguments);
        if (wordOffset < 0 || wordOffset > arguments.Length - 3 || width < 1 || height < 1)
            throw new ArgumentOutOfRangeException(nameof(wordOffset));
        if (kernel.Reduction != null || kernel.ScatterOutput >= 0)
            throw new ArgumentException("Use a separate indirect buffer and a single-pass kernel.");
        foreach (var binding in buffers)
        {
            if (binding == arguments)
                throw new ArgumentException("Indirect arguments cannot alias shader bindings.");
        }

        _pending.Add(new(kernel, width, height, uniforms.ToArray(), [.. buffers], null, arguments, wordOffset));
    }

    /// <summary>Copy words to caller-owned native storage on completion. Keep the destination alive through submission.</summary>
    public unsafe void DownloadNative(GpuBuffer<uint> source, int wordOffset, nint destination, int count)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (count < 0)
            throw new ArgumentOutOfRangeException(nameof(count));
        int start = source.ByteOffset(wordOffset, count);
        if (count == 0)
            return;
        if (destination == 0)
            throw new ArgumentNullException(nameof(destination));
        int bytes = checked(count * 4);
        var staging = _device.CreateStaging(source, bytes);
        _scratch.Add(staging);
        _pending.Add(new(null, 0, 0, [], [source], new(staging, start, bytes,
            span => span.CopyTo(new Span<byte>((void*)destination, bytes)))));
    }
}

/// <summary>Four logical bytes per storage word. Byte zero is the low byte of word zero.</summary>
public sealed class GpuPackedBytes : IDisposable
{
    public int Length { get; }
    public GpuBuffer<uint> Words { get; }

    public GpuPackedBytes(GpuDevice device, int length, bool mapped = false)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(length);
        Length = length;
        int count = 1 + (length - 1) / 4;
        Words = mapped ? device.AllocateMapped<uint>(count) : device.Allocate<uint>(count);
    }

    public void Upload(ReadOnlySpan<byte> data)
    {
        if (data.Length != Length)
            throw new ArgumentException("Expected exactly Length bytes.", nameof(data));
        var words = new uint[Words.Length];
        data.CopyTo(MemoryMarshal.AsBytes(words.AsSpan()));
        if (!BitConverter.IsLittleEndian)
            System.Buffers.Binary.BinaryPrimitives.ReverseEndianness(words, words);
        Words.Upload(words);
    }

    public void Download(Span<byte> destination)
    {
        if (destination.Length < Length)
            throw new ArgumentException("Destination too short.", nameof(destination));
        var words = Words.Download();
        if (!BitConverter.IsLittleEndian)
            System.Buffers.Binary.BinaryPrimitives.ReverseEndianness(words, words);
        MemoryMarshal.AsBytes(words.AsSpan())[..Length].CopyTo(destination);
    }

    public void Dispose() => Words.Dispose();
}
