using System;
using System.Reflection;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Silk.NET.Vulkan;

namespace IspcSharp.Vulkan;

/// <summary>Device-local storage. Dispose to release it early, or dispose the owning device.</summary>
public abstract class GpuBuffer : IDisposable
{
    internal readonly GpuDevice Owner;
    internal readonly Allocation Storage;
    public int Length { get; }

    internal GpuBuffer(GpuDevice owner, Allocation storage, int length)
        => (Owner, Storage, Length) = (owner, storage, length);

    public void Dispose() => Owner.Release(this);
}

/// <summary>Uploads and downloads complete before returning. Offsets are measured in elements.</summary>
public sealed class GpuBuffer<T> : GpuBuffer where T : unmanaged
{
    internal GpuBuffer(GpuDevice owner, Allocation storage, int length) : base(owner, storage, length) { }

    public void Upload(ReadOnlySpan<T> source, int offset = 0)
        => _ = UploadCore(source, offset, false);

    public void Download(Span<T> destination, int offset = 0)
        => _ = DownloadCore(destination, offset, false);

    public GpuProfile ProfileUpload(ReadOnlySpan<T> source, int offset = 0)
        => UploadCore(source, offset, true)!;

    public GpuProfile ProfileDownload(Span<T> destination, int offset = 0)
        => DownloadCore(destination, offset, true)!;

    private GpuProfile? UploadCore(ReadOnlySpan<T> source, int offset, bool profile)
    {
        int start = ByteOffset(offset, source.Length);
        if (!GpuLayout<T>.RequiresPacking)
            return Owner.Upload(this, MemoryMarshal.AsBytes(source), start, profile);
        int[] words = new int[source.Length * (GpuLayout<T>.Stride / 4)];
        GpuLayout<T>.Expand(source, words);
        return Owner.Upload(this, MemoryMarshal.AsBytes(words.AsSpan()), start, profile);
    }

    private GpuProfile? DownloadCore(Span<T> destination, int offset, bool profile)
    {
        int start = ByteOffset(offset, destination.Length);
        if (!GpuLayout<T>.RequiresPacking)
            return Owner.Download(this, MemoryMarshal.AsBytes(destination), start, profile);
        int[] words = new int[destination.Length * (GpuLayout<T>.Stride / 4)];
        var result = Owner.Download(this, MemoryMarshal.AsBytes(words.AsSpan()), start, profile);
        GpuLayout<T>.Pack(words, destination);
        return result;
    }

    public void Download(T[,] destination)
    {
        ArgumentNullException.ThrowIfNull(destination);
        Download(destination.Length == 0 ? [] :
            MemoryMarshal.CreateSpan(ref destination[0, 0], destination.Length));
    }

    public T[] Download()
    {
        var result = new T[Length];
        Download(result);
        return result;
    }

    internal int ByteOffset(int offset, int count)
    {
        if (offset < 0 || offset > Length - count)
            throw new ArgumentOutOfRangeException(nameof(offset));
        int block = GpuLayout<T>.BlockSize;
        if (block > 0 && count > 0 && (offset % block != 0 || (count % block != 0 && offset + count != Length)))
            throw new ArgumentException("Transfers of blocked SoA buffers must cover complete blocks, including the final short block.");
        return offset * GpuLayout<T>.Stride;
    }
}

internal readonly record struct Allocation(Silk.NET.Vulkan.Buffer Buffer, DeviceMemory Memory, int Bytes, nint Mapped = 0);

// Subword storage uses one word per element so independent writes never share a word.
// Half is represented by its exactly representable float value.
internal static class GpuLayout<T> where T : unmanaged
{
    private static int Size { get; } = GetStride();
    public static int BlockSize { get; } = GetBlockSize();
    public static bool RequiresPacking => Unsafe.SizeOf<T>() < 4 || BlockSize > 0;

    private static int GetBlockSize()
    {
        if (typeof(T).IsPrimitive)
            return 0;
        foreach (var attribute in typeof(T).CustomAttributes)
        {
            if (attribute.AttributeType.FullName != "IspcSharp.SpmdStructAttribute")
                continue;
            foreach (var arg in attribute.NamedArguments)
            {
                if (arg.MemberName == "SoaBlockSize" && arg.TypedValue.Value is int size && size > 0)
                    return size;
            }
        }

        return 0;
    }

    // The final block is compact. No padding is visible through OpArrayLength.
    private static void Transpose(ReadOnlySpan<int> input, Span<int> output, bool toDevice)
    {
        int fields = Stride / 4;
        for (int start = 0; start < input.Length;)
        {
            int length = Math.Min(BlockSize, (input.Length - start) / fields);
            for (int i = 0; i < length; i++)
            {
                for (int f = 0; f < fields; f++)
                {
                    int aos = start + (i * fields) + f;
                    int soa = start + (f * length) + i;
                    output[toDevice ? soa : aos] = input[toDevice ? aos : soa];
                }
            }

            start += length * fields;
        }
    }

    public static int Stride => Size > 0 ? Size : throw new NotSupportedException($"Unsupported GPU layout for {typeof(T)}.");

    private static int GetStride()
    {
        var t = typeof(T);
        if (t == typeof(byte) || t == typeof(sbyte) || t == typeof(short) || t == typeof(ushort) || t == typeof(Half))
            return 4;
        if (t == typeof(int) || t == typeof(uint) || t == typeof(float) ||
            t == typeof(long) || t == typeof(ulong) || t == typeof(double))
        {
            return Unsafe.SizeOf<T>();
        }

        if (!t.IsLayoutSequential || t.IsPrimitive || t.IsEnum)
            return 0;
        int offset = 0;
        foreach (var f in t.GetFields(BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic))
        {
            if ((f.FieldType != typeof(float) && f.FieldType != typeof(int) && f.FieldType != typeof(uint)) ||
                (int)Marshal.OffsetOf<T>(f.Name) != offset)
            {
                return 0;
            }

            offset += 4;
        }

        return offset == Unsafe.SizeOf<T>() ? offset : 0;
    }

    internal static void Expand(ReadOnlySpan<T> source, Span<int> words)
    {
        if (BlockSize > 0)
        {
            Transpose(MemoryMarshal.Cast<T, int>(source), words, true);
            return;
        }

        for (int i = 0; i < source.Length; i++)
        {
            T value = source[i];
            words[i] = typeof(T) == typeof(Half) ? BitConverter.SingleToInt32Bits((float)Unsafe.As<T, Half>(ref value))
                : typeof(T) == typeof(short) ? Unsafe.As<T, short>(ref value)
                : typeof(T) == typeof(ushort) ? Unsafe.As<T, ushort>(ref value)
                : typeof(T) == typeof(sbyte) ? Unsafe.As<T, sbyte>(ref value) : Unsafe.As<T, byte>(ref value);
        }
    }

    internal static void Pack(ReadOnlySpan<int> words, Span<T> destination)
    {
        if (BlockSize > 0)
        {
            Transpose(words, MemoryMarshal.Cast<T, int>(destination), false);
            return;
        }

        for (int i = 0; i < words.Length; i++)
        {
            if (typeof(T) == typeof(Half))
                Unsafe.As<T, Half>(ref destination[i]) = (Half)BitConverter.Int32BitsToSingle(words[i]);
            else if (Unsafe.SizeOf<T>() == 2)
                Unsafe.As<T, ushort>(ref destination[i]) = unchecked((ushort)words[i]);
            else
                Unsafe.As<T, byte>(ref destination[i]) = unchecked((byte)words[i]);
        }
    }
}
