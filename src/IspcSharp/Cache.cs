using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace IspcSharp;

public enum PrefetchHint { L1, L2, L3, NonTemporal }

public static partial class Memory
{
    /// <summary>Best-effort read hint. Lookahead beyond either end is harmless.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static unsafe void Prefetch<T>(ReadOnlySpan<T> source, int index, PrefetchHint hint = PrefetchHint.L1)
        where T : unmanaged
    {
        if (!Sse.IsSupported || (uint)index >= (uint)source.Length)
            return;
        fixed (T* address = &source[index])
        {
            switch (hint)
            {
                case PrefetchHint.L1:
                    Sse.Prefetch0(address);
                    break;
                case PrefetchHint.L2:
                    Sse.Prefetch1(address);
                    break;
                case PrefetchHint.L3:
                    Sse.Prefetch2(address);
                    break;
                case PrefetchHint.NonTemporal:
                    Sse.PrefetchNonTemporal(address);
                    break;
            }
        }
    }

    /// <summary>Hint only for the active indices of a future gather.</summary>
    public static void Prefetch<T>(ReadOnlySpan<T> source, VInt indices, VMask active,
        PrefetchHint hint = PrefetchHint.L1) where T : unmanaged
    {
        if (Sse.IsSupported)
        {
            foreach (int lane in Spmd.ForeachActive(active))
                Prefetch(source, indices.V[lane], hint);
        }
    }

    /// <summary>Read one vector, using a streaming load where available and aligned.
    /// Intended for write-combining memory. Ordinary cached RAM may see no benefit.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static unsafe Vector<T> LoadStreaming<T>(ReadOnlySpan<T> source, int index = 0) where T : unmanaged
    {
        var data = source.Slice(index, Vector<T>.Count);
        fixed (T* address = data)
        {
            if (((nuint)address & (nuint)(Vector<byte>.Count - 1)) == 0)
            {
                // MOVNTDQA is an integer load. Reinterpret the bits for floating-point vectors.
                if (Vector<byte>.Count == 64 && Avx512F.IsSupported)
                    return Vector.As<int, T>(Vector512.LoadAlignedNonTemporal((int*)address).AsVector());
                if (Vector<byte>.Count == 32 && Avx2.IsSupported)
                    return Vector.As<int, T>(Vector256.LoadAlignedNonTemporal((int*)address).AsVector());
                if (Vector<byte>.Count == 16 && Sse41.IsSupported)
                    return Vector.As<int, T>(Vector128.LoadAlignedNonTemporal((int*)address).AsVector());
            }

            return new Vector<T>(data);
        }
    }
}
