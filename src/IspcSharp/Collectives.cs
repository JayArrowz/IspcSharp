using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;

namespace IspcSharp;

public static partial class Reduce
{
    public static bool Equal(VInt value) => Equal(value, out _);
    public static bool Equal(VInt value, VMask mask) => Equal(value, mask, out _);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static bool Equal(VInt value, out int shared)
    {
        shared = value.V[0];
        // Broadcast lane zero directly. The equality check and the scalar
        // table index can then be computed independently. Vector256.Shuffle
        // with zero indices uses VPERMD and slows mostly shared lookups.
        if (Avx2.IsSupported && VInt.LaneCount == 8)
        {
            var keys = value.V.AsVector256();
            return keys == Avx2.BroadcastScalarToVector256(keys.GetLower());
        }

        return Vector.EqualsAll(value.V, new Vector<int>(shared));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static bool Equal(VInt value, VMask mask, out int shared)
    {
        ulong bits = mask.ToBitmask();
        shared = bits == 0 ? default : value.V[BitOperations.TrailingZeroCount(bits)];
        return bits != 0 && (VInt.Eq(value, shared) | !mask).AllActive();
    }

    public static bool Equal(VFloat value) => Equal(value, out _);
    public static bool Equal(VFloat value, VMask mask) => Equal(value, mask, out _);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static bool Equal(VFloat value, out float shared)
    {
        shared = value.V[0];
        return Vector.EqualsAll(value.V, new Vector<float>(shared));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static bool Equal(VFloat value, VMask mask, out float shared)
    {
        ulong bits = mask.ToBitmask();
        shared = bits == 0 ? default : value.V[BitOperations.TrailingZeroCount(bits)];
        return bits != 0 && (VFloat.Eq(value, shared) | !mask).AllActive();
    }

    public static bool Equal(VLong value) => Equal(value, out _);
    public static bool Equal(VLong value, VMaskD mask) => Equal(value, mask, out _);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static bool Equal(VLong value, out long shared)
    {
        shared = value.V[0];
        return Vector.EqualsAll(value.V, new Vector<long>(shared));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static bool Equal(VLong value, VMaskD mask, out long shared)
    {
        ulong bits = mask.ToBitmask();
        shared = bits == 0 ? default : value.V[BitOperations.TrailingZeroCount(bits)];
        return bits != 0 && (VLong.Eq(value, shared) | !mask).AllActive();
    }

    public static bool Equal(VDouble value) => Equal(value, out _);
    public static bool Equal(VDouble value, VMaskD mask) => Equal(value, mask, out _);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static bool Equal(VDouble value, out double shared)
    {
        shared = value.V[0];
        return Vector.EqualsAll(value.V, new Vector<double>(shared));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static bool Equal(VDouble value, VMaskD mask, out double shared)
    {
        ulong bits = mask.ToBitmask();
        shared = bits == 0 ? default : value.V[BitOperations.TrailingZeroCount(bits)];
        return bits != 0 && (VDouble.Eq(value, shared) | !mask).AllActive();
    }

    public static bool Equal(VByte value) => Equal(value, out _);
    public static bool Equal(VByte value, VMaskB mask) => Equal(value, mask, out _);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static bool Equal(VByte value, out byte shared)
    {
        shared = value.V[0];
        return Vector.EqualsAll(value.V, new Vector<byte>(shared));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static bool Equal(VByte value, VMaskB mask, out byte shared)
    {
        ulong bits = mask.ToBitmask();
        shared = bits == 0 ? default : value.V[BitOperations.TrailingZeroCount(bits)];
        return bits != 0 && (VByte.Eq(value, shared) | !mask).AllActive();
    }

    public static bool Equal(VShort value) => Equal(value, out _);
    public static bool Equal(VShort value, VMaskS mask) => Equal(value, mask, out _);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static bool Equal(VShort value, out short shared)
    {
        shared = value.V[0];
        return Vector.EqualsAll(value.V, new Vector<short>(shared));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static bool Equal(VShort value, VMaskS mask, out short shared)
    {
        ulong bits = mask.ToBitmask();
        shared = bits == 0 ? default : value.V[BitOperations.TrailingZeroCount(bits)];
        return bits != 0 && (VShort.Eq(value, shared) | !mask).AllActive();
    }
}

public static partial class Memory
{
    /// <summary>Process full gangs of a direct lookup and return the first unprocessed index.</summary>
    public static int Gather(ReadOnlySpan<float> source, ReadOnlySpan<int> keys, Span<float> output,
        int start, int end) => Lookup(MemoryMarshal.Cast<float, int>(source), keys,
            MemoryMarshal.Cast<float, int>(output), start, end, coherent: false);

    /// <inheritdoc cref="Gather(ReadOnlySpan{float}, ReadOnlySpan{int}, Span{float}, int, int)"/>
    public static int Gather(ReadOnlySpan<int> source, ReadOnlySpan<int> keys, Span<int> output,
        int start, int end) => Lookup(source, keys, output, start, end, coherent: false);

    /// <inheritdoc cref="Gather(ReadOnlySpan{float}, ReadOnlySpan{int}, Span{float}, int, int)"/>
    public static int GatherCoherent(ReadOnlySpan<float> source, ReadOnlySpan<int> keys, Span<float> output,
        int start, int end) => Lookup(MemoryMarshal.Cast<float, int>(source), keys,
            MemoryMarshal.Cast<float, int>(output), start, end, coherent: true);

    /// <inheritdoc cref="Gather(ReadOnlySpan{float}, ReadOnlySpan{int}, Span{float}, int, int)"/>
    public static int GatherCoherent(ReadOnlySpan<int> source, ReadOnlySpan<int> keys, Span<int> output,
        int start, int end) => Lookup(source, keys, output, start, end, coherent: true);

    private static unsafe int Lookup(ReadOnlySpan<int> source, ReadOnlySpan<int> keys, Span<int> output,
        int start, int end, bool coherent)
    {
        // The generated checked loop handles short, invalid and overlapping ranges.
        if (start < 0 || end <= start || end > keys.Length || end > output.Length ||
            end - start < 256 || keys.Overlaps(output) || source.Overlaps(output))
        {
            return start;
        }

        int width = VInt.LaneCount;
        end -= (end - start) % width;
        ref int input = ref MemoryMarshal.GetReference(keys);
        ref int dest = ref MemoryMarshal.GetReference(output);
        int i = start;
        while (i < end)
        {
            int stop = i + Math.Min(32768, end - i);
            if (coherent && MostlyShared(ref input, i, stop))
            {
                fixed (int* ptr = source)
                {
                    for (; i <= stop - (2 * width); i += 2 * width)
                    {
                        var lo = new VInt(Vector.LoadUnsafe(ref input, (uint)i));
                        var hi = new VInt(Vector.LoadUnsafe(ref input, (uint)(i + width)));
                        var a = LookupShared(source, ptr, lo);
                        var b = LookupShared(source, ptr, hi);
                        Vector.StoreUnsafe(a, ref dest, (uint)i);
                        Vector.StoreUnsafe(b, ref dest, (uint)(i + width));
                    }

                    if (i < stop)
                    {
                        var k = new VInt(Vector.LoadUnsafe(ref input, (uint)i));
                        Vector.StoreUnsafe(LookupShared(source, ptr, k), ref dest, (uint)i);
                        i = stop;
                    }
                }
            }
            else
            {
                LookupIndependent(source, ref input, ref dest, i, stop);
                i = stop;
            }
        }

        return i;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe Vector<int> LookupShared(ReadOnlySpan<int> source, int* ptr, VInt keys)
    {
        if (Reduce.Equal(keys, out int key))
            return new Vector<int>(source[key]);
        if (Avx2.IsSupported && VInt.LaneCount == 8)
        {
            CheckGatherIndices(keys, VMask.All, source.Length);
            return Avx2.GatherVector256(ptr, keys.V.AsVector256(), 4).AsVector();
        }

        return Gather(source, keys).V;
    }

    // Both ordinary gathers and mixed coherent blocks use this exact loop.
    [MethodImpl(MethodImplOptions.NoInlining)]
    private static void LookupIndependent(ReadOnlySpan<int> source, ref int input, ref int dest, int start, int stop)
    {
        // Independent reads expose memory parallelism on large tables.
        // Only sequential accesses have been validated above. Every
        // indirect access still uses the span's own bounds check.
        for (nint i = start; i < stop; i += 4)
        {
            int a = source[Unsafe.Add(ref input, i)];
            int b = source[Unsafe.Add(ref input, i + 1)];
            int c = source[Unsafe.Add(ref input, i + 2)];
            int d = source[Unsafe.Add(ref input, i + 3)];
            Vector128.Create(a, b, c, d).StoreUnsafe(ref dest, (nuint)i);
        }
    }

    private static class ProcessorPolicy
    {
        // Cache cost hints once. All instruction dispatch still checks
        // the runtime's ISA support, including when features are disabled.
        internal static readonly (int Samples, int MixedPer64, bool Prefer256BitStreams) Settings = Select();

        private static (int, int, bool) Select()
        {
            if (VInt.LaneCount == 4)
                return (32, 0, false);
            if (!X86Base.IsSupported)
                return (16, 10, false);

            var (maxLeaf, ebx, ecx, edx) = X86Base.CpuId(0, 0);
            // "GenuineIntel" in EBX, EDX, ECX. Query hardware even when
            // the runtime disables AVX-512 in a comparison run.
            if (maxLeaf >= 7 && ebx == 0x756e6547 && edx == 0x49656e69 &&
                ecx == 0x6c65746e && (X86Base.CpuId(7, 0).Ebx & (1 << 16)) != 0)
            {
                return (32, 0, false);
            }

            // Zen 3 reaches break-even near 90% sharing. Use the family
            // and model ranges from LLVM compiler-rt's x86 CPU model.
            if (maxLeaf >= 1 && ebx == 0x68747541 && edx == 0x69746e65 && ecx == 0x444d4163)
            {
                int signature = X86Base.CpuId(1, 0).Eax;
                int family = ((signature >> 8) & 15) + ((signature >> 20) & 255);
                int model = ((signature >> 4) & 15) | ((signature >> 12) & 240);
                if (family == 0x19 && model is <= 0x0f or (>= 0x20 and <= 0x5f))
                    return (16, 6, false);

                // On AVX-512 family 19h (Zen 4), use 256-bit operations
                // for the two bandwidth-bound streams. Keep the wider
                // arithmetic path on family 1Ah and the other targets.
                if (family == 0x19 && Avx512F.IsSupported)
                    return (64, 10, true);
            }

            return Avx512F.IsSupported ? (64, 10, false) : (16, 10, false);
        }
    }

    // The caller validated the complete range and rounded it to full gangs.
    // This is only a dispatch decision. The broadcast loop rechecks every key.
    private static bool MostlyShared(ref int input, int start, int stop)
    {
        int width = VInt.LaneCount;
        int count = (stop - start) / width;
        if (count < 3)
            return false;

        // Reject random keys from the first few gangs, while the line is hot.
        if (!Shared(ref input, start) && !Shared(ref input, start + width) && !Shared(ref input, start + (2 * width)))
            return false;

        // Sample both halves so a dense prefix cannot choose the loop for
        // the entire block.
        int middle = start + (count / 2 * width);

        // Look at every lane, including when the first and last keys match.
        // Four lanes save fewer reads per broadcast, so require more sharing.
        // With fast AVX-512 gathers a larger sample avoids rejecting
        // nearly uniform blocks by chance.
        var (samples, mixedPer64, _) = ProcessorPolicy.Settings;
        int half = Math.Min(samples, count / 2);
        int budget = half * mixedPer64 / 32;
        for (int j = 0; j < half; j++)
        {
            int offset = j * width;
            budget -= Shared(ref input, start + offset) ? 0 : 1;
            budget -= Shared(ref input, middle + offset) ? 0 : 1;
            if (budget < 0)
                return false;
        }

        return true;

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        static bool Shared(ref int keys, int i)
            => Reduce.Equal(new VInt(Vector.LoadUnsafe(ref keys, (uint)i)), out _);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static VInt GatherCoherent(ReadOnlySpan<int> source, VInt indices)
        => Reduce.Equal(indices, out int index) ? new VInt(source[index]) : Gather(source, indices);

    public static VInt GatherCoherent(ReadOnlySpan<int> source, VInt indices, VMask mask, int fallback = 0)
        => Reduce.Equal(indices, mask, out int index)
            ? VInt.Select(mask, source[index], fallback) : Gather(source, indices, mask, fallback);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static VFloat GatherCoherent(ReadOnlySpan<float> source, VInt indices)
        => Reduce.Equal(indices, out int index) ? new VFloat(source[index]) : Gather(source, indices);

    public static VFloat GatherCoherent(ReadOnlySpan<float> source, VInt indices, VMask mask, float fallback = 0)
        => Reduce.Equal(indices, mask, out int index)
            ? VFloat.Select(mask, source[index], fallback) : Gather(source, indices, mask, fallback);
}

public static partial class Lanes
{
    // The two shuffles have disjoint non-zero lanes, including for invalid indices.
    public static VInt Shuffle(VInt a, VInt b, VInt indices)
        => Shuffle(a, indices) | Shuffle(b, indices - VInt.LaneCount);

    public static VFloat Shuffle(VFloat a, VFloat b, VInt indices)
        => new(Vector.AsVectorSingle(Shuffle(new VInt(Vector.AsVectorInt32(a.V)),
            new VInt(Vector.AsVectorInt32(b.V)), indices).V));

    public static VShort Shuffle(VShort a, VShort b, VShort indices)
        => Shuffle(a, indices) | Shuffle(b, indices - (short)VShort.LaneCount);

    public static VByte Shuffle(VByte a, VByte b, VByte indices)
        => Shuffle(a, indices) | Shuffle(b, indices - (byte)VByte.LaneCount);

    public static VInt ExclusiveScanAdd(VInt value, VMask mask)
        => ExclusiveScanAdd(VInt.Select(mask, value, VInt.Zero));

    public static VInt ExclusiveScanAdd(VInt value)
    {
        if (Avx2.IsSupported && VInt.LaneCount == 8)
        {
            // Scan each 128-bit half, then carry lane 3 into the upper half.
            var x = value.V.AsVector256();
            var sums = x + Avx2.ShiftLeftLogical128BitLane(x.AsByte(), 4).AsInt32();
            sums += Avx2.ShiftLeftLogical128BitLane(sums.AsByte(), 8).AsInt32();
            var carry = Avx2.Permute2x128(sums, sums, 0x08);
#if NET10_0_OR_GREATER
            var broadcast = Vector256.Shuffle(carry, Vector256.Create(3, 3, 3, 3, 7, 7, 7, 7));
#else
            var broadcast = Avx2.Shuffle(carry, 0xff);
#endif
            return new VInt((sums - x + broadcast).AsVector());
        }

        if (Avx512F.IsSupported && VInt.LaneCount == 16)
        {
            var v = value.V.AsVector512();
            var zero = Vector512<int>.Zero;
            var sums = v + Avx512F.AlignRight32(v, zero, 15);
            sums += Avx512F.AlignRight32(sums, zero, 14);
            sums += Avx512F.AlignRight32(sums, zero, 12);
            sums += Avx512F.AlignRight32(sums, zero, 8);
            return new VInt((sums - v).AsVector());
        }

        if (VInt.LaneCount == 4 && Sse2.IsSupported)
        {
            var v = value.V.AsVector128();
            var sums = v + Sse2.ShiftLeftLogical128BitLane(v.AsByte(), 4).AsInt32();
            sums += Sse2.ShiftLeftLogical128BitLane(sums.AsByte(), 8).AsInt32();
            return new VInt((sums - v).AsVector());
        }

        if (VInt.LaneCount == 4 && AdvSimd.IsSupported)
        {
            var v = value.V.AsVector128();
            var zero = Vector128<int>.Zero;
            var sums = v + AdvSimd.ExtractVector128(zero, v, 3);
            sums += AdvSimd.ExtractVector128(zero, sums, 2);
            return new VInt((sums - v).AsVector());
        }

        for (int step = 1; step < VInt.LaneCount; step *= 2)
            value += ShiftLanes(value, -step);
        return ShiftLanes(value, -1);
    }

    public static VFloat ExclusiveScanAdd(VFloat value, VMask mask)
        => ExclusiveScanAdd(VFloat.Select(mask, value, VFloat.Zero));

    public static VFloat ExclusiveScanAdd(VFloat value)
    {
        for (int step = 1; step < VFloat.LaneCount; step *= 2)
            value += ShiftLanes(value, -step);
        return ShiftLanes(value, -1);
    }

    public static VInt ExclusiveScanOr(VInt value, VMask mask)
        => ExclusiveScanOr(VInt.Select(mask, value, VInt.Zero));

    public static VInt ExclusiveScanOr(VInt value)
    {
        for (int step = 1; step < VInt.LaneCount; step *= 2)
            value |= ShiftLanes(value, -step);
        return ShiftLanes(value, -1);
    }

    public static VInt ExclusiveScanAnd(VInt value, VMask mask)
        => ExclusiveScanAnd(VInt.Select(mask, value, -1));

    public static VInt ExclusiveScanAnd(VInt value)
    {
        for (int step = 1; step < VInt.LaneCount; step *= 2)
            value &= ~ShiftLanes(~value, -step);
        return ~ShiftLanes(~value, -1);
    }
}
