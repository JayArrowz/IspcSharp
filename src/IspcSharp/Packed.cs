using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;

namespace IspcSharp;

public static partial class Memory
{
    /// <summary>Compress active bytes in ascending lane order. Only the returned prefix is written.</summary>
    public static int PackedStoreActive(Span<byte> destination, int offset, VByte values, VMaskB mask)
    {
        ulong bits = mask.ToBitmask();
        if (bits == 0)
            return 0;
        int count = BitOperations.PopCount(bits);
        var prefix = destination.Slice(offset, count);
        if (count == VByte.LaneCount)
        {
            values.V.CopyTo(prefix);
            return count;
        }

#if NET10_0_OR_GREATER
        unsafe
        {
            fixed (byte* ptr = prefix)
            {
                if (SimdDispatch.Avx512Vbmi2Gang())
                    Avx512Vbmi2.CompressStore(ptr, mask.Bits.AsVector512(), values.V.AsVector512());
                else if (SimdDispatch.Avx512Vbmi2VLGang256())
                    Avx512Vbmi2.VL.CompressStore(ptr, mask.Bits.AsVector256(), values.V.AsVector256());
                else if (SimdDispatch.Avx512Vbmi2VLGang128())
                    Avx512Vbmi2.VL.CompressStore(ptr, mask.Bits.AsVector128(), values.V.AsVector128());
                else if (SimdDispatch.HasAvx10v1() && VByte.LaneCount == 32)
                    Avx10v1.CompressStore(ptr, mask.Bits.AsVector256(), values.V.AsVector256());
                else if (SimdDispatch.HasAvx10v1() && VByte.LaneCount == 16)
                    Avx10v1.CompressStore(ptr, mask.Bits.AsVector128(), values.V.AsVector128());
                else
                    PackBytes(prefix, values, mask, bits);
            }
        }
#else
        PackBytes(prefix, values, mask, bits);
#endif
        return count;
    }

    private static void PackBytes(Span<byte> prefix, VByte values, VMaskB mask, ulong bits)
    {
        int at = 0;
        if (SimdDispatch.HasBmi2X64() && prefix.Length >= 4)
        {
            // Each true lane selects all eight bits. Overlap the partial words in
            // scratch so even a tightly sized destination is safe.
            Span<byte> temp = stackalloc byte[VByte.LaneCount];
            var words = Vector.AsVectorUInt64(values.V);
            var selectors = Vector.AsVectorUInt64(Vector.LessThan(Vector.AsVectorSByte(mask.Bits), Vector<sbyte>.Zero));
            if (Vector<ulong>.Count == 4)
            {
                // Offsets come directly from the movemask, independent of each PEXT.
                WriteWord(temp, words[0], selectors[0]);
                WriteWord(temp[BitOperations.PopCount(bits & 0xff)..], words[1], selectors[1]);
                WriteWord(temp[BitOperations.PopCount(bits & 0xffff)..], words[2], selectors[2]);
                WriteWord(temp[BitOperations.PopCount(bits & 0xffffff)..], words[3], selectors[3]);
            }
            else
            {
                for (int i = 0; i < Vector<ulong>.Count; i++)
                {
                    WriteWord(temp[at..], words[i], selectors[i]);
                    at += BitOperations.PopCount(selectors[i]) / 8;
                }
            }

            static void WriteWord(Span<byte> dest, ulong word, ulong selector)
            {
                ulong packed = Bmi2.X64.ParallelBitExtract(word, selector);
                MemoryMarshal.Write(dest, in packed);
            }

            temp[..prefix.Length].CopyTo(prefix);
            return;
        }

        foreach (int lane in new ActiveLanes(bits))
            prefix[at++] = values.V[lane];
    }

    // Build only on the eight-lane path. Pack permutes active values to the front,
    // expand maps each active lane back to its rank in that dense prefix.
    private static class Permutations
    {
        internal static readonly Vector256<int>[] Pack = Build(expand: false);
        internal static readonly Vector256<int>[] Expand = Build(expand: true);

        // Only called on AVX2. Pack indices carry a sign bit for MaskStore,
        // so we need the native low-three-bit semantics even on newer runtimes.
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        internal static Vector256<int> Apply(Vector256<int> values, Vector256<int> indices)
#if NET10_0_OR_GREATER
            => Vector256.ShuffleNative(values, indices);
#else
            => Avx2.PermuteVar8x32(values, indices);
#endif

        private static Vector256<int>[] Build(bool expand)
        {
            var table = new Vector256<int>[256];
            for (int bits = 1; bits < table.Length; bits++)
            {
                int rank = 0;
                foreach (int lane in new ActiveLanes((ulong)bits))
                {
                    // VPERMD reads only the low three bits. The sign bit
                    // doubles as the store mask for each occupied position.
                    table[bits] = expand ? table[bits].WithElement(lane, rank)
                        : table[bits].WithElement(rank, int.MinValue | lane);
                    rank++;
                }
            }

            return table;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<int> PrefixMask(int count)
        => Vector256.GreaterThan(Vector256.Create(count), Vector256.Create(0, 1, 2, 3, 4, 5, 6, 7));

    // TBL selects bytes, so each active 32-bit lane contributes four indices.
    private static class NeonPack
    {
        internal static readonly Vector128<byte>[] Indices = Build();

        private static Vector128<byte>[] Build()
        {
            var table = new Vector128<byte>[16];
            for (int bits = 1; bits < table.Length; bits++)
            {
                int index = 0;
                foreach (int lane in new ActiveLanes((ulong)bits))
                {
                    for (int b = 0; b < 4; b++)
                        table[bits] = table[bits].WithElement(index++, (byte)((lane * 4) + b));
                }
            }

            return table;
        }
    }

    /// <summary>Write exactly the selected elements in lane order and return the count.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int PackedStoreActive(Span<float> destination, int offset, VFloat values, VMask mask)
        => PackedStoreActive(MemoryMarshal.Cast<float, int>(destination), offset, new VInt(Vector.AsVectorInt32(values.V)), mask);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static unsafe int PackedStoreActive(Span<int> destination, int offset, VInt values, VMask mask)
    {
        ulong bits = mask.ToBitmask();
        if (bits == (1UL << VInt.LaneCount) - 1)
        {
            values.V.CopyTo(destination.Slice(offset, VInt.LaneCount));
            return VInt.LaneCount;
        }

        if (bits == 0)
            return 0;

        int count = BitOperations.PopCount(bits);
        var prefix = destination.Slice(offset, count);
        if (count == 1)
        {
            prefix[0] = values.V[BitOperations.TrailingZeroCount(bits)];
        }
#if NET10_0_OR_GREATER
        else if (SimdDispatch.Avx512FGang())
        {
            fixed (int* ptr = prefix)
                Avx512F.CompressStore(ptr, mask.Bits.AsVector512(), values.V.AsVector512());
        }
        else if (SimdDispatch.CanPackInt32())
        {
            fixed (int* ptr = prefix)
            {
                if (SimdDispatch.HasAvx10v1())
                {
                    if (VInt.LaneCount == 8)
                        Avx10v1.CompressStore(ptr, mask.Bits.AsVector256(), values.V.AsVector256());
                    else
                        Avx10v1.CompressStore(ptr, mask.Bits.AsVector128(), values.V.AsVector128());
                }
                else if (VInt.LaneCount == 8)
                {
                    Avx512F.VL.CompressStore(ptr, mask.Bits.AsVector256(), values.V.AsVector256());
                }
                else
                {
                    Avx512F.VL.CompressStore(ptr, mask.Bits.AsVector128(), values.V.AsVector128());
                }
            }
        }
#endif
        else if (SimdDispatch.Avx2Gang())
        {
            var packed = Permutations.Apply(values.V.AsVector256(), Permutations.Pack[bits]);
            fixed (int* ptr = prefix)
                Avx2.MaskStore(ptr, PrefixMask(count), packed);
        }
        else if (SimdDispatch.AdvSimdArm64Gang())
        {
            // The empty, single and full masks have already returned or stored.
            var packed = AdvSimd.Arm64.VectorTableLookup(values.V.AsVector128().AsByte(), NeonPack.Indices[bits]).AsInt32();
            packed.GetLower().StoreUnsafe(ref MemoryMarshal.GetReference(prefix));
            if (count == 3)
                prefix[2] = packed.GetElement(2);
        }
        else
        {
            int i = 0;
            foreach (int lane in new ActiveLanes(bits))
                prefix[i++] = values.V[lane];
        }

        return count;
    }

    /// <summary>Append values above a threshold in order. Returns the next input and output indices.
    /// Unsupported widths and insufficient capacity leave both indices unchanged.</summary>
    public static unsafe (int Next, int Written) PackGreaterThan(ReadOnlySpan<float> input, Span<float> output,
        float threshold, int start, int end, int written)
    {
        // The caller retains its ordinary exact-store path for short destinations,
        // other widths and the tail. Even an all-match batch must fit.
#if NET10_0_OR_GREATER
        bool wide = SimdDispatch.UseCompressStore512();
#else
        bool wide = false;
#endif
        if ((!wide && !SimdDispatch.CanUseAvx2()) || start < 0 || end <= start ||
            end > input.Length || (uint)written > (uint)output.Length || end - start > output.Length - written)
        {
            return (start, written);
        }

        int i = start;
        int dst = written;
        fixed (float* src = input, target = output)
        {
            // Preserve the checked loop's gang boundaries for shifted aliases
            // that can overwrite a future input before it is tested.
            if (target + dst > src + start && target + dst < src + end)
                return (start, written);

#if NET10_0_OR_GREATER
            if (wide && !SimdDispatch.WalkSparseBeforeCompress())
                return Compress512(src, target, threshold, i, end, dst);
#endif
            int batch = 64;
            int block = wide ? 16 : 8;
            while (i <= end - block)
            {
                // Recheck after each dense batch. A single burst shouldn't
                // force the rest of a sparse input through masked stores.
                int probe = i;
                (i, dst) = WalkSparse(src, target, threshold, i, end, dst);
                if (i > end - block)
                    break;
                if (probe != i)
                    batch = 64;
                int stop = i + Math.Min(batch, end - i);
                batch = Math.Min(4096, batch * 4);
#if NET10_0_OR_GREATER
                if (wide)
                {
                    (i, dst) = Compress512(src, target, threshold, i, stop, dst);
                    continue;
                }
#endif
                (i, dst) = PackDense(src, target, threshold, i, stop, dst);
            }
        }

        return (i, dst);
    }

#if NET10_0_OR_GREATER
    private static unsafe (int, int) Compress512(float* src, float* target, float threshold, int i, int end, int dst)
    {
        var limit = Vector512.Create(threshold);
        for (; i <= end - 16; i += 16)
        {
            var values = Vector512.Load(src + i);
            var mask = Vector512.GreaterThan(values, limit);
            Avx512F.CompressStore(target + dst, mask, values);
            dst += BitOperations.PopCount(mask.ExtractMostSignificantBits());
        }

        return (i, dst);
    }
#endif

    private static unsafe (int, int) WalkSparse(float* src, float* target, float threshold, int i, int end, int dst)
    {
        var limit = Vector256.Create(threshold);
        // Eight gangs fit in a single bit walk. Only visit lanes that passed.
        static uint Matches(float* p, Vector256<float> limit)
            => unchecked((uint)(Avx.MoveMask(Avx.CompareLessThan(limit, Avx.LoadVector256(p))) |
                (Avx.MoveMask(Avx.CompareLessThan(limit, Avx.LoadVector256(p + 8))) << 8) |
                (Avx.MoveMask(Avx.CompareLessThan(limit, Avx.LoadVector256(p + 16))) << 16) |
                (Avx.MoveMask(Avx.CompareLessThan(limit, Avx.LoadVector256(p + 24))) << 24)));

        for (; i <= end - 64; i += 64)
        {
            float* p = src + i;
            ulong hits = Matches(p, limit) | ((ulong)Matches(p + 32, limit) << 32);
            if (BitOperations.PopCount(hits) > 16)
                break;

            while (hits != 0)
            {
                target[dst++] = p[BitOperations.TrailingZeroCount(hits)];
                hits &= hits - 1;
            }
        }

        return (i, dst);
    }

    private static unsafe (int, int) PackDense(float* src, float* target, float threshold, int i, int end, int dst)
    {
        var limit = Vector256.Create(threshold);
        ref var pack = ref MemoryMarshal.GetArrayDataReference(Permutations.Pack);
        // For almost-full output, the single-gang loop can use regular stores
        // for each full mask, even when a nearby gang drops a lane.
        if (i <= end - 32 && BitOperations.PopCount((uint)Avx.MoveMask(
            Avx.CompareGreaterThan(Avx.LoadVector256(src + i), limit))) < 7)
        {
            for (; i <= end - 32; i += 32)
            {
                var a = Avx.LoadVector256(src + i);
                var b = Avx.LoadVector256(src + i + 8);
                var c = Avx.LoadVector256(src + i + 16);
                var d = Avx.LoadVector256(src + i + 24);
                int ma = Avx.MoveMask(Avx.CompareGreaterThan(a, limit));
                int mb = Avx.MoveMask(Avx.CompareGreaterThan(b, limit));
                int mc = Avx.MoveMask(Avx.CompareGreaterThan(c, limit));
                int md = Avx.MoveMask(Avx.CompareGreaterThan(d, limit));
                dst += StoreMatches(target + dst, a, ma, ref pack);
                dst += StoreMatches(target + dst, b, mb, ref pack);
                dst += StoreMatches(target + dst, c, mc, ref pack);
                dst += StoreMatches(target + dst, d, md, ref pack);
            }
        }

        for (; i <= end - 8; i += 8)
        {
            var values = Avx.LoadVector256(src + i);
            int bits = Avx.MoveMask(Avx.CompareGreaterThan(values, limit));
            if (bits == 255)
            {
                Avx.Store(target + dst, values);
                dst += 8;
                continue;
            }

            dst += StoreMatches(target + dst, values, bits, ref pack);
        }

        return (i, dst);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe int StoreMatches(float* dest, Vector256<float> values, int bits, ref Vector256<int> pack)
    {
        // MoveMask returns exactly eight bits and the table has 256 entries.
        var lanes = Unsafe.Add(ref pack, bits);
        Avx.MaskStore(dest, lanes.AsSingle(), Avx2.PermuteVar8x32(values, lanes));
        return BitOperations.PopCount((uint)bits);
    }

    /// <summary>Read CountActive consecutive values into selected lanes. Inactive lanes are zero.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static VFloat PackedLoadActive(ReadOnlySpan<float> source, int offset, VMask mask)
        => new(Vector.AsVectorSingle(PackedLoadActive(MemoryMarshal.Cast<float, int>(source), offset, mask).V));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static unsafe VInt PackedLoadActive(ReadOnlySpan<int> source, int offset, VMask mask)
    {
        ulong bits = mask.ToBitmask();
        if (bits == 0)
            return VInt.Zero;
        int count = BitOperations.PopCount(bits);
        var prefix = source.Slice(offset, count);
        if (count == VInt.LaneCount)
            return new VInt(new Vector<int>(prefix));
#if NET10_0_OR_GREATER
        if (SimdDispatch.Avx512FGang())
        {
            fixed (int* ptr = prefix)
                return new VInt(Avx512F.ExpandLoad(ptr, mask.Bits.AsVector512(), Vector512<int>.Zero).AsVector());
        }

        if (SimdDispatch.CanPackInt32())
        {
            fixed (int* ptr = prefix)
            {
                if (SimdDispatch.HasAvx10v1())
                {
                    return VInt.LaneCount == 8
                        ? new(Avx10v1.ExpandLoad(ptr, mask.Bits.AsVector256(), Vector256<int>.Zero).AsVector())
                        : new(Avx10v1.ExpandLoad(ptr, mask.Bits.AsVector128(), Vector128<int>.Zero).AsVector());
                }

                return VInt.LaneCount == 8
                    ? new(Avx512F.VL.ExpandLoad(ptr, mask.Bits.AsVector256(), Vector256<int>.Zero).AsVector())
                    : new(Avx512F.VL.ExpandLoad(ptr, mask.Bits.AsVector128(), Vector128<int>.Zero).AsVector());
            }
        }
#endif
        if (SimdDispatch.Avx2Gang())
        {
            fixed (int* ptr = prefix)
            {
                var packed = Avx2.MaskLoad(ptr, PrefixMask(count));
                return new VInt(Permutations.Apply(packed, Permutations.Expand[bits]).AsVector() & mask.Bits);
            }
        }

        Span<int> lanes = stackalloc int[VInt.LaneCount];
        lanes.Clear();
        int i = 0;
        foreach (int lane in new ActiveLanes(bits))
            lanes[lane] = prefix[i++];
        return new VInt(new Vector<int>(lanes));
    }
}
