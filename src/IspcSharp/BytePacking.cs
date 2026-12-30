using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace IspcSharp;

public static partial class Memory
{
    /// <summary>Store selected bytes in order. Bit zero selects lane zero, bits beyond the vector
    /// are ignored. Returns the number written. By default only that prefix is touched.
    /// With allowScratch the destination must fit one full vector at offset and its unused
    /// suffix may be overwritten. Use this for successive writes to a private output stream.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static int PackedStoreBits(Span<byte> destination, int offset, VByte values, ulong bits, bool allowScratch = false)
    {
        if (allowScratch && !LaneIO.Fits<byte>(destination.Length, offset))
            LaneIO.ThrowGangOutOfRange();

        if (UseByteShuffle)
        {
            uint mask = (uint)bits;
            var packed = ShuffleBytes(values, mask);
            int count = BitOperations.PopCount(mask);
            if (allowScratch)
            {
                // The second 16-byte store starts at most 16 bytes after the first.
                ref byte start = ref Unsafe.Add(ref MemoryMarshal.GetReference(destination), offset);
                StoreHalves(ref start, packed, mask);
            }
            else
            {
                StoreExact(destination.Slice(offset, count), packed, mask);
            }

            return count;
        }

        return PackedStoreActive(destination, offset, values, ExpandBytes(bits));
    }

    private static bool UseByteShuffle
    {
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        get
        {
#if NET10_0_OR_GREATER
            if (Avx512Vbmi2.VL.IsSupported)
                return false;
#endif
            return Avx2.IsSupported && VByte.LaneCount == 32;
        }
    }

    private static VMaskB ExpandBytes(ulong bits)
    {
        // Broadcast eight mask bits per word, then test a different bit in each byte.
        Span<ulong> words = stackalloc ulong[Vector<ulong>.Count];
        for (int i = 0; i < words.Length; i++)
            words[i] = (byte)(bits >> (8 * i)) * 0x0101010101010101UL;
        var selectors = new Vector<ulong>(BitConverter.IsLittleEndian ? 0x8040201008040201UL : 0x0102040810204080UL);
        var selected = Vector.AsVectorByte(new Vector<ulong>(words) & selectors);
        return new VMaskB(~Vector.Equals(selected, Vector<byte>.Zero));
    }

    private static class ByteShuffles
    {
        // VPSHUFB shuffles each 16-byte half independently. Lane 15 is always last
        // if present, so its bit affects the count but never the permutation.
        internal static readonly Vector128<byte>[] Table = Build();

        private static Vector128<byte>[] Build()
        {
            var table = new Vector128<byte>[1 << 15];
            Span<byte> lanes = stackalloc byte[16];
            for (int mask = 0; mask < table.Length; mask++)
            {
                int n = 0;
                for (uint pending = (uint)mask | 0x8000; pending != 0; pending &= pending - 1)
                    lanes[n++] = (byte)BitOperations.TrailingZeroCount(pending);
                lanes[n..].Fill(0x80);
                table[mask] = Vector128.Create<byte>(lanes);
            }

            return table;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<byte> ShuffleBytes(VByte values, uint bits)
    {
        // Both indexes are 15-bit offsets into the fixed 32,768-entry table.
        ref var first = ref MemoryMarshal.GetArrayDataReference(ByteShuffles.Table);
        var indexes = Vector256.Create(Unsafe.Add(ref first, (int)(bits & 0x7fff)),
            Unsafe.Add(ref first, (int)((bits >> 16) & 0x7fff)));
        return Avx2.Shuffle(values.V.AsVector256(), indexes);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void StoreHalves(ref byte start, Vector256<byte> packed, uint bits)
    {
        packed.GetLower().StoreUnsafe(ref start);
        packed.GetUpper().StoreUnsafe(ref start, (nuint)BitOperations.PopCount(bits & 0xffff));
    }

    private static void StoreExact(Span<byte> prefix, Vector256<byte> packed, uint bits)
    {
        Span<byte> temp = stackalloc byte[32];
        StoreHalves(ref MemoryMarshal.GetReference(temp), packed, bits);
        temp[..prefix.Length].CopyTo(prefix);
    }
}
