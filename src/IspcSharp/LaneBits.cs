using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.Wasm;
using System.Runtime.Intrinsics.X86;

namespace IspcSharp;

/// <summary>Integer bit operations. Counts stay in their original lane width.</summary>
public static class LaneBits
{
    // Vector<T> lacks a generic ExtractMostSignificantBits. Choose by
    // vector size so all four mask types share the same JIT-folded path.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static ulong ToBitmask<T>(Vector<T> bits) where T : struct
    {
        if (Vector<byte>.Count == 64)
            return bits.AsVector512().ExtractMostSignificantBits();
        if (Vector<byte>.Count == 32)
            return bits.AsVector256().ExtractMostSignificantBits();
        if (Vector<byte>.Count == 16)
            return bits.AsVector128().ExtractMostSignificantBits();
        return ToBitmaskPortable(bits);
    }

    [MethodImpl(MethodImplOptions.NoInlining)]
    private static ulong ToBitmaskPortable<T>(Vector<T> bits) where T : struct
    {
        if (Vector<T>.Count > 64)
            throw new NotSupportedException($"ToBitmask needs <= 64 lanes, gang is {Vector<T>.Count}");
        ulong mask = 0;
        for (int i = 0; i < Vector<T>.Count; i++)
        {
            if (!bits[i].Equals(default(T)))
                mask |= 1UL << i;
        }

        return mask;
    }

    /// <summary>Bit i is the parity of input bits 0 through i, inclusive.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static ulong PrefixXor(ulong bits)
    {
        if (SimdDispatch.HasPclmulqdq())
        {
            // Each coefficient of this polynomial product is one prefix parity.
            return Pclmulqdq.CarrylessMultiply(Vector128.CreateScalar(bits),
                Vector128.Create(ulong.MaxValue), 0).ToScalar();
        }

        bits ^= bits << 1;
        bits ^= bits << 2;
        bits ^= bits << 4;
        bits ^= bits << 8;
        bits ^= bits << 16;
        return bits ^ (bits << 32);
    }

    /// <summary>Compute inclusive bit parity independently in each 64-bit lane.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector<ulong> PrefixXor(Vector<ulong> bits)
    {
        bits ^= bits << 1;
        bits ^= bits << 2;
        bits ^= bits << 4;
        bits ^= bits << 8;
        bits ^= bits << 16;
        return bits ^ (bits << 32);
    }

    public static int PopCount(int x) => BitOperations.PopCount((uint)x);
    public static int LeadingZeros(int x) => BitOperations.LeadingZeroCount((uint)x);
    public static int TrailingZeros(int x) => BitOperations.TrailingZeroCount((uint)x);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static VInt PopCount(VInt x)
    {
        if (SimdDispatch.Avx2Gang())
        {
            var input = x.V.AsVector256().AsByte();
            // Each half of VPSHUFB needs its own copy of the 4-bit population counts.
            var counts = Vector128.Create((byte)0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4);
            var table = Vector256.Create(counts, counts);
            var nibble = Vector256.Create((byte)15);
            var cnt = Avx2.Shuffle(table, input & nibble) +
                      Avx2.Shuffle(table, (input.AsUInt16() >> 4).AsByte() & nibble);
            // Sum consecutive bytes in pairs, then combine the two pairs in each 32-bit lane.
            var pairs = Avx2.MultiplyAddAdjacent(cnt, Vector256.Create((sbyte)1));
            return new(Avx2.MultiplyAddAdjacent(pairs, Vector256.Create((short)1)).AsVector());
        }

#if NET10_0_OR_GREATER
        if (SimdDispatch.SveGang())
            return new(SimdDispatch.SvePopCount(x.V));
#endif
        if (SimdDispatch.AdvSimdGang())
        {
            var bytes = AdvSimd.PopCount(x.V.AsVector128().AsByte());
            return new(AdvSimd.AddPairwiseWidening(AdvSimd.AddPairwiseWidening(bytes)).AsInt32().AsVector());
        }

        if (SimdDispatch.WasmGang())
        {
            var bytes = PackedSimd.PopCount(x.V.AsVector128().AsByte());
            return new(PackedSimd.AddPairwiseWidening(PackedSimd.AddPairwiseWidening(bytes)).AsInt32().AsVector());
        }

        var v = Vector.AsVectorUInt32(x.V);
        v -= (v >> 1) & new Vector<uint>(0x55555555);
        v = (v & new Vector<uint>(0x33333333)) + ((v >> 2) & new Vector<uint>(0x33333333));
        v = (v + (v >> 4)) & new Vector<uint>(0x0f0f0f0f);
        return new(Vector.AsVectorInt32((v * new Vector<uint>(0x01010101)) >> 24));
    }

    public static VInt LeadingZeros(VInt x)
    {
        if (SimdDispatch.Avx512CDGang())
            return new(Avx512CD.LeadingZeroCount(x.V.AsVector512()).AsVector());
        if (SimdDispatch.Avx512CDVLGang())
            return new(Avx512CD.VL.LeadingZeroCount(x.V.AsVector256()).AsVector());
        var v = Vector.AsVectorUInt32(x.V);
        v |= v >> 1;
        v |= v >> 2;
        v |= v >> 4;
        v |= v >> 8;
        v |= v >> 16;
        return PopCount(new VInt(Vector.AsVectorInt32(~v)));
    }

    public static VInt TrailingZeros(VInt x) => PopCount(new VInt(~x.V & (x.V - Vector<int>.One)));

    public static uint Deposit(uint x, uint mask) => SimdDispatch.HasBmi2()
        ? Bmi2.ParallelBitDeposit(x, mask) : (uint)Deposit((ulong)x, mask);

    public static uint Extract(uint x, uint mask) => SimdDispatch.HasBmi2()
        ? Bmi2.ParallelBitExtract(x, mask) : (uint)Extract((ulong)x, mask);

    public static ulong Deposit(ulong x, ulong mask)
    {
        if (SimdDispatch.HasBmi2X64())
            return Bmi2.X64.ParallelBitDeposit(x, mask);
        ulong result = 0;
        while (mask != 0)
        {
            if ((x & 1) != 0)
                result |= mask & unchecked(0UL - mask);
            mask &= mask - 1;
            x >>= 1;
        }

        return result;
    }

    public static ulong Extract(ulong x, ulong mask)
    {
        if (SimdDispatch.HasBmi2X64())
            return Bmi2.X64.ParallelBitExtract(x, mask);
        ulong result = 0;
        for (ulong bit = 1; mask != 0; bit <<= 1)
        {
            if ((x & mask & unchecked(0UL - mask)) != 0)
                result |= bit;
            mask &= mask - 1;
        }

        return result;
    }

    public static Vector<uint> Deposit(Vector<uint> x, Vector<uint> mask) => Move(x, mask, true);
    public static Vector<uint> Extract(Vector<uint> x, Vector<uint> mask) => Move(x, mask, false);
    public static Vector<ulong> Deposit(Vector<ulong> x, Vector<ulong> mask) => Move(x, mask, true);
    public static Vector<ulong> Extract(Vector<ulong> x, Vector<ulong> mask) => Move(x, mask, false);

    private static Vector<uint> Move(Vector<uint> x, Vector<uint> mask, bool deposit)
    {
        Span<uint> output = stackalloc uint[Vector<uint>.Count];
        for (int i = 0; i < output.Length; i++)
            output[i] = deposit ? Deposit(x[i], mask[i]) : Extract(x[i], mask[i]);
        return new(output);
    }

    private static Vector<ulong> Move(Vector<ulong> x, Vector<ulong> mask, bool deposit)
    {
        Span<ulong> output = stackalloc ulong[Vector<ulong>.Count];
        for (int i = 0; i < output.Length; i++)
            output[i] = deposit ? Deposit(x[i], mask[i]) : Extract(x[i], mask[i]);
        return new(output);
    }
}
