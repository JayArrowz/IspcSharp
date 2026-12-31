using System;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace IspcSharp;

/// <summary>Format integers as contiguous, invariant UTF-8 digits without separators.
/// Each end offset is exclusive. The first value starts at zero. A minus sign is
/// included for negative values. Inputs and both outputs must be disjoint.</summary>
public static class DecimalUtf8
{
    /// <summary>True when the optional native AVX-512 IFMA formatter is available.</summary>
    public static unsafe bool IsIfmaSupported => NativeKernels.Decimal.Run != null;

    public static int Format(ReadOnlySpan<int> values, Span<byte> destination, Span<int> ends)
        => FormatCore(values, destination, ends, 11);

    public static int Format(ReadOnlySpan<uint> values, Span<byte> destination, Span<int> ends)
        => FormatCore(values, destination, ends, 10);

    public static int Format(ReadOnlySpan<long> values, Span<byte> destination, Span<int> ends)
        => FormatCore(values, destination, ends, 20);

    public static int Format(ReadOnlySpan<ulong> values, Span<byte> destination, Span<int> ends)
        => FormatCore(values, destination, ends, 20);

    private static unsafe int FormatCore<T>(ReadOnlySpan<T> values, Span<byte> destination, Span<int> ends,
        int maxLength) where T : unmanaged, IBinaryInteger<T>
    {
        if (values.Length > int.MaxValue / maxLength || ends.Length < values.Length)
            throw new ArgumentException("Expected one end offset per integer and a 32-bit output size.");
        if (values.IsEmpty)
            return 0;
        var input = MemoryMarshal.AsBytes(values);
        var offsets = MemoryMarshal.AsBytes(ends);
        if (input.Overlaps(destination) || input.Overlaps(offsets) || destination.Overlaps(offsets))
            throw new ArgumentException("Decimal buffers must be disjoint.");

        // A full-capacity caller only needs one pass. Otherwise validate the exact
        // size before touching either output, including for the signed minima.
        if (destination.Length < values.Length * maxLength)
        {
            int required = 0;
            foreach (var value in values)
            {
                ulong bits = ulong.CreateTruncating(value);
                required += T.IsNegative(value) ? 1 + Digits(unchecked(0UL - bits)) : Digits(bits);
            }

            if (destination.Length < required)
                throw new ArgumentException("Decimal output is too small.", nameof(destination));
        }

        if (IsIfmaSupported)
        {
            fixed (T* source = values)
            fixed (byte* dst = destination)
            fixed (int* positions = ends)
                return NativeKernels.Decimal.Run(source, values.Length, sizeof(T), T.IsNegative(T.AllBitsSet) ? 1 : 0, dst, positions);
        }

        int written = 0;
        for (int index = 0; index < values.Length; index++)
        {
            var value = values[index];
            ulong magnitude = ulong.CreateTruncating(value);
            if (T.IsNegative(value))
            {
                destination[written++] = (byte)'-';
                magnitude = unchecked(0UL - magnitude);
            }

            written += Write(magnitude, destination[written..]);
            ends[index] = written;
        }

        return written;
    }

    private static int Digits(ulong value)
    {
        ReadOnlySpan<ulong> powers = [10, 100, 1000, 10000, 100000, 1000000, 10000000, 100000000,
            1000000000, 10000000000, 100000000000, 1000000000000, 10000000000000,
            100000000000000, 1000000000000000, 10000000000000000, 100000000000000000,
            1000000000000000000, 10000000000000000000UL];
        int k = (BitOperations.Log2(value) * 1233) >> 12;
        return k + (value >= powers[k] ? 2 : 1);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int Write(ulong value, Span<byte> output)
    {
        int length = Digits(value);
        int i = length;
        while (i > 8)
        {
            ulong quotient = value / 100000000;
            i -= 8;
            WriteEight((uint)(value - (quotient * 100000000)), output[i..]);
            value = quotient;
        }

        if (i == 8)
        {
            WriteEight((uint)value, output);
            return length;
        }

        uint top = (uint)value;
        while (top >= 100)
        {
            uint quotient = top / 100;
            i -= 2;
            Pair(top - (quotient * 100), output[i..]);
            top = quotient;
        }

        if (top < 10)
            output[0] = (byte)('0' + top);
        else
            Pair(top, output);
        return length;
    }

    private static void Pair(uint n, Span<byte> output)
    {
        var pairs = "00010203040506070809101112131415161718192021222324252627282930313233343536373839404142434445464748495051525354555657585960616263646566676869707172737475767778798081828384858687888990919293949596979899"u8;
        pairs.Slice((int)n * 2, 2).CopyTo(output);
    }

    // Split two four-digit groups into four pairs and convert the pairs in parallel.
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void WriteEight(uint n, Span<byte> output)
    {
        uint a = n / 10000, b = n - (a * 10000);
        if (SimdDispatch.HasSse2())
        {
            var groups = Vector128.CreateScalar(a | (b << 16)).AsUInt16();
            var hundreds = Sse2.MultiplyHigh(groups, Vector128.Create((ushort)5243)) >> 3;
#if NET11_0_OR_GREATER
            var pairs = Vector128.ZipLower(hundreds, groups - (hundreds * 100));
#else
            var pairs = Sse2.UnpackLow(hundreds, groups - (hundreds * 100));
#endif
            var tens = (pairs * 205) >> 11;
            var digits = (pairs << 8) + (tens * unchecked((ushort)(1 - 2560))) + Vector128.Create((ushort)0x3030);
            digits.AsByte().GetLower().CopyTo(output);
            return;
        }

        Pair(a / 100, output);
        Pair(a % 100, output[2..]);
        Pair(b / 100, output[4..]);
        Pair(b % 100, output[6..]);
    }
}
