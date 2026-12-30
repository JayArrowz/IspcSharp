using System;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;

namespace IspcSharp;

/// <summary>Exact integer products with wrapping 32-bit accumulation.</summary>
public static class PackedMath
{
    // .NET 11 folds these half-vector loads into VPMOVSXBW/VPMOVZXBW.
    // Earlier JITs issue extra loads in the hot loop for WidenLower.
    private static Vector256<short> Widen(ref sbyte source, int i)
#if NET11_0_OR_GREATER
        => Vector256.WidenLower(Vector128.LoadUnsafe(ref source, (nuint)i).ToVector256Unsafe());
#else
        => Avx2.ConvertToVector256Int16(Vector128.LoadUnsafe(ref source, (nuint)i));
#endif

    private static Vector256<short> Widen(ref byte source, int i)
#if NET11_0_OR_GREATER
        => Vector256.WidenLower(Vector128.LoadUnsafe(ref source, (nuint)i).ToVector256Unsafe()).AsInt16();
#else
        => Avx2.ConvertToVector256Int16(Vector128.LoadUnsafe(ref source, (nuint)i));
#endif

    public static int Dot(ReadOnlySpan<sbyte> x, ReadOnlySpan<sbyte> y)
    {
        if (x.Length != y.Length)
            throw new ArgumentException("Dot product lengths must match.");
        int i = 0;
        int sum = 0;
        ref sbyte a = ref MemoryMarshal.GetReference(x);
        ref sbyte b = ref MemoryMarshal.GetReference(y);
        if (Dp.IsSupported)
        {
            var acc = Vector128<int>.Zero;
            for (; i <= x.Length - 16; i += 16)
                acc = Dp.DotProduct(acc, Vector128.LoadUnsafe(ref a, (nuint)i), Vector128.LoadUnsafe(ref b, (nuint)i));
            sum = Vector128.Sum(acc);
        }
        else if (Avx2.IsSupported)
        {
            var acc = Vector256<int>.Zero;
            for (; i <= x.Length - 16; i += 16)
            {
                var left = Widen(ref a, i);
                var right = Widen(ref b, i);
                acc += Avx2.MultiplyAddAdjacent(left, right);
            }

            sum = Vector256.Sum(acc);
        }

        for (; i < x.Length; i++)
            sum = unchecked(sum + (x[i] * y[i]));
        return sum;
    }

    public static int Dot(ReadOnlySpan<byte> x, ReadOnlySpan<sbyte> y)
    {
        if (x.Length != y.Length)
            throw new ArgumentException("Dot product lengths must match.");
        int i = 0;
        int sum = 0;
        ref byte a = ref MemoryMarshal.GetReference(x);
        ref sbyte b = ref MemoryMarshal.GetReference(y);
#if NET9_0_OR_GREATER
        if (AvxVnni.IsSupported)
        {
            var acc = Vector256<int>.Zero;
            for (; i <= x.Length - 32; i += 32)
                acc = AvxVnni.MultiplyWideningAndAdd(acc, Vector256.LoadUnsafe(ref a, (nuint)i), Vector256.LoadUnsafe(ref b, (nuint)i));
            sum = Vector256.Sum(acc);
        }
#endif
        if (Avx2.IsSupported)
        {
            // The byte form of MultiplyAddAdjacent saturates at 16 bits. Widen first.
            var acc = Vector256<int>.Zero;
            for (; i <= x.Length - 16; i += 16)
            {
                var left = Widen(ref a, i);
                var right = Widen(ref b, i);
                acc += Avx2.MultiplyAddAdjacent(left, right);
            }

            sum = unchecked(sum + Vector256.Sum(acc));
        }
        else if (Dp.IsSupported)
        {
            // Flip the sign bit, then compensate for the bias in each group of four.
            var acc = Vector128<int>.Zero;
            var correction = Vector128<int>.Zero;
            for (; i <= x.Length - 16; i += 16)
            {
                var left = Vector128.LoadUnsafe(ref a, (nuint)i) ^ Vector128.Create((byte)128);
                var right = Vector128.LoadUnsafe(ref b, (nuint)i);
                acc = Dp.DotProduct(acc, left.AsSByte(), right);
                correction = Dp.DotProduct(correction, Vector128.Create((sbyte)1), right);
            }

            sum = Vector128.Sum(acc + (correction << 7));
        }

        for (; i < x.Length; i++)
            sum = unchecked(sum + (x[i] * y[i]));
        return sum;
    }

    public static int Dot(ReadOnlySpan<short> x, ReadOnlySpan<short> y)
    {
        if (x.Length != y.Length)
            throw new ArgumentException("Dot product lengths must match.");
        int i = 0;
        int sum = 0;
        ref short a = ref MemoryMarshal.GetReference(x);
        ref short b = ref MemoryMarshal.GetReference(y);
        if (Avx2.IsSupported)
        {
            var acc = Vector256<int>.Zero;
            for (; i <= x.Length - 16; i += 16)
                acc += Avx2.MultiplyAddAdjacent(Vector256.LoadUnsafe(ref a, (nuint)i), Vector256.LoadUnsafe(ref b, (nuint)i));
            sum = Vector256.Sum(acc);
        }
        else if (Vector128.IsHardwareAccelerated)
        {
            var acc = Vector128<int>.Zero;
            for (; i <= x.Length - 8; i += 8)
            {
                var left = Vector128.LoadUnsafe(ref a, (nuint)i);
                var right = Vector128.LoadUnsafe(ref b, (nuint)i);
                if (Sse2.IsSupported)
                {
                    acc += Sse2.MultiplyAddAdjacent(left, right);
                }
                else
                {
                    acc += (Vector128.WidenLower(left) * Vector128.WidenLower(right)) +
                        (Vector128.WidenUpper(left) * Vector128.WidenUpper(right));
                }
            }

            sum = Vector128.Sum(acc);
        }

        for (; i < x.Length; i++)
            sum = unchecked(sum + (x[i] * y[i]));
        return sum;
    }
}
