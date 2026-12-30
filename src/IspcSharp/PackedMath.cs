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

    // Both byte forms need exact signed 32-bit accumulation. The byte form of
    // MultiplyAddAdjacent saturates, so widen 32 elements before multiplying.
    private static int DotBytes512<T>(ref T a, ref sbyte b, int length) where T : unmanaged
    {
        int i = 0;
        var acc = Vector512<int>.Zero;
#if NET10_0_OR_GREATER
        if (SimdDispatch.HasAvxVnniInt8V512())
        {
            for (; i <= length - 64; i += 64)
            {
                var left = Vector512.LoadUnsafe(ref a, (nuint)i);
                var right = Vector512.LoadUnsafe(ref b, (nuint)i);
                acc = typeof(T) == typeof(byte)
                    ? AvxVnniInt8.V512.MultiplyWideningAndAdd(acc, right, left.AsByte())
                    : AvxVnniInt8.V512.MultiplyWideningAndAdd(acc, left.AsSByte(), right);
            }
        }
#endif
        for (; i <= length - 32; i += 32)
        {
            var x = Vector256.LoadUnsafe(ref a, (nuint)i);
            var y = Vector256.LoadUnsafe(ref b, (nuint)i);
#if NET11_0_OR_GREATER
            var left = typeof(T) == typeof(byte)
                ? Vector512.WidenLower(x.AsByte().ToVector512Unsafe()).AsInt16()
                : Vector512.WidenLower(x.AsSByte().ToVector512Unsafe());
            var right = Vector512.WidenLower(y.ToVector512Unsafe());
#else
            var left = typeof(T) == typeof(byte)
                ? Avx512BW.ConvertToVector512Int16(x.AsByte())
                : Avx512BW.ConvertToVector512Int16(x.AsSByte());
            var right = Avx512BW.ConvertToVector512Int16(y);
#endif
            acc += Avx512BW.MultiplyAddAdjacent(left, right);
        }

        return Vector512.Sum(acc);
    }

    public static int Dot(ReadOnlySpan<sbyte> x, ReadOnlySpan<sbyte> y)
    {
        if (x.Length != y.Length)
            throw new ArgumentException("Dot product lengths must match.");
        int i = 0;
        int sum = 0;
        ref sbyte a = ref MemoryMarshal.GetReference(x);
        ref sbyte b = ref MemoryMarshal.GetReference(y);
        if (SimdDispatch.CanUseAvx512BW() && x.Length >= 32)
        {
            sum = DotBytes512(ref a, ref b, x.Length);
            i = x.Length & ~31;
        }

        if (SimdDispatch.HasDp())
        {
            var acc = Vector128<int>.Zero;
            for (; i <= x.Length - 16; i += 16)
                acc = Dp.DotProduct(acc, Vector128.LoadUnsafe(ref a, (nuint)i), Vector128.LoadUnsafe(ref b, (nuint)i));
            sum = Vector128.Sum(acc);
        }
        else if (SimdDispatch.HasAvx2())
        {
            var acc = Vector256<int>.Zero;
            for (; i <= x.Length - 16; i += 16)
            {
                var left = Widen(ref a, i);
                var right = Widen(ref b, i);
                acc += Avx2.MultiplyAddAdjacent(left, right);
            }

            sum = unchecked(sum + Vector256.Sum(acc));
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
        if (SimdDispatch.CanUseAvx512BW() && x.Length >= 32)
        {
            sum = DotBytes512(ref a, ref b, x.Length);
            i = x.Length & ~31;
        }
#if NET9_0_OR_GREATER
        else if (SimdDispatch.HasAvxVnni())
        {
            var acc = Vector256<int>.Zero;
            for (; i <= x.Length - 32; i += 32)
                acc = AvxVnni.MultiplyWideningAndAdd(acc, Vector256.LoadUnsafe(ref a, (nuint)i), Vector256.LoadUnsafe(ref b, (nuint)i));
            sum = Vector256.Sum(acc);
        }
#endif
        if (SimdDispatch.HasAvx2())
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
        else if (SimdDispatch.HasDp())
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
        if (SimdDispatch.CanUseAvx512BW() && x.Length >= 32)
        {
            var acc = Vector512<int>.Zero;
            for (; i <= x.Length - 32; i += 32)
                acc += Avx512BW.MultiplyAddAdjacent(Vector512.LoadUnsafe(ref a, (nuint)i), Vector512.LoadUnsafe(ref b, (nuint)i));
            sum = Vector512.Sum(acc);
        }

        if (SimdDispatch.HasAvx2())
        {
            var acc = Vector256<int>.Zero;
            for (; i <= x.Length - 16; i += 16)
                acc += Avx2.MultiplyAddAdjacent(Vector256.LoadUnsafe(ref a, (nuint)i), Vector256.LoadUnsafe(ref b, (nuint)i));
            sum = unchecked(sum + Vector256.Sum(acc));
        }
        else if (SimdDispatch.AcceleratesVector128())
        {
            var acc = Vector128<int>.Zero;
            for (; i <= x.Length - 8; i += 8)
            {
                var left = Vector128.LoadUnsafe(ref a, (nuint)i);
                var right = Vector128.LoadUnsafe(ref b, (nuint)i);
                if (SimdDispatch.HasSse2())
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
