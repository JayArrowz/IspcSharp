#if NET10_0_OR_GREATER
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics.Arm;

namespace IspcSharp.CompilerServices;

// The SDK still marks these intrinsics experimental. Contain the dependency
// here and use only gangs whose size matches the active SVE vector length.
#pragma warning disable SYSLIB5003
public static partial class SimdDispatch
{
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool SveGang() => Sve.IsSupported && Sve.Count8BitElements() == (ulong)Vector<byte>.Count;

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static bool Sve2Gang() => Sve2.IsSupported && SveGang();

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static Vector<int> SvePopCount(Vector<int> value) => Vector.AsVectorInt32(Sve.PopCount(value));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    internal static Vector<short> SveMultiplyAddQ15(Vector<short> acc, Vector<short> a, Vector<short> b)
        => Sve2.MultiplyRoundedDoublingSaturateAndAddHigh(acc, a, b);

    internal static int SveDot(ref sbyte a, ref sbyte b, int length, out int i)
    {
        var acc = Vector<int>.Zero;
        for (i = 0; i <= length - Vector<sbyte>.Count; i += Vector<sbyte>.Count)
            acc = Sve.DotProduct(acc, Vector.LoadUnsafe(ref a, (nuint)i), Vector.LoadUnsafe(ref b, (nuint)i));
        return Vector.Sum(acc);
    }

    internal static int Sve2Dot(ref short a, ref short b, int length, out int i)
    {
        var even = Vector<int>.Zero;
        var odd = Vector<int>.Zero;
        for (i = 0; i <= length - Vector<short>.Count; i += Vector<short>.Count)
        {
            var left = Vector.LoadUnsafe(ref a, (nuint)i);
            var right = Vector.LoadUnsafe(ref b, (nuint)i);
            even = Sve2.MultiplyWideningEvenAndAdd(even, left, right);
            odd = Sve2.MultiplyWideningOddAndAdd(odd, left, right);
        }

        return Vector.Sum(even + odd);
    }
}
#pragma warning restore SYSLIB5003
#endif
