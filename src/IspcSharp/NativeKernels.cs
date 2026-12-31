using System;
using System.IO;
using System.Runtime.InteropServices;

namespace IspcSharp;

/// <summary>Optional accelerators, loaded only from the application's own directory.</summary>
internal static unsafe class NativeKernels
{
    private static readonly nint Handle = Load();

    private static nint Load()
    {
        if (!SimdDispatch.AcceleratesVector() || !(OperatingSystem.IsLinux() || OperatingSystem.IsMacOS()))
            return 0;
        string file = OperatingSystem.IsMacOS() ? "libispcsharp_cpu.dylib" : "libispcsharp_cpu.so";
        return NativeLibrary.TryLoad(Path.Combine(AppContext.BaseDirectory, file), out nint handle) ? handle : 0;
    }

    private static nint Resolve(string name)
    {
        if (Handle == 0 || !NativeLibrary.TryGetExport(Handle, name, out nint function) ||
            !NativeLibrary.TryGetExport(Handle, name + "_supported", out nint probe))
        {
            return 0;
        }

        return ((delegate* unmanaged[Cdecl]<int>)probe)() != 0 ? function : 0;
    }

    internal static class Decimal
    {
        internal static readonly delegate* unmanaged[Cdecl]<void*, int, int, int, byte*, int*, int> Run =
            (delegate* unmanaged[Cdecl]<void*, int, int, int, byte*, int*, int>)
                (SimdDispatch.HasAvx512F() ? Resolve("ispcsharp_decimal") : 0);
        internal static readonly delegate* unmanaged[Cdecl]<long*, long*, long*, int, int, void> Madd52 =
            (delegate* unmanaged[Cdecl]<long*, long*, long*, int, int, void>)
                (SimdDispatch.HasAvx512F() ? Resolve("ispcsharp_madd52") : 0);
    }

    internal static class HalfOps
    {
        internal static readonly delegate* unmanaged[Cdecl]<Half*, Half*, Half*, int, int, void> Run =
            (delegate* unmanaged[Cdecl]<Half*, Half*, Half*, int, int, void>)
                (SimdDispatch.HasAvx512F() || SimdDispatch.HasAdvSimdArm64() ? Resolve("ispcsharp_fp16") : 0);
    }

    internal static class Tiles
    {
        internal static readonly delegate* unmanaged[Cdecl]<sbyte*, sbyte*, int*, void> Run =
            (delegate* unmanaged[Cdecl]<sbyte*, sbyte*, int*, void>)Resolve("ispcsharp_amx");
    }
}

public enum HalfOperation { Add, Subtract, Multiply, Divide }

/// <summary>Each arithmetic operation rounds to Half. The optional native path handles whole vectors.</summary>
public static class HalfMath
{
    public static unsafe bool IsAccelerated => NativeKernels.HalfOps.Run != null;

    public static unsafe void Apply(ReadOnlySpan<Half> left, ReadOnlySpan<Half> right,
        Span<Half> output, HalfOperation operation)
    {
        if (left.Length != right.Length || output.Length < left.Length)
            throw new ArgumentException("Half input lengths must match and fit the destination.");
        if ((uint)operation > (uint)HalfOperation.Divide)
            throw new ArgumentOutOfRangeException(nameof(operation));

        int i = 0;
        int width = SimdDispatch.HasAdvSimdArm64() ? 8 : 32;
        int count = left.Length & -width;
        // Exact in-place use is safe. Shifted overlaps retain the scalar loop's order.
        if (count > 0 && IsAccelerated && (!left.Overlaps(output, out int l) || l == 0)
            && (!right.Overlaps(output, out int r) || r == 0))
        {
            fixed (Half* a = left, b = right, dst = output)
                NativeKernels.HalfOps.Run(a, b, dst, count, (int)operation);
            i = count;
        }

        for (; i < left.Length; i++)
        {
            output[i] = operation switch
            {
                HalfOperation.Add => left[i] + right[i],
                HalfOperation.Subtract => left[i] - right[i],
                HalfOperation.Multiply => left[i] * right[i],
                _ => left[i] / right[i]
            };
        }
    }

    public static void ApplyRange(ReadOnlySpan<Half> left, ReadOnlySpan<Half> right,
        Span<Half> output, int start, int end, HalfOperation operation)
    {
        if (end > start)
            Apply(left[start..end], right[start..end], output[start..end], operation);
    }
}

/// <summary>Signed INT8 matrix tile product with a managed packed-dot fallback.</summary>
public static class MatrixTile
{
    public static unsafe bool IsAmxSupported => NativeKernels.Tiles.Run != null;

    /// <summary>Multiply 16 rows of 64 bytes by the transpose of another 16 rows.
    /// Write 16 by 16 row-major int results. The output cannot alias either input.</summary>
    public static unsafe void MultiplyTransposed(ReadOnlySpan<sbyte> left, ReadOnlySpan<sbyte> right, Span<int> output)
    {
        if (left.Length < 1024 || right.Length < 1024 || output.Length < 256)
            throw new ArgumentException("Expected two 16x64 inputs and a 16x16 destination.");
        var bytes = MemoryMarshal.Cast<int, sbyte>(output[..256]);
        if (left[..1024].Overlaps(bytes) || right[..1024].Overlaps(bytes))
            throw new ArgumentException("The tile destination must be disjoint.", nameof(output));

        if (IsAmxSupported)
        {
            fixed (sbyte* a = left, b = right)
            fixed (int* dst = output)
                NativeKernels.Tiles.Run(a, b, dst);
            return;
        }

        if (SimdDispatch.UseAvx2Tile())
        {
            PackedMath.MultiplyTileAvx2(left, right, output);
            return;
        }

        for (int i = 0; i < 16; i++)
        {
            for (int j = 0; j < 16; j++)
                output[(i * 16) + j] = PackedMath.Dot(left.Slice(i * 64, 64), right.Slice(j * 64, 64));
        }
    }
}
