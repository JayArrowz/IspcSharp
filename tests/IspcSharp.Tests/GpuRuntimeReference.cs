using System;
using Microsoft.CodeAnalysis;

namespace IspcSharp.Tests;

internal sealed partial class RuntimeExample
{
    private static int Lanes(string vector, int width) => vector switch
    {
        "VDouble" or "VLong" or "VMaskD" => width / 2,
        "VShort" or "VMaskS" => width * 2,
        "VByte" or "VMaskB" => width * 4,
        "Scalar" => 1,
        _ => width
    };

    private object WideScalar(object value)
    {
        const int width = 32;
        if (Name == "CompactHeight")
            return 4;
        if (Name == "CompactWidth")
            return 8;
        if (Name == "LaneCount")
            return Lanes(Owner, width);
        if (Name == "ToBitmask")
        {
            int bits = Math.Min(64, Lanes(Owner, width));
            return 0xaaaaaaaaaaaaaaaaUL >> (64 - bits);
        }

        if (Name == "CombineBits")
            return 0x55555555aaaaaaaaUL;
        if (Owner == "UnsignedLanes" && Name == "Sum")
            return unchecked((uint)value * (uint)(width / Spmd.LaneCount));
        if (Name == "PackedStoreBits")
            return 32;
        if (Name == "PackedStoreActive")
            return Lanes(((IMethodSymbol)member).Parameters[2].Type.Name, width) / 2;
        if (Name is "CountActive" or "ReduceAdd" || (Owner == "Reduce" && Name == "Add"))
            return Convert.ToDouble(value) * (width / Spmd.LaneCount);
        return value;
    }

    private object Scan(int lane)
    {
        bool masked = ((IMethodSymbol)member).Parameters.Length > 1;
        bool fp = ((IMethodSymbol)member).Parameters[0].Type.Name == "VFloat";
        if (fp)
            return ((lane + 1) / 2 * -3.25) + (masked ? 0 : lane / 2 * 5.5);
        int total = Name == "ExclusiveScanAnd" ? -1 : 0;
        for (int i = 0; i < lane; i++)
        {
            if (masked && i % 2 != 0)
                continue;
            int v = i % 2 == 0 ? -17 : 23;
            total = Name switch
            {
                "ExclusiveScanAnd" => total & v,
                "ExclusiveScanOr" => total | v,
                _ => total + v
            };
        }

        return total;
    }

    private bool CheckFloatEndpoints => Owner == "VectorMath" && Name is "Asin" or "Acos" or "Round" &&
        member is IMethodSymbol { ReturnType.Name: "VFloat" };

    // Build a 32-lane reference from the native SIMD result. Map each
    // operand half separately for narrowing.
    public Array Wide(Array cpu, int output)
    {
        if (WidthIndependent || CheckFloatEndpoints)
            return cpu;
        int host = Spmd.LaneCount;
        const int width = 32;
        string shape = Buffers[output].Shape;
        int step = shape.StartsWith("Strided", StringComparison.Ordinal) ? 2 : 1;
        if (step == 2)
            shape = shape[7..];
        int small = Lanes(shape, host), large = Lanes(shape, width);
        int stride = shape == "Scalar" ? 1 : Math.Max(large, width);
        var expected = Initial(cpu.GetType().GetElementType()!, Buffers[output]);
        for (int group = 0; group < (Single ? 1 : 2); group++)
        {
            for (int i = 0; i < large; i++)
            {
                int pos = i % small;
                if (Name == "Narrow")
                    pos = (i / (large / 2) * (small / 2)) + (i % (small / 2));
                object value = cpu.GetValue((pos * step) + step - 1)!;
                if (shape == "Scalar")
                {
                    value = WideScalar(value);
                }
                else if (Name == "PackedStoreBits")
                {
                    value = i < 32 ? cpu.GetValue(0)! : 91;
                }
                else if (Name == "PackedStoreActive")
                {
                    value = i < large / 2 ? cpu.GetValue(0)! : 91;
                }
                else if (Owner == "UnsignedLanes" && Name == "Index")
                {
                    value = 5 + i;
                }
                else if (Name == "CompactX")
                {
                    value = i % 8;
                }
                else if (Name == "CompactY")
                {
                    value = i / 8;
                }
                else if (Name == "ProgramIndex")
                {
                    value = i;
                }
                else if (Name == "FirstN" && i > 0)
                {
                    value = 0;
                }
                else if (Name == "ShiftLanes")
                {
                    bool pair = ((IMethodSymbol)member).Parameters[0].Type.Name == "VLong2";
                    if (i == large - 1 && (!pair || output == Buffers.Count - 1))
                        value = 0;
                    else if (pos == small - 1)
                        value = pair ? -17 : Buffers[0].Even;
                }
                else if (Name.StartsWith("ExclusiveScan", StringComparison.Ordinal))
                {
                    value = Scan(i);
                }

                expected.SetValue(Cast(value, cpu.GetType().GetElementType()!), ((group * stride) + i) * step + step - 1);
            }
        }

        return expected;
    }

    private static object Cast(object value, Type t) => value.GetType() == t ? value : t == typeof(Half) ? (Half)Convert.ToSingle(value)
        : Convert.ChangeType(value, t, System.Globalization.CultureInfo.InvariantCulture);

    public Array Initial(Type element, Buffer buffer)
    {
        Array array = Array.CreateInstance(element, 272);
        for (int i = 0; i < array.Length; i++)
        {
            double value = buffer.Shape == "Input" ? (i % 2 == 0 ? buffer.Even : buffer.Odd) : 91;
            // Keep the first 32 elements periodic. Exercise endpoints and
            // adjacent representable values in the second 32-lane gang.
            if (buffer.Shape == "Input" && i >= 32 && CheckFloatEndpoints)
            {
                if (Name is "Asin" or "Acos")
                    value = i % 2 == 0 ? -1 : 1;
                if (Name == "Round")
                    value = i % 2 == 0 ? float.BitDecrement(0.5f) : float.BitIncrement(-0.5f);
            }

            array.SetValue(Cast(value, element), i);
        }

        return array;
    }

    public void Compare(Array expected, Array actual, string backend)
    {
        bool device = backend is "GPU" or "GPU32";
        bool approximate = device && Owner == "VectorMath" && Name is "Acos" or "Asin" or "Atan" or "Atan2" or "Cbrt" or
            "Sin" or "Cos" or "Tan" or "Tanh" or "Sigmoid" or "SinCosProduct" or "SinCos" or "Pow" or "Exp" or
            "Log" or "Sqrt" or "Rsqrt" or "Hypot" or "Rcp";
        double tolerance = (expected is float[]) ? 0.00002 : 1e-10;
        for (int i = 0; i < expected.Length; i++)
        {
            object a = expected.GetValue(i)!, b = actual.GetValue(i)!;
            if (a.Equals(b))
                continue;
            if (device && Name == "op_Division" && a is float f && b is float g &&
                (g == float.BitIncrement(f) || g == float.BitDecrement(f)))
            {
                continue;
            }

            if (approximate)
            {
                double x = Convert.ToDouble(a), y = Convert.ToDouble(b);
                if (double.IsFinite(x) && Math.Abs(x - y) <= tolerance * Math.Max(1, Math.Abs(x)))
                    continue;
            }

            throw new InvalidOperationException($"{backend}[{i}] expected {a}, received {b}");
        }
    }
}
