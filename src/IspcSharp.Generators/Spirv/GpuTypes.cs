using System;
using System.Collections.Generic;
using System.Linq;
using IspcSharp.Generators.Analyzers;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.Operations;

namespace IspcSharp.Generators.Spirv;

internal static class GpuTypes
{
    public static string Name(ITypeSymbol t) => t.ToDisplayString(SymbolDisplayFormat.FullyQualifiedFormat);
    public static bool Half(ITypeSymbol t) => t.Name == "Half" && t.ContainingNamespace.ToDisplayString() == "System";
    public static bool Wide(ITypeSymbol t) => t.SpecialType is SpecialType.System_Double or SpecialType.System_Int64 or SpecialType.System_UInt64;

    public static bool Scalar(ITypeSymbol t) => Half(t) || Wide(t) || t.SpecialType is SpecialType.System_Single
        or SpecialType.System_Int32 or SpecialType.System_UInt32 or SpecialType.System_Byte or SpecialType.System_SByte
        or SpecialType.System_Int16 or SpecialType.System_UInt16;

    public static IFieldSymbol[] Fields(ITypeSymbol t)
    {
        if (!t.IsUnmanagedType || t.TypeKind != TypeKind.Struct ||
            !t.GetAttributes().Any(a => a.AttributeClass?.ToDisplayString() == "IspcSharp.SpmdStructAttribute") ||
            t.GetAttributes().Any(a => a.AttributeClass?.Name == "StructLayoutAttribute"))
        {
            return [];
        }

        var fields = t.GetMembers().OfType<IFieldSymbol>().Where(f => !f.IsStatic).ToArray();
        return fields.All(f => !f.IsImplicitlyDeclared && f.Type.SpecialType is SpecialType.System_Single
            or SpecialType.System_Int32 or SpecialType.System_UInt32) ? fields : [];
    }

    // Logical struct values are flattened in declaration order. Managed
    // references never cross the device boundary. Buffer layouts stay stricter.
    public static int Length(IFieldSymbol field)
    {
        if (field.Type is not IArrayTypeSymbol { Rank: 1 })
            return 0;
        var attribute = field.GetAttributes().FirstOrDefault(a => a.AttributeClass?.ToDisplayString() == "IspcSharp.SpmdArrayAttribute");
        return attribute is { ConstructorArguments.Length: 1 } && attribute.ConstructorArguments[0].Value is int n && n is > 0 and <= 128 ? n : 0;
    }

    public static IFieldSymbol[] Members(ITypeSymbol type)
    {
        if (type.TypeKind != TypeKind.Struct || !type.GetAttributes().Any(a =>
            a.AttributeClass?.ToDisplayString() == "IspcSharp.SpmdStructAttribute"))
        {
            return [];
        }

        var fields = type.GetMembers().OfType<IFieldSymbol>().Where(f => !f.IsStatic).ToArray();
        return fields.All(f => !f.IsImplicitlyDeclared && (Scalar(f.Type) ||
            (Length(f) > 0 && Scalar(((IArrayTypeSymbol)f.Type).ElementType)))) ? fields : [];
    }

    public static IEnumerable<(ITypeSymbol Type, string Expression)> Components(ITypeSymbol type, string name)
    {
        foreach (var field in Members(type))
        {
            string member = $"{name}.@{field.Name}";
            if (field.Type is IArrayTypeSymbol array)
            {
                for (int i = 0; i < Length(field); i++)
                    yield return (array.ElementType, $"{member}[{i}]");
            }
            else
            {
                yield return (field.Type, member);
            }
        }
    }

    public static IFieldSymbol[] Captures(IOperation body)
        => [.. body.DescendantsAndSelf().OfType<IFieldReferenceOperation>().Select(f => f.Field)
            .Where(f => f.IsStatic && f.IsReadOnly && Scalar(f.Type)).Distinct<IFieldSymbol>(SymbolEqualityComparer.Default)];

    public static IEnumerable<(ITypeSymbol Type, string Expression)> Uniforms(IParameterSymbol[] uniforms, IFieldSymbol[] captures)
    {
        foreach (var p in uniforms)
        {
            if (Scalar(p.Type))
            {
                yield return (p.Type, "@" + p.Name);
            }
            else
            {
                foreach (var component in Components(p.Type, "@" + p.Name))
                    yield return component;
            }
        }

        foreach (var field in captures)
            yield return (field.Type, $"{Name(field.ContainingType)}.@{field.Name}");
    }

    public static string[] PushWords(IParameterSymbol[] uniforms, IFieldSymbol[] captures)
    {
        var words = new List<string>();
        foreach (var (t, value) in Uniforms(uniforms, captures))
        {
            if (Wide(t))
            {
                if (words.Count % 2 != 0)
                    words.Add("0u");
                string bits = t.SpecialType == SpecialType.System_Double
                    ? $"global::System.BitConverter.DoubleToUInt64Bits({value})" : $"unchecked((ulong){value})";
                words.Add($"unchecked((uint){bits})");
                words.Add($"(uint)({bits} >> 32)");
            }
            else
            {
                words.Add(Half(t) || t.SpecialType == SpecialType.System_Single
                    ? $"global::System.BitConverter.SingleToUInt32Bits((float){value})" : $"unchecked((uint){value})");
            }
        }

        return [.. words];
    }
}

internal sealed partial class SpirvEmitter
{
    private readonly Dictionary<ITypeSymbol, uint> _structures = new(SymbolEqualityComparer.Default);
    public bool RequiresInt64 => _m.RequiresInt64;
    public bool RequiresFloat64 => _m.RequiresFloat64;

    private uint TypeId(ITypeSymbol? type)
    {
        if (type == null)
            throw new GpuProblem(GpuRules.Operation, "A typed scalar expression is required.");
        if (ir.Plan.Manual != null && LaneType(type) is { } lane)
            return lane;
        return type.SpecialType switch
        {
            SpecialType.System_Int32 or SpecialType.System_Int16 or SpecialType.System_SByte => _m.Int,
            SpecialType.System_UInt32 or SpecialType.System_UInt16 or SpecialType.System_Byte => _m.UInt,
            SpecialType.System_Single => _m.Float,
            SpecialType.System_Double => _m.Double,
            SpecialType.System_Int64 => _m.Long,
            SpecialType.System_UInt64 => _m.ULong,
            SpecialType.System_Boolean => _m.Bool,
            _ when GpuTypes.Half(type) => _m.Float,
            _ => Structure(type)
        };
    }

    private uint Structure(ITypeSymbol type)
    {
        if (_structures.TryGetValue(type, out uint id))
            return id;
        var fields = GpuTypes.Components(type, "").ToArray();
        if (fields.Length == 0)
            throw new GpuProblem(GpuRules.Operation, $"Unsupported GPU type '{type}'.");
        uint[] types = [.. fields.Select(f => TypeId(f.Type))];
        id = GpuTypes.Fields(type).Length == 0 ? _m.LogicalStructure(types) : _m.Structure(types);
        _structures.Add(type, id);
        return id;
    }

    private uint Literal(uint type, object? value) => _m.Constant(type, value switch
    {
        int i => unchecked((uint)i),
        long l => unchecked((ulong)l),
        uint i => i,
        ulong l => l,
        short s => unchecked((uint)s),
        sbyte s => unchecked((uint)s),
        ushort s => s,
        byte b => b,
        float f => BitConverter.ToUInt32(BitConverter.GetBytes(f), 0),
        double d => unchecked((ulong)BitConverter.DoubleToInt64Bits(d)),
        bool b => b ? 1u : 0u,
        _ => throw new GpuProblem(GpuRules.Operation, "Unsupported GPU constant.")
    });

    private uint Narrow(uint value, ITypeSymbol type)
    {
        if (GpuTypes.Half(type))
            return _m.Result(Op.QuantizeToF16, _m.Float, value);
        int width = type.SpecialType switch
        {
            SpecialType.System_Byte or SpecialType.System_SByte => 8,
            SpecialType.System_UInt16 or SpecialType.System_Int16 => 16,
            _ => 32
        };
        if (width == 32)
            return value;
        uint id = TypeId(type);
        uint shift = _m.Constant(_m.Int, (uint)(32 - width));
        return _m.Result(_m.IsUnsigned(id) ? Op.ShiftRightLogical : Op.ShiftRightArithmetic,
            id, _m.Result(Op.ShiftLeftLogical, id, value, shift), shift);
    }

    private uint ConvertValue(uint value, uint from, uint to)
    {
        if (from == to)
            return value;
        if (_m.IsFloat(from))
            return _m.Result(_m.IsFloat(to) ? Op.FConvert : _m.IsUnsigned(to) ? Op.ConvertFToU : Op.ConvertFToS, to, value);
        if (_m.IsFloat(to))
            return _m.Result(_m.IsUnsigned(from) ? Op.ConvertUToF : Op.ConvertSToF, to, value);
        if (_m.IsWide(from) != _m.IsWide(to))
        {
            bool unsigned = _m.IsUnsigned(from);
            from = _m.IsWide(to) ? unsigned ? _m.ULong : _m.Long : unsigned ? _m.UInt : _m.Int;
            value = _m.Result(unsigned ? Op.UConvert : Op.SConvert, from, value);
        }

        return from == to ? value : _m.Result(Op.Bitcast, to, value);
    }
}
