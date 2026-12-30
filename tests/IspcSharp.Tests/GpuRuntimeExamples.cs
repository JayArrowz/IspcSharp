using System;
using System.Collections.Generic;
using System.Linq;
using Microsoft.CodeAnalysis;

namespace IspcSharp.Tests;

// A dedicated expression for one XML documentation ID. Save the complete
// result, including both halves of pairs and the out values of reductions.
internal sealed partial class RuntimeExample(ISymbol member)
{
    public string Id => member.GetDocumentationCommentId()!;
    private string Owner => member.ContainingType.Name;
    private string Name => member.Name;
    internal sealed record Buffer(string Element, string Shape, double Even = 0, double Odd = 0);
    public List<Buffer> Buffers { get; } = [];
    public bool Single => Owner == "VFloat" && Name == "Store" && ((IMethodSymbol)member).Parameters.Length == 1;
    private string _body = "";

    private string Bind(string element, string shape, double even = 0, double odd = 0)
    {
        string name = "b" + Buffers.Count;
        Buffers.Add(new(element, shape, even, odd));
        return name;
    }

    private static string Element(string name) => name switch
    {
        "VFloat" => "float",
        "VDouble" or "VDouble2" => "double",
        "VInt" or "VMask" => "int",
        "VLong" or "VLong2" or "VMaskD" => "long",
        "VByte" or "VMaskB" => "byte",
        "VShort" or "VMaskS" => "short",
        _ => throw new ArgumentException(name)
    };

    private static string Offset(string name) => name switch
    {
        "VByte" => "c.Base * 4",
        "VShort" => "c.Base * 2",
        _ => "c.Base"
    };

    private static string BitsType(string name) => name switch
    {
        "VMask" => "VInt",
        "VMaskD" => "VLong",
        "VMaskB" => "VByte",
        "VMaskS" => "VShort",
        _ => name
    };

    private static string Mask(string name, int position)
    {
        string v = BitsType(name);
        return $"{v}.Eq({v}.ProgramIndex & {v}.One, {v}.{(position % 2 == 0 ? "One" : "Zero")})";
    }

    // Period two divides every supported vector width. This lets the 32-lane
    // reference reuse CPU lanes for pointwise operations without dropping
    // high lanes or confusing group boundaries with vector data.
    private string Input(string v, int position)
    {
        if (v.StartsWith("VMask", StringComparison.Ordinal))
            return Mask(v, position);
        (double a, double b) = position switch
        {
            0 when Name is "Sqrt" or "Rsqrt" or "Pow" or "Log" => (0.25, 2.25),
            0 when Name is "Asin" or "Acos" => (-0.5, 0.75),
            0 when Name is "Round" or "RoundToEven" => (-2.5, 0.5),
            0 when Owner == "VectorMath" && v is "VDouble" or "VDouble2" or "VFloat" => (-0.75, 0.5),
            0 when v == "VByte" => (254, 2),
            0 when v == "VShort" => (-32767, 32766),
            0 when v is "VFloat" or "VDouble" or "VDouble2" => (-3.25, 5.5),
            0 => (-17, 23),
            1 when Name is "Clamp" or "ClampOrdered" => (-1, -1),
            1 => (3, 5),
            _ => (1, 2)
        };
        if (Name == "Narrow" && position == 1)
            (a, b) = (39, 81);
        if (Name == "AsFloat")
            (a, b) = (1065353216, -1073741824);
        if (v is "VDouble2" or "VLong2")
        {
            string small = v == "VDouble2" ? "VFloat" : "VInt";
            string data = Bind(Element(small), "Input", a, b);
            return $"{v}.From{small.Substring(1)}({small}.Load({data}, c.Base))";
        }

        return $"{v}.Load({Bind(Element(v), "Input", a, b)}, {Offset(v)})";
    }

    private void Scalar(string type, string value)
    {
        if (type == "bool")
        {
            type = "int";
            value = $"({value} ? 1 : 0)";
        }

        _body += $"{Bind(type, "Scalar")}[c.Base / Spmd.LaneCount] = {value};\n";
    }

    private void Store(string vector, string expression)
    {
        if (vector is "VDouble2" or "VLong2")
        {
            Store(vector[..^1], expression + ".Lower");
            Store(vector[..^1], expression + ".Upper");
            return;
        }

        string v = BitsType(vector);
        if (v != vector)
            expression = $"new {v}({expression}.Bits)";
        _body += $"{expression}.Store({Bind(Element(v), v)}, {Offset(v)});\n";
    }

    private void Save(ITypeSymbol type, string value)
    {
        if (type is INamedTypeSymbol { IsTupleType: true } tuple)
        {
            _body += $"var (left, right) = {value};\n";
            Save(tuple.TupleElements[0].Type, "left");
            Save(tuple.TupleElements[1].Type, "right");
        }
        else if (type is INamedTypeSymbol { Name: "Vector" } raw)
        {
            string element = raw.TypeArguments[0].Name;
            string v = element switch
            {
                "UInt32" or "Int32" => "VInt",
                "UInt64" or "Int64" => "VLong",
                "Byte" => "VByte",
                "Int16" => "VShort",
                "Single" => "VFloat",
                "Double" => "VDouble",
                _ => throw new ArgumentException(element)
            };
            if (element is "UInt32" or "UInt64")
                value = $"Vector.AsVector{element[1..]}({value})";
            Store(v, $"new {v}({value})");
        }
        else if (type.SpecialType != SpecialType.None)
        {
            Scalar(type.ToDisplayString(), value);
        }
        else
        {
            string local = "result" + Buffers.Count;
            _body += $"var {local} = {value};\n";
            Store(type.Name, local);
        }
    }

    private string Argument(IParameterSymbol p, int position)
    {
        string type = p.Type.Name;
        if (p.RefKind == RefKind.Out)
            return "out var shared";
        if (p.Type is INamedTypeSymbol { Name: "Vector" } raw)
        {
            if (Owner == "LaneBits")
            {
                return raw.TypeArguments[0].Name == "UInt32"
                    ? $"Vector.AsVectorUInt32({Input("VInt", position)}.V)"
                    : $"Vector.AsVectorUInt64({Input("VLong", position)}.V)";
            }

            return $"{Input(Owner, 0)}.{(Owner.StartsWith("VMask", StringComparison.Ordinal) ? "Bits" : "V")}";
        }

        if (Owner == "Lanes" && Name == "Shuffle" && p.Ordinal == ((IMethodSymbol)member).Parameters.Length - 1)
        {
            // Include both source vectors in a two-input shuffle.
            return position == 1 ? $"({type}.ProgramIndex ^ {type}.One)"
                : $"({type}.ProgramIndex + (({type}.ProgramIndex & {type}.One) * new {type}(({Element(type)}){type}.LaneCount)))";
        }

        if (type.StartsWith('V'))
            return Input(type, position);
        return type switch
        {
            "Byte" => "(byte)7",
            "Int16" => "(short)-11",
            "Int32" when Name is "GetLane" or "IsLaneActive" or "FirstN" or "Broadcast" or "Rotate" or "ShiftLanes" => "1",
            "Int32" => position == 0 ? "19" : "3",
            "Single" => "2.25f",
            "Double" => "2.25d",
            "Int64" => "11L",
            "UInt32" => position == 0 ? "251u" : "85u",
            "UInt64" => position == 0 ? "0xff000000abUL" : "0xf000000055UL",
            "Boolean" => "true",
            _ => throw new ArgumentException(Id)
        };
    }

    private void Expression()
    {
        if (member is IPropertySymbol prop)
        {
            Save(prop.Type, Owner + "." + Name);
            return;
        }

        if (member is IFieldSymbol field)
        {
            Save(field.Type, Input(Owner, 0) + "." + Name);
            return;
        }

        var method = (IMethodSymbol)member;
        bool instance = !method.IsStatic && method.MethodKind != MethodKind.Constructor;
        string target = instance ? Input(Owner, 0) : Owner;
        string[] args = [.. method.Parameters.Select(p => Argument(p, p.Ordinal + (instance ? 1 : 0)))];
        if (Name == "CombineBits")
            args[2] = args[3] = "VMask.None";
        if (Name == "ToBitmask" && Owner == "VMaskB")
            target = $"({target} & VMaskB.FirstN(64))";
        string call = GpuApiAuditTests.Call(method, target, args) ?? throw new ArgumentException(Id);
        Save(method.MethodKind == MethodKind.Constructor ? method.ContainingType : method.ReturnType, call);
        foreach (var p in method.Parameters.Where(p => p.RefKind == RefKind.Out))
            Save(p.Type, "shared");
    }

    public string Source(string name, int width)
    {
        string prefix = $"[Spmd(GenerateGpu = true, GpuLaneCount = {width})] public static ";
        return _bulk == null ? Driver(prefix + "void " + name)
            : prefix + _bulk.Replace(" K(", " " + name + "(", StringComparison.Ordinal) + ";\n";
    }

    public bool Prepare()
    {
        if (Owner is "Spmd" or "ActiveLanes" or "UniqueKeys" or "LoopState" or "SpmdContext" or "SoaFloat3")
        {
            Control();
            return true;
        }

        if (member is IMethodSymbol method)
        {
            if (Owner == "Atomic")
            {
                Atomic(method);
            }
            else if (Owner == "UnsignedLanes")
            {
                Unsigned(method);
            }
            else if (Owner == "HalfIO" || (Owner.StartsWith('V') && (Name.StartsWith("Load", StringComparison.Ordinal) ||
                Name.StartsWith("Store", StringComparison.Ordinal))) || (Owner == "Memory" &&
                (Name is "Gather" or "GatherCoherent" && method.Parameters.Length < 5 ||
                 Name is "Scatter" or "LoadStrided" or "StoreStrided" or "LoadStreaming" or "PackedLoadActive" or "PackedStoreActive" or "PackedStoreBits" or "GatherExtremum")))
            {
                MemoryCall(method);
            }

            if (_body.Length != 0)
                return true;
        }

        if (Owner.StartsWith('V') || Owner is "Lanes" or "LaneBits" ||
            (Owner == "Reduce" && Name is not ("Extremum" or "SumBytes" or "TopK")))
        {
            Expression();
            return true;
        }

        return PrepareBulk();
    }
}
