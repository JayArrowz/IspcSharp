using System;
using System.Linq;
using Microsoft.CodeAnalysis;

namespace IspcSharp.Tests;

internal sealed partial class RuntimeExample
{
    private void MemoryCall(IMethodSymbol method)
    {
        if (Name == "LoadStreaming")
        {
            Store("VFloat", $"new VFloat(Memory.LoadStreaming<float>({Bind("float", "Input", -1, 7)}, c.Base))");
            return;
        }

        bool writes = Name.Contains("Store", StringComparison.Ordinal) || Name == "Scatter";
        var first = method.Parameters[0].Type;
        var element = first is IArrayTypeSymbol array ? array.ElementType : ((INamedTypeSymbol)first).TypeArguments[0];
        string vector = !writes ? method.ReturnType.Name : !method.IsStatic ? Owner :
            method.Parameters.Last(p => p.Type.Name is "VFloat" or "VInt" or "VDouble" or "VLong" or "VByte").Type.Name;
        string target = method.IsStatic ? Owner : Input(Owner, 0);
        string shape = Name == "StoreStrided" ? "Strided" + vector : vector;
        string data = Bind(element.ToDisplayString(), writes ? shape : "Input", 11, 2);
        string Arg(IParameterSymbol p)
        {
            if (Name == "PackedStoreBits" && p.Ordinal >= 3)
                return p.Ordinal == 3 ? "0xaaaaaaaaaaaaaaaaUL" : "false";
            if (p.Ordinal == 0)
                return $"({first.ToDisplayString()}){data}";
            if (Name is "LoadStrided" or "StoreStrided" && p.Ordinal is 2 or 3)
                return p.Ordinal == 2 ? "2" : "1";
            if (p.Ordinal == 1 && Name is "Gather" or "GatherCoherent" or "Scatter" or "GatherExtremum")
                return p.Type.Name == "VLong" ? "VLong.ProgramIndex + (long)c.Base" : "c.Index";
            if (Name == "GatherExtremum" && p.Ordinal == 2)
                return "c.Index ^ 1";
            if (p.Ordinal == 1)
                return Offset(vector);
            if (p.Type.Name.StartsWith("VMask", StringComparison.Ordinal))
                return Mask(p.Type.Name, 0);
            return Argument(p, 0);
        }

        string call = $"{target}.{Name}({string.Join(", ", method.Parameters.Select(Arg))})";
        if (method.ReturnsVoid)
            _body += call + ";";
        else
            Save(method.ReturnType, call);
    }

    private void Atomic(IMethodSymbol method)
    {
        bool vector = method.ReturnsVoid;
        string counters = Bind("int", vector ? "VInt" : "Scalar");
        string operand = Name == "Max" ? "121" : "13";
        string comparison = Name != "CompareExchange" ? "" : vector ? ", new VInt(91)" : ", 91";
        if (vector)
            _body += $"Atomic.{Name}({counters}, c.Index, new VInt({operand}){comparison}, {Mask("VMask", 0)});";
        else
            Scalar("int", $"Atomic.{Name}({counters}, c.Base / Spmd.LaneCount, {operand}{comparison})");
    }

    private void Unsigned(IMethodSymbol method)
    {
        const string all = "Vector<uint>.AllBitsSet";
        const string indices = "UnsignedLanes.Index<uint>(c.Base)";
        string Raw() => $"Vector.AsVectorUInt32({Input("VInt", 0)}.V)";
        string mask = $"Vector.AsVectorUInt32({Mask("VMask", 0)}.Bits)";
        if (Name == "Store16")
        {
            string extra = method.Parameters.Length == 4 ? $", {Mask("VMask", 0)}.Bits" : "";
            _body = $"UnsignedLanes.Store16({Bind("ushort", "VInt")}, c.Base, Vector.AsVectorInt32({Raw()}){extra});";
        }
        else if (Name == "Scatter")
        {
            _body = $"UnsignedLanes.Scatter<uint>({Bind("uint", "VInt")}, {indices}, {Raw()}, {mask});";
        }
        else if (Name == "Load16")
        {
            string extra = method.Parameters.Length == 3 ? ", c.Active.Bits" : "";
            Store("VInt", $"new VInt(UnsignedLanes.Load16({Bind("ushort", "Input", 65533, 2)}, c.Base{extra}))");
        }
        else if (Name is "Sum" or "Min" or "Max")
        {
            Scalar("uint", $"UnsignedLanes.{Name}({Raw()})");
        }
        else
        {
            string value = Name switch
            {
                "Index" => "UnsignedLanes.Index<uint>(5)",
                "Load" => $"UnsignedLanes.Load<uint>({Bind("uint", "Input", 15, 2)}, c.Base, {all})",
                "Gather" => $"UnsignedLanes.Gather<uint>({Bind("uint", "Input", 15, 2)}, {indices}, {mask})",
                "Shift" => $"UnsignedLanes.Shift({Raw()}, Vector<uint>.One, false)",
                _ => throw new ArgumentException(Id)
            };
            Store("VInt", $"new VInt(Vector.AsVectorInt32({value}))");
        }
    }
}
