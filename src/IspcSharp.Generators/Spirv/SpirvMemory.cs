using System;
using System.Linq;
using IspcSharp.Generators.Analyzers;
using IspcSharp.Generators.Models;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Microsoft.CodeAnalysis.Operations;

namespace IspcSharp.Generators.Spirv;

internal sealed partial class SpirvEmitter
{
    private sealed record BufferIndex(IParameterSymbol Parameter, IOperation Index, bool Matrix = false);

    private BufferIndex? Access(IOperation op) => op switch
    {
        IArrayElementReferenceOperation { ArrayReference: IParameterReferenceOperation p, Indices.Length: 2 } a
            when ir.Is2D && a.Indices[0] is ILocalReferenceOperation row && row.Local.Name == ir.Y &&
                 a.Indices[1] is ILocalReferenceOperation col && col.Local.Name == ir.X => new(p.Parameter, col, true),
        IArrayElementReferenceOperation { ArrayReference: IParameterReferenceOperation p, Indices.Length: 1 } a =>
            new(p.Parameter, a.Indices[0]),
        IPropertyReferenceOperation { Property.IsIndexer: true, Instance: IParameterReferenceOperation p, Arguments.Length: 1 } a
            when KernelParameter.BufferElement(p.Parameter.Type) != null => new(p.Parameter, a.Arguments[0].Value),
        _ => null
    };

    private static uint FieldIndex(IFieldReferenceOperation field)
    {
        uint offset = 0;
        foreach (var member in GpuTypes.Members(field.Field.ContainingType))
        {
            if (SymbolEqualityComparer.Default.Equals(member, field.Field))
                return offset;
            offset += (uint)Math.Max(1, GpuTypes.Length(member));
        }

        throw Unsupported(field);
    }

    private readonly System.Collections.Generic.Dictionary<string, (uint Block, uint[] Types)> _blocked = [];

    private uint Bind(IParameterSymbol parameter, uint binding)
    {
        var element = KernelParameter.BufferElement(parameter.Type)!;
        var attribute = element.GetAttributes().FirstOrDefault(a => a.AttributeClass?.ToDisplayString() == "IspcSharp.SpmdStructAttribute");
        if (attribute?.NamedArguments.FirstOrDefault(a => a.Key == "SoaBlockSize").Value.Value is int size && size > 0)
        {
            _blocked.Add(parameter.Name, ((uint)size, [.. GpuTypes.Fields(element).Select(f => TypeId(f.Type))]));
            return _m.Buffer(_m.UInt, binding);
        }

        return _m.Buffer(TypeId(element), binding);
    }

    // Blocks store adjacent lanes of a field together. For the last block the
    // field stride is the actual tail length rather than the nominal block size.
    private uint BlockSlot(string name, uint index, uint field)
    {
        var (block, types) = _blocked[name];
        uint variable = _bindings[name].Variable;
        uint C(uint n) => _m.Constant(_m.UInt, n);
        uint U(Op op, uint a, uint b) => _m.Result(op, _m.UInt, a, b);
        uint count = U(Op.UDiv, _m.Result(Op.ArrayLength, _m.UInt, variable, 0), C((uint)types.Length));
        uint i = _m.Result(Op.Bitcast, _m.UInt, index);
        uint lane = U(Op.UMod, i, C(block)), first = U(Op.ISub, i, lane);
        uint size = _m.Result(Op.ExtInst, _m.UInt, _m.Math, 38, C(block), U(Op.ISub, count, first));
        uint start = U(Op.IAdd, U(Op.IMul, first, C((uint)types.Length)), U(Op.IMul, field, size));
        return _m.Element(_m.UInt, variable, U(Op.IAdd, start, lane));
    }

    private uint LoadBlocked(string name, uint index, uint type)
    {
        uint[] types = _blocked[name].Types;
        uint[] fields = new uint[types.Length];
        for (uint i = 0; i < types.Length; i++)
        {
            uint word = _m.Result(Op.Load, _m.UInt, BlockSlot(name, index, _m.Constant(_m.UInt, i)));
            fields[i] = types[i] == _m.UInt ? word : _m.Result(Op.Bitcast, types[i], word);
        }

        return _m.Result(Op.CompositeConstruct, type, fields);
    }

    // The same unit-stride proof drives CPU contiguous loads and GPU lane
    // independence. Offset destinations must be isolated from other accesses.
    private bool UnitStride(IOperation index)
    {
        if (ir.Is2D || index.Syntax is not ExpressionSyntax syntax)
            return false;
        var model = compilation.GetSemanticModel(syntax.SyntaxTree);
        return KernelIr.TryClassifyAffine(syntax, ir.X, null,
            term => model.GetOperation(term) is IParameterReferenceOperation { Type.SpecialType: SpecialType.System_Int32 }
                or { ConstantValue.HasValue: true, Type.SpecialType: SpecialType.System_Int32 }, out _);
    }

    private int _offsetWrites;

    private bool StoreOffset(ISimpleAssignmentOperation store)
    {
        if (Access(store.Target) is not { } access || access.Matrix || ValidIndex(access.Index) ||
            access.Index.Type?.SpecialType != SpecialType.System_Int32 || !UnitStride(access.Index) ||
            !GpuTypes.Scalar(store.Target.Type!))
        {
            return false;
        }

        var (variable, bit) = _bindings[access.Parameter.Name];
        if (((Linear | Gathers | Writes | Atomics) & bit) != 0)
            throw new GpuProblem(GpuRules.Race, "Use a dedicated destination for an offset write.");
        // Use the same no-alias rule as atomic targets. Guard before forming the pointer.
        Writes |= bit;
        Atomics |= bit;
        _offsetWrites |= bit;
        uint address = Value(access.Index);
        Branch(InRange(variable, address), () =>
            _m.Emit(Op.Store, _m.Element(TypeId(store.Target.Type), variable, address), Value(store.Value)), () => { });
        return true;
    }

    private bool StoreBlocked(ISimpleAssignmentOperation store)
    {
        var field = store.Target as IFieldReferenceOperation;
        if (Access(field?.Instance ?? store.Target) is not { } access ||
            !_blocked.TryGetValue(access.Parameter.Name, out var layout))
        {
            return false;
        }

        string name = access.Parameter.Name;
        int bit = _bindings[name].Bit;
        if (!ValidIndex(access.Index) || (Gathers & bit) != 0)
            throw new GpuProblem(GpuRules.Race, "Blocked SoA writes must use the current lane.");
        Writes |= bit;
        uint value = Value(store.Value);
        for (uint i = 0; i < layout.Types.Length; i++)
        {
            if (field != null && FieldIndex(field) != i)
                continue;
            uint type = layout.Types[i];
            uint part = field == null ? _m.Result(Op.CompositeExtract, type, value, i) : value;
            uint word = type == _m.UInt ? part : _m.Result(Op.Bitcast, _m.UInt, part);
            _m.Emit(Op.Store, BlockSlot(name, _index, _m.Constant(_m.UInt, i)), word);
        }

        return true;
    }

    // Pass zero elects the last source lane for each valid address. After
    // the dispatch barrier exactly one lane writes the full element, even
    // for 64-bit payloads on devices without 64-bit atomics.
    private bool StoreScatter(ISimpleAssignmentOperation store)
    {
        if (ScatterOutput < 0 || Access(store.Target) is not { } access ||
            _bindings[access.Parameter.Name].Bit != (1 << ScatterOutput))
        {
            return false;
        }

        var (variable, bit) = _bindings[access.Parameter.Name];
        if (((Linear | Gathers | Writes) & bit) != 0 || !GpuTypes.Scalar(store.Target.Type!))
            throw new GpuProblem(GpuRules.Race, "A scatter destination must be write-only.");
        Writes |= bit;
        uint index = Index32(access.Index);
        Elect(variable, index, _index, InRange(variable, index), TypeId(store.Target.Type), () => Value(store.Value));
        return true;
    }

    private void Elect(uint variable, uint index, uint source, uint valid, uint type, Func<uint> value)
    {
        Branch(valid, () =>
        {
            uint ticket = _m.Element(_m.Int, _winners, index);
            uint lane = _m.Result(Op.IAdd, _m.Int, source, _m.Constant(_m.Int, 1));
            uint elect = _m.Result(Op.IEqual, _m.Bool, _scatterPass, _m.Constant(_m.Int, 0));
            Branch(elect, () => _ = _m.Result(Op.AtomicSMax, _m.Int, ticket, _m.Constant(_m.UInt, 1), _m.Constant(_m.UInt, 0), lane), () =>
            {
                uint winner = _m.Result(Op.IEqual, _m.Bool, lane, _m.Result(Op.Load, _m.Int, ticket));
                Branch(winner, () => _m.Emit(Op.Store, _m.Element(type, variable, index),
                    value()), () => { });
            });
        }, () => { });
    }

    private uint Index32(IOperation index) => Index32(Value(index), TypeId(index.Type));

    private uint Index32(uint address, uint indexType)
    {
        if (_m.IsWide(indexType))
        {
            uint fits = _m.Result(Op.ULessThanEqual, _m.Bool, address, _m.Constant(indexType, int.MaxValue));
            address = _m.Result(Op.Select, _m.Int, fits, ConvertValue(address, indexType, _m.Int), _m.Constant(_m.Int, uint.MaxValue));
        }
        else if (indexType == _m.UInt)
        {
            address = _m.Result(Op.Bitcast, _m.Int, address);
        }

        return address;
    }

    private uint Address(IOperation op, bool write = true)
    {
        if (op is ILocalReferenceOperation local && _locals.TryGetValue(local.Local, out uint slot))
            return slot;
        if (op is IArrayElementReferenceOperation
            {
                ArrayReference: IFieldReferenceOperation
                { Instance: ILocalReferenceOperation owner } member, Indices.Length: 1
            } item &&
            item.Indices[0].ConstantValue is { HasValue: true, Value: int index } &&
            index >= 0 && index < GpuTypes.Length(member.Field))
        {
            return _m.Field(TypeId(op.Type), Address(owner, write), FieldIndex(member) + (uint)index, false);
        }

        if (op is IFieldReferenceOperation { Instance: { } instance } field)
            return _m.Field(TypeId(op.Type), Address(instance, write), FieldIndex(field), Access(instance) != null);
        if (Access(op) is not { } access)
            throw Unsupported(op);

        var (variable, bit) = _bindings[access.Parameter.Name];
        if (_blocked.ContainsKey(access.Parameter.Name))
            throw new GpuProblem(GpuRules.Operation, "Use simple assignments for blocked SoA fields.");
        if ((!access.Matrix && !ValidIndex(access.Index)) || ((Gathers | Atomics) & bit) != 0)
            throw new GpuProblem(GpuRules.Race, "Use a lane-local destination or an explicit atomic update.", access.Index.Syntax.GetLocation());
        if (write)
            Writes |= bit;
        else
            Linear |= bit;
        return _m.Element(TypeId(op.Type), variable, _index);
    }

    public int Linear { get; private set; }

    private uint Read(BufferIndex access, uint type)
    {
        var (variable, bit) = _bindings[access.Parameter.Name];
        var index = access.Index;
        if ((Atomics & bit) != 0 || (ScatterOutput >= 0 && bit == (1 << ScatterOutput)))
            throw new GpuProblem(GpuRules.Race, "Atomic and scatter targets must be isolated from ordinary reads.");
        if (access.Matrix || ValidIndex(index))
        {
            Linear |= bit;
            return _blocked.ContainsKey(access.Parameter.Name)
                ? LoadBlocked(access.Parameter.Name, _index, type) : _m.LoadElement(type, variable, _index);
        }

        var location = index.Syntax.GetLocation();
        if ((Writes & bit) != 0)
            throw new GpuProblem(GpuRules.Race, "Gather tables must be read-only throughout the dispatch.", location);
        if (index.Type?.SpecialType is not (SpecialType.System_Int32 or SpecialType.System_Int64 or SpecialType.System_UInt32 or SpecialType.System_UInt64))
            throw new GpuProblem(GpuRules.Index, "Use an integer index.", location);
        Gathers |= bit;
        if (report != null && !UnitStride(index) && !(index is ILocalReferenceOperation row && row.Local.Name == ir.Plan.Rows?.Row))
            report(Diagnostic.Create(GpuRules.Gather, location));
        uint address = Index32(index);
        if (!GpuTypes.Scalar(KernelParameter.BufferElement(access.Parameter.Type)!))
        {
            // A zero struct is assembled from the individual field constants.
            bool blocked = _blocked.TryGetValue(access.Parameter.Name, out var layout);
            uint valid = blocked ? _m.Result(Op.ULessThan, _m.Bool, _m.Result(Op.Bitcast, _m.UInt, address),
                _m.Result(Op.UDiv, _m.UInt, _m.Result(Op.ArrayLength, _m.UInt, variable, 0), _m.Constant(_m.UInt, (uint)layout.Types.Length)))
                : InRange(variable, address);
            return Choose(type, valid,
                () => blocked ? LoadBlocked(access.Parameter.Name, address, type) : _m.LoadElement(type, variable, address),
                () => _m.Result(Op.CompositeConstruct, type, [.. GpuTypes.Fields(KernelParameter.BufferElement(access.Parameter.Type)!)
                    .Select(f => _m.Constant(TypeId(f.Type), 0))]));
        }

        return _m.Gather(type, variable, address);
    }

    private uint InRange(uint variable, uint index)
    {
        uint length = _m.Result(Op.ArrayLength, _m.UInt, variable, 0);
        return _m.Result(Op.ULessThan, _m.Bool, _m.Result(Op.Bitcast, _m.UInt, index), length);
    }

    private bool ValidIndex(IOperation index)
    {
        if (index is ILocalReferenceOperation i)
            return _linearIndices.Contains(i.Local) || (!ir.Is2D && i.Local.Name == ir.X);
        if (ir.Plan.Rows is { } rows && index is IBinaryOperation
            {
                OperatorKind: BinaryOperatorKind.Add, LeftOperand: ILocalReferenceOperation start,
                RightOperand: ILocalReferenceOperation lane
            } && lane.Local.Name == ir.X &&
            rows.Bases.Contains(start.Local.Name) && !ir.Plan.Effects.Modified.Contains(start.Local.Name))
        {
            return true;
        }

        return ir.Is2D && index is IBinaryOperation
        {
            OperatorKind: BinaryOperatorKind.Add,
            LeftOperand: IBinaryOperation
            {
                OperatorKind: BinaryOperatorKind.Multiply,
                LeftOperand: ILocalReferenceOperation row,
                RightOperand: IParameterReferenceOperation stride
            },
            RightOperand: ILocalReferenceOperation column
        } && row.Local.Name == ir.Y && stride.Parameter.Name == ir.Width && column.Local.Name == ir.X;
    }

    private void Atomic(IInvocationOperation call)
    {
        var args = call.Arguments.OrderBy(a => a.Parameter!.Ordinal).ToArray();
        if (args[0].Value is not IParameterReferenceOperation target || reduction != null)
            throw Unsupported(call);
        var (variable, bit) = _bindings[target.Parameter.Name];
        uint index = Value(args[1].Value), value = Value(args[2].Value);
        uint comparand = args.Length == 4 ? Value(args[3].Value) : 0;
        if (((Linear | Gathers | _offsetWrites | (Writes & ~Atomics)) & bit) != 0)
            throw new GpuProblem(GpuRules.Race, "Use a dedicated buffer for atomic updates.");
        Atomics |= bit;
        Writes |= bit;
        var op = call.TargetMethod.Name switch
        {
            "Add" => Op.AtomicIAdd,
            "Min" => Op.AtomicSMin,
            "Max" => Op.AtomicSMax,
            "CompareExchange" => Op.AtomicCompareExchange,
            _ => throw Unsupported(call)
        };
        Branch(InRange(variable, index), () =>
        {
            uint address = _m.Element(_m.Int, variable, index);
            uint device = _m.Constant(_m.UInt, 1), relaxed = _m.Constant(_m.UInt, 0);
            _ = op == Op.AtomicCompareExchange
                ? _m.Result(op, _m.Int, address, device, relaxed, relaxed, value, comparand)
                : _m.Result(op, _m.Int, address, device, relaxed, value);
        }, () => { });
    }
}
