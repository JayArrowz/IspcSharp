using System;
using System.Collections.Generic;
using System.Linq;
using IspcSharp.Generators.Analyzers;
using IspcSharp.Generators.Models;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.Operations;

namespace IspcSharp.Generators.Spirv;

internal sealed partial class SpirvEmitter
{
    // Workgroup memory decouples the logical gang from the device subgroup.
    // Reuse one scratch array per scalar type, including across loop iterations.
    private readonly Dictionary<uint, uint> _exchange = [];

    public bool HasExchange => _exchange.Count != 0;
    private Func<uint, uint> Publish(uint type, uint value)
    {
        uint storage = type == _m.Bool ? _m.Int : type;
        if (subgroups)
        {
            uint start = _m.Result(Op.BitwiseAnd, _m.Int, _gangStart, I(31));
            uint data = type == _m.Bool ? Select(_m.Int, value, I(1), I(0)) : value;
            return i =>
            {
                uint lane = _m.Result(Op.Bitcast, _m.UInt, Add(start, i));
                uint v = _m.Result(Op.GroupNonUniformShuffle, storage, _m.Constant(_m.UInt, 3), data, lane);
                return type == _m.Bool ? Equal(v, I(1)) : v;
            };
        }

        if (!_exchange.TryGetValue(storage, out uint shared))
            _exchange.Add(storage, shared = _m.Shared(storage, 128));
        _m.WorkgroupBarrier();
        _m.Emit(Op.Store, _m.Slot(storage, shared, _physical),
            type == _m.Bool ? Select(_m.Int, value, I(1), I(0)) : value);
        _m.WorkgroupBarrier();
        return index =>
        {
            uint v = _m.Result(Op.Load, storage, _m.Slot(storage, shared, Add(_gangStart, index)));
            return type == _m.Bool ? Equal(v, I(1)) : v;
        };
    }

    private uint Shuffle(uint type, uint value, uint index, uint width)
    {
        uint valid = _m.Result(Op.ULessThan, _m.Bool, index, width);
        uint v = Publish(type, value)(Select(_m.Int, valid, index, I(0)));
        return Select(type, valid, v, _m.Constant(type, 0));
    }

    private void Repeat(Func<uint> condition, Action body)
    {
        uint header = _m.Id(), check = _m.Id(), begin = _m.Id(), next = _m.Id(), end = _m.Id();
        _m.Emit(Op.Branch, header);
        _m.Emit(Op.Label, header);
        _m.Emit(Op.LoopMerge, end, next, 0);
        _m.Emit(Op.Branch, check);
        _m.Emit(Op.Label, check);
        uint run = condition();
        _m.Emit(Op.BranchConditional, run, begin, end);
        _m.Emit(Op.Label, begin);
        body();
        _m.Emit(Op.Branch, next);
        _m.Emit(Op.Label, next);
        _m.Emit(Op.Branch, header);
        _m.Emit(Op.Label, end);
    }

    private uint Fold(uint type, uint value, uint count, uint identity, Func<uint, uint, uint> combine)
    {
        var at = Publish(type, value);
        uint total = NewLocal(type, identity), pos = NewLocal(_m.Int, I(0));
        // Shuffle sources must participate even when a lane needs a shorter prefix.
        uint bound = subgroups ? _gangWidth : count;
        Repeat(() => Less(ReadLocal(_m.Int, pos), bound), () =>
        {
            uint i = ReadLocal(_m.Int, pos);
            uint item = at(i);
            if (subgroups)
                item = Select(type, Less(i, count), item, identity);
            _m.Emit(Op.Store, total, combine(ReadLocal(type, total), item));
            _m.Emit(Op.Store, pos, Add(i, I(1)));
        });
        return ReadLocal(type, total);
    }

    private uint Ballot(uint mask, uint width)
    {
        uint bit = _m.Result(Op.ShiftLeftLogical, _m.Int, I(1), _m.Result(Op.BitwiseAnd, _m.Int, _lane, I(31)));
        return Fold(_m.Int, Select(_m.Int, mask, bit, I(0)), width, I(0),
            (a, b) => _m.Result(Op.BitwiseOr, _m.Int, a, b));
    }

    private uint Rank(uint bits) => _m.Result(Op.BitCount, _m.Int, _m.Result(Op.BitwiseAnd, _m.Int, bits,
        Sub(_m.Result(Op.ShiftLeftLogical, _m.Int, I(1), _m.Result(Op.BitwiseAnd, _m.Int, _lane, I(31))), I(1))));

    private uint EqualLanes(IInvocationOperation call, IOperation[] args)
    {
        uint type = TypeId(args[0].Type), width = Width(args[0].Type), value = Value(args[0]);
        bool hasOut = call.TargetMethod.Parameters.Last().RefKind == RefKind.Out;
        uint mask = args.Length == (hasOut ? 3 : 2) ? Value(args[1]) : _m.Constant(_m.Bool, 1);
        uint first = Fold(_m.Int, Select(_m.Int, mask, _lane, width), width, width,
            (x, y) => _m.Combine(ReduceOp.Min, _m.Int, x, y));
        uint leader = Shuffle(type, value, first, width);
        if (hasOut)
        {
            var target = args[args.Length - 1];
            if (target is IDeclarationExpressionOperation declaration)
                target = declaration.Expression;
            if (target is ILocalReferenceOperation local)
            {
                if (!_locals.TryGetValue(local.Local, out uint slot))
                    _locals.Add(local.Local, slot = _m.Local(type));
                _m.Emit(Op.Store, slot, leader);
            }
            else if (target is not IDiscardOperation)
            {
                throw Unsupported(target);
            }
        }

        uint different = Binary(call, BinaryOperatorKind.NotEquals, type, _m.Bool, value, leader);
        uint mismatch = Fold(_m.Bool, And(mask, different), width, _m.Constant(_m.Bool, 0), Or);
        return And(Less(first, width), Not(mismatch));
    }

    private uint Collective(IInvocationOperation call, IOperation[] args, uint[] a, uint t, uint result)
    {
        string name = call.TargetMethod.Name;
        uint width = Width(args[0].Type);
        switch (name)
        {
            case "Shuffle" when a.Length == 3:
                uint source = Index32(a[2], TypeId(args[2].Type));
                uint first = Shuffle(t, a[0], source, width);
                uint second = Shuffle(t, a[1], Sub(source, width), width);
                return Select(t, Less(source, width), first, second);
            case "Broadcast":
            case "IsLaneActive":
            case "GetLane":
            case "Shuffle":
                return Shuffle(t, a[0], Index32(a[1], TypeId(args[1].Type)), width);
            case "Rotate":
            case "ShiftLanes":
                uint index = Add(_lane, a[1]);
                if (name == "Rotate")
                    index = _m.Result(Op.BitwiseAnd, _m.Int, index, Sub(width, I(1)));
                return Shuffle(t, a[0], index, width);
            case "ArgMin":
            case "ArgMax":
                uint include = a.Length == 1 ? _m.Constant(_m.Bool, 1) : a[1];
                uint seed = I(name == "ArgMin" ? int.MaxValue : int.MinValue);
                uint best = Fold(t, Select(t, include, a[0], seed), width, seed,
                    (x, y) => _m.Combine(name == "ArgMin" ? ReduceOp.Min : ReduceOp.Max, t, x, y));
                uint matches = Ballot(And(include, Equal(a[0], best)), width);
                return Select(t, Equal(matches, I(0)), I(-1), FirstBit(matches));
            case "CountActive" or "Any" or "AllActive" or "NoneActive" when Scale(args[0].Type) != 1:
                uint total = Fold(_m.Int, Select(_m.Int, a[0], I(1), I(0)), width, I(0), Add);
                return name switch
                {
                    "CountActive" => total,
                    "AllActive" => Equal(total, width),
                    "Any" => Not(Equal(total, I(0))),
                    _ => Equal(total, I(0))
                };
            case "ToBitmask" when Scale(args[0].Type) != 1:
                if (ir.Plan.Manual!.Width == 32 && Scale(args[0].Type) == 4)
                {
                    // VMaskB has 128 lanes in this mode. Require a statically
                    // bounded low half before projecting the mask to a ulong.
                    if (!FitsBallot(args[0]))
                        throw new GpuProblem(GpuRules.Operation, "A 32-lane byte mask has 128 bits. Bound the mask with VMaskB.FirstN(64) before calling ToBitmask.");
                    width = I(64);
                }

                uint bit = _m.Result(Op.ShiftLeftLogical, result, _m.Constant(result, 1), _m.Result(Op.BitwiseAnd, _m.Int, _lane, I(63)));
                return Fold(result, Select(result, a[0], bit, _m.Constant(result, 0)), width, _m.Constant(result, 0),
                    (x, y) => _m.Result(Op.BitwiseOr, result, x, y));
            case "AllActive":
            case "Any":
            case "NoneActive":
            case "ToBitmask":
            case "CountActive":
                uint bits = Ballot(a[0], width);
                uint count = _m.Result(Op.BitCount, _m.Int, bits);
                return name switch
                {
                    "CountActive" => count,
                    "ToBitmask" => _m.Result(Op.UConvert, result, _m.Result(Op.Bitcast, _m.UInt, bits)),
                    "AllActive" => Equal(count, width),
                    "Any" => Not(Equal(bits, I(0))),
                    _ => Equal(bits, I(0))
                };
            case "Add":
            case "ReduceAdd":
            case "Min":
            case "Max":
            case "ExclusiveScanAdd":
            case "ExclusiveScanAnd":
            case "ExclusiveScanOr":
                break;
            default:
                throw Unsupported(call);
        }

        bool scan = name.StartsWith("ExclusiveScan");
        bool min = name == "Min";
        uint identity = _m.Constant(t, 0);
        if (min || name == "Max")
        {
            identity = t == _m.UInt ? _m.Constant(t, min ? 255u : 0u)
                : args[0].Type?.Name == "VShort" ? I(min ? short.MaxValue : short.MinValue)
                : t == _m.Float ? Literal(t, min ? float.PositiveInfinity : float.NegativeInfinity)
                : t == _m.Double ? Literal(t, min ? double.PositiveInfinity : double.NegativeInfinity)
                : t == _m.Long ? Literal(t, min ? long.MaxValue : long.MinValue)
                : I(min ? int.MaxValue : int.MinValue);
        }
        else if (name == "ExclusiveScanAnd")
        {
            identity = I(-1);
        }

        uint input = a.Length == 1 ? a[0] : Select(t, a[1], a[0], identity);
        if (subgroups && ir.Plan.Manual!.Width == 32 && name is "Add" or "ExclusiveScanAdd")
        {
            return _m.Result(_m.IsFloat(t) ? Op.GroupNonUniformFAdd : Op.GroupNonUniformIAdd, t,
                _m.Constant(_m.UInt, 3), scan ? 2u : 0u, input);
        }

        uint folded = Fold(t, input, scan ? _m.Combine(ReduceOp.Min, _m.Int, _lane, width) : width,
            identity, (x, y) => name switch
            {
                "ExclusiveScanOr" => _m.Result(Op.BitwiseOr, t, x, y),
                "ExclusiveScanAnd" => _m.Result(Op.BitwiseAnd, t, x, y),
                _ => _m.Combine(min ? ReduceOp.Min : name == "Max" ? ReduceOp.Max : ReduceOp.Add, t, x, y)
            });
        return ConvertValue(folded, t, result);
    }

    private static bool FitsBallot(IOperation mask) => mask switch
    {
        IPropertyReferenceOperation { Property.Name: "None" } => true,
        IInvocationOperation { TargetMethod.Name: "FirstN" } first =>
            first.Arguments[0].Value.ConstantValue is { HasValue: true, Value: int count } && count <= 64,
        IBinaryOperation { OperatorKind: BinaryOperatorKind.And } b => FitsBallot(b.LeftOperand) || FitsBallot(b.RightOperand),
        _ => false
    };

    private uint FirstBit(uint bits) => _m.Result(Op.BitCount, _m.Int,
        _m.Result(Op.BitwiseAnd, _m.Int, _m.Result(Op.Not, _m.Int, bits), Sub(bits, I(1))));
}
