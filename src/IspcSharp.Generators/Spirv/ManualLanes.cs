using System;
using System.Linq;
using IspcSharp.Generators.Analyzers;
using IspcSharp.Generators.Models;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.Operations;

namespace IspcSharp.Generators.Spirv;

internal sealed partial class SpirvEmitter
{
    private uint _gangWidth, _gangBase, _lane, _physical, _live, _activeLane, _gangStart;
    private uint I(int value) => _m.Constant(_m.Int, unchecked((uint)value));
    private uint Add(uint a, uint b) => _m.Result(Op.IAdd, _m.Int, a, b);
    private uint Sub(uint a, uint b) => _m.Result(Op.ISub, _m.Int, a, b);
    private uint And(uint a, uint b) => _m.Result(Op.LogicalAnd, _m.Bool, a, b);
    private uint Or(uint a, uint b) => _m.Result(Op.LogicalOr, _m.Bool, a, b);
    private uint Not(uint a) => _m.Result(Op.LogicalNot, _m.Bool, a);
    private uint Equal(uint a, uint b) => _m.Result(Op.IEqual, _m.Bool, a, b);
    private uint Less(uint a, uint b) => _m.Result(Op.SLessThan, _m.Bool, a, b);
    private uint Select(uint type, uint condition, uint a, uint b) => _m.Result(Op.Select, type, condition, a, b);
    private uint ReadLocal(uint type, uint slot) => _m.Result(Op.Load, type, slot);
    private uint NewLocal(uint type, uint value)
    {
        uint slot = _m.Local(type);
        _m.Emit(Op.Store, slot, value);
        return slot;
    }

    private static IAnonymousFunctionOperation Lambda(IOperation op)
        => op is IDelegateCreationOperation { Target: IAnonymousFunctionOperation f } ? f : throw Unsupported(op);

    private static IOperation[] Args(IInvocationOperation call)
        => [.. call.Arguments.OrderBy(a => a.Parameter!.Ordinal).Select(a => a.Value)];

    private void ManualBody(IInvocationOperation entry)
    {
        var f = Lambda(entry.Arguments.Single(a => a.Parameter!.Name == "kernel").Value);
        bool isolated = ir.Plan.Manual!.Isolated;
        uint local = _m.Result(Op.BitwiseAnd, _m.Int, _m.X, I((int)ir.Plan.Manual.GroupSize - 1));
        _physical = subgroups ? _m.SubgroupIndex() : local;
        _lane = isolated ? _physical : _m.Result(Op.BitwiseAnd, _m.Int, _physical, Sub(_gangWidth, I(1)));
        _gangStart = Sub(_physical, _lane);
        if (!ir.Plan.Manual.Ordered)
        {
            _gangBase = isolated ? _m.Result(Op.IMul, _m.Int, _m.Result(Op.SDiv, _m.Int, _m.X, I((int)ir.Plan.Manual.GroupSize)), _gangWidth)
                : Add(Sub(_m.X, local), _gangStart);
        }

        _index = Add(_gangBase, _lane);
        _live = And(Less(_lane, _gangWidth), Less(_gangBase, _count));
        _activeLane = And(_live, Less(_index, _count));
        if (ir.Plan.Manual.Compact)
        {
            uint tileWidth = CompactWidth();
            uint x = _m.Result(Op.IMul, _m.Int, _m.Result(Op.SDiv, _m.Int, _gangBase, _gangWidth), tileWidth);
            uint y = _m.Result(Op.IMul, _m.Int, _m.Y, CompactHeight());
            uint column = Add(x, CompactX()), row = Add(y, CompactY());
            _live = Less(_lane, _gangWidth);
            _activeLane = And(_live, And(Less(column, _count), Less(row, _second)));
            _arguments.Add(f.Symbol.Parameters[0], column);
            _arguments.Add(f.Symbol.Parameters[1], row);
            _arguments.Add(f.Symbol.Parameters[2], _activeLane);
            _index = Add(_index, _m.Result(Op.IMul, _m.Int, y,
                _m.Result(Op.BitwiseAnd, _m.Int, Add(_count, Sub(tileWidth, I(1))), Sub(I(0), tileWidth))));
        }
        else if (ir.Is2D)
        {
            _strideName = (Args(entry)[0] as IParameterReferenceOperation)?.Parameter.Name;
            _arguments.Add(f.Symbol.Parameters[1], _m.Y);
        }
        // A collective must be reached by the whole workgroup. All branches
        // that contain exchanges are gang-uniform in isolated mode.
        if (f.Body.DescendantsAndSelf().Any(o => o is IReturnOperation { IsImplicit: false, ReturnedValue: null }
            or IBranchOperation or IBinaryOperation { OperatorKind: BinaryOperatorKind.ConditionalAnd or BinaryOperatorKind.ConditionalOr }))
        {
            throw new GpuProblem(GpuRules.Operation, "Use explicit lane masks for manual control flow.", f.Syntax.GetLocation());
        }

        Statement(f.Body);
        if ((Writes & Gathers) != 0 || (ScatterOutput >= 0 && (Writes != (1 << ScatterOutput) || Atomics != 0)))
            throw new GpuProblem(GpuRules.Race, "Use isolated tables and a single write-only scatter destination.");
    }

    private uint? LaneType(ITypeSymbol? type)
    {
        if (type?.ToDisplayString() == "IspcSharp.SpmdContext")
        {
            if (!_structures.TryGetValue(type, out uint context))
                _structures.Add(type, context = _m.LogicalStructure([_m.Int, _m.Bool, _m.Bool]));
            return context;
        }

        if (type is INamedTypeSymbol { IsTupleType: true, TupleElements.Length: 2 } tuple &&
            LaneType(tuple.TupleElements[0].Type) is { } first && LaneType(tuple.TupleElements[1].Type) is { } second)
        {
            if (!_structures.TryGetValue(type, out uint id))
                _structures.Add(type, id = _m.LogicalStructure([first, second]));
            return id;
        }

        if (VectorElement(type) is { } element)
            return TypeId(element);
        if (type?.ContainingNamespace?.ToDisplayString() != "IspcSharp")
            return null;
        return type.Name switch
        {
            "VFloat" => _m.Float,
            "VInt" or "VShort" => _m.Int,
            "VByte" => _m.UInt,
            "VMask" or "VMaskD" or "VMaskB" or "VMaskS" => _m.Bool,
            "VDouble" or "VDouble2" => _m.Double,
            "VLong" or "VLong2" => _m.Long,
            _ => null
        };
    }

    private uint CompactHeight() => Select(_m.Int, Less(_gangWidth, I(16)), I(2), I(4));
    private uint CompactWidth() => _m.Result(Op.SDiv, _m.Int, _gangWidth, CompactHeight());
    private uint CompactX() => _m.Result(Op.SRem, _m.Int, _lane, CompactWidth());
    private uint CompactY() => _m.Result(Op.SDiv, _m.Int, _lane, CompactWidth());

    private static ITypeSymbol? VectorElement(ITypeSymbol? type)
        => type is INamedTypeSymbol { Name: "Vector", TypeArguments.Length: 1 } v &&
            v.ContainingNamespace.ToDisplayString() == "System.Numerics" ? v.TypeArguments[0] : null;

    private static int Scale(ITypeSymbol? type) => (VectorElement(type) ?? type)?.Name switch
    {
        "Int16" or "UInt16" or "VShort" or "VMaskS" => 2,
        "Byte" or "SByte" or "VByte" or "VMaskB" => 4,
        _ => 1
    };

    private uint Width(ITypeSymbol? type) => (VectorElement(type) ?? type)?.Name switch
    {
        "Int64" or "UInt64" or "Double" or "VLong" or "VDouble" or "VMaskD" => _m.Result(Op.SDiv, _m.Int, _gangWidth, I(2)),
        _ when Scale(type) != 1 => _m.Result(Op.IMul, _m.Int, _gangWidth, I(Scale(type))),
        _ => _gangWidth
    };

    private uint WrapLane(ITypeSymbol? type, uint value)
    {
        if (ir.Plan.Manual == null)
            return value;
        return type?.Name switch
        {
            "VByte" => _m.Result(Op.BitwiseAnd, _m.UInt, value, _m.Constant(_m.UInt, 255)),
            "VShort" => _m.Result(Op.ShiftRightArithmetic, _m.Int, _m.Result(Op.ShiftLeftLogical, _m.Int, value, I(16)), I(16)),
            _ => value
        };
    }

    private uint? ManualValue(IOperation op, uint type)
    {
        switch (op)
        {
            case IFieldReferenceOperation { Instance: { } raw } f when VectorElement(f.Type) != null && LaneType(raw.Type) != null:
                return f.Field.Name == "Bits"
                    ? Select(type, Value(raw), Narrow(_m.Constant(type, ulong.MaxValue), VectorElement(f.Type)!), _m.Constant(type, 0))
                    : Value(raw);
            case IFieldReferenceOperation { Instance: { } vector } f when f.Field.ContainingType.Name is "VLong2" or "VDouble2" &&
                    f.Field.Name is "Lower" or "Upper":
                return f.Field.Name == "Lower" ? Value(vector)
                    : Shuffle(type, Value(vector), Add(_lane, Width(f.Type)), _gangWidth);
            case IFieldReferenceOperation { Instance: { } pair } f when f.Field.ContainingType.IsTupleType:
                return _m.Result(Op.CompositeExtract, type, Value(pair),
                    (f.Field.CorrespondingTupleField ?? f.Field).Name == "Item1" ? 0u : 1u);
            case IObjectCreationOperation make when make.Type?.ToDisplayString() == "IspcSharp.SpmdContext":
                return _m.Result(Op.CompositeConstruct, type, [.. make.Arguments.OrderBy(a => a.Parameter!.Ordinal).Select(a => Value(a.Value))]);
            case IFieldReferenceOperation f when f.Field.ContainingType.ToDisplayString() == "IspcSharp.SpmdContext":
                if (f.Instance is not null and not IParameterReferenceOperation)
                {
                    uint instance = Value(f.Instance);
                    uint field = f.Field.Name switch { "Active" => 1u, "IsFullGang" => 2u, _ => 0u };
                    uint item = _m.Result(Op.CompositeExtract, type, instance, field);
                    return f.Field.Name == "Index" ? Add(item, _lane) : item;
                }

                return f.Field.Name switch
                {
                    "Index" => _index,
                    "Base" => _gangBase,
                    "Active" => _activeLane,
                    "IsFullGang" => Not(Less(Sub(_count, _gangBase), _gangWidth)),
                    _ => throw Unsupported(f)
                };
            case IPropertyReferenceOperation p when p.Property.ContainingType.ToDisplayString() == "IspcSharp.LoopState":
                return ReadLocal(_m.Bool, State(p.Property.Name, p));
            case IPropertyReferenceOperation p when LaneType(p.Property.ContainingType) != null ||
                    p.Property.ContainingType.ToDisplayString() == "IspcSharp.Spmd":
                return p.Property.Name switch
                {
                    "CompactX" => CompactX(),
                    "CompactY" => CompactY(),
                    "CompactWidth" => CompactWidth(),
                    "CompactHeight" => CompactHeight(),
                    "Count" or "LaneCount" => Width(p.Property.ContainingType),
                    "Zero" or "None" => _m.Constant(type, 0),
                    "One" => ConvertValue(I(1), _m.Int, type),
                    "AllBitsSet" => Narrow(_m.Constant(type, ulong.MaxValue), VectorElement(p.Type)!),
                    "All" => _m.Constant(_m.Bool, 1),
                    "Indices" or "ProgramIndex" => ConvertValue(_lane, _m.Int, type),
                    _ => throw Unsupported(p)
                };
            case IConversionOperation c when LaneType(c.Type) != null && c.Operand.Type != null:
                return ConvertValue(Value(c.Operand), TypeId(c.Operand.Type), type);
            case IObjectCreationOperation { Arguments.Length: 1 } make when LaneType(make.Type) != null:
                var argument = make.Arguments[0].Value;
                if (type == _m.Bool)
                    return Not(Equal(Value(argument), _m.Constant(TypeId(argument.Type), 0)));
                return ConvertValue(Value(argument), TypeId(argument.Type), type);
            case IInvocationOperation cast when cast.TargetMethod.ContainingType.ToDisplayString() == "System.Numerics.Vector" &&
                cast.TargetMethod.Name.StartsWith("AsVector", StringComparison.Ordinal) && cast.Arguments.Length == 1:
                var inputVector = cast.Arguments[0].Value;
                if (Scale(inputVector.Type) != Scale(cast.Type) || _m.IsWide(type) != _m.IsWide(TypeId(inputVector.Type)))
                    throw Unsupported(cast);
                return _m.Result(Op.Bitcast, type, Value(inputVector));
            case IInvocationOperation c when c.TargetMethod.ContainingNamespace.ToDisplayString() == "IspcSharp":
                return ManualCall(c, type);
            case IBinaryOperation b when b.OperatorKind is BinaryOperatorKind.Equals or BinaryOperatorKind.NotEquals &&
                    LaneType(b.LeftOperand.Type) is { } input:
                uint same = Binary(b, BinaryOperatorKind.Equals, input, _m.Bool, Value(b.LeftOperand), Value(b.RightOperand));
                uint all = Fold(_m.Bool, same, Width(b.LeftOperand.Type), _m.Constant(_m.Bool, 1), And);
                return b.OperatorKind == BinaryOperatorKind.Equals ? all : Not(all);
            case IObjectCreationOperation { Arguments.Length: 2 } pair when pair.Type?.Name is "VLong2" or "VDouble2":
                uint half = Width(pair.Arguments[0].Value.Type);
                uint low = Value(pair.Arguments[0].Value);
                uint high = Shuffle(type, Value(pair.Arguments[1].Value), Sub(_lane, half), half);
                return Select(type, Less(_lane, half), low, high);
            default:
                return null;
        }
    }

    private uint Unsigned(IInvocationOperation call, IOperation[] args, uint type)
    {
        string name = call.TargetMethod.Name;
        if (name is "Gather" or "Scatter" or "Load" or "Load16" or "Store16")
            return ManualMemory(call, args);
        var element = call.TargetMethod.TypeArguments[0];
        uint x = Value(args[0]);
        if (name == "Index")
            return Narrow(ConvertValue(Add(x, _lane), _m.Int, type), element);
        if (name == "Shift")
        {
            uint count = _m.Result(Op.BitwiseAnd, type, Value(args[1]), _m.Constant(type, _m.IsWide(type) ? 63u : 31u));
            uint right = _m.Result(_m.IsUnsigned(type) ? Op.ShiftRightLogical : Op.ShiftRightArithmetic, type, x, count);
            return Narrow(Select(type, Value(args[2]), _m.Result(Op.ShiftLeftLogical, type, x, count), right), element);
        }

        var op = name switch
        {
            "Sum" => ReduceOp.Add,
            "Min" => ReduceOp.Min,
            "Max" => ReduceOp.Max,
            _ => throw Unsupported(call)
        };
        uint seed = op == ReduceOp.Add ? _m.Constant(type, 0) : Shuffle(type, x, I(0), Width(args[0].Type));
        return Narrow(Fold(type, x, Width(args[0].Type), seed, (a, b) => _m.Combine(op, type, a, b)), element);
    }

    private uint? ManualCall(IInvocationOperation call, uint type)
    {
        var method = call.TargetMethod;
        string owner = method.ContainingType.Name, name = method.Name;
        var args = Args(call);
        if (owner == "SoaFloat3" && name == "Dot")
        {
            uint[] Components(IOperation op)
            {
                while (op is IConversionOperation convert)
                    op = convert.Operand;
                if (op is not ITupleOperation tuple)
                    throw Unsupported(op);
                return [.. tuple.Elements.Select(Value)];
            }

            uint[] x = Components(args[0]), y = Components(args[1]);
            uint Product(int i) => _m.Result(Op.FMul, _m.Float, x[i], y[i]);
            return _m.Result(Op.FAdd, _m.Float, _m.Result(Op.FAdd, _m.Float, Product(0), Product(1)), Product(2));
        }

        if (owner == "UnsignedLanes")
            return Unsigned(call, args, type);
        if (owner == "Reduce" && name == "Equal")
            return EqualLanes(call, args);
        if (owner == "Atomic")
            return ManualAtomic(call, returnValue: true);
        if (owner is "Memory" or "HalfIO" || (LaneType(method.ContainingType) != null &&
            name is "Load" or "LoadMasked" or "LoadZeroExtend" or "LoadSignExtend"))
        {
            return ManualMemory(call, args);
        }

        if (LaneType(method.ContainingType) == null && owner is not ("Lanes" or "Reduce" or "LaneBits" or "VectorMath"))
            return null;
        if (owner == "LaneBits" && LaneType(args[0].Type) == null)
            return null;

        var operands = call.Instance == null ? args : [call.Instance, .. args];
        uint[] a = [.. operands.Select(Value)];
        uint t = TypeId(operands[0].Type);
        if (name == "Equals" && method.Parameters[0].Type.SpecialType != SpecialType.System_Object)
        {
            uint equal = Binary(call, BinaryOperatorKind.Equals, t, _m.Bool, a[0], a[1]);
            if (_m.IsFloat(t))
                equal = Or(equal, And(_m.Result(Op.IsNan, _m.Bool, a[0]), _m.Result(Op.IsNan, _m.Bool, a[1])));
            return Fold(_m.Bool, equal, Width(operands[0].Type), _m.Constant(_m.Bool, 1), And);
        }

        if (owner is "Lanes" or "Reduce" || name is "GetLane" or "Any" or "AllActive" or "NoneActive" or
            "IsLaneActive" or "CountActive" or "ToBitmask" or "ReduceAdd")
        {
            return Collective(call, operands, a, t, type);
        }

        if (owner == "LaneBits")
        {
            if (name == "PrefixXor")
                return PrefixXor(a[0], type);
            if (name is "Deposit" or "Extract")
                return PermuteBits(a[0], a[1], name == "Deposit", type);
            uint bits = name == "LeadingZeros" ? _m.Result(Op.BitReverse, t, a[0]) : a[0];
            return _m.Result(Op.BitCount, t, name == "PopCount" ? bits :
                _m.Result(Op.BitwiseAnd, t, _m.Result(Op.Not, t, bits), Sub(bits, I(1))));
        }

        switch (name)
        {
            case "AddSaturate":
            case "SubtractSaturate":
                uint x = ConvertValue(a[0], t, _m.Int), y = ConvertValue(a[1], t, _m.Int);
                uint v = name == "AddSaturate" ? Add(x, y) : Sub(x, y);
                uint clamped = _m.Result(Op.ExtInst, _m.Int, _m.Math, 45, v,
                    I(type == _m.UInt ? 0 : short.MinValue), I(type == _m.UInt ? 255 : short.MaxValue));
                return ConvertValue(clamped, _m.Int, type);
            case "Average":
                return _m.Result(Op.ShiftRightLogical, t, _m.Result(Op.IAdd, t,
                    _m.Result(Op.IAdd, t, a[0], a[1]), _m.Constant(t, 1)), I(1));
            case "MultiplyAdd52Low" or "MultiplyAdd52High":
                return MultiplyAdd52(a[0], a[1], a[2], name == "MultiplyAdd52High");
            case "MultiplyHigh":
                return _m.Result(Op.ShiftRightArithmetic, t, _m.Result(Op.IMul, t, a[0], a[1]), I(16));
            case "CombineBits":
                // A ulong can only contain the first two 32-lane masks. Never
                // issue a shift by 64 or silently discard live lanes.
                int masks = ir.Plan.Manual!.Width == 32 ? 2 : 4;
                if (args.Skip(masks).Any(arg => arg is not IPropertyReferenceOperation { Property.Name: "None" }))
                    throw new GpuProblem(GpuRules.Operation, "Use VMask.None for both high masks at 32 lanes, or combine each pair separately.");
                uint combined = _m.Constant(type, 0);
                for (int i = 0; i < masks; i++)
                {
                    uint mask = _m.Result(Op.Bitcast, _m.UInt, Ballot(a[i], _gangWidth));
                    uint shift = _m.Result(Op.IMul, _m.Int, _gangWidth, I(i));
                    combined = _m.Result(Op.BitwiseOr, type, combined,
                        _m.Result(Op.ShiftLeftLogical, type, _m.Result(Op.UConvert, type, mask), shift));
                }

                return combined;
            case "Widen":
                var half = ((INamedTypeSymbol)call.Type!).TupleElements[0].Type;
                uint output = TypeId(half), offset = Width(half);
                uint upper = Shuffle(t, a[0], Add(_lane, offset), Width(operands[0].Type));
                return _m.Result(Op.CompositeConstruct, type, ConvertValue(a[0], t, output), ConvertValue(upper, t, output));
            case "SinCos":
                return _m.Result(Op.CompositeConstruct, type, ManualMath(call, "Sin", t, a), ManualMath(call, "Cos", t, a));
            case "ToUInt":
                return ConvertValue(a[0], t, type);
            case "FromUInt":
                return _m.Result(Op.Bitcast, type, _m.Result(Op.UConvert, _m.ULong, _m.Result(Op.Bitcast, _m.UInt, a[0])));
            case "Narrow":
                uint size = Width(operands[0].Type);
                uint lo = Shuffle(t, a[0], _lane, size), hi = Shuffle(t, a[1], Sub(_lane, size), size);
                return WrapLane(call.Type, ConvertValue(Select(t, Less(_lane, size), lo, hi), t, type));
            case "Eq":
            case "Neq":
                return Binary(call, name == "Eq" ? BinaryOperatorKind.Equals : BinaryOperatorKind.NotEquals, t, type, a[0], a[1]);
            case "FirstN":
                return Less(_lane, a[0]);
            case "AndNot":
                return And(a[0], Not(a[1]));
            case "Select":
                return Select(type, a[0], a[1], a[2]);
            case "Blend":
                return Select(type, a[1], a[2], a[0]);
            case "AsFloat":
            case "AsInt":
                return _m.Result(Op.Bitcast, type, a[0]);
            case "ToFloat":
            case "ToInt":
            case "ToDouble":
            case "ToDouble2":
            case "FromFloat":
            case "FromInt":
            case "FromDoubleTruncate":
            case "FromFloatTruncate":
            case "ToIntTruncate":
                return ConvertValue(a[0], t, type);
            case "ShiftRightLogical" when owner == "VShort":
                return WrapLane(call.Type, _m.Result(Op.ShiftRightLogical, _m.Int, _m.Result(Op.BitwiseAnd, _m.Int, a[0], I(65535)),
                    _m.Result(Op.BitwiseAnd, _m.Int, a[1], I(15))));
            case "ShiftRightLogical":
            case "ShiftRightLogicalVariable":
            case "ShiftRightArithmeticVariable":
            case "ShiftLeftVariable":
                return Binary(call, name == "ShiftLeftVariable" ? BinaryOperatorKind.LeftShift :
                    name == "ShiftRightArithmeticVariable" ? BinaryOperatorKind.RightShift : BinaryOperatorKind.UnsignedRightShift,
                    t, type, a[0], ConvertValue(a[1], TypeId(operands[1].Type), _m.Int));
            case "Divide":
            case "Remainder":
                return Binary(call, name == "Divide" ? BinaryOperatorKind.Divide : BinaryOperatorKind.Remainder, t, type, a[0], a[1]);
            case "MultiplyHighUnsigned":
                uint Widen(uint v) => _m.Result(Op.UConvert, _m.ULong, _m.Result(Op.Bitcast, _m.UInt, v));
                uint product = _m.Result(Op.IMul, _m.ULong, Widen(a[0]), Widen(a[1]));
                return ConvertValue(_m.Result(Op.ShiftRightLogical, _m.ULong, product, I(32)), _m.ULong, _m.Int);
            case "Min":
            case "Max":
                return _m.Combine(name == "Min" ? ReduceOp.Min : ReduceOp.Max, type, a[0], a[1]);
            case "Clamp":
            case "ClampOrdered":
                return _m.Combine(ReduceOp.Min, type, _m.Combine(ReduceOp.Max, type, a[0], a[1]), a[2]);
            case "Abs":
                return _m.Result(Op.ExtInst, type, _m.Math, _m.IsFloat(type) ? 4u : 5u, a[0]);
            case "MulAdd" when !_m.IsFloat(type):
                return _m.Result(Op.IAdd, type, _m.Result(Op.IMul, type, a[0], a[1]), a[2]);
            default:
                return ManualMath(call, name, type, a);
        }
    }

    private uint ManualMath(IInvocationOperation call, string name, uint type, uint[] args)
    {
        uint F(Op op, uint x, uint y) => _m.Result(op, type, x, y);
        uint Ext(uint op, uint x) => _m.Result(Op.ExtInst, type, _m.Math, op, x);
        if (!_m.IsFloat(type))
            throw Unsupported(call);
        uint one = ConvertValue(I(1), _m.Int, type);
        uint a = args[0];
        switch (name)
        {
            case "Lerp":
                return F(Op.FAdd, a, F(Op.FMul, F(Op.FSub, args[1], a), args[2]));
            case "Rcp":
                return F(Op.FDiv, one, a);
            case "Rsqrt":
                return Ext(32, a);
            case "Sqrt":
                return Ext(31, a);
            case "RoundToEven":
                return Ext(2, a);
            case "Round":
                return RoundAway(type, a);
            case "Floor":
                return Ext(8, a);
            case "Truncate":
                return Ext(3, a);
            case "MulAdd":
                return _m.Result(Op.ExtInst, type, [_m.Math, 50, .. args]);
            case "Hypot":
                return Ext(31, F(Op.FAdd, F(Op.FMul, a, a), F(Op.FMul, args[1], args[1])));
        }

        if (type == _m.Double)
        {
            uint C(double x) => Literal(type, x);
            uint Atan2(uint y, uint x)
            {
                uint angle = Atan64(F(Op.FDiv, y, x));
                uint neg = _m.Result(Op.FOrdLessThan, _m.Bool, y, C(0));
                uint offset = Select(type, neg, C(-Math.PI), C(Math.PI));
                uint quadrant = Select(type, _m.Result(Op.FOrdLessThan, _m.Bool, x, C(0)), F(Op.FAdd, angle, offset), angle);
                return Select(type, _m.Result(Op.FOrdEqual, _m.Bool, x, C(0)), F(Op.FMul, Ext(6, y), C(Math.PI / 2)), quadrant);
            }

            switch (name)
            {
                case "Asin":
                case "Acos":
                    uint root = Ext(31, F(Op.FSub, one, F(Op.FMul, a, a)));
                    return name == "Asin" ? Atan2(a, root) : Atan2(root, a);
                case "Tanh":
                    uint exp = Exp64(F(Op.FMul, C(-2), Ext(4, a)));
                    return F(Op.FMul, Ext(6, a), F(Op.FDiv, F(Op.FSub, one, exp), F(Op.FAdd, one, exp)));
                case "Atan2":
                    return Atan2(a, args[1]);
                case "Sigmoid":
                    return F(Op.FDiv, one, F(Op.FAdd, one, Exp64(_m.Result(Op.FNegate, type, a))));
                case "Sin":
                    return Sin64(a);
                case "Cos":
                    return Sin64(a, true);
                case "Tan":
                    return F(Op.FDiv, Sin64(a), Sin64(a, true));
                case "SinCosProduct":
                    return F(Op.FMul, Sin64(a), Sin64(a, true));
                case "Atan":
                    return Atan64(a);
                case "Exp":
                    return Exp64(a);
                case "Log":
                    return Log64(a);
                case "Pow":
                    return Pow64(a, args[1]);
                case "Cbrt":
                    return F(Op.FMul, Ext(6, a), Pow64(Ext(4, a), C(1.0 / 3)));
                default:
                    throw Unsupported(call);
            }
        }

        if (name is "Asin" or "Acos")
        {
            // Some drivers approximate the inverse sine instructions poorly.
            // Use VectorMath.Acos's half-angle identity and guard x == -1.
            uint endpoint = _m.Result(Op.FOrdLessThanEqual, _m.Bool, a, Literal(type, -1f));
            uint denominator = Select(type, endpoint, one, F(Op.FAdd, one, a));
            uint ratio = F(Op.FDiv, F(Op.FSub, one, a), denominator);
            uint angle = F(Op.FMul, Literal(type, 2f), Ext(18, Ext(31, ratio)));
            uint acos = Select(type, endpoint, Literal(type, (float)Math.PI), angle);
            return name == "Acos" ? acos : F(Op.FSub, Literal(type, (float)(Math.PI / 2)), acos);
        }

        return name switch
        {
            "Sin" => Ext(13, a),
            "Cos" => Ext(14, a),
            "Tan" => Ext(15, a),
            "Atan" => Ext(18, a),
            "Atan2" => _m.Result(Op.ExtInst, type, _m.Math, 25, a, args[1]),
            "Tanh" => Ext(21, a),
            "Exp" => Ext(27, a),
            "Log" => Ext(28, a),
            "Pow" => _m.Result(Op.ExtInst, type, _m.Math, 26, a, args[1]),
            "Sigmoid" => F(Op.FDiv, one, F(Op.FAdd, one, Ext(27, _m.Result(Op.FNegate, type, a)))),
            "SinCosProduct" => F(Op.FMul, Ext(13, a), Ext(14, a)),
            "Cbrt" => F(Op.FMul, Ext(6, a), _m.Result(Op.ExtInst, type, _m.Math, 26, Ext(4, a), Literal(type, 1f / 3))),
            _ => throw Unsupported(call)
        };
    }

    private uint MultiplyAdd52(uint acc, uint x, uint y, bool high)
    {
        uint t = _m.Long;
        uint Plus(uint a, uint b) => _m.Result(Op.IAdd, t, a, b);
        uint Times(uint a, uint b) => _m.Result(Op.IMul, t, a, b);
        uint Limb(uint a, int bits) => _m.Result(Op.BitwiseAnd, t, a, _m.Constant(t, (1UL << bits) - 1));
        uint Upper(uint a) => _m.Result(Op.ShiftRightLogical, t, a, I(26));
        if (!high)
            return Plus(acc, Limb(Times(x, y), 52));

        uint loX = Limb(x, 26), hiX = Limb(Upper(x), 26);
        uint loY = Limb(y, 26), hiY = Limb(Upper(y), 26);
        uint mid = Plus(Plus(Times(loX, hiY), Times(hiX, loY)), Upper(Times(loX, loY)));
        return Plus(acc, Plus(Times(hiX, hiY), Upper(mid)));
    }
}
