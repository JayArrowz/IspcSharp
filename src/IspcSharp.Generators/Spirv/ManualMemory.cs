using System.Linq;
using IspcSharp.Generators.Analyzers;
using IspcSharp.Generators.Models;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.Operations;

namespace IspcSharp.Generators.Spirv;

internal sealed partial class SpirvEmitter
{
    private static bool BaseOffset(IOperation op) => op is IFieldReferenceOperation { Field.Name: "Base", Instance: IParameterReferenceOperation } b &&
        b.Field.ContainingType.ToDisplayString() == "IspcSharp.SpmdContext";

    private bool GangOffset(IOperation op)
    {
        if (!ir.Is2D)
            return BaseOffset(op);
        if (op is not IBinaryOperation { OperatorKind: BinaryOperatorKind.Add } sum)
            return false;
        var mul = BaseOffset(sum.LeftOperand) ? sum.RightOperand : BaseOffset(sum.RightOperand) ? sum.LeftOperand : null;
        return mul is IBinaryOperation
        {
            OperatorKind: BinaryOperatorKind.Multiply,
            LeftOperand: IParameterReferenceOperation row, RightOperand: IParameterReferenceOperation stride
        } &&
            row.Parameter.Name == ir.Y && stride.Parameter.Name == _strideName;
    }

    public bool SingleGang { get; private set; }
    private string? _strideName;
    private int _packed;
    private uint ManualMemory(IInvocationOperation call, IOperation[] args)
    {
        var method = call.TargetMethod;
        string name = method.Name;
        bool span = args.Length == 1 && method.ContainingType.Name == "VFloat" && name is "Load" or "Store";
        if (name is not ("LoadStreaming" or "Load16" or "Store16" or "Load" or "LoadMasked" or "LoadZeroExtend" or "LoadSignExtend" or "Store" or
            "StoreMasked" or "StoreNarrow" or "StoreNonTemporal" or "Gather" or "GatherCoherent" or
            "Scatter" or "GatherExtremum" or "LoadStrided" or "StoreStrided" or "PackedStoreActive" or "PackedStoreBits" or "PackedLoadActive") ||
            (!span && args.Length < 2) || ManualPlan.Buffer(args[0]) is not { } p || KernelParameter.BufferElement(p.Type) is not { } element ||
            !GpuTypes.Scalar(element) || !SymbolEqualityComparer.Default.Equals(p.ContainingSymbol,
                compilation.GetSemanticModel(ir.Entry.SyntaxTree).GetEnclosingSymbol(ir.Entry.SpanStart)))
        {
            throw Unsupported(call);
        }

        bool store = name.Contains("Store") || name == "Scatter";
        bool indexed = name is "Gather" or "GatherCoherent" or "Scatter";
        bool strided = name is "LoadStrided" or "StoreStrided";
        bool packed = name.StartsWith("Packed");
        var (buffer, bit) = _bindings[p.Name];
        if (name == "GatherExtremum")
        {
            Gathers |= bit;
            uint ReadAt(IOperation address)
            {
                uint at = Value(address);
                return Choose(_m.Int, InRange(buffer, at), () => _m.LoadElement(_m.Int, buffer, at), () => I(0));
            }

            uint x = ReadAt(args[1]), y = ReadAt(args[2]);
            return Select(_m.Int, Value(args[3]), _m.Combine(ReduceOp.Max, _m.Int, x, y),
                _m.Combine(ReduceOp.Min, _m.Int, x, y));
        }

        var source = store ? call.Instance ?? args[strided ? 4 : 2] : null;
        var vector = source?.Type ?? call.Type;
        if (LaneType(vector) == null || (indexed && LaneType(args[1].Type) == null))
            throw Unsupported(call);
        uint payload = source == null ? 0 : Value(source);
        uint index = span ? I(0) : indexed ? Index32(args[1]) : Value(args[1]);
        int scale = Scale(vector);
        if (span && store)
        {
            if (ir.Is2D)
                throw Unsupported(call);
            SingleGang = true;
        }

        // A VLong occupies half a gang. Base / 2 therefore gives consecutive,
        // non-overlapping blocks. Keep this output isolated from Base stores.
        bool denseLong = store && !ir.Is2D && !indexed && !strided && !packed && vector?.Name == "VLong" &&
            args[1] is IBinaryOperation { OperatorKind: BinaryOperatorKind.Divide } div &&
            BaseOffset(div.LeftOperand) && div.RightOperand.ConstantValue.Value is 2;
        bool linear = span ? store : scale == 1 ? GangOffset(args[1]) : !ir.Is2D &&
            args[1] is IBinaryOperation { OperatorKind: BinaryOperatorKind.Multiply } mul &&
            BaseOffset(mul.LeftOperand) && mul.RightOperand.ConstantValue.Value is int factor && factor == scale;
        uint enabled = ir.Plan.Manual!.Compact ? Less(_lane, Width(vector)) : And(Less(_gangBase, _count), Less(_lane, Width(vector)));
        if (method.ContainingType.Name == "UnsignedLanes" && method.Parameters.Last().Name == "active")
        {
            var active = args[args.Length - 1];
            uint mask = Not(Equal(Value(active), _m.Constant(TypeId(active.Type), 0)));
            // UnsignedLanes.Load uses the mask only on the partial-vector path.
            if (!indexed && !store)
                mask = Or(mask, And(Not(Less(index, I(0))), InRange(buffer, Sub(Add(index, Width(vector)), I(1)))));
            enabled = And(enabled, mask);
        }

        if (name == "PackedStoreBits")
        {
            // The CPU may use excess space, but exact stores also satisfy the
            // scratch contract. A ulong only addresses the first 64 byte lanes.
            uint shift = _m.Result(Op.BitwiseAnd, _m.Int, _lane, I(63));
            uint bitAtLane = _m.Result(Op.ShiftLeftLogical, _m.ULong, _m.Constant(_m.ULong, 1), shift);
            uint selected = _m.Result(Op.BitwiseAnd, _m.ULong, Value(args[3]), bitAtLane);
            uint active = _m.Result(Op.INotEqual, _m.Bool, selected, _m.Constant(_m.ULong, 0));
            enabled = And(enabled, And(Less(_lane, I(64)), active));
        }

        int maskAt = method.Parameters.FirstOrDefault(x => x.Name == "mask")?.Ordinal ?? -1;
        if (maskAt >= 0)
            enabled = And(enabled, Value(args[maskAt]));
        uint count = 0, offset = _lane;
        if (packed && scale == 4)
        {
            // A narrow gang occupies an isolated workgroup with up to 128
            // byte lanes. A single 32-bit ballot would lose the upper lanes.
            uint flag = Select(_m.Int, enabled, I(1), I(0));
            uint sum = flag;
            int size = (int)ir.Plan.Manual.GroupSize;
            for (int step = 1; step < size; step *= 2)
            {
                uint previous = Sub(_lane, I(step));
                sum = Add(sum, Shuffle(_m.Int, sum, previous, I(size)));
            }

            offset = Sub(sum, flag);
            count = Publish(_m.Int, sum)(I(size - 1));
        }
        else if (packed)
        {
            uint bits = Ballot(enabled, _gangWidth);
            offset = Rank(bits);
            count = _m.Result(Op.BitCount, _m.Int, bits);
        }

        if (!indexed)
            index = Add(index, offset);
        if (strided)
        {
            if (store && (args[2].ConstantValue.Value is not int stride || stride <= 0 ||
                args[3].ConstantValue.Value is not int field || field < 0 || field >= stride))
            {
                throw new GpuProblem(GpuRules.Index, "Use a positive constant stride and an in-range field.");
            }

            index = Add(_m.Result(Op.IMul, _m.Int, index, Value(args[2])), Value(args[3]));
        }

        uint valid = And(enabled, InRange(buffer, index));
        uint storage = TypeId(element), laneType = TypeId(vector);
        if (!store)
        {
            if (!indexed && linear && !packed && !strided)
                Linear |= bit;
            else
                Gathers |= bit;
            if ((Atomics & bit) != 0 || (ScatterOutput >= 0 && bit == (1 << ScatterOutput)))
                throw new GpuProblem(GpuRules.Race, "Scatter and atomic targets must be write-only.");
            uint fallback = method.Parameters.Last().Name == "fallback"
                ? ConvertValue(Value(args[args.Length - 1]), TypeId(args[args.Length - 1].Type), laneType)
                : _m.Constant(laneType, 0);
            return Choose(laneType, valid, () => ConvertValue(_m.LoadElement(storage, buffer, index), storage, laneType), () => fallback);
        }

        if ((Atomics & bit) != 0 || (denseLong && (Gathers & bit) != 0) ||
            (((Writes | Linear) & bit) != 0 && (packed || indexed || strided || denseLong)))
        {
            throw new GpuProblem(GpuRules.Race, "Use a dedicated destination for packed, indexed or dense 64-bit stores.");
        }

        uint data = Narrow(ConvertValue(payload, laneType, storage), element);
        Writes |= bit;
        if (indexed)
        {
            if (ScatterOutput < 0 || (ir.Is2D && !ir.Plan.Manual.Compact) || bit != (1 << ScatterOutput))
                throw new GpuProblem(GpuRules.Race, "Use one scatter store in a 1D or compact manual kernel.");
            uint ticket = scale == 1 ? _index : Add(_m.Result(Op.IMul, _m.Int, _gangBase, I(scale)), _lane);
            Elect(buffer, index, ticket, valid, storage, () => data);
        }
        else
        {
            bool cursor = ir.Plan.Manual.Ordered && packed && args[1] is ILocalReferenceOperation;
            if (!linear && !denseLong && !cursor)
                throw new GpuProblem(GpuRules.Race, "Store at ctx.Base or row * width + ctx.Base.", args[1].Syntax.GetLocation());
            if (packed || strided || denseLong)
            {
                Atomics |= bit; // dedicated output, no aliasing
                _packed |= bit;
            }

            Branch(valid, () => _m.Emit(Op.Store, _m.Element(storage, buffer, index), data), () => { });
        }

        return count;
    }

    private uint ManualAtomic(IInvocationOperation call, bool returnValue)
    {
        var args = Args(call);
        if (ManualPlan.Buffer(args[0]) is not { } p)
            throw Unsupported(call);
        var (buffer, bit) = _bindings[p.Name];
        if (((Gathers | Linear | _packed | (Writes & ~Atomics)) & bit) != 0)
            throw new GpuProblem(GpuRules.Race, "Atomic destinations must be isolated.");
        Writes |= bit;
        Atomics |= bit;
        uint index = Value(args[1]), value = Value(args[2]);
        // A scalar call belongs to the whole gang. Only its leader updates the buffer.
        uint mask = args[1].Type?.Name == "VInt" ? Value(args[args.Length - 1]) : Equal(_lane, I(0));
        uint comparison = call.TargetMethod.Name == "CompareExchange" ? Value(args[3]) : 0;
        var op = call.TargetMethod.Name switch
        {
            "Add" => Op.AtomicIAdd,
            "Min" => Op.AtomicSMin,
            "Max" => Op.AtomicSMax,
            "CompareExchange" => Op.AtomicCompareExchange,
            _ => throw Unsupported(call)
        };
        uint Update()
        {
            uint address = _m.Element(_m.Int, buffer, index), scope = _m.Constant(_m.UInt, 1), relaxed = _m.Constant(_m.UInt, 0);
            return op == Op.AtomicCompareExchange
                ? _m.Result(op, _m.Int, address, scope, relaxed, relaxed, value, comparison)
                : _m.Result(op, _m.Int, address, scope, relaxed, value);
        }

        uint enabled = And(And(_live, mask), InRange(buffer, index));
        if (!returnValue)
        {
            Branch(enabled, () => Update(), () => { });
            return 0;
        }

        uint prior = Choose(_m.Int, enabled, Update, () => I(0));
        uint result = op switch
        {
            Op.AtomicIAdd => Add(prior, value),
            Op.AtomicSMin => _m.Combine(ReduceOp.Min, _m.Int, prior, value),
            Op.AtomicSMax => _m.Combine(ReduceOp.Max, _m.Int, prior, value),
            _ => prior
        };
        return Shuffle(_m.Int, result, I(0), _gangWidth);
    }
}
