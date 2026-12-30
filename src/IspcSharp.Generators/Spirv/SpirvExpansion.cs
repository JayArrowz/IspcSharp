using IspcSharp.Generators.Models;

namespace IspcSharp.Generators.Spirv;

internal sealed partial class SpirvModule
{
    // Count before scatter so that each invocation owns its complete output
    // interval. The second pass uses the exclusive ends for either direction.
    internal void EmitExpansion(Expansion plan, string element, bool write)
    {
        uint type = element switch { "int" => Int, "uint" => UInt, "long" => Long, _ => ULong };
        uint input = Buffer(type, 0), offsets = Buffer(Int, 1);
        uint data = write ? Buffer(Int, 2) : 0;
        uint ends = write ? Buffer(Int, 3) : 0;
        uint written = write ? Buffer(Int, 4) : 0;
        uint[] args = PushConstants([Int, Int]);
        uint n = args[0], active = Less(X, n);
        if (write)
        {
            uint total = LoadElement(Int, offsets, SubI(n, C(1)));
            uint fits = Result(Op.ULessThanEqual, Bool, total, args[1]);
            When(Less(X, C(1)), () => Emit(Op.Store, Element(Int, written, C(0)),
                Result(Op.Select, Int, fits, total, C(uint.MaxValue))));
            active = Both(active, fits);
        }

        When(active, () =>
        {
            uint value = LoadElement(type, input, X);
            uint emit = plan.Prefix < 0 || type == UInt || type == ULong ? Constant(Bool, 0)
                : Result(Op.SLessThan, Bool, value, Constant(type, 0));
            if (type == Int)
                value = Result(Op.SConvert, Long, value);
            uint x = type == UInt ? Result(Op.UConvert, ULong, value) : type == ULong ? value : Result(Op.Bitcast, ULong, value);
            if (plan.Negate)
                x = Result(Op.Select, ULong, emit, Result(Op.ISub, ULong, Constant(ULong, 0), x), x);
            uint extra = Result(Op.Select, Int, emit, C(1), C(0));
            ulong radix = (ulong)plan.Divisor;
            if (!write)
            {
                uint length = AddI(C(1), extra);
                for (ulong power = radix; ; power *= radix)
                {
                    uint more = Result(Op.UGreaterThanEqual, Bool, x, Constant(ULong, power));
                    length = AddI(length, Result(Op.Select, Int, more, C(1), C(0)));
                    if (power > ulong.MaxValue / radix)
                        break;
                }

                Emit(Op.Store, Element(Int, offsets, X), length);
                return;
            }

            uint start = GuardedLoad(Int, offsets, SubI(X, C(1)), Less(C(0), X));
            uint end = LoadElement(Int, offsets, X);
            Emit(Op.Store, Element(Int, ends, X), end);
            if (plan.Prefix >= 0)
                When(emit, () => Emit(Op.Store, Element(Int, data, start), C((uint)plan.Prefix)));
            uint pos = Local(Int), current = Local(ULong);
            Emit(Op.Store, pos, plan.Reverse ? end : AddI(start, extra));
            Emit(Op.Store, current, x);
            uint head = Id(), body = Id(), next = Id(), done = Id();
            Emit(Op.Branch, head);
            Emit(Op.Label, head);
            Emit(Op.LoopMerge, done, next, 0);
            Emit(Op.Branch, body);
            Emit(Op.Label, body);
            uint v = Result(Op.Load, ULong, current);
            uint q = Result(Op.UDiv, ULong, v, Constant(ULong, radix));
            uint r = Result(Op.ISub, ULong, v, Result(Op.IMul, ULong, q, Constant(ULong, radix)));
            uint mapped = AddI(C((uint)plan.Bias), Result(Op.Bitcast, Int, Result(Op.UConvert, UInt, r)));
            uint p = Result(Op.Load, Int, pos);
            uint target = plan.Reverse ? SubI(p, C(1)) : p;
            Emit(Op.Store, Element(Int, data, target), mapped);
            Emit(Op.Store, current, q);
            Emit(Op.Store, pos, plan.Reverse ? target : AddI(p, C(1)));
            Emit(Op.Branch, next);
            Emit(Op.Label, next);
            Emit(Op.BranchConditional, Result(Op.INotEqual, Bool, q, Constant(ULong, 0)), head, done);
            Emit(Op.Label, done);
        });
    }
}
