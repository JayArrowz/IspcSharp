namespace IspcSharp.Generators.Spirv;

internal sealed partial class SpirvModule
{
    private void Clear()
    {
        uint dest = Buffer(Int, 0), n = PushConstants([Int])[0];
        When(Less(X, n), () => Emit(Op.Store, Element(Int, dest, X), C(0)));
    }

    private void Products()
    {
        uint a = Buffer(Int, 0), b = Buffer(Int, 1), result = Buffer(Int, 2);
        uint n = PushConstants([Int])[0];
        uint lane = Result(Op.BitwiseAnd, Int, X, C(127));
        uint shared = Shared(Int, 128);
        uint active = Less(X, n);
        uint v = MulI(GuardedLoad(Int, a, X, active), GuardedLoad(Int, b, X, active));
        for (uint stride = 64; stride != 0; stride >>= 1)
        {
            Emit(Op.Store, Slot(Int, shared, lane), v);
            WorkgroupBarrier();
            uint other = Result(Op.BitwiseXor, Int, lane, C(stride));
            v = AddI(v, Result(Op.Load, Int, Slot(Int, shared, other)));
            WorkgroupBarrier();
        }

        When(Less(lane, C(1)), () => _ = Result(Op.AtomicIAdd, Int, Element(Int, result, C(0)),
            Constant(UInt, 1), Constant(UInt, 0), v));
    }

    private void CheckWidthsPass()
    {
        uint widths = Buffer(Int, 0), status = Buffer(Int, 1);
        uint[] a = PushConstants([Int, Int]);
        When(Less(X, a[0]), () => When(Less(a[1], LoadElement(Int, widths, X)), () =>
            _ = Result(Op.AtomicExchange, Int, Element(Int, status, C(0)), Constant(UInt, 1), Constant(UInt, 0), C(uint.MaxValue))));
    }

    private void PrepareBytesPass()
    {
        uint prefix = Buffer(Int, 0), output = Buffer(Int, 1), status = Buffer(Int, 2);
        uint[] a = PushConstants([Int, Int]);
        uint total = LoadElement(Int, prefix, SubI(a[0], C(1)));
        uint bytes = Result(Op.ShiftRightLogical, Int, AddI(total, C(7)), C(3));
        uint valid = Both(Result(Op.IEqual, Bool, LoadElement(Int, status, C(0)), C(0)),
            Result(Op.ULessThanEqual, Bool, bytes, a[1]));
        // Only X=0 is dispatched for the count. Clearing uses a separate pass
        // so that validation always finishes before the first output write.
        When(Less(X, C(1)), () => Emit(Op.Store, Element(Int, output, C(0)),
            Result(Op.Select, Int, valid, bytes, C(uint.MaxValue))));
    }

    private void ClearPackedPass()
    {
        uint output = Buffer(Int, 0), count = Buffer(Int, 1);
        _ = PushConstants([Int]);
        When(Less(X, LoadElement(Int, count, C(0))), () => Emit(Op.Store, Element(Int, output, X), C(0)));
    }

    // One invocation per field. The prefix scan gives disjoint bit intervals.
    // Atomic OR merges adjacent fields that share the same output byte.
    private void PackFields(uint type)
    {
        uint source = Buffer(type, 0), widths = Buffer(Int, 1), prefix = Buffer(Int, 2);
        uint dest = Buffer(UInt, 3), status = Buffer(Int, 4);
        uint[] a = PushConstants([Int, Int]);
        When(Both(Less(X, a[0]), Less(C(0), LoadElement(Int, status, C(0)))), () =>
        {
            uint value = LoadElement(type, source, X), width = LoadElement(Int, widths, X);
            uint start = SubI(LoadElement(Int, prefix, X), width);
            uint msb = Result(Op.IEqual, Bool, a[1], C(0));
            uint cursor = Local(Int);
            Emit(Op.Store, cursor, C(0));
            uint head = Id(), body = Id(), next = Id(), end = Id();
            Emit(Op.Branch, head);
            Emit(Op.Label, head);
            uint j = Result(Op.Load, Int, cursor);
            uint more = Less(j, width);
            Emit(Op.LoopMerge, end, next, 0);
            Emit(Op.BranchConditional, more, body, end);
            Emit(Op.Label, body);
            uint at = AddI(start, j), offset = Result(Op.BitwiseAnd, Int, at, C(7));
            uint take = Combine(Models.ReduceOp.Min, Int, SubI(C(8), offset), SubI(width, j));
            uint shift = Result(Op.Select, Int, msb, SubI(width, AddI(j, take)), j);
            uint part = Result(Op.ShiftRightLogical, type, value, shift);
            if (type != UInt)
                part = Result(Op.UConvert, UInt, part);
            uint mask = Result(Op.ISub, UInt, Result(Op.ShiftLeftLogical, UInt, Constant(UInt, 1), take), Constant(UInt, 1));
            uint position = Result(Op.Select, Int, msb, SubI(C(8), AddI(offset, take)), offset);
            uint bits = Result(Op.ShiftLeftLogical, UInt, Result(Op.BitwiseAnd, UInt, part, mask), position);
            uint dst = Element(UInt, dest, Result(Op.ShiftRightLogical, Int, at, C(3)));
            _ = Result(Op.AtomicOr, UInt, dst, Constant(UInt, 1), Constant(UInt, 0), bits);
            Emit(Op.Store, cursor, AddI(j, take));
            Emit(Op.Branch, next);
            Emit(Op.Label, next);
            Emit(Op.Branch, head);
            Emit(Op.Label, end);
        });
    }
}
