namespace IspcSharp.Generators.Spirv;

internal sealed partial class SpirvModule
{
    // One invocation per integer. The length pass and the write pass share the
    // same unsigned magnitude conversion, including the most negative value.
    private void DecimalPass(uint type, bool write)
    {
        uint source = Buffer(type, 0), prefix = Buffer(Int, 1);
        uint bytes = write ? Buffer(Int, 2) : 0;
        uint ends = write ? Buffer(Int, 3) : 0;
        uint written = write ? Buffer(Int, 4) : 0;
        uint[] args = PushConstants([Int, Int, Int]);
        uint n = args[0], valid = Less(X, n);
        if (write)
        {
            uint total = LoadElement(Int, prefix, SubI(n, C(1)));
            uint fits = Result(Op.ULessThanEqual, Bool, total, args[2]);
            When(Less(X, C(1)), () => Emit(Op.Store, Element(Int, written, C(0)),
                Result(Op.Select, Int, fits, total, C(uint.MaxValue))));
            valid = Both(valid, fits);
        }

        When(valid, () =>
        {
            uint raw = LoadElement(type, source, X);
            uint sign = Result(Op.ShiftRightLogical, type, raw, C(type == UInt ? 31u : 63u));
            uint negative = Both(Less(C(0), args[1]), Result(Op.INotEqual, Bool, sign, Constant(type, 0)));
            uint magnitude = Result(Op.Select, type, negative, Result(Op.ISub, type, Constant(type, 0), raw), raw);
            if (!write)
            {
                uint length = Result(Op.Select, Int, negative, C(2), C(1));
                ulong power = 10;
                for (int i = 1; i < (type == UInt ? 10 : 20); i++)
                {
                    uint extra = Result(Op.UGreaterThanEqual, Bool, magnitude, Constant(type, power));
                    length = AddI(length, Result(Op.Select, Int, extra, C(1), C(0)));
                    power = unchecked(power * 10);
                }

                Emit(Op.Store, Element(Int, prefix, X), length);
                return;
            }

            uint limit = LoadElement(Int, prefix, X);
            Emit(Op.Store, Element(Int, ends, X), limit);
            uint cursor = Local(Int), number = Local(type);
            Emit(Op.Store, cursor, limit);
            Emit(Op.Store, number, magnitude);
            uint head = Id(), body = Id(), next = Id(), end = Id();
            Emit(Op.Branch, head);
            Emit(Op.Label, head);
            Emit(Op.LoopMerge, end, next, 0);
            Emit(Op.Branch, body);
            Emit(Op.Label, body);
            uint v = Result(Op.Load, type, number);
            uint q = Result(Op.UDiv, type, v, Constant(type, 10));
            uint digit = Result(Op.ISub, type, v, Result(Op.IMul, type, q, Constant(type, 10)));
            uint pos = SubI(Result(Op.Load, Int, cursor), C(1));
            uint low = type == UInt ? digit : Result(Op.UConvert, UInt, digit);
            Emit(Op.Store, Element(Int, bytes, pos), AddI(C(48), Result(Op.Bitcast, Int, low)));
            Emit(Op.Store, cursor, pos);
            Emit(Op.Store, number, q);
            Emit(Op.Branch, next);
            Emit(Op.Label, next);
            Emit(Op.BranchConditional, Result(Op.INotEqual, Bool, q, Constant(type, 0)), head, end);
            Emit(Op.Label, end);
            When(negative, () => Emit(Op.Store, Element(Int, bytes, SubI(Result(Op.Load, Int, cursor), C(1))), C(45)));
        });
    }
}
