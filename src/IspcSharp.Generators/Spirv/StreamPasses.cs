namespace IspcSharp.Generators.Spirv;

internal sealed partial class SpirvModule
{
    // Inclusive maximum of these markers gives one past the last non-escape.
    // Unlike per-block look-behind this remains linear even on all-escape inputs.
    private void NonEscapePass()
    {
        uint input = Buffer(Int, 0), markers = Buffer(Int, 1);
        uint[] args = PushConstants([Int, Int]);
        When(Less(X, args[0]), () =>
        {
            uint slash = Result(Op.IEqual, Bool, LoadElement(Int, input, X), args[1]);
            Emit(Op.Store, Element(Int, markers, X), Result(Op.Select, Int, slash, C(0), AddI(X, C(1))));
        });
    }

    private void QuotePass()
    {
        uint input = Buffer(Int, 0), previous = Buffer(Int, 1), flags = Buffer(Int, 2);
        uint[] args = PushConstants([Int, Int]);
        When(Less(X, args[0]), () =>
        {
            uint start = GuardedLoad(Int, previous, SubI(X, C(1)), Less(C(0), X));
            uint odd = Result(Op.BitwiseAnd, Int, SubI(X, start), C(1));
            uint quote = Result(Op.IEqual, Bool, LoadElement(Int, input, X), args[1]);
            uint toggle = Both(quote, Result(Op.IEqual, Bool, odd, C(0)));
            Emit(Op.Store, Element(Int, flags, X), Result(Op.Select, Int, toggle, C(1), C(0)));
        });
    }

    private void KeepPass()
    {
        uint input = Buffer(Int, 0), parity = Buffer(Int, 1), flags = Buffer(Int, 2);
        uint[] args = PushConstants([Int, Int, Int, Int, Int]);
        When(Less(X, args[0]), () =>
        {
            uint value = LoadElement(Int, input, X);
            uint inside = Result(Op.BitwiseAnd, Int, LoadElement(Int, parity, X), C(1));
            uint keep = Result(Op.INotEqual, Bool, value, args[1]);
            for (int i = 2; i < args.Length; i++)
                keep = Both(keep, Result(Op.INotEqual, Bool, value, args[i]));
            Emit(Op.Store, Element(Int, flags, X), Result(Op.Select, Int, keep, C(1), inside));
        });
    }

    private void AsciiPass(bool copy)
    {
        uint input = Buffer(Int, 0), flags = Buffer(Int, 1);
        if (!copy)
        {
            uint[] args = PushConstants([Int, Int, Int, Int]);
            When(Less(X, args[0]), () =>
            {
                uint value = LoadElement(Int, input, X);
                uint valid = Both(Result(Op.SGreaterThanEqual, Bool, value, args[1]), Less(value, C(128)));
                valid = Both(valid, Both(Result(Op.INotEqual, Bool, value, args[2]), Result(Op.INotEqual, Bool, value, args[3])));
                Emit(Op.Store, Element(Int, flags, X), Result(Op.Select, Int, valid, C(0), C(1)));
            });
            return;
        }

        uint output = Buffer(Int, 2), written = Buffer(Int, 3);
        uint count = PushConstants([Int])[0];
        When(Less(X, count), () =>
        {
            uint valid = Result(Op.IEqual, Bool, LoadElement(Int, flags, X), C(0));
            When(valid, () => Emit(Op.Store, Element(Int, output, X), Result(Op.BitwiseAnd, Int, LoadElement(Int, input, X), C(255))));
            uint previous = GuardedLoad(Int, flags, SubI(X, C(1)), Less(C(0), X));
            uint firstInvalid = Both(Result(Op.LogicalNot, Bool, valid), Result(Op.IEqual, Bool, previous, C(0)));
            uint last = Both(valid, Result(Op.IEqual, Bool, AddI(X, C(1)), count));
            When(Result(Op.LogicalOr, Bool, firstInvalid, last), () =>
                Emit(Op.Store, Element(Int, written, C(0)), Result(Op.Select, Int, valid, count, X)));
        });
        When(Both(Result(Op.IEqual, Bool, count, C(0)), Less(X, C(1))), () => Emit(Op.Store, Element(Int, written, C(0)), C(0)));
    }
}
