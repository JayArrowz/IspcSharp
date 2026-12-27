using System;

namespace IspcSharp.Generators.Spirv;

internal sealed partial class SpirvModule
{
    private void TransposePass(uint type)
    {
        uint input = Buffer(type, 0), output = Buffer(type, 1);
        uint[] a = PushConstants([Int, Int]);
        When(Both(Less(X, a[0]), Less(Y, a[1])), () =>
            Emit(Op.Store, Element(type, output, AddI(MulI(X, a[1]), Y)),
                LoadElement(type, input, AddI(MulI(Y, a[0]), X))));
    }

    private void StreamPass(Op op, bool half = false, bool scaled = false)
    {
        uint type = op is Op.Load or Op.IMul ? Int : Float;
        uint x = Buffer(type, 0), y = Buffer(type, 1), output = Buffer(type, 2);
        uint[] a = PushConstants([Int, Int, scaled ? Float : Int]);
        When(Less(X, a[0]), () =>
        {
            uint i = AddI(a[1], X);
            uint b = LoadElement(type, y, i);
            uint value = op switch
            {
                Op.Load => GuardedLoad(Int, x, b, Result(Op.ULessThan, Bool, b, a[2])),
                Op.FAdd when scaled => Result(Op.ExtInst, Float, Math, 50, LoadElement(Float, x, i), a[2], b),
                _ => Result(op, type, LoadElement(type, x, i), b)
            };
            if (op == Op.IMul)
                value = Result(Op.ShiftRightArithmetic, Int, value, C(16));
            if (half)
                value = Result(Op.QuantizeToF16, Float, value);
            Emit(Op.Store, Element(type, output, i), value);
        });
    }

    private void TilePass()
    {
        uint x = Buffer(Int, 0), y = Buffer(Int, 1), output = Buffer(Int, 2);
        _ = PushConstants([Int]);
        uint row = MulI(Result(Op.SDiv, Int, X, C(16)), C(64));
        uint column = MulI(Result(Op.SRem, Int, X, C(16)), C(64));
        uint sum = C(0);
        for (uint i = 0; i < 64; ++i)
            sum = AddI(sum, MulI(LoadElement(Int, x, AddI(row, C(i))), LoadElement(Int, y, AddI(column, C(i)))));
        Emit(Op.Store, Element(Int, output, X), sum);
    }

    private void ThresholdPass()
    {
        uint data = Buffer(Float, 0), flags = Buffer(Int, 1);
        uint[] a = PushConstants([Int, Int, Float]);
        When(Less(X, a[0]), () =>
        {
            uint keep = Both(Result(Op.SGreaterThanEqual, Bool, X, a[1]),
                Result(Op.FOrdGreaterThan, Bool, LoadElement(Float, data, X), a[2]));
            Emit(Op.Store, Element(Int, flags, X), Result(Op.Select, Int, keep, C(1), C(0)));
        });
    }

    private void ForRange(uint start, uint stop, uint step, Action<uint> body)
    {
        uint cursor = Local(Int);
        Emit(Op.Store, cursor, start);
        uint head = Id(), begin = Id(), next = Id(), end = Id();
        Emit(Op.Branch, head);
        Emit(Op.Label, head);
        uint i = Result(Op.Load, Int, cursor), more = Less(i, stop);
        Emit(Op.LoopMerge, end, next, 0);
        Emit(Op.BranchConditional, more, begin, end);
        Emit(Op.Label, begin);
        body(i);
        Emit(Op.Branch, next);
        Emit(Op.Label, next);
        Emit(Op.Store, cursor, AddI(i, C(step)));
        Emit(Op.Branch, head);
        Emit(Op.Label, end);
    }

    private uint FoldGroup(uint type, uint lane, uint value, Func<uint, uint, uint> combine)
    {
        uint data = Shared(type, _sizeX);
        for (uint stride = _sizeX / 2; stride > 0; stride >>= 1)
        {
            Emit(Op.Store, Slot(type, data, lane), value);
            WorkgroupBarrier();
            uint other = Result(Op.BitwiseXor, Int, lane, C(stride));
            value = combine(value, Result(Op.Load, type, Slot(type, data, other)));
            WorkgroupBarrier();
        }

        return value;
    }

    // First pass reduces one block per workgroup. A final workgroup sums
    // those partials with 64-bit accumulation even for inputs larger than 16 MiB.
    private void ByteSum(bool final)
    {
        uint type = final ? Long : Int;
        uint source = Buffer(type, 0), dest = Buffer(Long, 1), n = PushConstants([Int])[0];
        uint lane = Result(Op.SRem, Int, X, C(_sizeX));
        uint sum = Local(Long);
        Emit(Op.Store, sum, Constant(Long, 0));
        void Accumulate(uint i)
        {
            uint value = LoadElement(type, source, i);
            if (!final)
                value = Result(Op.SConvert, Long, value);
            Emit(Op.Store, sum, Result(Op.IAdd, Long, Result(Op.Load, Long, sum), value));
        }

        if (final)
            ForRange(X, n, _sizeX, Accumulate);
        else
            When(Less(X, n), () => Accumulate(X));
        uint total = FoldGroup(Long, lane, Result(Op.Load, Long, sum), (x, y) => Result(Op.IAdd, Long, x, y));
        When(Less(lane, C(1)), () => Emit(Op.Store, Element(Long, dest, Result(Op.SDiv, Int, X, C(_sizeX))), total));
    }

    private void ExtremumPass()
    {
        uint input = Buffer(Float, 0), result = Buffer(Float, 1);
        uint[] a = PushConstants([Int, Int, Int]);
        uint max = Result(Op.INotEqual, Bool, a[2], C(0));
        uint Pick(uint x, uint y)
        {
            uint better = Result(Op.Select, Bool, max, Result(Op.FOrdGreaterThan, Bool, x, y), Result(Op.FOrdLessThan, Bool, x, y));
            uint negative = Less(Result(Op.Bitcast, Int, x), C(0));
            uint tie = Both(Result(Op.FOrdEqual, Bool, x, y), Result(Op.LogicalNotEqual, Bool, negative, max));
            uint keep = Result(Op.LogicalOr, Bool, Result(Op.IsNan, Bool, x), Result(Op.LogicalOr, Bool, tie, better));
            return Result(Op.Select, Float, keep, x, y);
        }

        uint best = Local(Float);
        Emit(Op.Store, best, LoadElement(Float, result, C(0)));
        ForRange(AddI(X, a[0]), a[1], _sizeX, i =>
            Emit(Op.Store, best, Pick(Result(Op.Load, Float, best), LoadElement(Float, input, i))));
        uint value = FoldGroup(Float, X, Result(Op.Load, Float, best), Pick);
        When(Less(X, C(1)), () => Emit(Op.Store, Element(Float, result, X), value));
    }

    // Each round selects the next score/index pair below the last winner.
    // The index breaks ties, including when every score is int.MinValue.
    private void RankScoresPass()
    {
        uint scores = Buffer(Int, 0), output = Buffer(Int, 1);
        uint[] a = PushConstants([Int, Int]);
        uint sentinel = C(int.MaxValue), low = C(0x80000000);
        uint previous = Local(Int), ceiling = Local(Int), best = Local(Int), index = Local(Int);
        Emit(Op.Store, previous, C(uint.MaxValue));
        Emit(Op.Store, ceiling, C(int.MaxValue));
        ForRange(C(0), a[1], 1, rank =>
        {
            Emit(Op.Store, best, low);
            Emit(Op.Store, index, sentinel);
            uint limit = Result(Op.Load, Int, ceiling), last = Result(Op.Load, Int, previous);
            ForRange(X, a[0], _sizeX, i =>
            {
                uint score = LoadElement(Int, scores, i);
                uint eligible = Result(Op.LogicalOr, Bool, Less(score, limit),
                    Both(Result(Op.IEqual, Bool, limit, score), Less(last, i)));
                uint current = Result(Op.Load, Int, best), at = Result(Op.Load, Int, index);
                uint take = Both(eligible, Result(Op.LogicalOr, Bool, Less(current, score), Result(Op.IEqual, Bool, at, sentinel)));
                Emit(Op.Store, best, Result(Op.Select, Int, take, score, current));
                Emit(Op.Store, index, Result(Op.Select, Int, take, i, at));
            });
            uint local = Result(Op.Load, Int, best);
            uint high = FoldGroup(Int, X, local, (x, y) => Combine(Models.ReduceOp.Max, Int, x, y));
            uint candidate = Result(Op.Select, Int, Result(Op.IEqual, Bool, high, local), Result(Op.Load, Int, index), sentinel);
            uint winner = FoldGroup(Int, X, candidate, (x, y) => Combine(Models.ReduceOp.Min, Int, x, y));
            Emit(Op.Store, previous, winner);
            Emit(Op.Store, ceiling, high);
            When(Less(X, C(1)), () => Emit(Op.Store, Element(Int, output, rank), winner));
        });
    }
}
