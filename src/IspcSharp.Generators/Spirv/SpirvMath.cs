using System;

namespace IspcSharp.Generators.Spirv;

internal sealed partial class SpirvEmitter
{
    // GLSL.std.450's exponential/logarithmic operations accept only 16/32-bit values.
    // Range reduce in double, keeping the power-of-two scale exact via Ldexp.
    private uint Exp64(uint x)
    {
        uint type = _m.Double;
        uint C(double n) => Literal(type, n);
        uint Mul(uint a, uint b) => _m.Result(Op.FMul, type, a, b);
        uint Sub(uint a, uint b) => _m.Result(Op.FSub, type, a, b);
        uint limited = _m.Result(Op.ExtInst, type, _m.Math, 43, x, C(-746), C(710));
        uint k = _m.Result(Op.ExtInst, type, _m.Math, 2, Mul(limited, C(1.4426950408889634)));
        uint r = Sub(Sub(limited, Mul(k, C(0.6931471803691238))), Mul(k, C(1.9082149292705877e-10)));
        uint result = C(1);
        for (int i = 14; i >= 1; i--)
            result = _m.Result(Op.FAdd, type, C(1), Mul(Mul(r, C(1.0 / i)), result));
        uint exponent = _m.Result(Op.ConvertFToS, _m.Int, k);
        // Ldexp has a bounded exponent operand. Split it for subnormals and overflow.
        uint half = _m.Result(Op.ShiftRightArithmetic, _m.Int, exponent, _m.Constant(_m.Int, 1));
        uint scaled = _m.Result(Op.ExtInst, type, _m.Math, 53, result, half);
        return _m.Result(Op.ExtInst, type, _m.Math, 53, scaled, _m.Result(Op.ISub, _m.Int, exponent, half));
    }

    // For positive inputs, choose a mantissa in [sqrt(1/2), sqrt(2)].
    // log(m) = 2 * atanh((m - 1) / (m + 1)).
    private uint Log64(uint x)
    {
        uint type = _m.Double;
        uint C(double n) => Literal(type, n);
        uint Mul(uint a, uint b) => _m.Result(Op.FMul, type, a, b);
        uint Add(uint a, uint b) => _m.Result(Op.FAdd, type, a, b);
        uint exponent = _m.Local(_m.Int);
        uint m = _m.Result(Op.ExtInst, type, _m.Math, 51, x, exponent);
        uint small = _m.Result(Op.FOrdLessThan, _m.Bool, m, C(0.7071067811865476));
        m = _m.Result(Op.Select, type, small, Add(m, m), m);
        uint k = _m.Result(Op.ISub, _m.Int, _m.Result(Op.Load, _m.Int, exponent),
            _m.Result(Op.Select, _m.Int, small, _m.Constant(_m.Int, 1), _m.Constant(_m.Int, 0)));
        uint z = _m.Result(Op.FDiv, type, Add(m, C(-1)), Add(m, C(1)));
        uint zz = Mul(z, z);
        uint result = C(1.0 / 23);
        for (int i = 21; i >= 1; i -= 2)
            result = Add(C(1.0 / i), Mul(zz, result));
        uint log = Add(Mul(_m.Result(Op.ConvertSToF, type, k), C(Math.Log(2))), Mul(Add(z, z), result));
        uint exceptional = _m.Result(Op.Select, type, _m.Result(Op.FOrdEqual, _m.Bool, x, C(0)),
            C(double.NegativeInfinity), C(double.NaN));
        return _m.Result(Op.Select, type, _m.Result(Op.FOrdGreaterThan, _m.Bool, x, C(0)), log, exceptional);
    }

    // Payne-Hanek range reduction. Split |x| into four base-2^24 digits
    // starting at exponent 24*k. Only seven reciprocal digits contribute
    // to the fractional turns. Each 24x24 product fits exactly in a double.
    private uint ReduceTurns(uint magnitude)
    {
        const double Radix = 16777216;
        uint t = _m.Double;
        uint C(double v) => Literal(t, v);
        uint I(int v) => _m.Constant(_m.Int, (uint)v);
        uint Mul(uint a, uint b) => _m.Result(Op.FMul, t, a, b);
        uint Sub(uint a, uint b) => _m.Result(Op.FSub, t, a, b);
        uint Round(uint a) => _m.Result(Op.ExtInst, t, _m.Math, 2, a);
        uint exponent = _m.Local(_m.Int);
        uint mantissa = _m.Result(Op.ExtInst, t, _m.Math, 51, magnitude, exponent);
        uint e = _m.Result(Op.Load, _m.Int, exponent);
        uint k = _m.Result(Op.SDiv, _m.Int, _m.Result(Op.IAdd, _m.Int, e, I(23)), I(24));
        uint shift = _m.Result(Op.ISub, _m.Int, e, _m.Result(Op.IMul, _m.Int, k, I(24)));
        uint fraction = _m.Result(Op.ExtInst, t, _m.Math, 53, mantissa, shift);
        uint first = _m.Result(Op.ISub, _m.Int, k, I(2));
        uint[] digits = new uint[7];
        for (int i = 0; i < digits.Length; i++)
            digits[i] = _m.TurnDigit(_m.Result(Op.IAdd, _m.Int, first, I(i)));

        uint turns = C(0);
        for (int i = 0; i < 4; i++)
        {
            uint scaled = Mul(fraction, C(Radix));
            uint limb = _m.Result(Op.ExtInst, t, _m.Math, 8, scaled);
            fraction = Sub(scaled, limb);
            double weight = 1 / Radix;
            for (int j = 0; j < 4; j++, weight /= Radix)
            {
                uint contribution = Mul(Mul(limb, digits[3 - i + j]), C(weight));
                if (j == 0)
                    contribution = Sub(contribution, Round(contribution));
                turns = _m.Result(Op.FAdd, t, turns, contribution);
            }
        }

        return Mul(Sub(turns, Round(turns)), C(2 * Math.PI));
    }

    // Split pi so that the first products are exact for moderate arguments.
    // Evaluate sin on [-pi/2, pi/2] and restore the half-period sign.
    private uint Sin64(uint x, bool cosine = false)
    {
        uint t = _m.Double;
        uint C(double v) => Literal(t, v);
        uint Mul(uint a, uint b) => _m.Result(Op.FMul, t, a, b);
        uint magnitude = _m.Result(Op.ExtInst, t, _m.Math, 4, x);
        uint large = _m.Result(Op.FOrdGreaterThan, _m.Bool, magnitude, C(16777216));
        uint finite = _m.Result(Op.LogicalNot, _m.Bool, _m.Result(Op.IsInf, _m.Bool, x));
        uint negative = _m.Result(Op.FOrdLessThan, _m.Bool, x, C(0));
        uint reduced = Choose(t, _m.Result(Op.LogicalAnd, _m.Bool, finite, large),
            () => ReduceTurns(magnitude), () => magnitude);
        x = _m.Result(Op.Select, t, negative, _m.Result(Op.FNegate, t, reduced), reduced);
        uint k = _m.Result(Op.ExtInst, t, _m.Math, 2, Mul(x, C(1 / Math.PI)));
        uint r = _m.Result(Op.FSub, t, x, Mul(k, C(3.14159262180328369140625)));
        r = _m.Result(Op.FSub, t, r, Mul(k, C(3.1786509424591713469e-8)));
        r = _m.Result(Op.FSub, t, r, Mul(k, C(1.2246467991473532072e-16)));
        uint rr = Mul(r, r);
        uint p = C(1);
        for (int i = cosine ? 24 : 23; i >= 2; i -= 2)
            p = _m.Result(Op.FSub, t, C(1), Mul(Mul(rr, C(1.0 / (i * (i - 1)))), p));
        uint result = cosine ? p : Mul(p, r);
        return _m.Result(Op.Select, t, Odd64(k), _m.Result(Op.FNegate, t, result), result);
    }

    private uint Odd64(uint integer)
    {
        uint t = _m.Double;
        uint half = _m.Result(Op.FMul, t, integer, Literal(t, 0.5));
        return _m.Result(Op.FUnordNotEqual, _m.Bool, half, _m.Result(Op.ExtInst, t, _m.Math, 3, half));
    }

    private uint Atan64(uint x)
    {
        uint t = _m.Double;
        uint C(double v) => Literal(t, v);
        uint Mul(uint a, uint b) => _m.Result(Op.FMul, t, a, b);
        uint Add(uint a, uint b) => _m.Result(Op.FAdd, t, a, b);
        uint magnitude = _m.Result(Op.ExtInst, t, _m.Math, 4, x);
        uint invert = _m.Result(Op.FOrdGreaterThan, _m.Bool, magnitude, C(1));
        uint z = _m.Result(Op.Select, t, invert, _m.Result(Op.FDiv, t, C(1), magnitude), magnitude);
        // Halve the angle twice to bound the alternating series by tan(pi/16).
        for (int i = 0; i < 2; i++)
            z = _m.Result(Op.FDiv, t, z, Add(C(1), _m.Result(Op.ExtInst, t, _m.Math, 31, Add(C(1), Mul(z, z)))));
        uint zz = Mul(z, z);
        uint p = C(1.0 / 25);
        for (int i = 23; i >= 1; i -= 2)
            p = _m.Result(Op.FSub, t, C(1.0 / i), Mul(zz, p));
        uint angle = Mul(C(4), Mul(z, p));
        angle = _m.Result(Op.Select, t, invert, _m.Result(Op.FSub, t, C(Math.PI / 2), angle), angle);
        return _m.Result(Op.Select, t, _m.Result(Op.FOrdLessThan, _m.Bool, x, C(0)),
            _m.Result(Op.FNegate, t, angle), angle);
    }

    private uint Pow64(uint x, uint y)
    {
        uint t = _m.Double;
        uint C(double v) => Literal(t, v);
        uint Eq(uint a, uint b) => _m.Result(Op.FOrdEqual, _m.Bool, a, b);
        uint Pick(uint condition, uint a, uint b) => _m.Result(Op.Select, t, condition, a, b);
        uint zero = C(0), one = C(1), infinity = C(double.PositiveInfinity);
        uint ax = _m.Result(Op.ExtInst, t, _m.Math, 4, x);
        uint infiniteX = _m.Result(Op.IsInf, _m.Bool, x), infiniteY = _m.Result(Op.IsInf, _m.Bool, y);
        uint nan = _m.Result(Op.LogicalOr, _m.Bool, _m.Result(Op.IsNan, _m.Bool, x), _m.Result(Op.IsNan, _m.Bool, y));
        uint negative = _m.Result(Op.FOrdLessThan, _m.Bool, y, zero);
        // Frexp requires finite inputs and sign comparisons lose negative zero.
        uint boundary = _m.Result(Op.LogicalOr, _m.Bool, Eq(ax, zero), infiniteX);
        uint safeX = Pick(_m.Result(Op.LogicalOr, _m.Bool, nan, boundary), one, ax);
        uint safeY = Pick(_m.Result(Op.LogicalOr, _m.Bool, nan, infiniteY), zero, y);
        uint magnitude = Exp64(_m.Result(Op.FMul, t, safeY, Log64(safeX)));
        magnitude = Pick(Eq(ax, zero), Pick(negative, infinity, zero), magnitude);
        magnitude = Pick(infiniteX, Pick(negative, zero, infinity), magnitude);
        uint whole = Eq(y, _m.Result(Op.ExtInst, t, _m.Math, 3, y));
        uint signed = Pick(Odd64(y), _m.Result(Op.FNegate, t, magnitude), magnitude);
        uint high = _m.Result(Op.CompositeExtract, _m.UInt, _m.Result(Op.Bitcast, _m.UIntPair, x), 1);
        uint sign = _m.Result(Op.SLessThan, _m.Bool, _m.Result(Op.Bitcast, _m.Int, high), _m.Constant(_m.Int, 0));
        uint value = Pick(sign, Pick(whole, signed, Pick(boundary, magnitude, C(double.NaN))), magnitude);
        value = Pick(infiniteY, Pick(Eq(ax, one), one,
            Pick(_m.Result(Op.FOrdGreaterThan, _m.Bool, ax, one), Pick(negative, zero, infinity),
                Pick(negative, infinity, zero))), value);
        return Pick(Eq(y, zero), one, Pick(Eq(x, one), one, Pick(nan, C(double.NaN), value)));
    }

    private uint PermuteBits(uint value, uint mask, bool deposit, uint t)
    {
        uint zero = _m.Constant(t, 0), one = _m.Constant(t, 1);
        uint remaining = _m.Local(t), bit = _m.Local(t), output = _m.Local(t);
        _m.Emit(Op.Store, remaining, mask);
        _m.Emit(Op.Store, bit, one);
        _m.Emit(Op.Store, output, zero);
        uint header = _m.Id(), body = _m.Id(), next = _m.Id(), end = _m.Id();
        _m.Emit(Op.Branch, header);
        _m.Emit(Op.Label, header);
        uint bits = _m.Result(Op.Load, t, remaining);
        uint more = _m.Result(Op.INotEqual, _m.Bool, bits, zero);
        _m.Emit(Op.LoopMerge, end, next, 0);
        _m.Emit(Op.BranchConditional, more, body, end);
        _m.Emit(Op.Label, body);
        uint fromMask = _m.Result(Op.BitwiseAnd, t, bits, _m.Result(Op.ISub, t, zero, bits));
        uint packed = _m.Result(Op.Load, t, bit);
        uint test = _m.Result(Op.BitwiseAnd, t, value, deposit ? packed : fromMask);
        uint set = _m.Result(Op.Select, t, _m.Result(Op.INotEqual, _m.Bool, test, zero), deposit ? fromMask : packed, zero);
        _m.Emit(Op.Store, output, _m.Result(Op.BitwiseOr, t, _m.Result(Op.Load, t, output), set));
        _m.Emit(Op.Branch, next);
        _m.Emit(Op.Label, next);
        _m.Emit(Op.Store, bit, _m.Result(Op.ShiftLeftLogical, t, packed, one));
        _m.Emit(Op.Store, remaining, _m.Result(Op.BitwiseXor, t, bits, fromMask));
        _m.Emit(Op.Branch, header);
        _m.Emit(Op.Label, end);
        return _m.Result(Op.Load, t, output);
    }
}
