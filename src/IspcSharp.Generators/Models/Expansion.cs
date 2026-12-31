using System.Collections.Generic;
using System.Linq;
using System.Text;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Microsoft.CodeAnalysis.Operations;
using static IspcSharp.Generators.Models.OrderedRange;

namespace IspcSharp.Generators.Models;

// A quotient recurrence emits one byte per remainder. Its trip count depends
// on one input only. Fold a following reversal into the direction of stores.
// The divisor, affine map and optional conditional prefix come from source.
internal sealed record Expansion(int Divisor, int Bias, int Prefix, bool Negate, bool Reverse)
{
    public int Bound(string element)
    {
        bool signed = element is "int" or "long";
        bool prefix = signed && Prefix >= 0;
        ulong largest = element switch
        {
            "uint" => uint.MaxValue,
            "int" when Negate => 1UL << 31,
            "long" when Negate => 1UL << 63,
            _ => ulong.MaxValue
        };
        return Powers().Count(p => p <= largest) + (prefix ? 1 : 0);
    }

    private List<ulong> Powers()
    {
        var values = new List<ulong> { 1 };
        while (values.Last() <= ulong.MaxValue / (ulong)Divisor)
            values.Add(values.Last() * (ulong)Divisor);
        return values;
    }

    public static Expansion? Bind(SyntaxList<StatementSyntax> body, SemanticModel model, string input, string output,
        string index, string cursor, string ends)
    {
        static ExpressionSyntax Uncheck(ExpressionSyntax e)
            => e is CheckedExpressionSyntax { Keyword.Text: "unchecked" } u ? Strip(u.Expression) : Strip(e);
        int Constant(ExpressionSyntax expr) => model.GetConstantValue(expr).Value switch
        {
            int i => i,
            byte b => b,
            char c => c,
            ulong u when u <= 255 => (int)u,
            _ => -1
        };
        if (body.Count < 3 || body[0] is not LocalDeclarationStatementSyntax { Declaration.Variables.Count: 1 } first ||
            first.Declaration.Variables[0] is not { Initializer.Value: var init } variable ||
            model.GetDeclaredSymbol(variable) is not ILocalSymbol { Type.SpecialType: SpecialType.System_UInt64 } ||
            !(Index(init, input, index) || (Uncheck(init) is CastExpressionSyntax cast && cast.Type.ToString() == "ulong" &&
                model.GetOperation(cast) is IConversionOperation { IsChecked: false } && Index(cast.Expression, input, index))))
        {
            return null;
        }

        string value = variable.Identifier.Text;
        int pos = 1, prefix = -1;
        bool negate = false;
        if (body[pos] is IfStatementSyntax
            {
                Else: null, Condition: BinaryExpressionSyntax
                { OperatorToken.Text: "<", Left: var check, Right: var zero }, Statement: BlockSyntax branch
            })
        {
            if (!Index(check, input, index) || Constant(zero) != 0 || branch.Statements.Count is < 1 or > 2 ||
                Append(branch.Statements[0], output, cursor) is not { } emit || Constant(emit) is < 0 or > 255)
            {
                return null;
            }

            prefix = Constant(emit);
            if (branch.Statements.Count == 2)
            {
                if (branch.Statements[1] is not ExpressionStatementSyntax
                    {
                        Expression: AssignmentExpressionSyntax
                        { Left: var target, OperatorToken.Text: "=", Right: var rhs }
                    } || target.ToString() != value ||
                    Uncheck(rhs) is not BinaryExpressionSyntax { OperatorToken.Text: "-", Left: var z, Right: var operand } ||
                    Constant(z) != 0 || operand.ToString() != value || model.GetOperation(Uncheck(rhs)) is not IBinaryOperation { IsChecked: false })
                {
                    return null;
                }

                negate = true;
            }

            pos++;
        }

        string? start = null;
        if (body[pos] is LocalDeclarationStatementSyntax { Declaration.Variables.Count: 1 } local &&
            local.Declaration.Variables[0] is { Initializer.Value: IdentifierNameSyntax saved } begin && saved.Identifier.Text == cursor)
        {
            start = begin.Identifier.Text;
            pos++;
        }

        if (body.Count != pos + (start == null ? 2 : 3) ||
            body[pos++] is not DoStatementSyntax
            {
                Statement: BlockSyntax { Statements.Count: 2 } repeat,
                Condition: BinaryExpressionSyntax { Left: var test, OperatorToken.Text: "!=", Right: var limit }
            } ||
            test.ToString() != value || Constant(limit) != 0 ||
            Append(repeat.Statements[0], output, cursor) is not CastExpressionSyntax convert || convert.Type.ToString() != "byte" ||
            repeat.Statements[1] is not ExpressionStatementSyntax
            {
                Expression: AssignmentExpressionSyntax
                { OperatorToken.Text: "/=", Left: var dividend, Right: var by }
            } || dividend.ToString() != value)
        {
            return null;
        }

        int divisor = Constant(by), bias = 0;
        var expression = Strip(convert.Expression);
        if (expression is BinaryExpressionSyntax { OperatorToken.Text: "+" } add)
        {
            bias = Constant(add.Left);
            expression = Strip(add.Right);
        }

        if (divisor is < 2 or > 255 || bias < 0 || bias > 256 - divisor ||
            expression is not BinaryExpressionSyntax { OperatorToken.Text: "%", Left: var x, Right: var d } ||
            x.ToString() != value || Constant(d) != divisor)
        {
            return null;
        }

        if (start != null)
        {
            if (body[pos++] is not ExpressionStatementSyntax { Expression: InvocationExpressionSyntax reverse } ||
                model.GetOperation(reverse) is not IInvocationOperation call ||
                call.TargetMethod.ContainingType.ToDisplayString() != "System.MemoryExtensions" ||
                reverse.Expression is not MemberAccessExpressionSyntax
                {
                    Name.Identifier.Text: "Reverse",
                    Expression: InvocationExpressionSyntax
                    {
                        Expression: MemberAccessExpressionSyntax
                        { Name.Identifier.Text: "Slice", Expression: var buffer }, ArgumentList.Arguments.Count: 2
                    } slice
                } ||
                buffer.ToString() != output || slice.ArgumentList.Arguments[0].Expression.ToString() != start ||
                slice.ArgumentList.Arguments[1].Expression is not BinaryExpressionSyntax
                { Left: var end, OperatorToken.Text: "-", Right: var offset } || end.ToString() != cursor || offset.ToString() != start)
            {
                return null;
            }
        }

        return body[pos] is ExpressionStatementSyntax
        {
            Expression: AssignmentExpressionSyntax
            { Left: var dest, OperatorToken.Text: "=", Right: var length }
        } && Index(dest, ends, index) && length.ToString() == cursor
            ? new(divisor, bias, prefix, negate, start != null) : null;
    }

    public void EmitCpu(StringBuilder code, string name, string element)
    {
        var powers = Powers();
        int bound = Bound(element);
        // Each binary exponent spans at most one boundary of the quotient
        // loop's trip count. One comparison resolves that boundary.
        int[] lengths = [.. Enumerable.Range(0, 64).Select(e => powers.Count(p => p <= (1UL << e)))];
        // Find an exact fixed-point map for the 64 possible exponents.
        int multiplier = Enumerable.Range(1, 63).Max(e => (((lengths[e] - 1) << 16) + e - 1) / e);
        bool linear = Enumerable.Range(0, 64).All(e => ((e * multiplier) >> 16) == lengths[e] - 1);
        string lookup = linear ? "" : $"ReadOnlySpan<byte> sizes = [{string.Join(", ", lengths)}];";
        string exponent = linear ? $"((System.Numerics.BitOperations.Log2(x) * {multiplier}) >> 16)" : "sizes[System.Numerics.BitOperations.Log2(x)] - 1";
        string prefix = Prefix < 0 || element.StartsWith("u", System.StringComparison.Ordinal) ? "false" : "input[i] < 0";
        string bits = Negate ? "negative ? unchecked(0UL - (ulong)input[i]) : unchecked((ulong)input[i])" : "unchecked((ulong)input[i])";
        string store = Prefix < 0 ? "" : $"if (negative) output[written++] = {Prefix};";
        _ = code.AppendLine($$"""
                /// <summary>Expand independent variable-length records and publish their exclusive ends.</summary>
                public static int {{name}}_Simd(ReadOnlySpan<{{element}}> input, Span<byte> output, Span<int> ends)
                {
                    if (ends.Length < input.Length || input.Length > int.MaxValue / {{bound}})
                        throw new ArgumentException("Expected one end per value and a 32-bit output size.");
                    var inputBytes = global::System.Runtime.InteropServices.MemoryMarshal.AsBytes(input);
                    var endBytes = global::System.Runtime.InteropServices.MemoryMarshal.AsBytes(ends);
                    if (inputBytes.Overlaps(output) || inputBytes.Overlaps(endBytes) || output.Overlaps(endBytes))
                        throw new ArgumentException("Use disjoint buffers for expansion.");
                    if (output.Length < input.Length * {{bound}})
                    {
                        int needed = 0;
                        for (int i = 0; i < input.Length; i++)
                        {
                            bool negative = {{prefix}};
                            needed += Size({{bits}}) + (negative ? 1 : 0);
                        }
                        if (output.Length < needed) throw new ArgumentException("Output too small.");
                    }
                    int written = 0;
                    for (int i = 0; i < input.Length; i++)
                    {
                        {{(Prefix < 0 ? "" : $"bool negative = {prefix};")}}
                        ulong x = {{bits}};
                        {{store}}
                        int size = Size(x);
                        Write(x, output[written..], size);
                        written += size;
                        ends[i] = written;
                    }
                    return written;

                    [MethodImpl(MethodImplOptions.AggressiveInlining)]
                    static int Size(ulong x)
                    {
                        {{lookup}}
                        ReadOnlySpan<ulong> thresholds = [{{string.Join(", ", powers.Skip(1).Select(n => n + "UL"))}}, 0UL];
                        int n = {{exponent}};
                        return n + ({{(lengths[63] == powers.Count ? $"n < {powers.Count - 1} && " : "")}}x >= thresholds[n] ? 2 : 1);
                    }

                    [MethodImpl(MethodImplOptions.AggressiveInlining)]
                    static void Write(ulong x, Span<byte> dest, int size)
                    {
            """);
        if (Reverse && Divisor <= 16)
        {
            EmitGroups(code);
        }
        else
        {
            _ = code.AppendLine($$"""
                        for (int j = 0; j < size; j++)
                        {
                            dest[{{(Reverse ? "size - j - 1" : "j")}}] = (byte)({{Bias}} + x % {{Divisor}});
                            x /= {{Divisor}};
                        }
                """);
        }

        _ = code.AppendLine("        }\n    }");
    }

    // For a two-place group v < d*d, find an exact reciprocal. The maximum
    // overestimate must be less than 1/d, including the last remainder.
    private static (int Factor, int Shift) Reciprocal(int d)
    {
        for (int shift = 0; shift < 32; shift++)
        {
            long unit = 1L << shift;
            long factor = (unit + d - 1) / d;
            if (shift < 16 && factor * ((d * d) - 1L) > ushort.MaxValue)
                continue;
            if (factor <= ushort.MaxValue && ((factor * d) - unit) * ((d * d) - 1L) < unit)
                return ((int)factor, shift);
        }

        return default;
    }

    private static string Quotient(string value, int factor, int shift) => shift < 16
        ? $"({value} * {factor}) >> {shift}"
        : $"Sse2.MultiplyHigh({value}, Vector128.Create((ushort){factor})) >> {shift - 16}";

    private void EmitGroups(StringBuilder code)
    {
        int square = Divisor * Divisor, fourth = square * square;
        ulong eighth = (ulong)fourth * (ulong)fourth;
        var (factor, shift) = Reciprocal(square);
        var (small, amount) = Reciprocal(Divisor);
        // Splitting two four-place groups in parallel avoids a chain of
        // dependent divisions. All lanes are bounded by the inferred radix.
        if (factor != 0 && small != 0)
        {
            _ = code.AppendLine($$"""
                            if (global::IspcSharp.CompilerServices.SimdDispatch.CanExpandDigits())
                            {
                                while (size >= 8)
                                {
                                    ulong q = x / {{eighth}}UL;
                                    uint r = (uint)(x - q * {{eighth}}UL);
                                    uint a = r / {{fourth}}u, b = r - a * {{fourth}}u;
                                    var groups = Vector128.CreateScalar(a | (b << 16)).AsUInt16();
                                    var h = {{Quotient("groups", factor, shift)}};
                #if NET11_0_OR_GREATER
                                    var pairs = Vector128.ZipLower(h, groups - h * {{square}});
                #else
                                    var pairs = Sse2.UnpackLow(h, groups - h * {{square}});
                #endif
                                    var high = {{Quotient("pairs", small, amount)}};
                                    var bytes = (pairs << 8) + high * unchecked((ushort)(1 - 256 * {{Divisor}})) + Vector128.Create((ushort){{Bias * 257}});
                                    size -= 8;
                                    bytes.AsByte().GetLower().CopyTo(dest[size..]);
                                    x = q;
                                }
                            }
                """);
        }

        var table = Enumerable.Range(0, square).SelectMany(v => new[] { Bias + (v / Divisor), Bias + (v % Divisor) });
        _ = code.AppendLine($$"""
                        ReadOnlySpan<byte> pairsTable = [{{string.Join(", ", table)}}];
                        while (size > 2)
                        {
                            ulong q = x / {{square}}UL;
                            size -= 2;
                            pairsTable.Slice((int)(x - q * {{square}}UL) * 2, 2).CopyTo(dest[size..]);
                            x = q;
                        }
                        if (size == 2)
                            pairsTable.Slice((int)x * 2, 2).CopyTo(dest);
                        else if (size == 1)
                            dest[0] = (byte)({{Bias}} + x);
            """);
    }
}
