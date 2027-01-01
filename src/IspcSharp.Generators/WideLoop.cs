using System.Collections.Generic;
using System.Linq;
using System.Text;
using IspcSharp.Generators.Models;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;

namespace IspcSharp.Generators;

/// <summary>
/// Specialize the already lowered contiguous body, preserving the emitter's choices
/// of promotions, fused products and saturating arithmetic. Accept only a closed
/// set of lane-local operations, ending in a single store. Anything else (notably
/// lane IDs, calls, gathers and masks with cross-lane effects) keeps the gang loop.
/// </summary>
internal sealed class WideLoop(ContiguousLoop plan, List<ParamInfo> parameters, string element, string wrapper)
{
    private const string Numerics = "global::System.Numerics.Vector";
    private const string Fixed = "global::System.Runtime.Intrinsics.Vector";
    private readonly HashSet<string> _locals = [];
    private int _version = 8;
    private int _intProducts;
    private bool _variableShifts;
    private bool _orderedClamp;
    private bool _streamUpdate;

    public static string? TryEmit(ContiguousLoop plan, ref string fast, List<ParamInfo> parameters)
    {
        var buffer = plan.Buffers.Values.First();
        if (plan.Buffers.Values.Any(p => p.ElemKind != buffer.ElemKind || p.IsUnsigned != buffer.IsUnsigned ||
            (p.IsUnsigned && p.UnsignedType != buffer.UnsignedType)))
        {
            return null;
        }

        string element = buffer.IsUnsigned ? buffer.UnsignedType : SpmdGenerator.ElemTypeName(buffer.ElemKind);
        string wrapper = buffer.IsUnsigned ? $"{Numerics}<{element}>" : element switch
        {
            "float" => "VFloat",
            "double" => "VDouble",
            "int" => "VInt",
            "long" => "VLong",
            "byte" => "VByte",
            "short" => "VShort",
            _ => ""
        };
        if (SyntaxFactory.ParseStatement("{" + fast + "}") is not BlockSyntax block || block.ContainsDiagnostics)
            return null;
        return new WideLoop(plan, parameters, element, wrapper).Emit(block, ref fast);
    }

    private string? Emit(BlockSyntax block, ref string fast)
    {
        var body = new StringBuilder();
        string? output = null;
        bool offsetOnly = false;
        foreach (var statement in block.Statements)
        {
            if (output != null)
                return null;
            if (statement is LocalDeclarationStatementSyntax { Declaration: var decl } &&
                decl.Type.ToString() == wrapper && decl.Variables.Count == 1 &&
                decl.Variables[0] is { Identifier.Text: var local, Initializer.Value: var init } &&
                Value(init) is { } initial)
            {
                _ = _locals.Add(local);
                _ = body.AppendLine($"        var {local} = {initial};");
            }
            else if (statement is ExpressionStatementSyntax { Expression: AssignmentExpressionSyntax assignment } &&
                assignment is { Left: IdentifierNameSyntax id, OperatorToken.Text: "=", Right: var rhs } &&
                _locals.Contains(id.Identifier.Text) && Value(rhs) is { } assigned)
            {
                _ = body.AppendLine($"        {id} = {assigned};");
            }
            else if (statement is ExpressionStatementSyntax { Expression: InvocationExpressionSyntax store } &&
                store.Expression.ToString() == Numerics + ".StoreUnsafe" && store.ArgumentList.Arguments is { Count: 3 } args &&
                args[2].Expression.ToString() == "(uint)__i" && plan.Buffers.ContainsKey(args[1].Expression.ToString()) &&
                Value(args[0].Expression) is { } value)
            {
                output = args[1].Expression.ToString();
                offsetOnly = element == "float" && block.Statements.Count == 1 && IsOffset(args[0].Expression);
                _ = body.AppendLine($"        {Fixed}WIDTH.StoreUnsafe({value}, ref {output}, (uint)__i);");
            }
            else
            {
                return null;
            }
        }

        if (output == null)
            return null;

        // Use the same validated expression tree at native width. In a
        // four-way unroll the ARM64 JIT otherwise stops inlining the VFloat
        // constructors and operators partway through the last copy.
        if (_orderedClamp && _version == 8)
        {
            fast = body.ToString();
            foreach (var pair in plan.Broadcasts)
            {
                if (pair.Value.Type == wrapper)
                    fast = fast.Replace($"{Fixed}WIDTH.Create<float>({pair.Value.Value})", pair.Key + ".V");
            }

            fast = fast.Replace(Fixed + "WIDTH.Create<float>", "new " + Numerics + "<float>")
                .Replace(Fixed + "WIDTH", Numerics);
        }

        // Two arrays are disjoint or start at the same index. A span may instead
        // alias a later gang. Do not change load/store order in that case.
        var dst = plan.Buffers[output];
        var guard = new StringBuilder();
        foreach (var input in plan.Buffers.Values)
        {
            if (input.Name != dst.Name && (input.IsSpan || dst.IsSpan))
            {
                string x = input.Is2D ? input.FlatName : input.Name;
                string y = dst.Is2D ? dst.FlatName : dst.Name;
                _ = guard.Append($" && !global::System.MemoryExtensions.Overlaps<{element}>({x}, {y})");
            }
        }

        var result = new StringBuilder();
        if (_version > 8)
            _ = result.AppendLine($"#if NET{_version}_0_OR_GREATER");
        foreach (int bits in new[] { 512, 256 })
        {
            string vector = Fixed + bits;
            string count = $"{vector}<{element}>.Count";
            // Keep the baseline single-gang loop on AVX2. Four copies of
            // the emulated arithmetic shift regressed on EPYC 7763.
            if (_variableShifts && bits != 512)
                continue;

            string probe = bits switch
            {
                512 when _streamUpdate && block.Statements.Count == 1 => $"CanWidenUpdate512<{element}>",
                512 when _orderedClamp => "CanWidenClamp512",
                512 when offsetOnly => "CanWidenOffset512",
                512 when _variableShifts => "CanWidenShifts512",
                512 when _intProducts >= 2 => $"CanWidenProducts512<{element}>",
                512 => $"CanWidenStream512<{element}>",
                256 when _intProducts >= 2 && element == "uint" => "UseUnsignedProducts256",
                _ => $"CanWiden256<{element}>"
            };

            // Do not call the 256-bit helper for an empty remainder after the
            // 512-bit loop. On hosts preferring 256 bits this runs the full range.
            string room = bits == 256 && _intProducts >= 2 && element == "uint"
                ? $" && __i <= __end - {count}" : "";
            // The JIT must see the width constant before importing the body.
            // A probe hidden behind a helper can spend the ARM64 inlining budget
            // on unreachable 512/256-bit operations before it folds to false.
            _ = result.AppendLine($"if ({vector}.IsHardwareAccelerated && global::IspcSharp.CompilerServices.SimdDispatch.{probe}(__w){room}{guard})");
            _ = result.AppendLine("{");
            string code = body.ToString().Replace(Fixed + "WIDTH", vector);
            // Keep four independent product chains on wide targets. Compile them
            // separately so a CPU preferring native gangs never imports the extra
            // copies into its hot loop. Pass the buffer refs explicitly.
            if (_intProducts >= 2)
            {
                string args = string.Join(", ", plan.Buffers.Keys.Select(n => $"ref {n}"));
                string refs = string.Join(", ", plan.Buffers.Keys.Select(n => $"ref {element} {n}"));
                _ = result.AppendLine($"    __i = __WideProducts{bits}(__i, __end, {args});");
                _ = result.AppendLine($"    int __WideProducts{bits}(int __i, int __end, {refs})");
                _ = result.AppendLine("    {");
                EmitFour(result, count, code, "    ");
                EmitLoop(result, count, code, "    ");
                _ = result.AppendLine("        return __i;");
                _ = result.AppendLine("    }");
            }
            else
            {
                // Keep clamping to one copy per width. Duplicating both
                // wide loops exhausts the ARM64 JIT's native inlining budget.
                if (element is "byte" or "short" || _intProducts > 0)
                    EmitFour(result, count, code, "");
                EmitLoop(result, count, code, "");
            }

            _ = result.AppendLine("}");
        }

        if (_version > 8)
            _ = result.AppendLine("#endif");
        return result.ToString();
    }

    // Look through the wrapper of the stored value only. A nested add in
    // a more expensive expression should retain the ordinary stream policy.
    private bool IsOffset(ExpressionSyntax e) => e switch
    {
        ParenthesizedExpressionSyntax p => IsOffset(p.Expression),
        MemberAccessExpressionSyntax { Name.Identifier.Text: "V" } v => IsOffset(v.Expression),
        BinaryExpressionSyntax { OperatorToken.Text: "+", Left: var x, Right: var y }
            => (IsFloatLoad(x) && IsBroadcast(y)) || (IsBroadcast(x) && IsFloatLoad(y)),
        _ => false
    };

    private static bool IsFloatLoad(ExpressionSyntax e)
        => e is ObjectCreationExpressionSyntax { ArgumentList.Arguments: { Count: 1 } args } &&
            args[0].Expression is InvocationExpressionSyntax call && call.Expression.ToString() == Numerics + ".LoadUnsafe";

    private bool IsBroadcast(ExpressionSyntax e) => e switch
    {
        IdentifierNameSyntax id => plan.Broadcasts.ContainsKey(id.Identifier.Text),
        ObjectCreationExpressionSyntax { ArgumentList.Arguments: { Count: 1 } args } => Scalar(args[0].Expression),
        _ => false
    };

    private static void EmitFour(StringBuilder result, string count, string code, string indent)
    {
        _ = result.AppendLine($"{indent}    for (; __i <= __end - 4 * {count}; __i += 4 * {count})");
        _ = result.AppendLine($"{indent}    {{");
        string body = SpmdGenerator.Reindent(code, indent.Length + 12);
        for (int k = 0; k < 4; k++)
        {
            _ = result.AppendLine($"{indent}        {{");
            string offset = $"((nuint)(uint)__i + {k} * (nuint){count})";
            _ = result.Append(body.Replace("(uint)__i", offset));
            _ = result.AppendLine($"{indent}        }}");
        }

        _ = result.AppendLine($"{indent}    }}");
    }

    private static void EmitLoop(StringBuilder result, string count, string code, string indent)
    {
        _ = result.AppendLine($"{indent}    for (; __i <= __end - {count}; __i += {count})");
        _ = result.AppendLine($"{indent}    {{");
        _ = result.Append(SpmdGenerator.Reindent(code, indent.Length + 8));
        _ = result.AppendLine($"{indent}    }}");
    }

    private string? Value(ExpressionSyntax e)
    {
        const string V = Fixed + "WIDTH";
        switch (e)
        {
            case ParenthesizedExpressionSyntax p:
                return Value(p.Expression);
            case MemberAccessExpressionSyntax { Name.Identifier.Text: "V" } member:
                return Value(member.Expression);
            case IdentifierNameSyntax id:
                if (_locals.Contains(id.Identifier.Text))
                    return id.Identifier.Text;
                if (plan.Broadcasts.TryGetValue(id.Identifier.Text, out var b) && b.Type == wrapper)
                    return $"{V}.Create<{element}>({b.Value})";
                return null;
            case ObjectCreationExpressionSyntax creation when creation.Type.ToString() == wrapper &&
                creation.ArgumentList?.Arguments.Count == 1:
                var arg = creation.ArgumentList.Arguments[0].Expression;
                if (arg is InvocationExpressionSyntax)
                    return Value(arg);
                return Scalar(arg) ? $"{V}.Create<{element}>({arg})" : null;
            case PrefixUnaryExpressionSyntax unary when unary.OperatorToken.Text is "-" or "~" &&
                Value(unary.Operand) is { } operand:
                return $"({unary.OperatorToken.Text}{operand})";
            case BinaryExpressionSyntax bin when Value(bin.Left) is { } left:
                string op = bin.OperatorToken.Text;
                if (op is "<<" or ">>" or ">>>" && bin.Right is LiteralExpressionSyntax)
                    return $"({left} {op} {bin.Right})";
                if (Value(bin.Right) is not { } right)
                    return null;
                if (op == "*" && element is "int" or "uint")
                    _intProducts++;
                if (op is "+" or "-" or "*" or "&" or "|" or "^" || (op == "/" && element is "float" or "double"))
                    return $"({left} {op} {right})";
                string? comparison = op switch
                {
                    "<" => "LessThan",
                    ">" => "GreaterThan",
                    "<=" => "LessThanOrEqual",
                    ">=" => "GreaterThanOrEqual",
                    _ => null
                };
                return comparison == null ? null : $"{V}.{comparison}({left}, {right})";
            case InvocationExpressionSyntax call when call.Expression is MemberAccessExpressionSyntax method:
                string owner = method.Expression.ToString();
                string name = method.Name.Identifier.Text;
                var args = call.ArgumentList.Arguments;
                if (owner == Numerics && name == "LoadUnsafe" && args.Count == 2 &&
                    plan.Buffers.ContainsKey(args[0].Expression.ToString()) && args[1].Expression.ToString() == "(uint)__i")
                {
                    return $"{V}.LoadUnsafe{call.ArgumentList}";
                }

                string?[] values = [.. args.Select(a => Value(a.Expression))];
                if (values.Any(v => v == null))
                    return null;
                if (owner == "VectorMath" && name == "ClampOrdered" && values.Length == 3 && element == "float")
                {
                    _orderedClamp = true;
                    return $"global::IspcSharp.CompilerServices.SimdDispatch.ClampOrdered({string.Join(", ", values)})";
                }

                if (owner != wrapper && owner != Numerics && owner != "VectorMath")
                    return null;
                switch (name)
                {
                    case "ShiftLeftVariable" or "ShiftRightArithmeticVariable" or "ShiftRightLogicalVariable"
                        when owner == "VLong" && element == "long" && values.Length == 2:
                        // AVX-512 saturates oversized counts. C# uses only the low six bits.
                        _variableShifts = true;
                        if (name == "ShiftLeftVariable")
                            name = "ShiftLeftLogicalVariable";
                        string counts = $"{V}.AsUInt64({values[1]}) & {V}.Create(63UL)";
                        return $"global::System.Runtime.Intrinsics.X86.Avx512F.{name}({values[0]}, {counts})";
                    case "MulAdd":
                        _streamUpdate |= element == "float";
                        _version = System.Math.Max(_version, 9);
                        name = "MultiplyAddEstimate";
                        break;
                    case "AddSaturate" or "SubtractSaturate":
                        _streamUpdate |= element == "short" && name == "AddSaturate";
                        _version = 10;
                        break;
                    case "Select":
                        name = "ConditionalSelect";
                        break;
                    case "Eq":
                        name = "Equals";
                        break;
                    case "Min" or "Max":
                        if (element is "float" or "double")
                            _version = System.Math.Max(_version, 9);
                        break;
                    case "ConditionalSelect" or "GreaterThan" or "LessThan" or "LessThanOrEqual" or "GreaterThanOrEqual" or "Equals":
                    case "Abs" or "Sqrt" when element is "float" or "double":
                        break;
                    default:
                        return null;
                }

                return $"{V}.{name}({string.Join(", ", values)})";
            default:
                return null;
        }
    }

    private bool Scalar(ExpressionSyntax e) => e switch
    {
        LiteralExpressionSyntax => true,
        IdentifierNameSyntax id => parameters.Any(p => !p.IsBuffer && p.Name == id.Identifier.Text),
        CastExpressionSyntax cast => Scalar(cast.Expression),
        CheckedExpressionSyntax check => Scalar(check.Expression),
        _ => false
    };
}
