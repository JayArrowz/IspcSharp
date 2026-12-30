using System.Collections.Generic;
using System.Linq;
using IspcSharp.Generators.Exceptions;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;

namespace IspcSharp.Generators.Models;

/// <summary>Backend-independent iteration domain, uniform scaffold and lane body.
/// Built per emission so Roslyn nodes never enter the incremental cache.</summary>
internal sealed record KernelIr(KernelPlan Plan, SyntaxNode Domain, string X, string Y, string Start,
    string End, string Width, string Height, string TileWidth, string TileHeight,
    bool Is2D, bool Tiled, bool Compact, bool Simple, List<LocalDeclarationStatementSyntax> Prologue,
    List<StatementSyntax> Epilogue, StatementSyntax[] Statements)
{
    public CommonForEachStatementSyntax Loop => (CommonForEachStatementSyntax)Domain;
    public ExpressionSyntax Entry => Domain is InvocationExpressionSyntax call ? call : Loop.Expression;
    public SyntaxList<StatementSyntax> Body => Plan.LoopCount == 1 && Loop.Statement is BlockSyntax block
        ? block.Statements : LaneList(Statements);

    private static SyntaxList<StatementSyntax> LaneList(StatementSyntax[] statements)
        => statements.Length == 1 ? SyntaxFactory.SingletonList(statements[0]) : SyntaxFactory.List(statements);
    public PackedFilter? Filter { get; init; }

    // Fusion is legal when every memory access uses the same lane and the
    // domains are identical. Keep scalar scaffolds and reductions out of it.
    private static bool CanFuse(MethodDeclarationSyntax method, List<CommonForEachStatementSyntax> loops)
    {
        if (method.Body!.Statements.Count != loops.Count || loops[0] is not ForEachStatementSyntax first ||
            first.Expression is not InvocationExpressionSyntax call ||
            call.ArgumentList.Arguments.Any(a => a.Expression is not IdentifierNameSyntax))
        {
            return false;
        }

        // Separate Span slices can overlap at different offsets even when
        // their source indices match. Array parameters cannot represent slices.
        var arrays = method.ParameterList.Parameters.Where(p => p.Type is ArrayTypeSyntax)
            .Select(p => p.Identifier.Text).ToList();
        foreach (var loop in loops)
        {
            if (loop is not ForEachStatementSyntax lane || lane.Identifier.Text != first.Identifier.Text ||
                !SyntaxFactory.AreEquivalent(first.Expression, lane.Expression) ||
                loop.Statement is not ExpressionStatementSyntax
                {
                    Expression: AssignmentExpressionSyntax
                    { Left: ElementAccessExpressionSyntax, OperatorToken.Text: "=" }
                })
            {
                return false;
            }

            foreach (var node in lane.Statement.DescendantNodes())
            {
                if (node is ElementAccessExpressionSyntax e && (e.Expression is not IdentifierNameSyntax buffer ||
                    !arrays.Contains(buffer.Identifier.Text) ||
                    e.ArgumentList.Arguments.Count != 1 || e.ArgumentList.Arguments[0].Expression.ToString() != first.Identifier.Text))
                {
                    return false;
                }

                if (node is InvocationExpressionSyntax or MemberAccessExpressionSyntax or PostfixUnaryExpressionSyntax or
                    PrefixUnaryExpressionSyntax { OperatorToken.Text: "++" or "--" } or
                    AssignmentExpressionSyntax { Parent: not ExpressionStatementSyntax })
                {
                    return false;
                }
            }
        }

        return true;
    }

    public static KernelIr? Lower(MethodDeclarationSyntax method, SemanticModel model)
    {
        if (ManualPlan.Lower(method, model) is { } manual)
            return manual;
        if (method.Body == null)
            return null;

        // Find the single Spmd.Range* loop, it may be nested inside uniform control flow
        // (a for/while/if scaffold), as in FFT stages or a matmul's row/col loops.
        var spmdForeaches = method.Body.DescendantNodes().OfType<CommonForEachStatementSyntax>()
            .Where(f => f.Expression is InvocationExpressionSyntax inv && IsSpmdRangeCallee(inv))
            .ToList();
        if (spmdForeaches.Count == 0)
        {
            return null;
        }

        if (spmdForeaches.Count > 1 && !CanFuse(method, spmdForeaches))
        {
            throw new UnsupportedConstructException(
                "more than one Spmd.Range loop in a kernel (split into separate [Spmd] methods)",
                spmdForeaches[1].GetLocation());
        }

        var fe = spmdForeaches[0];
        var rangeCall = (InvocationExpressionSyntax)fe.Expression;

        // Simple shape: foreach at the method-body top level, preceded only by local decls.
        // Anything else (foreach nested in for/while/if) is the "scaffold" shape.
        bool simpleShape = fe.Parent == method.Body &&
            method.Body.Statements.TakeWhile(s => s != fe).All(s => s is LocalDeclarationStatementSyntax);

        var pre = simpleShape ? method.Body.Statements.TakeWhile(s => s != fe)
            .Cast<LocalDeclarationStatementSyntax>().ToList() : [];

        string rangeCallee = rangeCall.Expression.ToString().Replace(" ", "");
        string loopVar, rowVar = "";
        bool is2D, isTiled = false;
        bool compact = rangeCallee is "Spmd.Range2DCompact" or "IspcSharp.Spmd.Range2DCompact";

        if (fe is ForEachStatementSyntax fe1 &&
            rangeCallee is "Spmd.Range" or "IspcSharp.Spmd.Range" &&
            rangeCall.ArgumentList.Arguments.Count is 1 or 2)
        {
            is2D = false;
            loopVar = fe1.Identifier.Text;
        }
        else if (fe is ForEachVariableStatementSyntax fe2 &&
                 (((compact || rangeCallee is "Spmd.Range2D" or "IspcSharp.Spmd.Range2D") &&
                  rangeCall.ArgumentList.Arguments.Count == 2)
                  ||
                  (rangeCallee is "Spmd.Range2DTiled" or "IspcSharp.Spmd.Range2DTiled" &&
                  rangeCall.ArgumentList.Arguments.Count is 2 or 4)) &&
                 fe2.Variable is DeclarationExpressionSyntax
                 {
                     Designation: ParenthesizedVariableDesignationSyntax { Variables.Count: 2 } pvd
                 } &&
                 pvd.Variables[0] is SingleVariableDesignationSyntax xd &&
                 pvd.Variables[1] is SingleVariableDesignationSyntax yd)
        {
            // foreach (var (x, y) in Spmd.Range2D[Tiled](width, height[, tileW, tileH])):
            // x is the gang (lane) variable along rows; y is a uniform row index.
            is2D = true;
            isTiled = rangeCallee.EndsWith("Tiled");
            loopVar = xd.Identifier.Text;
            rowVar = yd.Identifier.Text;
        }
        else
        {
            return null;
        }

        if (simpleShape && !is2D && spmdForeaches.Count == 1 && fe is ForEachStatementSyntax range &&
            OrderedRange.Bind(method, range, model) is { } ordered)
        {
            var signature = model.GetDeclaredSymbol(method)!.Parameters.Select(p =>
                new KernelParameter(Classify(p.Type.ToDisplayString()), KernelParameter.BufferElement(p.Type) != null));
            var orderedPlan = new KernelPlan(loopVar, "", false, false, false, true, 0, 1, default,
                new([.. signature]), default, default, null, null, new(default, default), null)
            { Ordered = ordered };
            return new(orderedPlan, fe, loopVar, "", "0", "", "", "", "", "", false, false, false, true, pre, [], []);
        }

        var lane = spmdForeaches.SelectMany(f => f.Statement is BlockSyntax block
            ? block.Statements : SyntaxFactory.SingletonList(f.Statement)).ToArray();
        var body = fe.Statement is BlockSyntax b ? b.Statements : LaneList(lane);
        var parameters = method.ParameterList.Parameters.Select(p =>
        {
            string type = p.Type?.ToString() ?? "";
            return new ParamInfo(p.Identifier.Text, Classify(type.Replace(" ", "")), type);
        }).ToList();
        // In-scope uniform locals + candidate reduction accumulators. Simple shape: the
        // pre-loop local declarations. Scaffold shape: every local/for-variable declared
        // outside the foreach body (loop counters, lengths, accumulators declared before it).
        var preLocals = new Dictionary<string, Kind>();
        if (simpleShape)
        {
            foreach (var d in pre)
            {
                string t = d.Declaration.Type.ToString();
                var k = t switch
                {
                    "float" => Kind.F,
                    "int" => Kind.I,
                    "double" => Kind.D,
                    "long" => Kind.L,
                    "byte" or "sbyte" or "short" or "ushort" => Kind.I,
                    _ => throw new UnsupportedConstructException($"pre-loop local of type '{t}' (only float/int/double/long/byte/short)", d.GetLocation()),
                };
                foreach (var v in d.Declaration.Variables)
                    preLocals[v.Identifier.Text] = k;
            }
        }
        else
        {
            foreach (var kv in CollectScaffoldUniforms(fe, method.Body))
                preLocals[kv.Key] = kv.Value;
        }

        // The 2D row variable is a uniform int inside the body.
        if (is2D)
            preLocals[rowVar] = Kind.I;

        var reductions = KernelIr.FindReductions(body, preLocals);
        if (is2D)
            _ = reductions.RemoveAll(r => r.Name == rowVar);

        var filter = simpleShape && !is2D ? PackedFilter.Match(body, parameters, pre) : null;
        var statements = method.Body.DescendantNodes().OfType<StatementSyntax>().ToList();
        var bindings = method.ParameterList.Parameters.Select((p, i) => new KernelParameter(parameters[i].PKind,
            model.GetDeclaredSymbol(p) is { } symbol && KernelParameter.BufferElement(symbol.Type) != null));
        var plan = new KernelPlan(loopVar, rowVar, is2D, isTiled, compact, simpleShape,
            statements.IndexOf(fe), spmdForeaches.Count, new([.. lane.Select(s => statements.IndexOf(s))]), new([.. bindings]),
            new([.. preLocals]), new(reductions), filter?.Cursor, filter?.Output,
            KernelPlan.Analyze(method, model, fe, loopVar), simpleShape ? null : RowDomain.Match(method, fe, model));
        return plan.Project(method, statements);
    }

    /// <summary>
    /// Every uniform local / for-loop variable declared OUTSIDE the foreach body: loop
    /// counters, lengths (e.g. 'int n = a.Length'), and reduction accumulators declared
    /// just before the loop. These become the foreach's visible uniforms.
    /// </summary>
    private static Dictionary<string, Kind> CollectScaffoldUniforms(CommonForEachStatementSyntax fe, BlockSyntax methodBody)
    {
        var result = new Dictionary<string, Kind>();
        var feBody = fe.Statement;
        foreach (var vd in methodBody.DescendantNodes().OfType<VariableDeclaratorSyntax>())
        {
            if (feBody.Span.Contains(vd.Span))
                continue;             // declared inside the loop body
            if (vd.Parent is not VariableDeclarationSyntax decl)
                continue;
            Kind? k = decl.Type.ToString() switch
            {
                "int" => Kind.I,
                "float" => Kind.F,
                "double" => Kind.D,
                "long" => Kind.L,
                "byte" or "sbyte" or "short" or "ushort" => Kind.I,
                _ => null,
            };
            if (k is { } kind)
                result[vd.Identifier.Text] = kind;
        }

        return result;
    }

    private static bool IsSpmdRangeCallee(InvocationExpressionSyntax inv)
    {
        string c = inv.Expression.ToString().Replace(" ", "");
        return c is "Spmd.Range" or "IspcSharp.Spmd.Range"
            or "Spmd.Range2D" or "IspcSharp.Spmd.Range2D"
            or "Spmd.Range2DCompact" or "IspcSharp.Spmd.Range2DCompact"
            or "Spmd.Range2DTiled" or "IspcSharp.Spmd.Range2DTiled";
    }

    /// <summary>
    /// Classify an index expression as affine-in-lane with unit stride: exactly one additive
    /// term is the loop variable or an affine-in-lane local, and every other term is uniform.
    /// Yields the uniform base offset ("0" when there is none). Used for both contiguous
    /// buffer access and to propagate affine-ness through 'int odd = even + half'.
    /// </summary>
    internal static bool TryClassifyAffine(ExpressionSyntax e, string lane,
        IReadOnlyDictionary<string, string>? aliases, System.Func<ExpressionSyntax, bool> uniform, out string offset)
    {
        offset = "0";
        var terms = new List<(ExpressionSyntax Expr, bool Negative)>();
        FlattenAdditive(e, terms, negative: false);

        var uniformParts = new List<string>();
        int unitStride = 0;
        foreach (var (t, negative) in terms)
        {
            var tt = Unparen(t);
            if (tt is IdentifierNameSyntax lv && lv.Identifier.Text == lane)
            {
                if (negative)
                    return false;   // 'u - i' walks backwards: stride -1, not a contiguous gang
                unitStride++;
                continue;
            }

            if (tt is IdentifierNameSyntax al && aliases != null && aliases.TryGetValue(al.Identifier.Text, out string? innerOff))
            {
                if (negative)
                    return false;
                unitStride++;
                if (innerOff != "0")
                    uniformParts.Add(innerOff.Contains(' ') ? $"({innerOff})" : innerOff);
                continue;
            }

            if (uniform(tt))
            {
                // A subtracted uniform term ('i - 1', 'i - half') is just a negative offset.
                // Anything but a simple operand is parenthesized so joining the terms with '+'
                // can't regroup it ('i + k + (a << 1)' must not become 'k + a << 1').
                bool simple = tt is IdentifierNameSyntax or LiteralExpressionSyntax or MemberAccessExpressionSyntax
                    or InvocationExpressionSyntax or ElementAccessExpressionSyntax;
                string part = simple ? tt.ToString() : $"({tt})";
                uniformParts.Add(negative ? $"-{part}" : part);
                continue;
            }

            return false;   // a lane-varying term that isn't unit-stride → not contiguous
        }

        if (unitStride != 1)
            return false;

        offset = uniformParts.Count == 0 ? "0" : string.Join(" + ", uniformParts);
        return true;
    }

    /// <summary>
    /// Split an index expression into its signed additive terms: 'i + a - (b - c)' yields
    /// +i, +a, -b, +c.
    /// </summary>
    private static void FlattenAdditive(ExpressionSyntax e, List<(ExpressionSyntax Expr, bool Negative)> terms, bool negative)
    {
        e = Unparen(e);
        if (e is BinaryExpressionSyntax { OperatorToken.Text: "+" or "-" } b)
        {
            FlattenAdditive(b.Left, terms, negative);
            FlattenAdditive(b.Right, terms, b.OperatorToken.Text == "-" ? !negative : negative);
        }
        else
        {
            terms.Add((e, negative));
        }
    }

    private static ExpressionSyntax Unparen(ExpressionSyntax e)
        => e is ParenthesizedExpressionSyntax p ? Unparen(p.Expression) : e;

    public static ParamKind Classify(string t) => t switch
    {
        "float[]" => ParamKind.FloatArray,
        "Span<float>" or "System.Span<float>" => ParamKind.FloatSpan,
        "ReadOnlySpan<float>" or "System.ReadOnlySpan<float>" => ParamKind.FloatReadOnlySpan,
        "int[]" => ParamKind.IntArray,
        "Span<int>" or "System.Span<int>" => ParamKind.IntSpan,
        "ReadOnlySpan<int>" or "System.ReadOnlySpan<int>" => ParamKind.IntReadOnlySpan,
        "double[]" => ParamKind.DoubleArray,
        "Span<double>" or "System.Span<double>" => ParamKind.DoubleSpan,
        "ReadOnlySpan<double>" or "System.ReadOnlySpan<double>" => ParamKind.DoubleReadOnlySpan,
        "long[]" => ParamKind.LongArray,
        "Span<long>" or "System.Span<long>" => ParamKind.LongSpan,
        "ReadOnlySpan<long>" or "System.ReadOnlySpan<long>" => ParamKind.LongReadOnlySpan,
        "Half[]" or "System.Half[]" => ParamKind.HalfArray,
        "Span<Half>" or "System.Span<Half>" or "Span<System.Half>" or "System.Span<System.Half>" => ParamKind.HalfSpan,
        "ReadOnlySpan<Half>" or "System.ReadOnlySpan<Half>" or "ReadOnlySpan<System.Half>" or "System.ReadOnlySpan<System.Half>" => ParamKind.HalfReadOnlySpan,
        "uint[]" or "ulong[]" or "ushort[]" => ParamKind.UnsignedArray,
        "Span<uint>" or "System.Span<uint>" or "Span<ulong>" or "System.Span<ulong>" or "Span<ushort>" or "System.Span<ushort>" => ParamKind.UnsignedSpan,
        "ReadOnlySpan<uint>" or "System.ReadOnlySpan<uint>" or "ReadOnlySpan<ulong>" or "System.ReadOnlySpan<ulong>" or "ReadOnlySpan<ushort>" or "System.ReadOnlySpan<ushort>" => ParamKind.UnsignedReadOnlySpan,
        "uint" or "ushort" or "ulong" => ParamKind.UniformUnsigned,
        "byte[]" => ParamKind.ByteArray,
        "Span<byte>" or "System.Span<byte>" => ParamKind.ByteSpan,
        "ReadOnlySpan<byte>" or "System.ReadOnlySpan<byte>" => ParamKind.ByteReadOnlySpan,
        "short[]" => ParamKind.ShortArray,
        "Span<short>" or "System.Span<short>" => ParamKind.ShortSpan,
        "ReadOnlySpan<short>" or "System.ReadOnlySpan<short>" => ParamKind.ShortReadOnlySpan,
        "float[,]" => ParamKind.FloatArray2D,
        "int[,]" => ParamKind.IntArray2D,
        "double[,]" => ParamKind.DoubleArray2D,
        "long[,]" => ParamKind.LongArray2D,
        "float" => ParamKind.UniformFloat,
        "int" => ParamKind.UniformInt,
        "double" => ParamKind.UniformDouble,
        "long" => ParamKind.UniformLong,
        "byte" => ParamKind.UniformByte,
        "short" => ParamKind.UniformShort,
        _ => ParamKind.Unsupported,
    };

    /// <summary>
    /// A reduction is a pre-loop local that appears in the loop body ONLY as
    /// 'name += expr;' (reduce_add), 'name = Math.Min(name, expr);' (reduce_min),
    /// or 'name = Math.Max(name, expr);' (reduce_max), one operator per variable.
    /// </summary>
    internal static List<ReductionInfo> FindReductions(SyntaxList<StatementSyntax> body, Dictionary<string, Kind> preLocals)
    {
        var result = new List<ReductionInfo>();
        foreach (var kv in preLocals)
        {
            ReduceOp? op = null;
            bool mixedOps = false, otherUse = false;

            void Record(ReduceOp seen)
            {
                if (op is { } prev && prev != seen)
                    mixedOps = true;
                op = seen;
            }

            foreach (var st in body)
            {
                foreach (var node in st.DescendantNodesAndSelf().OfType<IdentifierNameSyntax>()
                                       .Where(id => id.Identifier.Text == kv.Key))
                {
                    if (node.Parent is AssignmentExpressionSyntax a && a.Left == node)
                    {
                        if (a.OperatorToken.Text == "+=")
                        {
                            Record(ReduceOp.Add);
                            continue;
                        }

                        if (a.OperatorToken.Text == "=" &&
                            IsMinMaxSelfCall(a.Right, kv.Key, out var mm))
                        {
                            Record(mm);
                            continue;
                        }

                        otherUse = true;
                    }
                    // The accumulator occurrence inside its own Min/Max call
                    // ('name = Math.Min(>name<, expr)') is part of the accumulation.
                    else if (!IsAccumulatorArgOfMinMaxSelfAssign(node, kv.Key))
                    {
                        otherUse = true;
                    }
                }
            }

            if (mixedOps)
            {
                throw new UnsupportedConstructException(
                    $"reduction variable '{kv.Key}' mixes accumulation operators (use only one of '+=', 'Math.Min', 'Math.Max')");
            }

            if (op != null && otherUse)
            {
                throw new UnsupportedConstructException(
                    $"reduction variable '{kv.Key}' is also read inside the loop (accumulators may only appear as '{kv.Key} += ...', '{kv.Key} = Math.Min({kv.Key}, ...)', or '{kv.Key} = Math.Max({kv.Key}, ...)')");
            }

            if (op is { } found)
                result.Add(new ReductionInfo { Name = kv.Key, LaneKind = kv.Value, Op = found });
        }

        return result;
    }

    /// <summary>
    /// Matches 'Math.Min(name, expr)' / 'Math.Max(expr, name)' (Math or MathF, exactly one arg is the bare accumulator).
    /// </summary>
    internal static bool IsMinMaxSelfCall(ExpressionSyntax rhs, string name, out ReduceOp op)
    {
        op = ReduceOp.Add;
        if (rhs is not InvocationExpressionSyntax inv ||
            inv.ArgumentList.Arguments.Count != 2)
        {
            return false;
        }

        switch (inv.Expression.ToString().Replace(" ", ""))
        {
            case "Math.Min" or "MathF.Min":
                op = ReduceOp.Min;
                break;
            case "Math.Max" or "MathF.Max":
                op = ReduceOp.Max;
                break;
            default:
                return false;
        }

        int selfArgs = inv.ArgumentList.Arguments.Count(arg =>
            arg.Expression is IdentifierNameSyntax id && id.Identifier.Text == name);
        return selfArgs == 1;
    }

    private static bool IsAccumulatorArgOfMinMaxSelfAssign(IdentifierNameSyntax node, string name)
    {
        return node.Parent is ArgumentSyntax { Parent: ArgumentListSyntax { Parent: InvocationExpressionSyntax inv } } &&
               inv.Parent is AssignmentExpressionSyntax asg &&
               asg.OperatorToken.Text == "=" &&
               asg.Left is IdentifierNameSyntax lhs && lhs.Identifier.Text == name &&
               IsMinMaxSelfCall(inv, name, out _);
    }
}
