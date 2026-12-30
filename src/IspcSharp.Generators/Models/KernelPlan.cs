using System.Collections.Generic;
using System.Linq;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Microsoft.CodeAnalysis.Operations;

namespace IspcSharp.Generators.Models;

/// <summary>Value-only kernel IR shared by sequential SIMD, parallel SIMD and SPIR-V.
/// Statements are numbered before name qualification. Rewriting a name never
/// changes statement ordinals, including those in nested uniform scaffolds.</summary>
internal sealed record KernelPlan(string X, string Y, bool Is2D, bool Tiled, bool Compact, bool Simple,
    int Loop, int LoopCount, EquatableReadOnlyList<int> Lane, EquatableReadOnlyList<KernelParameter> Parameters,
    EquatableReadOnlyList<KeyValuePair<string, Kind>> Locals, EquatableReadOnlyList<ReductionInfo> Reductions,
    string? Cursor, string? Destination, KernelEffects Effects, RowDomain? Rows)
{
    public OrderedRange? Ordered { get; init; }
    public ManualPlan? Manual { get; init; }

    // Attach the qualified CPU syntax to the existing domain and statement
    // plan. No loop discovery, fusion or reduction recognition is repeated.
    internal KernelIr Project(MethodDeclarationSyntax method, IReadOnlyList<StatementSyntax>? statements = null)
    {
        statements ??= [.. method.Body!.DescendantNodes().OfType<StatementSyntax>()];
        var loop = (CommonForEachStatementSyntax)statements[Loop];
        var args = ((InvocationExpressionSyntax)loop.Expression).ArgumentList.Arguments;
        var body = Lane.Select(i => statements[i]).ToArray();
        var pre = new List<LocalDeclarationStatementSyntax>();
        var post = new List<StatementSyntax>();
        if (Simple)
        {
            var outer = method.Body!.Statements;
            int position = outer.IndexOf(loop);
            pre.AddRange(outer.Take(position).Cast<LocalDeclarationStatementSyntax>());
            post.AddRange(outer.Skip(position + LoopCount));
        }

        PackedFilter? filter = null;
        if (Cursor != null && Destination != null)
        {
            var branch = (IfStatementSyntax)body[0];
            var store = branch.Statement is BlockSyntax block ? block.Statements[0] : branch.Statement;
            var assignment = (AssignmentExpressionSyntax)((ExpressionStatementSyntax)store).Expression;
            filter = new(Cursor, Destination, branch.Condition, assignment.Right);
        }

        return new(this, loop, X, Y, !Is2D && args.Count == 2 ? args[0].ToString() : "0",
            Is2D ? "" : args[args.Count - 1].ToString(), Is2D ? args[0].ToString() : "",
            Is2D ? args[1].ToString() : "", args.Count == 4 ? args[2].ToString() : "64",
            args.Count == 4 ? args[3].ToString() : "64", Is2D, Tiled, Compact, Simple,
            pre, post, body)
        { Filter = filter };
    }

    internal static KernelEffects Analyze(MethodDeclarationSyntax method, SemanticModel model, CommonForEachStatementSyntax loop, string lane)
    {
        var modified = new HashSet<string>();
        var indirect = new HashSet<string>();
        var writes = new List<MemoryWrite>();
        if (model.GetOperation(method.Body!) is not { } body)
            return new(default, default);
        foreach (var op in body.DescendantsAndSelf())
        {
            if (op is IVariableDeclaratorOperation { Initializer.Value: { } value } local && Indirect(value))
                _ = indirect.Add(local.Symbol.Name);
            if (op is IAssignmentOperation { Target: ILocalReferenceOperation l })
                _ = modified.Add(l.Local.Name);
            if (op is IIncrementOrDecrementOperation { Target: ILocalReferenceOperation counter } &&
                !(op.Syntax.Parent is ForStatementSyntax step && step.Parent == method.Body && step.Statement.Span.Contains(loop.Span)))
            {
                _ = modified.Add(counter.Local.Name);
            }

            if (op is IAssignmentOperation
                {
                    Target: IArrayElementReferenceOperation
                    { ArrayReference: IParameterReferenceOperation p, Indices.Length: 1 } a
                })
            {
                var index = a.Indices[0];
                var kind = index is ILocalReferenceOperation i && i.Local.Name == lane ? IndexKind.Linear
                    : Indirect(index) ? IndexKind.Indirect : IndexKind.Other;
                writes.Add(new(p.Parameter.Ordinal, kind, index.Type?.SpecialType ?? SpecialType.None));
            }
        }

        return new(new([.. modified.OrderBy(x => x)]), new(writes));

        bool Indirect(IOperation expression) => expression.DescendantsAndSelf().Any(op =>
            op is IArrayElementReferenceOperation or IPropertyReferenceOperation { Property.IsIndexer: true } ||
            (op is ILocalReferenceOperation l && indirect.Contains(l.Local.Name)));
    }
}

// Keep the source kind for SIMD and the bound storage class for both
// backends, including aliased span types and user-defined element types.
internal sealed record KernelParameter(ParamKind PKind, bool IsBuffer)
{
    public static ITypeSymbol? BufferElement(ITypeSymbol t) => t switch
    {
        IArrayTypeSymbol { Rank: 1 or 2 } array => array.ElementType,
        INamedTypeSymbol { IsGenericType: true, Name: "Span" or "ReadOnlySpan" } span
            when span.ContainingNamespace.ToDisplayString() == "System" => span.TypeArguments[0],
        _ => null
    };
}

internal enum IndexKind { Linear, Indirect, Other }
internal sealed record MemoryWrite(int Parameter, IndexKind Index, SpecialType IndexType);
internal sealed record KernelEffects(EquatableReadOnlyList<string> Modified, EquatableReadOnlyList<MemoryWrite> Writes);

/// <summary>Proven zero-based, unit-step row loop with a rectangular lane domain.
/// A local initialized to row * width is a legal base for flattened accesses.</summary>
internal sealed record RowDomain(string Row, string Height, string Width, EquatableReadOnlyList<string> Bases)
{
    public static RowDomain? Match(MethodDeclarationSyntax method, CommonForEachStatementSyntax lane, SemanticModel model)
    {
        if (lane is not ForEachStatementSyntax || method.Body!.Statements.Count != 1 ||
            method.Body.Statements[0] is not ForStatementSyntax { Statement: BlockSyntax block } outer ||
            block.Statements.LastOrDefault() != lane || block.Statements.Take(block.Statements.Count - 1)
                .Any(s => s is not LocalDeclarationStatementSyntax) ||
            outer.Declaration is not { Variables.Count: 1 } declaration ||
            declaration.Variables[0].Initializer?.Value is not LiteralExpressionSyntax { Token.Value: 0 } ||
            outer.Condition is not BinaryExpressionSyntax { OperatorToken.Text: "<", Right: IdentifierNameSyntax limit } test ||
            outer.Incrementors.Count != 1 || outer.Incrementors[0] is not PostfixUnaryExpressionSyntax { OperatorToken.Text: "++" } step ||
            lane.Expression is not InvocationExpressionSyntax { ArgumentList.Arguments.Count: 1 } range ||
            range.ArgumentList.Arguments[0].Expression is not IdentifierNameSyntax width ||
            model.GetSymbolInfo(limit).Symbol is not IParameterSymbol { Type.SpecialType: SpecialType.System_Int32 } ||
            model.GetSymbolInfo(width).Symbol is not IParameterSymbol { Type.SpecialType: SpecialType.System_Int32 })
        {
            return null;
        }

        string row = declaration.Variables[0].Identifier.Text;
        if (test.Left.ToString() != row || step.Operand.ToString() != row || declaration.Type.ToString() != "int")
            return null;
        var bases = new List<string>();
        foreach (var local in block.Statements.OfType<LocalDeclarationStatementSyntax>().SelectMany(s => s.Declaration.Variables))
        {
            if (local.Initializer?.Value is BinaryExpressionSyntax { OperatorToken.Text: "*" } mul &&
                mul.Left.ToString() == row && mul.Right.ToString() == width.ToString())
            {
                bases.Add(local.Identifier.Text);
            }
        }

        return new(row, limit.Identifier.ValueText, width.Identifier.ValueText, new(bases));
    }
}
