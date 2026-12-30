using System.Collections.Generic;
using System.Linq;
using IspcSharp.Generators.Exceptions;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Microsoft.CodeAnalysis.Operations;

namespace IspcSharp.Generators.Models;

// A bit plane represents the value of a scalar predicate at consecutive
// iterations. A scan reference retains which side of the assignment was read.
internal abstract record Plane;
internal sealed record Comparison(string Operator, int Constant) : Plane;
internal sealed record Logic(string Operator, Plane Left, Plane? Right = null) : Plane;
internal sealed record State(int Id, bool Inclusive) : Plane;
internal sealed record ScanStep(int Id, bool Alternating, Plane Predicate);

internal sealed record OrderedRange(string Element, bool Limit, bool Stop, bool Parallel,
    EquatableReadOnlyList<ScanStep> Steps, Plane? Condition, Expansion? Expand)
{
    internal static ExpressionSyntax Strip(ExpressionSyntax e)
    {
        while (e is ParenthesizedExpressionSyntax p)
            e = p.Expression;
        return e;
    }

    internal static StatementSyntax Single(StatementSyntax s)
        => s is BlockSyntax { Statements.Count: 1 } block ? block.Statements[0] : s;

    internal static bool Index(ExpressionSyntax e, string buffer, string index)
        => e is ElementAccessExpressionSyntax { Expression: IdentifierNameSyntax b, ArgumentList.Arguments.Count: 1 } read &&
           b.Identifier.Text == buffer && Strip(read.ArgumentList.Arguments[0].Expression) is IdentifierNameSyntax id &&
           id.Identifier.Text == index;

    internal static ExpressionSyntax? Append(StatementSyntax s, string buffer, string cursor)
        => Single(s) is ExpressionStatementSyntax
        {
            Expression: AssignmentExpressionSyntax
            {
                OperatorToken.Text: "=", Right: var value,
                Left: ElementAccessExpressionSyntax { Expression: IdentifierNameSyntax b, ArgumentList.Arguments.Count: 1 } store
            }
        } && b.Identifier.Text == buffer && store.ArgumentList.Arguments[0].Expression is PostfixUnaryExpressionSyntax
        { OperatorToken.Text: "++", Operand: IdentifierNameSyntax pos } && pos.Identifier.Text == cursor ? value : null;

    public static OrderedRange? Bind(MethodDeclarationSyntax method, ForEachStatementSyntax loop, SemanticModel model)
    {
        var outer = method.Body!.Statements;
        if (outer.Count < 3 || outer[outer.Count - 2] != loop ||
            outer.Last() is not ReturnStatementSyntax { Expression: IdentifierNameSyntax result } ||
            model.GetDeclaredSymbol(method) is not IMethodSymbol { IsStatic: true, ReturnType.SpecialType: SpecialType.System_Int32 } symbol ||
            symbol.Parameters.Length is < 2 or > 3 || symbol.Parameters.Any(p => p.RefKind != RefKind.None) ||
            model.GetOperation(loop.Expression) is not IInvocationOperation { Arguments.Length: 1 } range ||
            range.TargetMethod.ContainingType.ToDisplayString() != "IspcSharp.Spmd")
        {
            return null;
        }

        var args = symbol.Parameters;
        string input = method.ParameterList.Parameters[0].Identifier.Text;
        string output = method.ParameterList.Parameters[1].Identifier.Text;
        string cursor = result.Identifier.Text, index = loop.Identifier.Text;
        string? element = KernelParameter.BufferElement(args[0].Type)?.ToDisplayString();
        if (element == null || KernelParameter.BufferElement(args[1].Type)?.SpecialType != SpecialType.System_Byte)
            return null;
        bool limit = args.Length == 3 && args[2].Type.SpecialType == SpecialType.System_Int32;
        if (limit ? range.Arguments[0].Value is not IParameterReferenceOperation { Parameter.Ordinal: 2 } :
            range.Arguments[0].Value is not IPropertyReferenceOperation { Property.Name: "Length", Instance: IParameterReferenceOperation { Parameter.Ordinal: 0 } })
        {
            return null;
        }

        var locals = new Dictionary<string, Plane>();
        var names = new Dictionary<string, int>();
        bool found = false;
        foreach (var st in outer.Take(outer.Count - 2).Cast<LocalDeclarationStatementSyntax>())
        {
            foreach (var v in st.Declaration.Variables)
            {
                string name = v.Identifier.Text;
                if (v.Initializer?.Value is not LiteralExpressionSyntax lit || model.GetDeclaredSymbol(v) is not ILocalSymbol sym)
                    return null;
                if (name == cursor && sym.Type.SpecialType == SpecialType.System_Int32 && lit.Token.Value is 0)
                {
                    found = true;
                }
                else if (sym.Type.SpecialType == SpecialType.System_Boolean && lit.Token.Value is false)
                {
                    names.Add(name, names.Count);
                    locals.Add(name, new State(names[name], false));
                }
                else
                {
                    return null;
                }
            }
        }

        if (!found || loop.Statement is not BlockSyntax block || block.Statements.Count < 2)
            return null;
        var body = block.Statements;
        if (element is "int" or "uint" or "long" or "ulong" && !limit && args.Length == 3 &&
            names.Count == 0 && KernelParameter.BufferElement(args[2].Type)?.SpecialType == SpecialType.System_Int32)
        {
            var exp = Expansion.Bind(body, model, input, output, index, cursor, method.ParameterList.Parameters[2].Identifier.Text);
            return exp == null ? null : new(element, false, false, false, default, null, exp);
        }

        if (element is not ("byte" or "short") || args.Length != (limit ? 3 : 2))
            return null;
        bool stop = body[body.Count - 2] is IfStatementSyntax { Else: null } guard && Single(guard.Statement) is BreakStatementSyntax;
        if (!stop && names.Count == 0)
            return null; // Leave independent conditional stores to PackedFilter.
        if (stop ? names.Count != 0 : element != "byte")
            return null;
        bool parallel = !stop && !symbol.GetAttributes().Where(a => a.AttributeClass?.ToDisplayString() == "IspcSharp.SpmdAttribute")
            .SelectMany(a => a.NamedArguments).Any(a => a.Key == "GenerateParallel" && a.Value.Value is false);
        string? alias = null;
        bool Input(ExpressionSyntax e) => Index(e, input, index) || (e is IdentifierNameSyntax id && id.Identifier.Text == alias);
        int? Constant(ExpressionSyntax expr) => model.GetConstantValue(expr).Value switch
        {
            int n => n,
            byte b => b,
            short s => s,
            char c => c,
            _ => null
        };
        Plane Predicate(ExpressionSyntax expr)
        {
            var e = Strip(expr);
            if (e is IdentifierNameSyntax id && locals.TryGetValue(id.Identifier.Text, out var known))
                return known;
            if (e is PrefixUnaryExpressionSyntax { OperatorToken.Text: "!" } unary)
                return new Logic("~", Predicate(unary.Operand));
            if (e is BinaryExpressionSyntax binary)
            {
                string op = binary.OperatorToken.Text;
                if (op is "&" or "&&" or "|" or "||" or "^")
                    return new Logic(op.Substring(0, 1), Predicate(binary.Left), Predicate(binary.Right));
                if (op is "==" or "!=" or "<" or ">" or "<=" or ">=" && Input(Strip(binary.Left)) &&
                    Constant(binary.Right) is int c &&
                    (element == "byte" ? c is >= 0 and <= 255 : c is >= short.MinValue and <= short.MaxValue))
                {
                    return new Comparison(op, c);
                }
            }

            throw new UnsupportedConstructException("ordered predicates require comparisons with in-range constants and boolean operations", expr.GetLocation());
        }

        var steps = new List<ScanStep>();
        int end = body.Count - (stop ? 2 : 1);
        for (int i = 0; i < end; i++)
        {
            if (body[i] is LocalDeclarationStatementSyntax { Declaration.Variables.Count: 1 } decl &&
                decl.Declaration.Variables[0] is { Initializer.Value: var init } local)
            {
                string name = local.Identifier.Text;
                if (Index(init, input, index) && alias == null && model.GetDeclaredSymbol(local) is ILocalSymbol inputLocal &&
                    inputLocal.Type.ToDisplayString() == element)
                {
                    alias = name;
                }
                else
                {
                    locals.Add(name, Predicate(init));
                }

                continue;
            }

            if (body[i] is not ExpressionStatementSyntax
                {
                    Expression: AssignmentExpressionSyntax
                    { Left: IdentifierNameSyntax target } a
                } || !names.TryGetValue(target.Identifier.Text, out int slot) ||
                locals[target.Identifier.Text] is not State { Inclusive: false })
            {
                return null;
            }

            var rhs = Predicate(a.Right);
            if (a.OperatorToken.Text == "^=" && !Depends(rhs, slot))
            {
                steps.Add(new(slot, false, rhs));
            }
            else if (a.OperatorToken.Text == "=" && rhs is Logic { Operator: "&", Right: Logic { Operator: "~", Left: State prior } } gate &&
                prior.Id == slot && !HasState(gate.Left))
            {
                steps.Add(new(slot, true, gate.Left));
            }
            else
            {
                return null;
            }

            locals[target.Identifier.Text] = new State(slot, true);
        }

        if (steps.Count != names.Count || steps.Count(s => !s.Alternating) > 1 || steps.Count > 8 ||
            body[end] is not IfStatementSyntax { Else: null } branch ||
            Append(stop ? body.Last() : branch.Statement, output, cursor) is not { } value)
        {
            return null;
        }

        if (element == "short")
        {
            if (value is not CastExpressionSyntax cast || cast.Type.ToString() != "byte" ||
                model.GetOperation(cast) is not IConversionOperation { IsChecked: false })
            {
                return null;
            }

            value = cast.Expression;
        }

        if (!Input(Strip(value)))
            return null;
        var sorted = steps.OrderBy(s => !s.Alternating).ToArray();
        return new(element, limit, stop, parallel, new(sorted), Predicate(branch.Condition), null);
    }

    internal static bool HasState(Plane value) => value is State ||
        (value is Logic l && (HasState(l.Left) || (l.Right != null && HasState(l.Right))));

    private static bool Depends(Plane value, int id) => (value is State state && state.Id == id) ||
        (value is Logic l && (Depends(l.Left, id) || (l.Right != null && Depends(l.Right, id))));
}
