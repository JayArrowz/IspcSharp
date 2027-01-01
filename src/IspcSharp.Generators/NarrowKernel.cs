using System.Collections.Generic;
using System.Linq;
using IspcSharp.Generators.Exceptions;
using IspcSharp.Generators.Models;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp.Syntax;

namespace IspcSharp.Generators;

/// <summary>
/// Recognize whole, pointwise narrow stores. A leaf fits its lane by construction.
/// Only the final cast can discard high bits, so never narrow an arbitrary intermediate.
/// </summary>
internal sealed class NarrowKernel(string index, List<ParamInfo> parameters, ContiguousLoop? plan = null)
{
    private ParamInfo? Buffer(ExpressionSyntax expr)
    {
        if (Strip(expr) is not ElementAccessExpressionSyntax { Expression: IdentifierNameSyntax name } access ||
            access.ArgumentList.Arguments.Count != 1 ||
            Strip(access.ArgumentList.Arguments[0].Expression) is not IdentifierNameSyntax i || i.Identifier.Text != index)
        {
            return null;
        }

        foreach (var p in parameters)
        {
            if (p.Name == name.Identifier.Text && p.IsBuffer && p.ElemKind is Kind.B or Kind.S)
                return p;
        }

        return null;
    }

    private static ExpressionSyntax Strip(ExpressionSyntax e)
        => e is ParenthesizedExpressionSyntax paren ? Strip(paren.Expression) : e;

    private static bool Literal(ExpressionSyntax e, int value)
        => Strip(e) is LiteralExpressionSyntax { Token.Value: int n } && n == value;

    // NameQualifyRewriter expands framework constants before generator emission.
    // The analyzer also runs this pass on the original, unqualified syntax.
    private static bool IsLimit(ExpressionSyntax expr, Kind kind, bool upper)
    {
        var e = Strip(expr);
        string member = upper ? "MaxValue" : "MinValue";
        string type = kind == Kind.B ? "Byte" : "Int16";
        if (e.ToString() == $"global::System.{type}.{member}" ||
            e.ToString() == $"{SpmdGenerator.ElemTypeName(kind)}.{member}")
        {
            return true;
        }

        if (kind == Kind.B)
            return Literal(e, upper ? 255 : 0);
        return upper ? Literal(e, 32767)
            : e is PrefixUnaryExpressionSyntax { OperatorToken.Text: "-" } neg && Literal(neg.Operand, 32768);
    }

    private static string Type(Kind kind) => kind == Kind.B ? "VByte" : "VShort";

    private string? Leaf(ExpressionSyntax e, Kind kind)
    {
        e = Strip(e);
        string vt = Type(kind);
        if (Buffer(e) is { } p && p.ElemKind == kind)
            return plan?.Load(p, vt) ?? $"{vt}.Load({p.Name}, __i)";
        if (e is IdentifierNameSyntax id &&
            parameters.Any(a => a.Name == id.Identifier.Text &&
                a.PKind == (kind == Kind.B ? ParamKind.UniformByte : ParamKind.UniformShort)))
        {
            // Keep the byte operand local to the saturating operation.
            // The wide lowering can still recognize this scalar constructor.
            if (kind == Kind.S && plan != null)
                return plan.Broadcast(vt, id.Identifier.Text);
            return $"new {vt}({id})";
        }

        if (e is LiteralExpressionSyntax { Token.Value: int n } && n >= 0 &&
            n <= (kind == Kind.B ? byte.MaxValue : short.MaxValue))
        {
            return $"new {vt}({n})";
        }

        return null;
    }

    public (string Mask, string Data) ByteFilter(PackedFilter filter)
    {
        string Test(ExpressionSyntax expression)
        {
            if (Strip(expression) is BinaryExpressionSyntax b)
            {
                string op = b.OperatorToken.Text;
                if (op is "&" or "|")
                    return $"({Test(b.Left)} {op} {Test(b.Right)})";
                if (Leaf(b.Left, Kind.B) is { } x && Leaf(b.Right, Kind.B) is { } y)
                {
                    if (op is "<" or ">" or "<=" or ">=")
                        return $"({x} {op} {y})";
                    if (op is "==" or "!=")
                        return $"VByte.{(op == "==" ? "Eq" : "Neq")}({x}, {y})";
                }
            }

            throw new UnsupportedConstructException("use a contiguous byte comparison for a packed byte filter", expression.GetLocation());
        }

        return (Test(filter.Condition), Value(filter.Value, Kind.B) ??
            throw new UnsupportedConstructException("use a pointwise byte value for a packed byte filter", filter.Value.GetLocation()));
    }

    private string? Value(ExpressionSyntax e, Kind kind)
    {
        e = Strip(e);
        string vt = Type(kind);
        if (e is CastExpressionSyntax cast && cast.Type.ToString() == SpmdGenerator.ElemTypeName(kind))
            e = Strip(cast.Expression);

        if (e is InvocationExpressionSyntax clamp && clamp.Expression.ToString() == "Math.Clamp" &&
            clamp.ArgumentList.Arguments.Count == 3)
        {
            var args = clamp.ArgumentList.Arguments;
            bool fullRange = IsLimit(args[1].Expression, kind, false) && IsLimit(args[2].Expression, kind, true);
            // Q15 multiply-add rounds the product before adding and saturates
            // only the final sum. Match the exact bias, shift and operand widths.
            if (fullRange && kind == Kind.S &&
                Strip(args[0].Expression) is BinaryExpressionSyntax { OperatorToken.Text: "+" } add &&
                Strip(add.Right) is BinaryExpressionSyntax { OperatorToken.Text: ">>" } shift && Literal(shift.Right, 15) &&
                Strip(shift.Left) is BinaryExpressionSyntax { OperatorToken.Text: "+" } round && Literal(round.Right, 16384) &&
                Strip(round.Left) is BinaryExpressionSyntax { OperatorToken.Text: "*" } product &&
                Leaf(add.Left, kind) is { } acc && Leaf(product.Left, kind) is { } left && Leaf(product.Right, kind) is { } right)
            {
                return $"global::IspcSharp.CompilerServices.SimdDispatch.MultiplyAddQ15({acc}, {left}, {right})";
            }

            if (fullRange && Strip(args[0].Expression) is BinaryExpressionSyntax { OperatorToken.Text: "+" or "-" } op &&
                Leaf(op.Left, kind) is { } a && Leaf(op.Right, kind) is { } b)
            {
                return $"{vt}.{(op.OperatorToken.Text == "+" ? "AddSaturate" : "SubtractSaturate")}({a}, {b})";
            }
        }

        if (e is InvocationExpressionSyntax call && call.ArgumentList.Arguments.Count == 2 &&
            call.Expression.ToString() is "Math.Min" or "Math.Max")
        {
            var args = call.ArgumentList.Arguments;
            var x = Strip(args[0].Expression);
            var y = Strip(args[1].Expression);
            bool min = call.Expression.ToString() == "Math.Min";
            if (kind == Kind.B && x is BinaryExpressionSyntax op && IsLimit(y, kind, min) &&
                op.OperatorToken.Text == (min ? "+" : "-") &&
                Leaf(op.Left, kind) is { } a && Leaf(op.Right, kind) is { } b)
            {
                return $"VByte.{(min ? "AddSaturate" : "SubtractSaturate")}({a}, {b})";
            }

            if (Leaf(x, kind) is { } l && Leaf(y, kind) is { } r)
                return $"{vt}.{(min ? "Min" : "Max")}({l}, {r})";
        }

        if (e is BinaryExpressionSyntax bin)
        {
            if (kind == Kind.S && bin.OperatorToken.Text == ">>" && Literal(bin.Right, 16) &&
                Strip(bin.Left) is BinaryExpressionSyntax { OperatorToken.Text: "*" } mul &&
                Leaf(mul.Left, kind) is { } a && Leaf(mul.Right, kind) is { } b)
            {
                return $"VShort.MultiplyHigh({a}, {b})";
            }

            if (bin.OperatorToken.Text is "&" or "|" or "^" or "+" or "-" &&
                Leaf(bin.Left, kind) is { } l && Leaf(bin.Right, kind) is { } r)
            {
                return $"({l} {bin.OperatorToken.Text} {r})";
            }
        }

        if (e is ConditionalExpressionSyntax c && Strip(c.Condition) is BinaryExpressionSyntax cmp &&
            Leaf(cmp.Left, kind) is { } lhs && Leaf(cmp.Right, kind) is { } rhs &&
            Leaf(c.WhenTrue, kind) is { } yes && Leaf(c.WhenFalse, kind) is { } no)
        {
            string? mask = cmp.OperatorToken.Text switch
            {
                "<" or ">" or "<=" or ">=" => $"{lhs} {cmp.OperatorToken.Text} {rhs}",
                "==" => $"{vt}.Eq({lhs}, {rhs})",
                "!=" => $"{vt}.Neq({lhs}, {rhs})",
                _ => null,
            };
            if (mask != null)
                return $"{vt}.Select({mask}, {yes}, {no})";
        }

        return Leaf(e, kind);
    }

    public bool TryStore(AssignmentExpressionSyntax assignment, out string width, out string body)
    {
        width = body = "";
        if (Buffer(assignment.Left) is not { } dest || dest.IsReadOnly)
            return false;

        string? value = null;
        if (assignment.OperatorToken.Text == "=")
        {
            value = Value(assignment.Right, dest.ElemKind);
        }
        else if (assignment.OperatorToken.Text is "+=" or "-=" or "&=" or "|=" or "^=" &&
                 Leaf(assignment.Right, dest.ElemKind) is { } rhs)
        {
            value = $"({Leaf(assignment.Left, dest.ElemKind)} {assignment.OperatorToken.Text[0]} {rhs})";
        }

        if (value == null)
            return false;

        width = Type(dest.ElemKind) + ".LaneCount";
        string store = plan?.Store(dest, value) ?? $"({value}).Store({dest.Name}, __i);";
        body = $"            {store}\n";
        return true;
    }

    public string? ByteSum(AssignmentExpressionSyntax assignment, List<ReductionInfo> reductions)
        => assignment.OperatorToken.Text == "+=" && reductions.Count == 1 &&
           reductions[0].LaneKind is Kind.I or Kind.L && assignment.Left.ToString() == reductions[0].Name &&
           Buffer(assignment.Right) is { ElemKind: Kind.B } source ? source.Name : null;
}
