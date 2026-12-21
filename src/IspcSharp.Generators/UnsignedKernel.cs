using System.Collections.Generic;
using System.Linq;
using IspcSharp.Generators.Exceptions;
using IspcSharp.Generators.Models;
using Microsoft.CodeAnalysis.CSharp.Syntax;

namespace IspcSharp.Generators;

/// <summary>Native unsigned pointwise operations on equal-width buffers.</summary>
internal sealed class UnsignedKernel(string index, List<ParamInfo> parameters, string type)
{
    private string Vector => $"global::System.Numerics.Vector<{type}>";
    private const string Ops = "global::System.Numerics.Vector";

    private string? Buffer(ExpressionSyntax e)
    {
        if (e is ElementAccessExpressionSyntax { Expression: IdentifierNameSyntax id, ArgumentList.Arguments.Count: 1 } a &&
            a.ArgumentList.Arguments[0].Expression.ToString() == index &&
            parameters.Any(p => p.Name == id.Identifier.Text && p.IsUnsigned && p.IsBuffer && p.UnsignedType == type))
        {
            return id.Identifier.Text;
        }

        return null;
    }

    public LoopBody Emit(StatementSyntax statement, out string width)
    {
        width = Vector + ".Count";
        if (statement is not ExpressionStatementSyntax { Expression: AssignmentExpressionSyntax { OperatorToken.Text: "=" } a } ||
            Buffer(a.Left) is not { } dest)
        {
            throw new UnsupportedConstructException("unsigned kernel requires one pointwise assignment", statement.GetLocation());
        }

        var rhs = a.Right;
        if (rhs is CastExpressionSyntax cast && cast.Type.ToString() == type)
            rhs = cast.Expression;
        return new LoopBody($"            ({Value(rhs)}).CopyTo(((Span<{type}>){dest}).Slice(__i));\n");
    }

    private string Value(ExpressionSyntax e)
    {
        if (Buffer(e) is { } name)
            return $"new {Vector}(((ReadOnlySpan<{type}>){name}).Slice(__i))";
        if (e is ParenthesizedExpressionSyntax parens)
            return Value(parens.Expression);
        if (e is IdentifierNameSyntax id && parameters.Any(p => p.Name == id.Identifier.Text &&
            p.IsUnsigned && !p.IsBuffer && p.UnsignedType == type))
        {
            return $"new {Vector}({id})";
        }

        // Wider literals could promote a comparison or a right shift to 64 bits.
        if (e is LiteralExpressionSyntax lit && (lit.Token.Value is int or uint ||
            (type == "ulong" && lit.Token.Value is long or ulong)))
        {
            return $"new {Vector}(unchecked(({type}){lit}))";
        }

        if (e is MemberAccessExpressionSyntax member && member.Name.Identifier.Text is "MaxValue" or "MinValue")
        {
            string frameworkName = type == "uint" ? "UInt32" : type == "ulong" ? "UInt64" : "UInt16";
            if (member.Expression.ToString() == type || member.Expression.ToString() == $"global::System.{frameworkName}")
                return $"new {Vector}({type}.{member.Name})";
        }

        if (e is PrefixUnaryExpressionSyntax { OperatorToken.Text: "~" } prefix)
            return $"(~{Value(prefix.Operand)})";
        if (e is BinaryExpressionSyntax bin)
        {
            string op = bin.OperatorToken.Text;
            if (op is "+" or "-" or "*" or "&" or "|" or "^")
                return $"({Value(bin.Left)} {op} {Value(bin.Right)})";
            if (type != "ushort" && op is "<<" or ">>" or ">>>" &&
                (bin.Right is LiteralExpressionSyntax || parameters.Any(p => p.Name == bin.Right.ToString() && p.PKind == ParamKind.UniformInt)))
            {
                return $"({Value(bin.Left)} {op} {bin.Right})";
            }
        }

        // ushort expressions promote to int in C#. Never truncate intermediates before comparing.
        if (e is ConditionalExpressionSyntax { Condition: BinaryExpressionSyntax test } select &&
            (type != "ushort" || (Buffer(test.Left) != null && Buffer(test.Right) != null)))
        {
            string comparison = test.OperatorToken.Text switch
            {
                "<" => "LessThan",
                ">" => "GreaterThan",
                "<=" => "LessThanOrEqual",
                ">=" => "GreaterThanOrEqual",
                "==" or "!=" => "Equals",
                _ => throw new UnsupportedConstructException("unsigned comparison", test.GetLocation())
            };
            string invert = test.OperatorToken.Text == "!=" ? "~" : "";
            return $"{Ops}.ConditionalSelect({invert}{Ops}.{comparison}({Value(test.Left)}, {Value(test.Right)}), " +
                $"{Value(select.WhenTrue)}, {Value(select.WhenFalse)})";
        }

        throw new UnsupportedConstructException("unsigned expression requires same-width pointwise operands", e.GetLocation());
    }
}
