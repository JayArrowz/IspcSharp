using System.Collections.Generic;
using System.Linq;
using IspcSharp.Generators.Models;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp.Syntax;

namespace IspcSharp.Generators;

/// <summary>One stable append per selected iteration. The cursor must have no other uses in the loop.</summary>
internal sealed record PackedFilter(string Cursor, string Output, ExpressionSyntax Condition, ExpressionSyntax Value)
{
    public static PackedFilter? Match(SyntaxList<StatementSyntax> body, List<ParamInfo> parameters,
        IEnumerable<LocalDeclarationStatementSyntax> pre)
    {
        if (body.Count != 1 || body[0] is not IfStatementSyntax { Else: null } branch)
            return null;
        var store = branch.Statement is BlockSyntax { Statements.Count: 1 } block ? block.Statements[0] : branch.Statement;
        if (store is not ExpressionStatementSyntax
            {
                Expression: AssignmentExpressionSyntax
                {
                    OperatorToken.Text: "=",
                    Right: var value,
                    Left: ElementAccessExpressionSyntax { Expression: IdentifierNameSyntax output, ArgumentList.Arguments.Count: 1 } access
                }
            } ||
            access.ArgumentList.Arguments[0].Expression is not PostfixUnaryExpressionSyntax
            { OperatorToken.Text: "++", Operand: IdentifierNameSyntax cursor })
        {
            return null;
        }

        string name = cursor.Identifier.Text;
        string destination = output.Identifier.Text;
        if (!pre.Any(d => d.Declaration.Type.ToString() == "int" &&
                          d.Declaration.Variables.Any(v => v.Identifier.Text == name)) ||
            !parameters.Any(p => p.Name == destination && p.IsBuffer && !p.IsHalf && p.ElemKind is Kind.I or Kind.F) ||
            branch.DescendantNodes().OfType<IdentifierNameSyntax>().Count(id => id.Identifier.Text == name) != 1 ||
            branch.DescendantNodes().OfType<IdentifierNameSyntax>().Count(id => id.Identifier.Text == destination) != 1)
        {
            return null;
        }

        return new PackedFilter(name, destination, branch.Condition, value);
    }

    // Only batch cheap, side-effect-free comparisons of contiguous inputs.
    // More general filters keep the existing masked vector evaluation.
    public bool CanWalkSparse(string index)
    {
        bool Direct(ExpressionSyntax e) => e is ElementAccessExpressionSyntax
        { Expression: IdentifierNameSyntax, ArgumentList.Arguments.Count: 1 } a &&
            a.ArgumentList.Arguments[0].Expression.ToString() == index;

        bool Operand(ExpressionSyntax e) => e is IdentifierNameSyntax or LiteralExpressionSyntax || Direct(e);
        return Condition is BinaryExpressionSyntax test && Operand(test.Left) && Operand(test.Right) &&
            (Direct(test.Left) || Direct(test.Right)) &&
            (Operand(Value) || (Value is BinaryExpressionSyntax binary && Operand(binary.Left) && Operand(binary.Right)));
    }
}
