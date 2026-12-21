using System.Collections.Generic;
using System.Linq;
using IspcSharp.Generators.Models;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp.Syntax;

namespace IspcSharp.Generators;

/// <summary>Alternative traversal for independent row-major countdown loops.</summary>
internal sealed record CompactRows(string Index, string Counts, string Counter, SyntaxList<StatementSyntax> Body, ContiguousLoop Plan)
{
    public static CompactRows? Match(SyntaxList<StatementSyntax> body, string x, string y, string width,
        List<ParamInfo> parameters, HashSet<string> uniforms)
    {
        // Flatten only when the coordinates are used solely to form y * width + x.
        if (body.Count is < 4 or > 8 ||
            body[0] is not LocalDeclarationStatementSyntax { Declaration.Variables.Count: 1 } first ||
            first.Declaration.Variables[0].Initializer?.Value is not BinaryExpressionSyntax
            { OperatorToken.Text: "+" } sum || sum.Right.ToString() != x ||
            (sum.Left is ParenthesizedExpressionSyntax parens ? parens.Expression : sum.Left)
                is not BinaryExpressionSyntax { OperatorToken.Text: "*" } product ||
            product.Left.ToString() != y || product.Right.ToString() != width ||
            !parameters.Any(p => p.Name == width && p.PKind == ParamKind.UniformInt))
        {
            return null;
        }

        string index = first.Declaration.Variables[0].Identifier.Text;
        var flat = body.RemoveAt(0);
        if (flat[flat.Count - 2] is not WhileStatementSyntax
            {
                Condition: BinaryExpressionSyntax { OperatorToken.Text: ">", Left: IdentifierNameSyntax counter } test,
                Statement: BlockSyntax block
            } || test.Right.ToString() != "0" ||
            flat[flat.Count - 1] is not ExpressionStatementSyntax
            { Expression: AssignmentExpressionSyntax { OperatorToken.Text: "=", Left: ElementAccessExpressionSyntax } } ||
            flat.Take(flat.Count - 2).Any(st => st is not LocalDeclarationStatementSyntax))
        {
            return null;
        }

        var nodes = flat.SelectMany(st => st.DescendantNodes()).ToList();
        if (nodes.Any(n => n is InvocationExpressionSyntax or ReturnStatementSyntax ||
            (n is IdentifierNameSyntax id && (id.Identifier.Text == x || id.Identifier.Text == y))))
        {
            return null;
        }

        var locals = flat.OfType<LocalDeclarationStatementSyntax>().SelectMany(st => st.Declaration.Variables).ToList();
        string name = counter.Identifier.Text;
        var declaration = locals.FirstOrDefault(v => v.Identifier.Text == name);
        if (declaration?.Parent is not VariableDeclarationSyntax type || type.Type.ToString() != "int" ||
            declaration.Initializer?.Value is not ElementAccessExpressionSyntax counts ||
            !parameters.Any(p => p.Name == counts.Expression.ToString() && p.PKind == ParamKind.IntArray) ||
            !block.Statements.Any(st => st is ExpressionStatementSyntax
            { Expression: PostfixUnaryExpressionSyntax { OperatorToken.Text: "--", Operand: IdentifierNameSyntax id } }
                && id.Identifier.Text == name))
        {
            return null;
        }

        // Keep the index immutable. A countdown may update its own lane
        // locals, with all observable output written by the final store.
        foreach (var statement in block.Statements)
        {
            if (statement is not ExpressionStatementSyntax expression)
                return null;

            var target = expression.Expression switch
            {
                AssignmentExpressionSyntax a => a.Left,
                PostfixUnaryExpressionSyntax post => post.Operand,
                PrefixUnaryExpressionSyntax pre => pre.Operand,
                _ => null
            };
            if (target is not IdentifierNameSyntax id || !locals.Any(v => v.Identifier.Text == id.Identifier.Text))
                return null;
        }

        // A scalar loop bound is valid only for exactly one unconditional
        // decrement per iteration, including writes nested in expressions.
        int writes = block.DescendantNodes().Count(n => n switch
        {
            AssignmentExpressionSyntax a => a.Left.ToString() == name,
            PostfixUnaryExpressionSyntax post => post.Operand.ToString() == name,
            PrefixUnaryExpressionSyntax pre => pre.Operand.ToString() == name && pre.OperatorToken.Text is "++" or "--",
            _ => false
        });
        if (writes != 1)
            return null;

        var plan = ContiguousLoop.TryCreate(nodes.OfType<ElementAccessExpressionSyntax>(), index, parameters, uniforms);
        return plan == null ? null : new CompactRows(index, counts.Expression.ToString(), name, flat, plan);
    }
}
