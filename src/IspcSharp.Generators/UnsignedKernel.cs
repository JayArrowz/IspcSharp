using System.Collections.Generic;
using System.Linq;
using System.Text;
using IspcSharp.Generators.Exceptions;
using IspcSharp.Generators.Models;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp.Syntax;

namespace IspcSharp.Generators;

/// <summary>Lower equal-width unsigned kernels without changing the signed emitter's hot paths.</summary>
internal sealed class UnsignedKernel(string index, List<ParamInfo> parameters, string type, ContiguousLoop? plan = null)
{
    private const string Ops = "global::System.Numerics.Vector";
    private readonly HashSet<string> _locals = [];
    private readonly HashSet<string> _fullReads = [];
    private readonly StringBuilder _body = new();
    private bool _promote;
    private int _id;
    private string Lane => _promote ? "int" : type;
    private string Vector => $"{Ops}<{Lane}>";
    private string All => $"{Vector}.AllBitsSet";

    public LoopBody Emit(SyntaxList<StatementSyntax> statements, out string width)
    {
        // Preserve full-width ushort for modular arithmetic, but evaluate other
        // expressions at C#'s promoted width before narrowing at assignment.
        _promote = type == "ushort" && (statements.Count != 1 ||
            statements[0].DescendantNodes().Any(n => n is ConditionalExpressionSyntax or
                InvocationExpressionSyntax or IfStatementSyntax or WhileStatementSyntax or
                BinaryExpressionSyntax { OperatorToken.Text: "/" or "%" or ">>" or ">>>" or "<<" }));
        width = Vector + ".Count";
        foreach (var statement in statements)
            EmitStatement(statement, null);
        return new LoopBody(_body.ToString());
    }

    private void Write(string line) => _body.AppendLine("            " + line);

    private void EmitStatement(StatementSyntax statement, string? mask)
    {
        switch (statement)
        {
            case BlockSyntax block:
                Write("{");
                foreach (var child in block.Statements)
                    EmitStatement(child, mask);
                Write("}");
                break;
            case LocalDeclarationStatementSyntax decl when decl.Declaration.Type.ToString() == type:
                foreach (var v in decl.Declaration.Variables)
                {
                    string init = v.Initializer == null ? $"{Vector}.Zero" : Narrow(Value(v.Initializer.Value, mask));
                    Write($"{Vector} {v.Identifier.Text} = {init};");
                    _ = _locals.Add(v.Identifier.Text);
                }

                break;
            case WhileStatementSyntax loop:
                string active = $"__running{_id++}";
                Write($"var {active} = {mask ?? All};");
                Write($"while (({active} &= {Test(loop.Condition, active)}) != {Vector}.Zero) {{");
                EmitStatement(loop.Statement, active);
                Write("}");
                break;
            case IfStatementSyntax branch:
                string m = $"__unsigned{_id++}";
                Write($"var {m} = {Combine(mask, Test(branch.Condition, mask))};");
                Write($"if ({m} != {Vector}.Zero) {{");
                EmitStatement(branch.Statement, m);
                Write("}");
                if (branch.Else != null)
                {
                    string other = $"__unsigned{_id++}";
                    Write($"var {other} = {Combine(mask, "~" + m)};");
                    Write($"if ({other} != {Vector}.Zero) {{");
                    EmitStatement(branch.Else.Statement, other);
                    Write("}");
                }

                break;
            case ExpressionStatementSyntax { Expression: AssignmentExpressionSyntax shift }
                when shift.OperatorToken.Text is "<<=" or ">>=" or ">>>=":
                Assign(shift.Left, "=", Shift(shift.Left, shift.Right, shift.OperatorToken.Text.TrimEnd('='), mask), mask);
                break;
            case ExpressionStatementSyntax { Expression: AssignmentExpressionSyntax a }:
                Assign(a.Left, a.OperatorToken.Text, Value(a.Right, mask), mask);
                break;
            case ExpressionStatementSyntax { Expression: PostfixUnaryExpressionSyntax inc }
                when inc.OperatorToken.Text is "++" or "--":
                Assign(inc.Operand, inc.OperatorToken.Text == "++" ? "+=" : "-=", $"{Vector}.One", mask);
                break;
            default:
                throw new UnsupportedConstructException("unsupported unsigned statement", statement.GetLocation());
        }
    }

    private string Narrow(string value) => _promote ? $"({value} & new {Vector}(65535))" : value;

    private void Assign(ExpressionSyntax left, string op, string value, string? mask)
    {
        if (op != "=")
            value = Binary(op.TrimEnd('='), Value(left, mask), value, mask, left);
        value = Narrow(value);
        if (left is ElementAccessExpressionSyntax access && Buffer(access) is { } dest)
        {
            var subscript = access.ArgumentList.Arguments[0].Expression;
            if (subscript.ToString() != index || (mask != null && !_promote))
            {
                if (_promote)
                    throw new UnsupportedConstructException("indexed ushort store", left.GetLocation());
                Write($"UnsignedLanes.Scatter<{type}>({dest}, {Value(subscript, mask)}, {value}, {mask ?? All});");
                return;
            }

            if (mask != null)
            {
                Write($"UnsignedLanes.Store16({dest}, __i, {value}, {mask});");
                return;
            }

            if (plan != null)
            {
                Write(plan.StoreVector(dest, value));
                return;
            }

            Write(_promote ? $"UnsignedLanes.Store16({dest}, __i, {value});"
                : $"({value}).CopyTo(((Span<{type}>){dest}).Slice(__i));");
            return;
        }

        if (left is not IdentifierNameSyntax id || !_locals.Contains(id.Identifier.Text))
            throw new UnsupportedConstructException("unsigned assignment target", left.GetLocation());
        Write(mask == null ? $"{id} = {value};" : $"{id} = {Ops}.ConditionalSelect({mask}, {value}, {id});");
    }

    private string? Buffer(ElementAccessExpressionSyntax access)
        => access.Expression is IdentifierNameSyntax name && access.ArgumentList.Arguments.Count == 1 &&
        parameters.Any(p => p.IsBuffer && p.Name == name.Identifier.Text) ? name.Identifier.Text : null;

    private static string Combine(string? mask, string value) => mask == null ? value : $"({mask} & {value})";

    private string Test(ExpressionSyntax e, string? mask)
    {
        if (e is ParenthesizedExpressionSyntax paren)
            return Test(paren.Expression, mask);
        if (e is PrefixUnaryExpressionSyntax { OperatorToken.Text: "!" } prefix)
            return $"(~{Test(prefix.Operand, mask)})";
        if (e is not BinaryExpressionSyntax test)
            throw new UnsupportedConstructException("unsigned comparison", e.GetLocation());
        string op = test.OperatorToken.Text;
        string left = op is "&&" or "||" ? Test(test.Left, mask) : Value(test.Left, mask);
        if (op is "&&" or "||")
        {
            string pass = Combine(mask, op == "&&" ? left : "~" + left);
            return $"({left} {op[0]} {Test(test.Right, pass)})";
        }

        string comparison = op switch
        {
            "<" => "LessThan",
            ">" => "GreaterThan",
            "<=" => "LessThanOrEqual",
            ">=" => "GreaterThanOrEqual",
            "==" or "!=" => "Equals",
            _ => throw new UnsupportedConstructException("unsigned comparison", test.GetLocation())
        };
        string invert = op == "!=" ? "~" : "";
        return $"{invert}{Ops}.{comparison}({left}, {Value(test.Right, mask)})";
    }

    private string Binary(string op, string x, string y, string? mask, ExpressionSyntax source)
    {
        if (op is "+" or "-" or "*" or "&" or "|" or "^")
            return $"({x} {op} {y})";
        if (op is "/" or "%")
        {
            string d = mask == null ? y : $"{Ops}.ConditionalSelect({mask}, {y}, {Vector}.One)";
            return op == "/" ? $"({x} / {d})" : $"({x} - ({x} / {d}) * {d})";
        }

        throw new UnsupportedConstructException("unsigned operator " + op, source.GetLocation());
    }

    private string Shift(ExpressionSyntax left, ExpressionSyntax right, string op, string? mask)
    {
        string x = Value(left, mask);
        if (right is LiteralExpressionSyntax || parameters.Any(p =>
            p.Name == right.ToString() && p.PKind == ParamKind.UniformInt))
        {
            return $"({x} {op} {right})";
        }

        if (!_promote && right is CastExpressionSyntax count && count.Type.ToString() == "int")
            return $"UnsignedLanes.Shift({x}, {Value(count.Expression, mask)}, {(op == "<<" ? "true" : "false")})";
        throw new UnsupportedConstructException("unsigned shift count", right.GetLocation());
    }

    private string Value(ExpressionSyntax e, string? mask)
    {
        if (e is ElementAccessExpressionSyntax access && Buffer(access) is { } name)
        {
            var subscript = access.ArgumentList.Arguments[0].Expression;
            if (subscript.ToString() == index)
            {
                // An unconditional read (e.g. in a ternary's condition) proves
                // this gang fits. Reuse that proof, never the value across stores.
                // Conditional and short-circuited reads cannot establish it.
                if (mask == null)
                    _ = _fullReads.Add(name);
                else if (_fullReads.Contains(name))
                    mask = null;

                if (plan != null)
                    return plan.LoadVector(name);
                if (_promote)
                    return mask == null ? $"UnsignedLanes.Load16({name}, __i)" : $"UnsignedLanes.Load16({name}, __i, {mask})";
                if (mask != null)
                    return $"UnsignedLanes.Load<{type}>({name}, __i, {mask})";
                return $"new {Vector}(((ReadOnlySpan<{type}>){name}).Slice(__i))";
            }

            if (!_promote)
                return $"UnsignedLanes.Gather<{type}>({name}, {Value(subscript, mask)}, {mask ?? All})";
        }

        if (e is ParenthesizedExpressionSyntax parens)
            return Value(parens.Expression, mask);
        if (e is CastExpressionSyntax cast && cast.Type.ToString() == type)
            return Narrow(Value(cast.Expression, mask));
        if (e is IdentifierNameSyntax id)
        {
            if (id.Identifier.Text == index)
                return $"UnsignedLanes.Index<{Lane}>(__i)";
            if (_locals.Contains(id.Identifier.Text))
                return id.Identifier.Text;
            if (parameters.Any(p => p.Name == id.Identifier.Text && p.IsUnsigned && !p.IsBuffer && p.UnsignedType == type))
                return $"new {Vector}({id})";
        }

        if (e is LiteralExpressionSyntax lit && (lit.Token.Value is int or uint ||
            (type == "ulong" && lit.Token.Value is long or ulong)))
        {
            return $"new {Vector}(unchecked(({Lane}){lit}))";
        }

        if (e is MemberAccessExpressionSyntax member && member.Name.Identifier.Text is "MaxValue" or "MinValue")
        {
            string frameworkName = type == "uint" ? "UInt32" : type == "ulong" ? "UInt64" : "UInt16";
            if (member.Expression.ToString() == type || member.Expression.ToString() == $"global::System.{frameworkName}")
                return $"new {Vector}({type}.{member.Name})";
        }

        if (e is PrefixUnaryExpressionSyntax { OperatorToken.Text: "~" } prefix)
            return $"(~{Value(prefix.Operand, mask)})";

        if (e is BinaryExpressionSyntax bin)
        {
            string op = bin.OperatorToken.Text;
            if (op is "<<" or ">>" or ">>>")
                return Shift(bin.Left, bin.Right, op, mask);

            return Binary(op, Value(bin.Left, mask), Value(bin.Right, mask), mask, bin);
        }

        if (e is ConditionalExpressionSyntax select)
        {
            string test = Test(select.Condition, mask);
            string yes = Value(select.WhenTrue, Combine(mask, test));
            string no = Value(select.WhenFalse, Combine(mask, "~" + test));
            return $"{Ops}.ConditionalSelect({test}, {yes}, {no})";
        }

        if (type == "ulong" && e is InvocationExpressionSyntax parity && parity.Expression.ToString() == "LaneBits.PrefixXor" &&
            parity.ArgumentList.Arguments.Count == 1)
        {
            return $"LaneBits.PrefixXor({Value(parity.ArgumentList.Arguments[0].Expression, mask)})";
        }

        if (e is InvocationExpressionSyntax call && call.ArgumentList.Arguments.Count == 2)
        {
            string fn = call.Expression.ToString();
            if (fn is "Math.Min" or "Math.Max" || (type != "ushort" && fn is "LaneBits.Deposit" or "LaneBits.Extract"))
            {
                string target = fn.Replace("Math.", Ops + ".");
                return $"{target}({Value(call.ArgumentList.Arguments[0].Expression, mask)}, {Value(call.ArgumentList.Arguments[1].Expression, mask)})";
            }
        }

        throw new UnsupportedConstructException("unsigned expression requires same-width operands", e.GetLocation());
    }
}
