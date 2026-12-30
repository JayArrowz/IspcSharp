using System.Collections.Generic;
using System.Linq;
using IspcSharp.Generators.Models;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp.Syntax;

namespace IspcSharp.Generators;

/// <summary>
/// A second version of a small, straight-line loop. Each buffer is accessed at exactly
/// the induction variable, optionally within one invariant row. Validate the complete
/// range before taking any references. The original checked loop handles everything else.
/// </summary>
internal sealed class ContiguousLoop
{
    private const string Vector = "global::System.Numerics.Vector";
    private const string Marshal = "global::System.Runtime.InteropServices.MemoryMarshal";
    private readonly Dictionary<string, string> _bases = [];
    internal readonly Dictionary<string, ParamInfo> Buffers = [];
    internal readonly Dictionary<string, (string Type, string Value)> Broadcasts = [];
    private readonly List<string> _guards = ["__start >= 0", "__end > __start"];
    public readonly List<string> Setup = [];
    public string Guard => string.Join(" && ", _guards);

    public static ContiguousLoop? TryCreate(SyntaxList<StatementSyntax> body, string index,
        List<ParamInfo> parameters, HashSet<string> uniforms)
    {
        // A coherent branch can still share a single range check. Its mixed
        // path blends with the old destination just like the checked emitter.
        if (body.Count > 8 || body.Any(st => st is not (ExpressionStatementSyntax or LocalDeclarationStatementSyntax)
            && !(st is WhileStatementSyntax loop && IsFloatIteration(loop, parameters))
            && !(st is IfStatementSyntax clamp && TryClamp(clamp, out _, out _, out _))
            && !(st is IfStatementSyntax branch && VectorBodyEmitter.TryUnwrapCoherent(branch.Condition, out _) &&
                 branch.Statement is ExpressionStatementSyntax &&
                 (branch.Else == null || branch.Else.Statement is ExpressionStatementSyntax))))
        {
            return null;
        }

        return TryCreate(body.SelectMany(st => st.DescendantNodes().OfType<ElementAccessExpressionSyntax>()),
            index, parameters, uniforms);
    }

    private static bool IsFloatIteration(WhileStatementSyntax loop, List<ParamInfo> parameters)
        => loop.Statement is BlockSyntax block && block.Statements.Count <= 4 &&
           block.Statements.All(st => st is LocalDeclarationStatementSyntax or ExpressionStatementSyntax) &&
           parameters.All(p => !p.IsBuffer || p.PKind == ParamKind.FloatArray) &&
           !loop.DescendantNodes().Any(n => n is ElementAccessExpressionSyntax) &&
           loop.DescendantNodes().OfType<BinaryExpressionSyntax>().Any(b => b.OperatorToken.Text == "/");

    // A chain of integer lookups can still validate the sequential streams once.
    // Keep indirect reads checked, including when two buffers alias. Reject any
    // derived use of the induction variable so an affine offset cannot be mistaken
    // for an access at the current gang base.
    public static ContiguousLoop? TryIndexed(SyntaxList<StatementSyntax> body, string index,
        List<ParamInfo> parameters, HashSet<string> uniforms)
    {
        if (body.Count is < 2 or > 8 || body.Take(body.Count - 1).Any(st => st is not LocalDeclarationStatementSyntax) ||
            body.Last() is not ExpressionStatementSyntax
            {
                Expression: AssignmentExpressionSyntax
                {
                    OperatorToken.Text: "=", Left: ElementAccessExpressionSyntax { Expression: IdentifierNameSyntax output } store
                }
            } || store.ArgumentList.Arguments.Count != 1 || store.ArgumentList.Arguments[0].Expression.ToString() != index)
        {
            return null;
        }

        var direct = new List<ElementAccessExpressionSyntax>();
        var tables = new HashSet<string>();
        int lookups = 0;
        foreach (var node in body.SelectMany(st => st.DescendantNodes()))
        {
            if ((node is IdentifierNameSyntax id && id.Identifier.Text == index &&
                id.Parent is not ArgumentSyntax { Parent: BracketedArgumentListSyntax }) ||
                (node is InvocationExpressionSyntax call && call.Expression.ToString() is not ("Math.Min" or "Math.Max")))
            {
                return null;
            }

            if (node is not ElementAccessExpressionSyntax read)
                continue;
            if (read.ArgumentList.Arguments.Count != 1 || read.Expression is not IdentifierNameSyntax buffer ||
                !parameters.Any(p => p.Name == buffer.Identifier.Text && p.PKind == ParamKind.IntArray))
            {
                return null;
            }

            if (read.ArgumentList.Arguments[0].Expression.ToString() == index)
            {
                direct.Add(read);
            }
            else
            {
                _ = tables.Add(buffer.Identifier.Text);
                lookups++;
            }
        }

        if (lookups < 2 || TryCreate(direct, index, parameters, uniforms) is not { } plan)
            return null;
        foreach (string name in tables)
        {
            plan.Setup.Add($"ReadOnlySpan<int> __table_{name} = {name};");
            _ = plan._tables.Add(name);
        }

        plan._output = output.Identifier.Text;
        return plan;
    }

    private string? _output;
    private readonly HashSet<string> _tables = [];
    public string Table(string name) => _tables.Contains(name) ? "__table_" + name : name;

    public string Gather(string name, string index)
    {
        if (!_tables.Contains(name))
            return $"Memory.Gather({name}, {index})";

        string lookup = $"__lookup_{name}";
        string setup = $"var {lookup} = new Memory.IntLookup({Table(name)}, {_output}, __end - __start);";
        if (!Setup.Contains(setup))
            Setup.Add(setup);
        return $"{lookup}.Gather({index})";
    }

    private readonly Dictionary<string, string> _broadcasts = [];

    public string Broadcast(string type, string value)
    {
        string expr = $"new {type}({value})";
        if (!_broadcasts.TryGetValue(expr, out string? name))
        {
            name = $"__broadcast{_broadcasts.Count}";
            Setup.Add($"{type} {name} = {expr};");
            _broadcasts.Add(expr, name);
            Broadcasts.Add(name, (type, value));
        }

        return name;
    }

    // Only constant ordered bounds and exact assignments can drop the else mask.
    internal static bool TryClamp(IfStatementSyntax branch, out string local, out string lower, out string upper)
    {
        local = lower = upper = "";
        if (branch.Condition is not BinaryExpressionSyntax { OperatorToken.Text: "<" } first ||
            first.Left is not IdentifierNameSyntax x ||
            first.Right is not LiteralExpressionSyntax { Token.Value: float lo } low ||
            branch.Else?.Statement is not IfStatementSyntax { Else: null } other ||
            other.Condition is not BinaryExpressionSyntax { OperatorToken.Text: ">" } second ||
            second.Left is not IdentifierNameSyntax y ||
            second.Right is not LiteralExpressionSyntax { Token.Value: float hi } high ||
            lo > hi || x.Identifier.Text != y.Identifier.Text)
        {
            return false;
        }

        static bool Assigns(StatementSyntax statement, string name, string bound)
        {
            if (statement is BlockSyntax { Statements.Count: 1 } block)
                statement = block.Statements[0];
            return statement is ExpressionStatementSyntax
            {
                Expression: AssignmentExpressionSyntax { OperatorToken.Text: "=", Left: IdentifierNameSyntax id, Right: var value }
            } && id.Identifier.Text == name && value.ToString() == bound;
        }

        local = x.Identifier.Text;
        lower = low.ToString();
        upper = high.ToString();
        return Assigns(branch.Statement, local, lower) && Assigns(other.Statement, local, upper);
    }

    public static ContiguousLoop? TryCreate(IEnumerable<ElementAccessExpressionSyntax> accesses, string index,
        List<ParamInfo> parameters, HashSet<string> uniforms, bool nativeWidth = false)
    {
        var plan = new ContiguousLoop();
        var rows = new Dictionary<string, string>();
        foreach (var access in accesses)
        {
            var args = access.ArgumentList.Arguments;
            if (access.Expression is not IdentifierNameSyntax id || args.Count == 0 ||
                args[args.Count - 1].Expression is not IdentifierNameSyntax col || col.Identifier.Text != index)
            {
                return null;
            }

            var p = parameters.FirstOrDefault(a => a.Name == id.Identifier.Text);
            if (p.Name == null || !p.IsBuffer || p.IsHalf ||
                (!nativeWidth && (p.IsUnsigned || p.ElemKind is Kind.B or Kind.S)) || args.Count != (p.Is2D ? 2 : 1))
            {
                return null;
            }

            string row = "";
            if (p.Is2D)
            {
                if (args[0].Expression is not IdentifierNameSyntax r)
                    return null;
                row = r.Identifier.Text;
                if (!uniforms.Contains(row) && !parameters.Any(a => a.Name == row && a.PKind == ParamKind.UniformInt))
                    return null;
            }

            if (rows.TryGetValue(p.Name, out string? prior))
            {
                if (row != prior)
                    return null;
                continue;
            }

            rows.Add(p.Name, row);
            plan.Add(p, row);
        }

        return rows.Count == 0 ? null : plan;
    }

    private void Add(ParamInfo p, string row)
    {
        string name = $"__base{_bases.Count}";
        _bases.Add(p.Name, name);
        Buffers.Add(name, p);
        string reference;
        if (p.Is2D)
        {
            // The checked flat span already exists. Validate row and columns separately
            // so neither a row spill nor a wrapped offset can reach the unchecked loop.
            _guards.Add($"unchecked((ulong){row}) < (uint)__rows_{p.Name}");
            _guards.Add($"__end <= {p.ColsName}");
            reference = $"{p.FlatName}[(int){row} * {p.ColsName}]";
        }
        else
        {
            if (!p.IsSpan)
                _guards.Add($"{p.Name} != null");
            _guards.Add($"__end <= {p.Name}.Length");
            reference = p.IsSpan ? $"{Marshal}.GetReference({p.Name})" : $"{Marshal}.GetArrayDataReference({p.Name})";
        }

        string element = p.IsUnsigned ? p.UnsignedType : SpmdGenerator.ElemTypeName(p.ElemKind);
        Setup.Add($"ref {element} {name} = ref {reference};");
    }

    public string ScalarLoad(string buffer, string index)
        => $"global::System.Runtime.CompilerServices.Unsafe.Add(ref {_bases[buffer]}, {index})";

    public string LoadVector(string name) => $"{Vector}.LoadUnsafe(ref {_bases[name]}, (uint)__i)";

    public string StoreVector(string name, string value)
        => $"{Vector}.StoreUnsafe({value}, ref {_bases[name]}, (uint)__i);";

    public string Load(ParamInfo p, string type) => $"new {type}({LoadVector(p.Name)})";

    public string Store(ParamInfo p, string value) => StoreVector(p.Name, $"({value}).V");
}
