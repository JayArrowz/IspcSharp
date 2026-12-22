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
    private readonly List<string> _guards = ["__start >= 0", "__end > __start"];
    public readonly List<string> Setup = [];
    public string Guard => string.Join(" && ", _guards);

    public static ContiguousLoop? TryCreate(SyntaxList<StatementSyntax> body, string index,
        List<ParamInfo> parameters, HashSet<string> uniforms)
    {
        // A coherent branch can still share a single range check. Its mixed
        // path blends with the old destination just like the checked emitter.
        if (body.Count > 5 || body.Any(st => st is not (ExpressionStatementSyntax or LocalDeclarationStatementSyntax)
            && !(st is IfStatementSyntax branch && VectorBodyEmitter.TryUnwrapCoherent(branch.Condition, out _) &&
                 branch.Statement is ExpressionStatementSyntax &&
                 (branch.Else == null || branch.Else.Statement is ExpressionStatementSyntax))))
        {
            return null;
        }

        return TryCreate(body.SelectMany(st => st.DescendantNodes().OfType<ElementAccessExpressionSyntax>()),
            index, parameters, uniforms);
    }

    public static ContiguousLoop? TryCreate(IEnumerable<ElementAccessExpressionSyntax> accesses, string index,
        List<ParamInfo> parameters, HashSet<string> uniforms)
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
            if (p.Name == null || !p.IsBuffer || p.IsHalf || p.IsUnsigned || p.ElemKind is Kind.B or Kind.S || args.Count != (p.Is2D ? 2 : 1))
                return null;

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

        Setup.Add($"ref {SpmdGenerator.ElemTypeName(p.ElemKind)} {name} = ref {reference};");
    }

    public string ScalarLoad(string buffer, string index)
        => $"global::System.Runtime.CompilerServices.Unsafe.Add(ref {_bases[buffer]}, {index})";

    public string Load(ParamInfo p, string type)
        => $"new {type}({Vector}.LoadUnsafe(ref {_bases[p.Name]}, (uint)__i))";

    public string Store(ParamInfo p, string value)
        => $"{Vector}.StoreUnsafe(({value}).V, ref {_bases[p.Name]}, (uint)__i);";
}
