using System.Collections.Generic;
using System.Linq;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;

namespace IspcSharp.Generators.Spirv;

/// <summary>Specialize only entire, equivalent loop nests. Extra statements, altered
/// indexing or a different twiddle expression must go through normal diagnostics.</summary>
internal static class GpuPatterns
{
    private const string Butterfly = """
        foreach (int k in Spmd.Range(half)) {
            float wr = MathF.Cos(k * angle);
            float wi = MathF.Sin(k * angle);
            int even = start + k;
            int odd = start + k + half;
            float tr = (r[odd] * wr) - (im[odd] * wi);
            float ti = (r[odd] * wi) + (im[odd] * wr);
            float er = r[even];
            float ei = im[even];
            r[even] = er + tr;
            im[even] = ei + ti;
            r[odd] = er - tr;
            im[odd] = ei - ti;
        }
        """;

    private const string Transform = """
        int j = 0;
        for (int start = 1; start < n; start++) {
            int bit = n >> 1;
            while ((j & bit) != 0) { j ^= bit; bit >>= 1; }
            j ^= bit;
            if (start < j) {
                (r[start], r[j]) = (r[j], r[start]);
                (im[start], im[j]) = (im[j], im[start]);
            }
        }
        for (int len = 2; len <= n; len <<= 1) {
            float angle = -2.0f * MathF.PI / len;
            int half = len / 2;
            for (int start = 0; start < n; start += len) {
        """ + Butterfly + "}}";

    // Canonicalize parameters by position and locals by declaration order.
    private static SyntaxNode Normalize(SyntaxNode block, IEnumerable<string> parameters)
    {
        var names = new Dictionary<string, string>();
        foreach (string name in parameters)
            names[name] = "p" + names.Count;
        foreach (var node in block.DescendantNodes())
        {
            string? name = node switch
            {
                VariableDeclaratorSyntax v => v.Identifier.ValueText,
                ForEachStatementSyntax f => f.Identifier.ValueText,
                _ => null
            };
            if (name != null && !names.ContainsKey(name))
                names[name] = "v" + names.Count;
        }

        return block.ReplaceTokens(block.DescendantTokens().Where(t => t.IsKind(SyntaxKind.IdentifierToken)),
            (t, _) => names.TryGetValue(t.ValueText, out string? name) ? SyntaxFactory.Identifier(name) : t);
    }

    public static string? Match(MethodDeclarationSyntax method, IMethodSymbol symbol, SemanticModel model)
    {
        var ps = symbol.Parameters;
        if (!symbol.ReturnsVoid || ps.Length < 2 || ps.Any(p => p.RefKind != RefKind.None) ||
            ps[0].Type is not IArrayTypeSymbol array || !SymbolEqualityComparer.Default.Equals(ps[1].Type, array))
        {
            return null;
        }

        var actual = Normalize(method.Body!, ps.Select(p => p.Name));
        bool Matches(string names, string body) => SyntaxFactory.AreEquivalent(actual,
            Normalize(SyntaxFactory.ParseStatement("{" + body + "}"), names.Split(' ')));
        string args = string.Join(", ", ps.Select(p => "@" + p.Name));
        if (array.Rank == 2 && ps.Length == 6 && SymbolEqualityComparer.Default.Equals(ps[2].Type, array) &&
            ps.Skip(3).All(p => p.Type.SpecialType == SpecialType.System_Int32) &&
            array.ElementType.SpecialType is SpecialType.System_Single or SpecialType.System_Double or SpecialType.System_Int32 or SpecialType.System_Int64)
        {
            string type = GpuTypes.Name(array.ElementType);
            string zero = type switch { "float" => "0f", "double" => "0d", _ => "0" };
            foreach (bool transpose in new[] { false, true })
            {
                string right = transpose ? "b[col,k]" : "b[k,col]";
                string columns = $$"""
                    for (int col = 0; col < p; col++) {
                        {{type}} sum = {{zero}};
                        foreach (int k in Spmd.Range(m)) { sum += a[row,k] * {{right}}; }
                        c[row,col] = sum;
                    }
                    """;
                string flag = transpose ? "true" : "false";
                if (Matches("a b c n m p", "for (int row = 0; row < n; row++) {" + columns + "}"))
                    return $"MatMul(__gpu, {args}, {flag})";
                if (Matches("a b c row m p", columns))
                    return $"MatMul(__gpu, @{ps[0].Name}, @{ps[1].Name}, @{ps[2].Name}, 1, @{ps[4].Name}, @{ps[5].Name}, {flag}, @{ps[3].Name})";
            }
        }

        if (array.Rank != 1 || array.ElementType.SpecialType != SpecialType.System_Single ||
            method.Body!.DescendantNodes().OfType<IdentifierNameSyntax>().Any(id =>
                id.Identifier.Text == "MathF" && model.GetSymbolInfo(id).Symbol?.ToDisplayString() != "System.MathF"))
        {
            return null;
        }

        if (ps.Length == 5 && ps[2].Type.SpecialType == SpecialType.System_Int32 &&
            ps[3].Type.SpecialType == SpecialType.System_Int32 && ps[4].Type.SpecialType == SpecialType.System_Single &&
            Matches("r im start half angle", Butterfly))
        {
            return $"FftGroup(__gpu, {args})";
        }

        if ((ps.Length == 2 && Matches("r im", "int n = r.Length;" + Transform)) ||
            (ps.Length == 3 && ps[2].Type.SpecialType == SpecialType.System_Int32 && Matches("r im n", Transform)))
        {
            return $"Fft(__gpu, {args})";
        }

        return null;
    }
}
