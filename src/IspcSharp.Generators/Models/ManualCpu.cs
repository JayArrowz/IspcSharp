using System.Linq;
using System.Text;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Microsoft.CodeAnalysis.Operations;

namespace IspcSharp.Generators.Models;

/// <summary>
/// Specialize the manual CPU drivers at the call site. A directly called local function
/// preserves lambda-local returns and mutable captures. Roslyn passes captures by ref
/// on the sequential path and the JIT can discard unused SpmdContext fields.
/// </summary>
internal static class ManualCpu
{
    public static MethodDeclarationSyntax Emit(MethodDeclarationSyntax method, IInvocationOperation call,
        IAnonymousFunctionOperation lambda, bool parallel, bool grid, bool compact, int unroll)
    {
        if (lambda.Symbol.IsAsync || lambda.Syntax is not AnonymousFunctionExpressionSyntax body ||
            body is AnonymousMethodExpressionSyntax { ParameterList: null })
        {
            return DelegateDriver(method, call, parallel, grid, compact);
        }

        // Only rename our scaffolding. User expressions may contain strings, escaped
        // identifiers, nested functions, and names that match the driver's locals.
        string prefix = "__spmd_";
        string[] identifiers = [.. method.DescendantTokens().Where(t => t.IsKind(SyntaxKind.IdentifierToken))
            .Select(t => t.ValueText)];
        while (identifiers.Any(s => s.StartsWith(prefix, System.StringComparison.Ordinal)))
            prefix += "_";

        var code = new StringBuilder("{\n");
        // Roslyn exposes explicit arguments in evaluation order, followed by omitted
        // optional arguments. Bind once, even for named arguments and empty domains.
        foreach (var arg in call.Arguments)
        {
            string name = arg.Parameter!.Name;
            if (name == "kernel" || (!parallel && name == "minChunkSize"))
                continue;
            string value = arg.IsImplicit
                ? ((int)arg.Parameter.ExplicitDefaultValue!).ToString(System.Globalization.CultureInfo.InvariantCulture)
                : ((ArgumentSyntax)arg.Syntax).Expression.ToString();
            _ = code.AppendLine($"int {prefix}{name} = {value};");
        }

        if (parallel && call.TargetMethod.Name == "Foreach")
        {
            // The sequential driver has no chunk argument. Use the referenced
            // runtime's default when synthesizing its parallel companion.
            var chunk = call.TargetMethod.ContainingType.GetMembers("ParallelForeach").OfType<IMethodSymbol>()
                .SelectMany(m => m.Parameters).FirstOrDefault(p => p.Name == "minChunkSize");
            if (chunk is not { HasExplicitDefaultValue: true, ExplicitDefaultValue: int size })
                return DelegateDriver(method, call, parallel, grid, compact);
            _ = code.AppendLine($"int {prefix}minChunkSize = {size};");
        }

        string driver = (compact, grid, parallel) switch
        {
            (true, _, _) => Compact,
            (_, true, _) => (parallel ? ParallelGrid : Grid) + Tile,
            (_, _, true) => ParallelRange,
            _ => "__Range(0, __count);"
        };
        if (!compact)
        {
            string copies = "";
            if (unroll is >= 2 and <= 4)
            {
                copies = $"for (; __fullEnd - __i >= {unroll} * __lanes; __i += {unroll} * __lanes)\n{{\n";
                for (int i = 0; i < unroll; i++)
                    copies += $"__Body(new global::IspcSharp.SpmdContext(__i + {i} * __lanes, global::IspcSharp.VMask.All, true)$arg);\n";
                copies += "}\n";
            }

            driver += Range.Replace("$copies", copies).Replace("$row", grid ? ", int __row" : "").Replace("$arg", grid ? ", __row" : "");
        }

        _ = code.AppendLine(driver.Replace("__", prefix));

        var parameters = lambda.Symbol.Parameters.Select(p =>
            (p.RefKind == RefKind.In ? "in " : "") + p.Type.ToDisplayString(SymbolDisplayFormat.FullyQualifiedFormat)
            + " " + (p.IsDiscard ? prefix + "discard" + p.Ordinal : "@" + p.Name));
        _ = code.AppendLine("[global::System.Runtime.CompilerServices.MethodImpl(global::System.Runtime.CompilerServices.MethodImplOptions.AggressiveInlining)]")
            .Append("void ").Append(prefix).Append("Body(").Append(string.Join(", ", parameters)).AppendLine(")")
            .AppendLine(body.Block?.ToString() ?? ("=> " + body.ExpressionBody + ";"))
            .AppendLine("}");
        var block = (BlockSyntax)SyntaxFactory.ParseStatement(code.ToString());
        if (method.Body?.Statements.Count > 1 && call.Syntax.Parent is ExpressionStatementSyntax statement)
            return method.ReplaceNode(statement, block);
        return method.WithExpressionBody(null).WithSemicolonToken(default).WithBody(block);
    }

    // Preserve the original driver for callbacks without a synchronous, named signature.
    private static MethodDeclarationSyntax DelegateDriver(MethodDeclarationSyntax method, IInvocationOperation call,
        bool parallel, bool grid, bool compact)
    {
        if (compact)
            return method;
        string driver = (parallel ? "ParallelForeach" : "Foreach") + (grid ? "2D" : "");
        var args = call.Arguments.Where(a => !a.IsImplicit && (parallel || a.Parameter!.Name != "minChunkSize"))
            .Select(a => (ArgumentSyntax)a.Syntax);
        var entry = (InvocationExpressionSyntax)call.Syntax;
        var rewritten = entry.WithExpression(SyntaxFactory.ParseExpression("global::IspcSharp.Spmd." + driver))
            .WithArgumentList(SyntaxFactory.ArgumentList(SyntaxFactory.SeparatedList(args)));
        return method.ReplaceNode(entry, rewritten);
    }

    private const string Range = """

        void __Range(int __start, int __end$row)
        {
            int __lanes = global::IspcSharp.Spmd.LaneCount;
            int __fullEnd = __end - ((__end - __start) % __lanes);
            int __i = __start;
            $copies
            for (; __i < __fullEnd; __i += __lanes)
                __Body(new global::IspcSharp.SpmdContext(__i, global::IspcSharp.VMask.All, true)$arg);
            if (__i < __end)
                __Body(new global::IspcSharp.SpmdContext(__i, global::IspcSharp.VMask.FirstN(__end - __i), false)$arg);
        }
        """;

    private const string ParallelRange = """
        if (__count <= __minChunkSize)
            __Range(0, __count);
        else
        {
            int __width = global::IspcSharp.Spmd.LaneCount;
            int __chunk = global::System.Math.Max(__width, __minChunkSize / __width * __width);
            global::System.Threading.Tasks.Parallel.For(0, 1 + ((__count - 1) / __chunk), __c =>
            {
                int __start = __c * __chunk;
                __Range(__start, __start + global::System.Math.Min(__chunk, __count - __start));
            });
        }
        """;

    private const string Grid = """
        for (int __ty = 0; __ty < __height; __ty += __tileH)
            for (int __tx = 0; __tx < __width; __tx += __tileW)
                __Tile(__tx, __ty);
        """;

    private const string ParallelGrid = """
        int __tilesX = (__width + __tileW - 1) / __tileW;
        int __tilesY = (__height + __tileH - 1) / __tileH;
        global::System.Threading.Tasks.Parallel.For(0, __tilesX * __tilesY,
            __t => __Tile(__t % __tilesX * __tileW, __t / __tilesX * __tileH));
        """;

    private const string Tile = """

        void __Tile(int __left, int __top)
        {
            int __right = global::System.Math.Min(__left + __tileW, __width);
            int __bottom = global::System.Math.Min(__top + __tileH, __height);
            for (int __y = __top; __y < __bottom; __y++)
                __Range(__left, __right, __y);
        }
        """;

    private const string Compact = """
        if (__width <= 0 || __height <= 0)
            return;
        int __strips = 1 + ((__height - 1) / global::IspcSharp.Spmd.CompactHeight);
        int __tiles = 1 + ((__width - 1) / global::IspcSharp.Spmd.CompactWidth);
        for (int __row = 0; __row < __strips; __row++)
        {
            var __y = global::IspcSharp.Spmd.CompactY + (__row * global::IspcSharp.Spmd.CompactHeight);
            for (int __tile = 0; __tile < __tiles; __tile++)
            {
                var __x = global::IspcSharp.Spmd.CompactX + (__tile * global::IspcSharp.Spmd.CompactWidth);
                __Body(__x, __y, (__x < __width) & (__y < __height));
            }
        }
        """;
}
