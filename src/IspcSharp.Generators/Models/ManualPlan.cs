using System.Linq;
using System.Text;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Microsoft.CodeAnalysis.Operations;

namespace IspcSharp.Generators.Models;

/// <summary>The manual frontend binds the delegate once, then projects the same
/// lambda onto the two CPU drivers and the Vulkan lane emitter.</summary>
internal sealed record ManualPlan(string CpuSource, int Width, bool Isolated, int Scatter)
{
    public bool Ordered { get; init; }
    public bool Compact { get; init; }
    public bool Narrow { get; init; }
    public uint GroupSize => Isolated && !Narrow ? 32u : 128u;
    public string? Bulk { get; init; }

    public static KernelIr? Lower(MethodDeclarationSyntax method, SemanticModel model)
    {
        var source = method.ExpressionBody?.Expression ??
            (method.Body?.Statements.Count == 1 ? method.Body.Statements[0] switch
            {
                ExpressionStatementSyntax s => s.Expression,
                ReturnStatementSyntax r => r.Expression,
                _ => null
            } : null);
        // A stream carries scalar locals from one gang to the next. Keep the
        // original declarations and return in scope around the specialized driver.
        bool ordered = false;
        if (method.Body?.Statements is { Count: >= 3 } statements &&
            statements[statements.Count - 1] is ReturnStatementSyntax &&
            statements[statements.Count - 2] is ExpressionStatementSyntax loop &&
            statements.Take(statements.Count - 2).All(s => s is LocalDeclarationStatementSyntax))
        {
            ordered = true;
            source = loop.Expression;
        }

        if (source is not InvocationExpressionSyntax entry ||
            model.GetOperation(entry) is not IInvocationOperation call ||
            model.GetDeclaredSymbol(method) is not { IsStatic: true } symbol)
        {
            return null;
        }

        string owner = call.TargetMethod.ContainingType.ToDisplayString();
        if (ordered && (owner != "IspcSharp.Spmd" || call.TargetMethod.Name != "Foreach" ||
            symbol.ReturnType.SpecialType != SpecialType.System_Int32))
        {
            return null;
        }

        string? bulk = (owner, call.TargetMethod.Name) switch
        {
            ("IspcSharp.Memory", "Gather" or "GatherCoherent") when call.Arguments.Length == 5 => "Lookup",
            ("IspcSharp.Memory", "Transpose" or "Transposed") => "Transpose",
            ("IspcSharp.Memory", "AddBlocks") => "AddStreaming",
            ("IspcSharp.Memory", "AddStreaming" or "MultiplyAddBlocks" or "MultiplyHigh" or "PackGreaterThan") => call.TargetMethod.Name,
            ("IspcSharp.Reduce", "SumBytes" or "TopK" or "Extremum") => call.TargetMethod.Name,
            ("IspcSharp.HalfMath", "Apply" or "ApplyRange") => "HalfApply",
            ("IspcSharp.MatrixTile", "MultiplyTransposed") => "MultiplyTile",
            ("IspcSharp.ByteStreams", "FilterQuoted" or "CopyAscii") when StreamCpu.Valid(symbol, call) => call.TargetMethod.Name,
            ("IspcSharp.DecimalUtf8", "Format") => "FormatDecimal",
            ("IspcSharp.BitPacking", "Pack") => "PackBits",
            ("IspcSharp.PackedMath", "Dot") => "PackedDot",
            _ => null
        };
        var lambda = (call.Arguments.FirstOrDefault(a => a.Parameter?.Name == "kernel")?.Value
            as IDelegateCreationOperation)?.Target as IAnonymousFunctionOperation;
        if (bulk == null && (owner != "IspcSharp.Spmd" || (!ordered && !symbol.ReturnsVoid) || lambda == null ||
            call.TargetMethod.Name is not ("Foreach" or "ParallelForeach" or "Foreach2D" or "ParallelForeach2D" or "Foreach2DCompact")))
        {
            return null;
        }

        bool compact = call.TargetMethod.Name == "Foreach2DCompact";
        bool grid = compact || call.TargetMethod.Name.EndsWith("2D");

        var attr = symbol.GetAttributes().FirstOrDefault(a => a.AttributeClass?.ToDisplayString() == "IspcSharp.SpmdAttribute");
        if (attr == null)
            return null;
        int width = attr.NamedArguments.FirstOrDefault(a => a.Key == "GpuLaneCount").Value.Value as int? ?? 0;
        int unroll = attr.NamedArguments.FirstOrDefault(a => a.Key == "Unroll").Value.Value as int? ?? 0;
        bool parallel = !ordered && attr.NamedArguments.FirstOrDefault(a => a.Key == "GenerateParallel").Value.Value is not false;
        var ops = lambda?.Body.DescendantsAndSelf().ToArray() ?? [];
        bool narrow = ops.Any(o => o is IObjectCreationOperation { Type.Name: "ActiveLanes" } || o.Type?.Name is "VByte" or "VShort" or "VMaskS" or "VMaskB" || o.Type?.ToDisplayString() is "System.Numerics.Vector<short>" or "System.Numerics.Vector<ushort>" or "System.Numerics.Vector<byte>" or "System.Numerics.Vector<sbyte>");
        bool isolated = ordered || compact || narrow || ops.Any(o => o is IForEachLoopOperation or IConditionalOperation or ILoopOperation or
            IInvocationOperation { TargetMethod.Name: "If" or "While" });
        var scatters = ops.OfType<IInvocationOperation>().Where(c =>
            c.TargetMethod.Name == "Scatter" && c.TargetMethod.ContainingType.ToDisplayString() is "IspcSharp.Memory" or "IspcSharp.HalfIO" or "IspcSharp.UnsignedLanes").ToArray();
        int scatter = scatters.Length == 1 && Buffer(scatters[0].Arguments.Single(a => a.Parameter!.Ordinal == 0).Value)
            is { } target ? target.Ordinal : -1;
        var (header, _, _, ns) = DeclarationModel.ContainerOf(method);
        var code = new StringBuilder("// <auto-generated/>\n");
        bool stream = bulk is "FilterQuoted" or "CopyAscii";
        var imports = method.Ancestors().Reverse().SelectMany(n => n switch
        {
            CompilationUnitSyntax root => root.Usings,
            BaseNamespaceDeclarationSyntax scope => scope.Usings,
            _ => default
        });
        foreach (var u in imports.Where(u => u.GlobalKeyword.IsKind(SyntaxKind.None)))
            _ = code.AppendLine(u.ToString());
        if (stream)
        {
            foreach (string name in new[] { "System", "System.Runtime.CompilerServices", "IspcSharp" })
            {
                if (!imports.Any(u => u.Name?.ToString() == name && u.Alias == null))
                    _ = code.AppendLine($"using {name};");
            }
        }

        if (ns.Length != 0)
            _ = code.AppendLine($"namespace {ns};");
        _ = code.AppendLine(header).AppendLine("{");
        if (stream)
            StreamCpu.Emit(code, method, call, parallel, unroll);

        bool[] drivers = stream ? [] : parallel && !compact && bulk == null && scatters.Length == 0 ? [false, true] : [false];
        foreach (bool multi in drivers)
        {
            var companion = (bulk == null ? ManualCpu.Emit(method, call, lambda!, multi, grid, compact, unroll) : method)
                .WithAttributeLists(default)
                .WithIdentifier(SyntaxFactory.Identifier(symbol.Name + (multi ? "_ParallelSimd" : "_Simd")));
            _ = code.AppendLine("/// <summary>Run the manual SIMD kernel.</summary>").AppendLine(companion.NormalizeWhitespace().ToFullString());
        }

        var manual = new ManualPlan(code.AppendLine("}").ToString(), width, isolated, scatter) { Ordered = ordered, Bulk = bulk, Narrow = narrow, Compact = compact };
        var parameters = symbol.Parameters.Select(p => new KernelParameter(
            KernelIr.Classify(p.Type.ToDisplayString()), KernelParameter.BufferElement(p.Type) != null));
        var plan = new KernelPlan(lambda?.Symbol.Parameters[0].Name ?? "", grid ? lambda!.Symbol.Parameters[1].Name : "",
            grid, false, false, true, 0, 1, default, new([.. parameters]), default, default,
            null, null, new(default, default), null)
        { Manual = manual };
        var ir = new KernelIr(plan, entry, plan.X, plan.Y, "0", "", "", "", "", "", grid, false, false, true, [], [], []);
        if (ordered)
        {
            ir.Prologue.AddRange(method.Body!.Statements.OfType<LocalDeclarationStatementSyntax>());
            ir.Epilogue.Add(method.Body.Statements.Last());
        }

        return ir;
    }

    public static IParameterSymbol? Buffer(IOperation op)
    {
        while (op is IConversionOperation c)
            op = c.Operand;
        return (op as IParameterReferenceOperation)?.Parameter;
    }
}
