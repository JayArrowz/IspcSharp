using System;
using System.Collections.Immutable;
using System.Linq;
using IspcSharp.Generators.Spirv;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Microsoft.CodeAnalysis.Diagnostics;

namespace IspcSharp.Generators.Analyzers;

/// <summary>GPU diagnostics use the same bound operations and checks as SPIR-V emission.</summary>
[DiagnosticAnalyzer(LanguageNames.CSharp)]
public sealed class GpuDiagnosticsAnalyzer : DiagnosticAnalyzer
{
    public override ImmutableArray<DiagnosticDescriptor> SupportedDiagnostics
        => [GpuRules.Shape, GpuRules.Parameter, GpuRules.Operation, GpuRules.Index, GpuRules.Runtime,
         GpuRules.Race, GpuRules.HostOnly, GpuRules.Divergence, GpuRules.Gather];

    public override void Initialize(AnalysisContext context)
    {
        context.ConfigureGeneratedCodeAnalysis(GeneratedCodeAnalysisFlags.None);
        context.EnableConcurrentExecution();
        context.RegisterSyntaxNodeAction(static ctx =>
        {
            var syntax = (MethodDeclarationSyntax)ctx.Node;
            if (syntax.AttributeLists.Count == 0 ||
                ctx.SemanticModel.GetDeclaredSymbol(syntax, ctx.CancellationToken) is not { } method ||
                !method.GetAttributes().Any(a => a.AttributeClass?.ToDisplayString() == "IspcSharp.SpmdAttribute"
                && GpuGenerator.Enabled(a)))
            {
                return;
            }

            GpuGenerator.Analyze(syntax, method, ctx.SemanticModel, ctx.ReportDiagnostic);
        }, SyntaxKind.MethodDeclaration);
    }
}

internal static class GpuRules
{
    public static readonly DiagnosticDescriptor Shape = new("ISPC200", "Unsupported GPU kernel shape",
        "GPU kernel '{0}' — {1}", "IspcSharp", DiagnosticSeverity.Error, true);
    public static readonly DiagnosticDescriptor Parameter = new("ISPC201", "Unsupported GPU parameter",
        "GPU kernel '{0}' — {1}", "IspcSharp", DiagnosticSeverity.Error, true);
    public static readonly DiagnosticDescriptor Operation = new("ISPC202", "Unsupported GPU operation",
        "GPU kernel '{0}' — {1}", "IspcSharp", DiagnosticSeverity.Error, true);
    public static readonly DiagnosticDescriptor Index = new("ISPC203", "Unsupported GPU indexing",
        "GPU kernel '{0}' — {1}", "IspcSharp", DiagnosticSeverity.Error, true);
    public static readonly DiagnosticDescriptor Runtime = new("ISPC204", "Missing Vulkan runtime",
        "GPU kernel '{0}' — {1}", "IspcSharp", DiagnosticSeverity.Error, true);
    public static readonly DiagnosticDescriptor Race = new("ISPC205", "Potential GPU data race",
        "GPU kernel '{0}' — {1}", "IspcSharp", DiagnosticSeverity.Error, true);
    public static readonly DiagnosticDescriptor HostOnly = new("ISPC206", "CPU-only operation in GPU kernel",
        "GPU kernel '{0}' — {1}", "IspcSharp", DiagnosticSeverity.Error, true);
    public static readonly DiagnosticDescriptor Divergence = new("ISPC210", "Potential GPU divergence",
        "Invocations may take different paths here. Group similar work to reduce divergence.",
        "IspcSharp.Performance", DiagnosticSeverity.Warning, true);
    public static readonly DiagnosticDescriptor Gather = new("ISPC211", "Potentially uncoalesced GPU reads",
        "Indirect GPU reads may be scattered. Prefer adjacent indices when possible.",
        "IspcSharp.Performance", DiagnosticSeverity.Warning, true);
}

internal sealed class GpuProblem(DiagnosticDescriptor rule, string message, Location? location = null) : Exception(message)
{
    public DiagnosticDescriptor Rule { get; } = rule;
    public Location? Location { get; } = location;
}
