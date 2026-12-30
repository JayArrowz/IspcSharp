using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Microsoft.CodeAnalysis.Operations;
using Xunit;

namespace IspcSharp.Tests;

public class GpuApiAuditTests
{
    // Inventory the referenced runtime, including overloads, operators and properties.
    // A symbol is covered only when its actual bound call has a GPU companion.
    [Fact]
    public void PublicSurfaceMatchesGpuCoverage()
    {
        var assembly = typeof(GpuApiAuditTests).Assembly;
        var template = GeneratorCachingTests.CreateCompilationFor("");
        var options = CSharpParseOptions.Default.WithPreprocessorSymbols("NET", "NET10_0_OR_GREATER", "NET9_0_OR_GREATER", "NET8_0_OR_GREATER");
        var trees = new List<SyntaxTree>();
        foreach (string path in assembly.GetManifestResourceNames().Where(n => n.StartsWith("Audit.", StringComparison.Ordinal)))
        {
            using var reader = new StreamReader(assembly.GetManifestResourceStream(path)!);
            var root = CSharpSyntaxTree.ParseText(reader.ReadToEnd(), options, path).GetRoot();
            if (root.DescendantNodes().OfType<AttributeSyntax>().Any(a => a.Name.ToString() == "Spmd"))
                trees.Add(root.SyntaxTree);
        }

        var compilation = CSharpCompilation.Create("Inventory", trees, template.References.Where(r => r.Display != assembly.Location),
            template.Options.WithAllowUnsafe(true));
        var runtime = compilation.GetTypeByMetadataName("IspcSharp.Spmd")!.ContainingAssembly;
        var api = PublicMembers(runtime);
        var examples = new Dictionary<string, string>();
        var synthetic = new StringBuilder("using IspcSharp; public static partial class Probes {\n");
        foreach (var member in api)
        {
            if (Probe(member, out string buffer) is not { } call)
                continue;
            string name = "P" + examples.Count;
            examples.Add(name, member.GetDocumentationCommentId()!);
            string assign = member is IMethodSymbol { ReturnsVoid: true, MethodKind: MethodKind.Ordinary } ? "" : "var result = ";
            _ = synthetic.AppendLine($"[Spmd(GenerateGpu = true)] public static void {name}({buffer}[] data, int n) => Spmd.Foreach(n, (in c) => {{ {assign}{call}; }});");
        }

        var probes = CSharpSyntaxTree.ParseText(synthetic.Append('}').ToString(), options, "Probes.cs");
        compilation = compilation.AddSyntaxTrees(probes);
        var driver = CSharpGeneratorDriver.Create([new Generators.SpmdGenerator().AsSourceGenerator()], parseOptions: options)
            .RunGeneratorsAndUpdateCompilation(compilation, out var updated, out _);
        var result = driver.GetRunResult();
        Assert.Empty(result.Diagnostics);
        Assert.Empty(updated.GetDiagnostics().Where(d => d.Severity == DiagnosticSeverity.Error &&
            d.Location.SourceTree?.FilePath.EndsWith("_Gpu.g.cs", StringComparison.Ordinal) == true));
        var generated = result.Results.Single().GeneratedSources.Where(s => s.HintName.EndsWith("_Gpu.g.cs", StringComparison.Ordinal))
            .ToDictionary(s => s.HintName, s => s.SourceText.ToString());
        var errors = new List<string>();
        var status = new Dictionary<string, string>();
        foreach (var tree in compilation.SyntaxTrees)
        {
            var model = compilation.GetSemanticModel(tree);
            foreach (var m in tree.GetRoot().DescendantNodes().OfType<MethodDeclarationSyntax>()
                .Where(m => m.AttributeLists.SelectMany(a => a.Attributes).Any(a => a.Name.ToString() == "Spmd")))
            {
                var symbol = model.GetDeclaredSymbol(m)!;
                string hint = $"{symbol.ContainingType}.{symbol.Name}_Gpu.g.cs";
                bool compiled = generated.TryGetValue(hint, out string? module);
                var operations = BoundMembers(model, m, runtime);
                if (tree == probes)
                {
                    string id = examples[symbol.Name];
                    if (!operations.Contains(id) || model.GetDiagnostics(m.Span).Any(d => d.Severity == DiagnosticSeverity.Error))
                        continue;
                    _ = status.TryAdd(id, compiled ? "probe" : "rejected");
                    if (compiled && Environment.GetEnvironmentVariable("ISPCSHARP_SPIRV_VAL") == "1")
                    {
                        try
                        {
                            GpuCoverageTests.ValidateModules(module!);
                        }
                        catch (Xunit.Sdk.XunitException e)
                        {
                            errors.Add(id + " " + e.Message);
                        }
                    }
                }
                else if (compiled)
                {
                    foreach (string id in operations)
                        status[id] = "kernel";
                }
            }
        }

        Assert.True(errors.Count == 0, string.Join("\n", errors));
        string report = string.Join("\n", api.Select(s =>
        {
            string id = s.GetDocumentationCommentId()!;
            bool host = s.ContainingType.Name is "SpmdProfile" or "SpmdMetrics" or "TaskIndex" or "SpmdTaskGroup"
                or "SpmdFunctionAttribute" or "SpmdAttribute" or "SpmdStructAttribute" or "SpmdArrayAttribute" or "KernelVerifier" or "Mismatch"
                or "PrefetchHint" or "SoaFloat2" || (s.ContainingType.Name == "SoaFloat3" && s.Name != "Dot")
                || (s.ContainingType.Name is "HalfMath" or "MatrixTile" or "DecimalUtf8" && s is IPropertySymbol)
                || s.ContainingType.Name == "BlockedSoa" || s.ContainingType.TypeKind == TypeKind.Delegate
                || s is IMethodSymbol { Name: "Equals", Parameters: [{ Type.SpecialType: SpecialType.System_Object }] }
                || s.Name is "GetHashCode" or "ToString";
            bool cpuOnly = (s.ContainingType.Name == "Memory" && s.Name is "Prefetch" or "StoreFence" or "StreamingPeel") ||
                (s.ContainingType.Name == "Spmd" && s.Name == "PreferRows");
            string category = cpuOnly ? "cpu" : status.GetValueOrDefault(id, host ? "host" : "unprobed");
            return $"{category}\t{id}";
        })) + "\n";
        Assert.Contains("kernel\tM:IspcSharp.Spmd.Foreach(", report);
        Assert.Contains("probe\t", report);
        string? output = Environment.GetEnvironmentVariable("ISPCSHARP_WRITE_API_AUDIT");
        if (!string.IsNullOrEmpty(output))
            File.WriteAllText(output, report);

        // A regenerated snapshot cannot bless missing GPU coverage.
        Assert.DoesNotContain("unprobed\t", report);
        Assert.DoesNotContain("rejected\t", report);
        if (!string.IsNullOrEmpty(output))
            return;
        using var baseline = new StreamReader(assembly.GetManifestResourceStream("GpuApi.tsv")!);
        Assert.Equal(baseline.ReadToEnd().ReplaceLineEndings("\n"), report);
    }

    internal static IEnumerable<string> BoundMembers(SemanticModel model, MethodDeclarationSyntax m, IAssemblySymbol runtime)
    {
        var operations = model.GetOperation(m)!.DescendantsAndSelf().Select(o => o switch
        {
            IInvocationOperation i => i.TargetMethod,
            IMemberReferenceOperation r => r.Member,
            IBinaryOperation b => b.OperatorMethod,
            IUnaryOperation u => u.OperatorMethod,
            IConversionOperation c => c.OperatorMethod,
            IObjectCreationOperation creation => creation.Constructor,
            _ => null
        }).Where(s => SymbolEqualityComparer.Default.Equals(runtime, s?.ContainingAssembly))
            .Select(s => s!.OriginalDefinition.GetDocumentationCommentId()!).ToArray();
        // foreach binds these members implicitly, outside the IOperation subtree.
        var enumeration = m.DescendantNodes().OfType<CommonForEachStatementSyntax>()
            .Select(loop => model.GetForEachStatementInfo(loop))
            .SelectMany(info => new ISymbol?[] { info.GetEnumeratorMethod, info.CurrentProperty, info.MoveNextMethod })
            .Where(member => SymbolEqualityComparer.Default.Equals(runtime, member?.ContainingAssembly))
            .Select(member => member!.OriginalDefinition.GetDocumentationCommentId()!);
        return operations.Concat(enumeration);
    }

    internal static ISymbol[] PublicMembers(IAssemblySymbol runtime)
        => runtime.GlobalNamespace.GetNamespaceMembers().Single(n => n.Name == "IspcSharp")
            .GetTypeMembers().Where(t => t.DeclaredAccessibility == Accessibility.Public)
            .SelectMany(t => t.GetMembers()).Where(m => m.DeclaredAccessibility == Accessibility.Public &&
                !m.IsImplicitlyDeclared && m is IFieldSymbol or IPropertySymbol or IMethodSymbol
                { MethodKind: MethodKind.Ordinary or MethodKind.Constructor or MethodKind.Conversion or MethodKind.UserDefinedOperator })
            .OrderBy(m => m.GetDocumentationCommentId(), StringComparer.Ordinal).ToArray();

    // Construct an independent call and verify its overload after Roslyn binding.
    private static string? Probe(ISymbol member, out string buffer)
    {
        buffer = "int";
        if (member is IPropertySymbol { IsStatic: true } prop && prop.ContainingType.Name.StartsWith("V", StringComparison.Ordinal))
            return prop.ContainingType.Name + "." + prop.Name;
        if (member is not IMethodSymbol method)
            return null;
        if (method.IsGenericMethod ||
            method.Parameters.Any(p => p.RefKind != RefKind.None) || method.Name is "GetHashCode" or "ToString" ||
            method.ContainingType.Name is not ("VFloat" or "VInt" or "VDouble" or "VLong" or "VDouble2" or "VLong2"
                or "VShort" or "VByte" or "VMask" or "VMaskD" or "VMaskB" or "VMaskS" or "LaneBits" or "Lanes" or "Reduce" or "VectorMath" or "Memory" or "HalfIO" or "Atomic"))
        {
            return null;
        }

        static ITypeSymbol? BufferElement(ITypeSymbol type) => type switch
        {
            IArrayTypeSymbol array => array.ElementType,
            INamedTypeSymbol { Name: "ReadOnlySpan" or "Span" } span => span.TypeArguments[0],
            _ => null
        };

        static string? Input(ITypeSymbol type) => type.Name switch
        {
            "VFloat" or "VInt" or "VDouble" or "VLong" or "VDouble2" or "VLong2" or "VShort" or "VByte" => type.Name + ".One",
            "VMask" or "VMaskD" or "VMaskB" or "VMaskS" => type.Name + ".All",
            "Byte" => "(byte)1",
            "Int16" => "(short)1",
            "Int32" => "1",
            "Single" => "1f",
            "Double" => "1d",
            "Int64" => "1L",
            "UInt32" => "1u",
            "UInt64" => "1UL",
            "Boolean" => "true",
            _ => null
        };
        string? target = method.IsStatic ? method.ContainingType.Name : Input(method.ContainingType);
        var args = method.Parameters.Select(p => Input(p.Type)).ToArray();
        if (args.Length >= 2 && BufferElement(method.Parameters[0].Type) is { } element)
        {
            buffer = element.ToDisplayString(SymbolDisplayFormat.FullyQualifiedFormat);
            args[0] = $"({method.Parameters[0].Type.ToDisplayString(SymbolDisplayFormat.FullyQualifiedFormat)})data";
            if (method.Name is "StoreStrided" or "LoadStrided")
            {
                args[2] = "2";
                args[3] = "1";
            }

            if (method.Parameters[1].Name is "offset" or "baseIndex")
            {
                args[1] = method.ContainingType.Name switch
                {
                    "Memory" when method.Name == "PackedStoreBits" => "c.Base * 4",
                    "VByte" => "c.Base * 4",
                    "VShort" => "c.Base * 2",
                    _ => "c.Base"
                };
            }
        }

        if (target == null || args.Contains(null))
            return null;
        return Call(method, target, args!);
    }

    internal static string? Call(IMethodSymbol method, string target, string[] args)
    {
        if (method.MethodKind == MethodKind.Constructor)
            return $"new {method.ContainingType.Name}({string.Join(", ", args)})";
        if (method.MethodKind == MethodKind.Conversion)
            return $"({method.ReturnType.Name}){args[0]}";
        if (method.MethodKind == MethodKind.UserDefinedOperator)
        {
            string? op = method.Name switch
            {
                "op_Addition" => "+",
                "op_Subtraction" or "op_UnaryNegation" => "-",
                "op_Multiply" => "*",
                "op_Division" => "/",
                "op_Modulus" => "%",
                "op_BitwiseAnd" => "&",
                "op_BitwiseOr" => "|",
                "op_ExclusiveOr" => "^",
                "op_OnesComplement" => "~",
                "op_LogicalNot" => "!",
                "op_LeftShift" => "<<",
                "op_RightShift" => ">>",
                "op_Equality" => "==",
                "op_Inequality" => "!=",
                "op_LessThan" => "<",
                "op_GreaterThan" => ">",
                "op_LessThanOrEqual" => "<=",
                "op_GreaterThanOrEqual" => ">=",
                _ => null
            };
            return op == null ? null : args.Length == 1 ? op + args[0] : string.Join(" " + op + " ", args);
        }

        return $"{target}.{method.Name}({string.Join(", ", args)})";
    }
}
