using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Text.RegularExpressions;
using System.Threading.Tasks;
using IspcSharp.Generators;
using IspcSharp.Generators.Analyzers;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Microsoft.CodeAnalysis.Diagnostics;
using Xunit;

namespace IspcSharp.Tests;

public class GpuCoverageTests
{
    [Fact]
    public void AChangedConstantInAnotherTreeUpdatesSpirvWithAnUnchangedKernel()
    {
        var constants = CSharpSyntaxTree.ParseText("public static class Gains { public const float Scale = 2f; }");
        var compilation = GeneratorCachingTests.CreateCompilationFor("""
            using IspcSharp;
            public static partial class ScaleKernels
            {
                [Spmd(GenerateGpu = true)]
                public static void Apply(float[] x, float[] y, int n)
                {
                    foreach (int i in Spmd.Range(n)) y[i] = x[i] * Gains.Scale;
                }
            }
            """).AddSyntaxTrees(constants);
        var driver = GeneratorCachingTests.CreateDriverFor().RunGenerators(compilation);
        string before = Module(driver);
        var changed = compilation.ReplaceSyntaxTree(constants,
            CSharpSyntaxTree.ParseText("public static class Gains { public const float Scale = 3f; }"));
        driver = driver.RunGenerators(changed);
        string after = Module(driver);
        Assert.Contains("0x40000000", before);
        Assert.Contains("0x40400000", after);
        Assert.NotEqual(before, after);

        static string Module(GeneratorDriver driver)
        {
            var sources = driver.GetRunResult().Results.Single().GeneratedSources;
            _ = Assert.Single(sources, s => s.HintName.EndsWith("_Spmd.g.cs", StringComparison.Ordinal));
            return Assert.Single(sources, s => s.HintName.EndsWith("_Gpu.g.cs", StringComparison.Ordinal)).SourceText.ToString();
        }
    }

    [Theory]
    [InlineData("Tests")]
    [InlineData("Benchmarks")]
    public async Task EverySimdKernelHasValidatedGpuCode(string project)
    {
        var assembly = typeof(GpuCoverageTests).Assembly;
        var files = assembly.GetManifestResourceNames().Where(n => n.StartsWith($"Audit.{project}.", StringComparison.Ordinal));
        var trees = new List<SyntaxTree>();
        var options = CSharpParseOptions.Default.WithPreprocessorSymbols("NET", "NET10_0_OR_GREATER", "NET9_0_OR_GREATER", "NET8_0_OR_GREATER");
        foreach (string path in files)
        {
            using var reader = new StreamReader(assembly.GetManifestResourceStream(path)!);
            var root = CSharpSyntaxTree.ParseText(reader.ReadToEnd(), options, path).GetRoot();
            var attributes = root.DescendantNodes().OfType<AttributeSyntax>().Where(a => a.Name.ToString() == "Spmd").ToArray();
            if (project == "Benchmarks")
                Assert.All(attributes, a => Assert.Contains("GenerateGpu = true", a.ToString()));
            var optIn = attributes.Where(a => !a.ToString().Contains("GenerateGpu"));
            root = root.ReplaceNodes(optIn, (a, _) => a.AddArgumentListArguments(SyntaxFactory.AttributeArgument(
                SyntaxFactory.LiteralExpression(SyntaxKind.TrueLiteralExpression)).WithNameEquals(SyntaxFactory.NameEquals("GenerateGpu"))));
            trees.Add(CSharpSyntaxTree.Create((CSharpSyntaxNode)root, options, path));
        }

        var template = GeneratorCachingTests.CreateCompilationFor("");
        var compilation = CSharpCompilation.Create("IspcSharp." + project, trees,
            template.References.Where(r => r.Display != assembly.Location), template.Options.WithAllowUnsafe(true));
        var driver = CSharpGeneratorDriver.Create([new SpmdGenerator().AsSourceGenerator()], parseOptions: options)
            .RunGeneratorsAndUpdateCompilation(compilation, out var updated, out var diagnostics);
        Assert.Empty(diagnostics.Where(d => d.Severity == DiagnosticSeverity.Error));
        var generated = driver.GetRunResult().Results.Single().GeneratedSources;
        var cpu = generated.Where(s => s.HintName.EndsWith("_Spmd.g.cs", StringComparison.Ordinal)).ToArray();
        var gpu = generated.Where(s => s.HintName.EndsWith("_Gpu.g.cs", StringComparison.Ordinal)).ToArray();
        Assert.True(cpu.Length >= (project == "Tests" ? 294 : 57), $"Only {cpu.Length} SIMD kernels found.");
        var failures = (await updated.WithAnalyzers([new GpuDiagnosticsAnalyzer()]).GetAnalyzerDiagnosticsAsync())
            .Where(d => d.Severity == DiagnosticSeverity.Error).Select(d =>
            {
                var method = d.Location.SourceTree!.GetRoot().FindNode(d.Location.SourceSpan)
                    .FirstAncestorOrSelf<MethodDeclarationSyntax>()!;
                return ((ClassDeclarationSyntax)method.Parent!).Identifier.Text + "." + method.Identifier.Text;
            }).Order(StringComparer.Ordinal).ToArray();
        Assert.Empty(failures);
        var missing = cpu.Select(s => s.HintName.Replace("_Spmd.g.cs", "")).Except(gpu.Select(s => s.HintName.Replace("_Gpu.g.cs", "")))
            .Select(name => string.Join(".", name.Split('.').TakeLast(2))).Order(StringComparer.Ordinal);
        Assert.Empty(missing);
        Assert.Equal(cpu.Length, gpu.Length);
        Assert.Empty(updated.GetDiagnostics().Where(d => d.Severity == DiagnosticSeverity.Error &&
            d.Location.SourceTree?.FilePath.EndsWith("_Gpu.g.cs", StringComparison.Ordinal) == true));
        if (Environment.GetEnvironmentVariable("ISPCSHARP_SPIRV_VAL") != "1")
            return;
        foreach (var source in gpu)
            ValidateModules(source.SourceText.ToString());
    }

    internal static void ValidateModules(string source)
    {
        foreach (Match module in Regex.Matches(source, @"new uint\[\] \{([^}]+)\}"))
        {
            uint[] words = [.. Regex.Matches(module.Groups[1].Value, @"0x[0-9a-f]{8}").Select(m => Convert.ToUInt32(m.Value, 16))];
            VulkanTests.Validate(words);
        }
    }
}
