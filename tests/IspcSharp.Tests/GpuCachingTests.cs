using System;
using System.Linq;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.Text;
using Xunit;

namespace IspcSharp.Tests;

public class GpuCachingTests
{
    private const string Kernels = """
        using IspcSharp;
        namespace Demo;
        public static partial class K
        {
            [Spmd(GenerateGpu = true)]
            public static void Map(float[] a, int n)
            {
                foreach (int i in Spmd.Range(n)) a[i] = Scale(a[i]);
            }

            [Spmd(GenerateGpu = true, GpuLaneCount = 8)]
            public static void Rotate(int[] x, int[] y, int n) => Spmd.Foreach(n, (in c) =>
            {
                var value = Memory.Gather(x, c.Index, c.Active);
                Lanes.Rotate(value, 1).StoreMasked(y, c.Base, c.Active);
            });
        }
        """;

    private const string Helper = """
        using IspcSharp;
        namespace Demo;
        public static partial class K
        {
            [SpmdFunction]
            public static float Scale(float x) => x * 2f;
        }
        """;

    private static CSharpCompilation Input() => GeneratorCachingTests.CreateCompilationFor(Kernels)
        .AddSyntaxTrees(CSharpSyntaxTree.ParseText(Helper));

    private static SourceText Output(GeneratorDriver driver, string hint)
    {
        var result = Assert.Single(driver.GetRunResult().Results);
        Assert.Null(result.Exception);
        Assert.Empty(result.Diagnostics);
        return result.GeneratedSources.Single(s => s.HintName == "Demo.K." + hint + ".g.cs").SourceText;
    }

    [Fact]
    public void UnrelatedEditCachesBothBackends()
    {
        var input = Input();
        var driver = GeneratorCachingTests.CreateDriverFor().RunGenerators(input);
        var next = driver.RunGenerators(input.AddSyntaxTrees(CSharpSyntaxTree.ParseText("class Unrelated {}")));
        var result = Assert.Single(next.GetRunResult().Results);
        Assert.Equal(2, result.TrackedSteps["SpmdGpuKernels"].Sum(s => s.Outputs.Length));
        Assert.All(result.TrackedOutputSteps.Values.SelectMany(steps => steps).SelectMany(s => s.Outputs),
            item => Assert.Equal(IncrementalStepRunReason.Cached, item.Reason));
        foreach (string hint in new[] { "Map_Spmd", "Map_Gpu", "Rotate_Spmd", "Rotate_Gpu" })
            Assert.Same(Output(driver, hint), Output(next, hint));
    }

    [Theory]
    [InlineData(0, "Scale(a[i])", "Scale(a[i]) + 1f", "Map", "Rotate")]
    [InlineData(0, "GpuLaneCount = 8", "GpuLaneCount = 32", "Rotate", "Map")]
    [InlineData(1, "2f", "4f", "Map", "Rotate")]
    public void ShaderInvalidationFollowsBoundDependencies(int file, string before, string after, string changed, string cached)
    {
        var input = Input();
        var driver = GeneratorCachingTests.CreateDriverFor().RunGenerators(input);
        var tree = input.SyntaxTrees[file];
        var edit = tree.WithChangedText(SourceText.From(tree.ToString().Replace(before, after, StringComparison.Ordinal)));
        var updated = input.ReplaceSyntaxTree(tree, edit);
        var next = driver.RunGeneratorsAndUpdateCompilation(updated, out var output, out var diagnostics);
        Assert.Empty(diagnostics);
        Assert.Empty(output.GetDiagnostics().Where(d => d.Severity == DiagnosticSeverity.Error));
        Assert.False(Output(driver, changed + "_Gpu").ContentEquals(Output(next, changed + "_Gpu")));
        Assert.Same(Output(driver, cached + "_Gpu"), Output(next, cached + "_Gpu"));
        var clean = GeneratorCachingTests.CreateDriverFor().RunGenerators(updated);
        Assert.True(Output(clean, changed + "_Gpu").ContentEquals(Output(next, changed + "_Gpu")));
    }

    [Fact]
    public void LosingAndRestoringRuntimeReferenceRemovesAndRestoresShaders()
    {
        var input = Input();
        var runtime = input.References.Single(r => r.Display == typeof(Vulkan.GpuDevice).Assembly.Location);
        var driver = GeneratorCachingTests.CreateDriverFor().RunGenerators(input);
        var missing = driver.RunGenerators(input.RemoveReferences(runtime));
        Assert.DoesNotContain(missing.GetRunResult().GeneratedTrees, t => t.FilePath.EndsWith("_Gpu.g.cs", StringComparison.Ordinal));
        Assert.Same(Output(driver, "Map_Spmd"), Output(missing, "Map_Spmd"));
        var restored = missing.RunGenerators(input);
        foreach (string hint in new[] { "Map_Gpu", "Rotate_Gpu" })
            Assert.True(Output(driver, hint).ContentEquals(Output(restored, hint)));
    }
}
