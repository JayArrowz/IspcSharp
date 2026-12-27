using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using System.Reflection;
using System.Runtime.Loader;
using IspcSharp.Vulkan;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.CSharp;
using Microsoft.CodeAnalysis.CSharp.Syntax;
using Xunit;

namespace IspcSharp.Tests;

public partial class VulkanTests
{
    [Requires("ISPCSHARP_VULKAN")]
    public void RuntimeOverloadParity()
    {
        using var reader = new StreamReader(typeof(VulkanTests).Assembly.GetManifestResourceStream("GpuApi.tsv")!);
        var remaining = reader.ReadToEnd().Split('\n', StringSplitOptions.RemoveEmptyEntries)
            .Select(line => line.TrimEnd('\r').Split('\t')).Where(row => row[0] is "kernel" or "probe")
            .Select(row => row[1]).ToHashSet(StringComparer.Ordinal);
        Assert.NotEmpty(remaining);
        var template = GeneratorCachingTests.CreateCompilationFor("").WithAssemblyName("RuntimeCases")
            .WithOptions(new CSharpCompilationOptions(OutputKind.DynamicallyLinkedLibrary, optimizationLevel: OptimizationLevel.Release));
        var runtime = template.GetTypeByMetadataName("IspcSharp.Spmd")!.ContainingAssembly;
        var examples = GpuApiAuditTests.PublicMembers(runtime)
            .Where(s => remaining.Contains(s.GetDocumentationCommentId()!))
            .Select(s => new RuntimeExample(s)).Where(e => e.Prepare()).ToArray();
        using var gpu = GpuDevice.Create();
        if (Environment.GetEnvironmentVariable("ISPCSHARP_REQUIRE_GPU") == "1")
            Assert.False(gpu.IsSoftware, $"Hardware Vulkan required, selected {gpu.Name}.");
        var errors = new List<string>();
        foreach (var batch in examples.Chunk(80))
            CheckBatch(template, runtime, batch, gpu, remaining, errors);
        Assert.True(errors.Count == 0, string.Join("\n", errors));
        Assert.Empty(remaining.Order(StringComparer.Ordinal));
    }

    private static void CheckBatch(CSharpCompilation template, IAssemblySymbol runtime, RuntimeExample[] cases,
        GpuDevice gpu, HashSet<string> remaining, List<string> errors)
    {
        string source = "using System; using System.Numerics; using System.Linq; using IspcSharp; using IspcSharp.Vulkan; public static partial class Cases {\n"
            + string.Concat(cases.Select((c, i) => c.Source("P" + i, 0) + c.Source("W" + i, 32) + c.Exercise(i))) + "}";
        var tree = CSharpSyntaxTree.ParseText(source);
        var compilation = template.AddSyntaxTrees(tree);
        var model = compilation.GetSemanticModel(tree);
        foreach (var method in tree.GetRoot().DescendantNodes().OfType<MethodDeclarationSyntax>().Where(m => m.AttributeLists.Count != 0))
        {
            int index = int.Parse(method.Identifier.Text.AsSpan(1));
            if (!GpuApiAuditTests.BoundMembers(model, method, runtime).Contains(cases[index].Id))
                errors.Add($"Incorrect binding for {cases[index].Id}: {method}");
        }

        _ = GeneratorCachingTests.CreateDriverFor().RunGeneratorsAndUpdateCompilation(compilation, out var generated, out var diagnostics);
        using var stream = new MemoryStream();
        var emit = generated.Emit(stream);
        if (!emit.Success || diagnostics.Any(d => d.Severity == DiagnosticSeverity.Error))
        {
            errors.AddRange(diagnostics.Concat(emit.Diagnostics).Where(d => d.Severity == DiagnosticSeverity.Error)
                .Take(15).Select(d => $"{d} {d.Location.SourceTree?.GetText().Lines[d.Location.GetLineSpan().StartLinePosition.Line]}"));
            return;
        }

        if (Environment.GetEnvironmentVariable("ISPCSHARP_SPIRV_VAL") == "1")
        {
            foreach (var module in generated.SyntaxTrees.Where(t => t.FilePath.EndsWith("_Gpu.g.cs", StringComparison.Ordinal)))
                GpuCoverageTests.ValidateModules(module.GetText().ToString());
        }

        var context = new AssemblyLoadContext(null, isCollectible: true);
        try
        {
            stream.Position = 0;
            var type = context.LoadFromStream(stream).GetType("Cases")!;
            for (int i = 0; i < cases.Length; i++)
            {
                try
                {
                    ExecuteCase(type, i, cases[i], gpu);
                    _ = remaining.Remove(cases[i].Id);
                }
                catch (Exception error)
                {
                    errors.Add($"{cases[i].Id} {error.GetBaseException().Message}");
                }
            }
        }
        finally
        {
            context.Unload();
        }
    }

    private static GpuBuffer UploadRuntime<T>(GpuDevice gpu, Array array) where T : unmanaged => gpu.Upload((T[])array);

    private static void ExecuteCase(Type type, int index, RuntimeExample example, GpuDevice gpu)
    {
        string name = "P" + index;
        MethodInfo Method(string id) => type.GetMethod(id) ?? throw new InvalidOperationException($"Missing {id}");
        if (example.IsBulk)
        {
            _ = Method("Run" + index).Invoke(null, [gpu]);
            return;
        }

        var serial = Method(name + "_Simd");
        var parallel = type.GetMethod(name + "_ParallelSimd");
        var parameters = serial.GetParameters();
        Array[] Fresh() => [.. example.Buffers.Select((buffer, i) =>
            example.Initial(parameters[i].ParameterType.GetElementType()!, buffer))];
        int n = example.Single ? Spmd.LaneCount : example.IsGrid ? 79 : example.WidthIndependent ? 65 : 64;
        object[] domain = example.IsGrid ? [n, 3] : [n];
        var reference = Fresh();
        _ = serial.Invoke(null, [.. reference, .. domain]);
        var other = Fresh();
        if (parallel != null)
        {
            object[] extra = [.. parallel.GetParameters().Skip(parameters.Length).Select(p => (object)1)];
            _ = parallel.Invoke(null, [.. other, .. domain, .. extra]);
        }
        else if (example.IsCompact)
        {
            // Compact traversal has no parallel driver. Partition independent
            // jobs across workers instead of changing the tile geometry.
            Spmd.ParallelForeach(2 * Spmd.LaneCount, (in c) =>
            {
                var destination = c.Base == 0 ? other : Fresh();
                _ = serial.Invoke(null, [.. destination, .. domain]);
                for (int i = 0; i < reference.Length; i++)
                    example.Compare(reference[i], destination[i], "Parallel compact SIMD");
            }, 1);
        }
        else if (example.IsScatter)
        {
            // Scatter omits the generated parallel entry point. The explicit
            // ParallelForeach examples here use unique destinations.
            _ = Method(name).Invoke(null, [.. other, .. domain]);
        }
        else
        {
            throw new InvalidOperationException("Missing ParallelSimd");
        }

        for (int i = 0; i < reference.Length; i++)
            example.Compare(reference[i], other[i], "Parallel SIMD");
        foreach (bool wide in new[] { false, true })
        {
            var args = new List<GpuBuffer>();
            try
            {
                foreach (var array in Fresh())
                {
                    var upload = typeof(VulkanTests).GetMethod(nameof(UploadRuntime), BindingFlags.Static | BindingFlags.NonPublic)!
                        .MakeGenericMethod(array.GetType().GetElementType()!);
                    args.Add((GpuBuffer)upload.Invoke(null, [gpu, array])!);
                }

                var dispatch = Method((wide ? "W" + index : name) + "_Gpu");
                if (wide && example.Single)
                    domain = [32];
                _ = dispatch.Invoke(null, [gpu, .. args, .. domain]);
                for (int i = 0; i < args.Count; i++)
                {
                    var actual = (Array)args[i].GetType().GetMethod("Download", Type.EmptyTypes)!.Invoke(args[i], null)!;
                    var expected = wide && example.Buffers[i].Shape != "Input" ? example.Wide(reference[i], i) : reference[i];
                    example.Compare(expected, actual, wide ? "GPU32" : "GPU");
                }
            }
            finally
            {
                foreach (var arg in args)
                    arg.Dispose();
            }
        }
    }
}
