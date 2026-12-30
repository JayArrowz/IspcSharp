using System;
using System.Linq;
using Microsoft.CodeAnalysis;
using Xunit;

namespace IspcSharp.Tests;

public class ManualCpuTests
{
    // Compile the CPU-specific cases separately, including custom tiles and
    // stateful callbacks that intentionally have no equivalent Vulkan kernel.
    private const string Source = """
        using IspcSharp;
        public static partial class ManualCpuKernels
        {
            [Spmd]
            public static void Linear(int[] output, int n) =>
                Spmd.Foreach(n, (in ctx) => (ctx.Index + 1).StoreMasked(output, ctx.Base, ctx.Active));

            [Spmd]
            public static void Chunks(int[] output, int n, int chunk) =>
                Spmd.ParallelForeach(n, (in ctx) =>
                {
                    if (ctx.Base == 0)
                        return;
                    (ctx.Index + (ctx.IsFullGang ? 7 : 11)).StoreMasked(output, ctx.Base, ctx.Active);
                }, minChunkSize: chunk);

            [Spmd]
            public static void Tiles(int[] output, int width, int height, int tile) =>
                Spmd.ParallelForeach2D(width, height, (in ctx, row) =>
                {
                    int start = (row * width) + ctx.Base;
                    (VInt.ProgramIndex + (ctx.IsFullGang ? start : -start)).StoreMasked(output, start, ctx.Active);
                }, tileH: 3, tileW: tile);

            [Spmd(GenerateParallel = false)]
            public static void Ordered(int[] output, int width, int height, int __spmd_i) =>
                Spmd.Foreach2D(height: height, width: width, tileW: 5, tileH: 2, kernel: (in @base, @class) =>
                {
                    output[__spmd_i++] = (@class * width) + @base.Base + 1;
                });

            [Spmd]
            public static void Count(int[] sums, int w, int h) =>
                Spmd.Foreach2DCompact(w, h, (_, _, active) => sums[0] += active.CountActive());

            [Spmd]
            public static void Compact(int[] output, int w, int h) =>
                Spmd.Foreach2DCompact(w, h, (x, y, active) =>
                {
                    foreach (int lane in Spmd.ForeachActive(active))
                        output[(y.GetLane(lane) * w) + x.GetLane(lane)] = lane + 1;
                });
        }
        """;

    private static readonly Lazy<Type> Kernels = new(Compile);

    private static Type Compile()
    {
        var input = GeneratorCachingTests.CreateCompilationFor(Source);
        var driver = GeneratorCachingTests.CreateDriverFor().RunGeneratorsAndUpdateCompilation(input, out var output, out var diagnostics);
        Assert.Empty(diagnostics);
        var sources = driver.GetRunResult().GeneratedTrees;
        Assert.Equal(6, sources.Length);
        foreach (var tree in sources)
        {
            string source = tree.ToString();
            Assert.DoesNotContain("Spmd.Foreach(", source);
            Assert.DoesNotContain("Spmd.Foreach2D", source);
            Assert.DoesNotContain("Spmd.ParallelForeach", source);
            Assert.Contains("AggressiveInlining", source);
        }

        using var stream = new System.IO.MemoryStream();
        var result = output.Emit(stream);
        Assert.Empty(result.Diagnostics.Where(d => d.Severity == DiagnosticSeverity.Error));
        return System.Reflection.Assembly.Load(stream.ToArray()).GetType("ManualCpuKernels", true)!;
    }

    private static void Run(string method, params object[] args)
        => _ = Kernels.Value.GetMethod(method)!.Invoke(null, args);

    [Fact]
    public void FullGangsAndTailsMatchCallbacks()
    {
        int lanes = Spmd.LaneCount;
        foreach (int n in new[] { 0, 1, lanes - 1, lanes, lanes + 1, (9 * lanes) + 3, 17003 })
        {
            int[] expected = new int[n], actual = new int[n];
            Run("Linear", expected, n);
            Run("Linear_Simd", actual, n);
            Assert.Equal(expected, actual);
            Array.Clear(actual);
            Run("Linear_ParallelSimd", actual, n);
            Assert.Equal(expected, actual);

            foreach (int chunk in new[] { 1, (2 * lanes) + 1, n + 1 })
            {
                Array.Clear(expected);
                Run("Chunks", expected, n, chunk);
                Array.Clear(actual);
                Run("Chunks_ParallelSimd", actual, n, chunk);
                Assert.Equal(expected, actual);
                Array.Clear(actual);
                Run("Chunks_Simd", actual, n, chunk);
                Assert.Equal(expected, actual);
            }
        }
    }

    [Theory]
    [InlineData(0, 9)]
    [InlineData(17, 0)]
    [InlineData(1, 1)]
    [InlineData(79, 11)]
    public void TileOrderAndEdgeMasksMatchCallbacks(int width, int height)
    {
        int[] sums = [0];
        Run("Count_Simd", sums, width, height);
        Assert.Equal(width * height, sums[0]);

        int tile = Spmd.LaneCount + 3;
        int[] expected = new int[width * height], actual = new int[expected.Length];
        Run("Tiles", expected, width, height, tile);
        Run("Tiles_ParallelSimd", actual, width, height, tile);
        Assert.Equal(expected, actual);
        Array.Clear(actual);
        Run("Tiles_Simd", actual, width, height, tile);
        Assert.Equal(expected, actual);

        Array.Clear(expected);
        Array.Clear(actual);
        Run("Ordered", expected, width, height, 0);
        Run("Ordered_Simd", actual, width, height, 0);
        Assert.Equal(expected, actual);

        Array.Clear(expected);
        Array.Clear(actual);
        Run("Compact", expected, width, height);
        Run("Compact_Simd", actual, width, height);
        Assert.Equal(expected, actual);
    }
}
