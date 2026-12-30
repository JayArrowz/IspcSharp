using System;
using System.Diagnostics;

namespace IspcSharp.Benchmarks;

// The original methods use the same delegate drivers as the old companions.
// Keep both paths in one executable and alternate their measurement order.
internal static partial class ForeachBenchmarks
{
    [Spmd(GenerateGpu = true, GenerateParallel = false)]
    private static void Scan(byte[] input, ulong[] masks, int n) => Spmd.Foreach(n, (in ctx) =>
    {
        VByte b = VByte.Load(input, ctx.Base * 4);
        masks[ctx.Base / Spmd.LaneCount] = ((b < 32) | VByte.Eq(b, (byte)'"') | VByte.Eq(b, (byte)'\\')).ToBitmask();
    });

    [Spmd(GenerateGpu = true)]
    private static void ParallelScan(byte[] input, ulong[] masks, int n) => Spmd.ParallelForeach(n, (in ctx) =>
    {
        VByte b = VByte.Load(input, ctx.Base * 4);
        masks[ctx.Base / Spmd.LaneCount] = ((b < 32) | VByte.Eq(b, (byte)'"') | VByte.Eq(b, (byte)'\\')).ToBitmask();
    });

    [Spmd(GenerateGpu = true, GenerateParallel = false)]
    private static void Grid(int[] output, int width, int height) => Spmd.Foreach2D(width, height, (in ctx, y) =>
        (ctx.Index + (y * width)).Store(output, (y * width) + ctx.Base));

    [Spmd(GenerateGpu = true)]
    private static void ParallelGrid(int[] output, int width, int height) => Spmd.ParallelForeach2D(width, height, (in ctx, y) =>
        (ctx.Index + (y * width)).Store(output, (y * width) + ctx.Base));

    [Spmd(GenerateGpu = true)]
    private static void Compact(int[] output, int width, int height) => Spmd.Foreach2DCompact(width, height, (x, y, active) =>
    {
        var indices = (y * width) + x;
        Memory.Scatter(output, indices, indices, active);
    });

    public static void Run()
    {
        // All domains are exact multiples of a gang on 128/256/512-bit machines.
        const int width = 1024, height = 256, n = width * height;
        var input = new byte[4 * n];
        var random = new Random(128);
        for (int i = 0; i < input.Length; i++)
            input[i] = random.Next(100) switch { 0 => 34, 1 => 92, 2 => 10, _ => (byte)random.Next(97, 123) };
        var masks = new ulong[n / Spmd.LaneCount];
        var output = new int[n];
        Console.WriteLine("| Driver | Delegate µs | Generated µs | Speedup |");
        Console.WriteLine("|---|---:|---:|---:|");
        Compare("Foreach", masks, () => Scan(input, masks, n), () => Scan_Simd(input, masks, n));
        Compare("ParallelForeach", masks, () => ParallelScan(input, masks, n), () => ParallelScan_ParallelSimd(input, masks, n));
        Compare("Foreach2D", output, () => Grid(output, width, height), () => Grid_Simd(output, width, height));
        Compare("ParallelForeach2D", output, () => ParallelGrid(output, width, height), () => ParallelGrid_ParallelSimd(output, width, height));
        Compare("Foreach2DCompact", output, () => Compact(output, width, height), () => Compact_Simd(output, width, height));
    }

    private static void Compare<T>(string name, T[] buffer, Action original, Action generated) where T : unmanaged
    {
        Array.Clear(buffer);
        original();
        var expected = (T[])buffer.Clone();
        Array.Clear(buffer);
        generated();
        if (!buffer.AsSpan().SequenceEqual(expected))
            throw new InvalidOperationException($"Output mismatch for {name}");

        double[] before = new double[31], after = new double[31];
        for (int round = -8; round < before.Length; round++)
        {
            bool reverse = (round & 1) != 0;
            double first = Measure(reverse ? generated : original);
            double second = Measure(reverse ? original : generated);
            if (round >= 0)
                (before[round], after[round]) = reverse ? (second, first) : (first, second);
        }

        Array.Sort(before);
        Array.Sort(after);
        double a = before[before.Length / 2], b = after[after.Length / 2];
        Console.WriteLine(FormattableString.Invariant($"| {name} | {a:F2} | {b:F2} | {a / b:F2}x |"));
    }

    private static double Measure(Action body)
    {
        const int repeats = 32;
        long start = Stopwatch.GetTimestamp();
        for (int i = 0; i < repeats; i++)
            body();
        return Stopwatch.GetElapsedTime(start).TotalMicroseconds / repeats;
    }
}
