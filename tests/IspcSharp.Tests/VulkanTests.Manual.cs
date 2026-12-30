using System;
using System.Linq;
using System.Threading.Tasks;
using IspcSharp.Generators.Analyzers;
using IspcSharp.Vulkan;
using Microsoft.CodeAnalysis.Diagnostics;
using Xunit;

namespace IspcSharp.Tests;

public static partial class ManualKernels
{
    [Spmd(GenerateGpu = true)]
    public static void Narrow(byte[] x, byte[] output, int n) => Spmd.Foreach(n, (in ctx) =>
    {
        VByte v = VByte.Load(x, ctx.Base * 4);
        var (lo, hi) = VByte.Widen(v);
        VByte w = VByte.Narrow(hi, lo);
        VByte.AddSaturate(w, new VByte(90)).Store(output, ctx.Base * 4);
    });

    [Spmd(GenerateGpu = true)]
    public static void Wide(float[] x, float[] output, int n) => Spmd.Foreach(n, (in ctx) =>
    {
        VDouble2 input = VDouble2.FromFloat(VFloat.LoadMasked(x, ctx.Base, ctx.Active));
        var v = VectorMath.Cos(input) + VectorMath.Atan(input);
        v.ToFloat().StoreMasked(output, ctx.Base, ctx.Active);
    });

    [Spmd(GenerateGpu = true)]
    public static void Ballots(int[] x, ulong[] masks, int[] y, int n) => Spmd.Foreach(n, (in ctx) =>
    {
        var input = Memory.Gather(x, ctx.Index, ctx.Active);
        var mask = ctx.Active & (input > 2);
        masks[ctx.Base / Spmd.LaneCount] = mask.ToBitmask();
        var rank = Reduce.ArgMax(input, mask);
        (Lanes.ExclusiveScanOr(input, mask) + rank).StoreMasked(y, ctx.Base, ctx.Active);
    });

    [Spmd(GenerateGpu = true)]
    public static int Fields(uint[] input, byte[] widths, byte[] output) => BitPacking.Pack(input, widths, output);

    [Spmd(GenerateGpu = true)]
    public static int WideFields(ulong[] input, byte[] widths, byte[] output)
        => BitPacking.Pack(input, widths, output, BitOrder.LeastSignificantFirst);

    [Spmd(GenerateGpu = true)]
    public static int PackedDot(byte[] x, sbyte[] y) => PackedMath.Dot(x, y);

    [Spmd(GenerateGpu = true)]
    public static int SignedDot(sbyte[] x, sbyte[] y) => PackedMath.Dot(x, y);

    [Spmd(GenerateGpu = true)]
    public static int MixedShortDot(ushort[] x, short[] y) => PackedMath.Dot(x, y);

    [Spmd(GenerateGpu = true)]
    public static int ShortDot(short[] x, short[] y) => PackedMath.Dot(x, y);

    [Spmd(GenerateGpu = true)]
    public static void Transform(float[] x, float[] y, int n) => Spmd.Foreach(n, (in ctx) =>
    {
        VFloat a = VFloat.LoadMasked(x, ctx.Base, ctx.Active, -1f);
        VFloat b = VectorMath.Sqrt(VectorMath.Abs(a)) + VFloat.One;
        VFloat.Select(a > 0, b * 2f, -b).StoreMasked(y, ctx.Base, ctx.Active);
    });

    [Spmd(GenerateGpu = true)]
    public static void Row(float[] x, float[] y, int w, int h)
    {
        Spmd.Foreach2D(w, h, (in ctx, row) =>
        {
            var a = VFloat.LoadMasked(x, (row * w) + ctx.Base, ctx.Active);
            (a + row).StoreMasked(y, (row * w) + ctx.Base, ctx.Active);
        });
    }

    [Spmd(GenerateGpu = true)]
    public static void Exchange(int[] data, int[] y, int[] totals, int n)
        => Spmd.ParallelForeach(n, (in ctx) =>
        {
            VInt a = Memory.Gather(data, ctx.Index, ctx.Active, -5);
            VInt b = Lanes.Shuffle(a, VInt.ProgramIndex ^ 1) + Lanes.Rotate(a, -3);
            VInt c = Lanes.Broadcast(b, 1) + Lanes.ShiftLanes(a, 2);
            (c + Lanes.ExclusiveScanAdd(a, ctx.Active)).StoreMasked(y, ctx.Base, ctx.Active);
            totals[ctx.Base / Spmd.LaneCount] = Reduce.Add(a) + ctx.Active.CountActive();
        });

    [Spmd(GenerateGpu = true, GpuLaneCount = 32)]
    public static void Warp(int[] y, int[] counts, int n) => Spmd.Foreach(n, (in ctx) =>
    {
        var prefix = Lanes.ExclusiveScanAdd(VInt.One, ctx.Active);
        (prefix + Lanes.Rotate(VInt.ProgramIndex, 1)).StoreMasked(y, ctx.Base, ctx.Active);
        counts[ctx.Base / Spmd.LaneCount] = ctx.Active.CountActive();
    });

    [Spmd(GenerateGpu = true)]
    public static void Diverge(int[] output, int n) => Spmd.Foreach(n, (in ctx) =>
    {
        var result = VInt.Zero;
        Spmd.If(ctx.Active, VInt.ProgramIndex > 2, m => result = result.Blend(m, 7), m => result = result.Blend(m, 3));
        var count = VInt.Zero;
        _ = Spmd.While(ctx.Active, running => running & (count < 6), (ref s) =>
        {
            count = count.Blend(s.Active, count + 1);
            s.Break(count > VInt.ProgramIndex);
            s.Continue(VInt.Eq(count, 2));
            result = result.Blend(s.Active, result + count);
        }, 12);
        result.StoreMasked(output, ctx.Base, ctx.Active);
    });

    [Spmd(GenerateGpu = true)]
    public static void Group(int[] keys, int[] output, int n) => Spmd.Foreach(n, (in ctx) =>
    {
        VInt k = Memory.Gather(keys, ctx.Index, ctx.Active);
        VInt result = VInt.Zero;
        foreach (var (key, mask) in Spmd.ForeachUnique(k, ctx.Active))
            result = result.Blend(mask, key * mask.CountActive());
        foreach (int lane in Spmd.ForeachActive(ctx.Active))
            result += k.GetLane(lane);
        result.StoreMasked(output, ctx.Base, ctx.Active);
    });

    [Spmd(GenerateGpu = true)]
    public static void Scatter(int[] indices, float[] output, int n) => Spmd.Foreach(n, (in ctx) =>
    {
        var keys = Memory.Gather(indices, ctx.Index, ctx.Active);
        Memory.Scatter(output, keys, ctx.Index.ToFloat(), ctx.Active);
    });

    [Spmd(GenerateGpu = true)]
    public static void GangAtomic(int[] counters, int[] output, int n) => Spmd.Foreach(n, (in ctx) =>
    {
        int group = ctx.Base / Spmd.LaneCount;
        int a = Atomic.Add(counters, group, 2);
        int b = Atomic.Min(counters, group, 4);
        int c = Atomic.Max(counters, group, 3);
        int d = Atomic.CompareExchange(counters, group, -1, 4);
        new VInt(a + (10 * b) + (100 * c) + (1000 * d)).StoreMasked(output, ctx.Base, ctx.Active);
    });

    [Spmd(GenerateGpu = true)]
    public static void Histogram(int[] indices, int[] output, int n) => Spmd.Foreach(n, (in ctx) =>
    {
        var keys = Memory.GatherCoherent(indices, ctx.Index, ctx.Active);
        Atomic.Add(output, keys, VInt.One, ctx.Active);
    });

    [Spmd(GenerateGpu = true)]
    public static void Pack(int[] output, int n) => Spmd.Foreach(n, (in ctx) =>
    {
        var selected = ctx.Active & VInt.Neq(ctx.Index & 3, 1);
        var x = LaneBits.PopCount(ctx.Index) + LaneBits.TrailingZeros(ctx.Index) + LaneBits.LeadingZeros(ctx.Index);
        _ = Memory.PackedStoreActive(output, ctx.Base, x, selected);
    });

    [Spmd(GenerateGpu = true)]
    public static void HalfTransform(Half[] input, Half[] output, int n) => Spmd.Foreach(n, (in ctx) =>
    {
        var x = HalfIO.Gather(input, ctx.Index, ctx.Active);
        HalfIO.Store(output, ctx.Base, VectorMath.Clamp(x * 2f, -2f, 3f), ctx.Active);
    });
}

public partial class VulkanTests
{
    [Theory]
    [InlineData(0, "Memory.StoreFence();", "ISPC206")]
    [InlineData(0, "Memory.Prefetch<int>(a, c.Base);", "ISPC206")]
    [InlineData(0, "Memory.Prefetch<int>(a, c.Index, c.Active);", "ISPC206")]
    [InlineData(0, "var rows = Spmd.PreferRows(a, 0, n, 1);", "ISPC206")]
    [InlineData(0, "var peel = Memory.StreamingPeel(new float[32], 0, n);", "ISPC206")]
    [InlineData(0, "var peel = Memory.StreamingPeel(new double[32], 0, n);", "ISPC206")]
    [InlineData(32, "var bits = VMaskB.All.ToBitmask();", "ISPC202")]
    [InlineData(32, "var bits = VMask.CombineBits(VMask.All, VMask.All, VMask.All, VMask.All);", "ISPC202")]
    [InlineData(3, "c.Index.StoreMasked(a, c.Base, c.Active);", "ISPC200")]
    [InlineData(0, "c.Index.StoreMasked(a, 0, c.Active);", "ISPC205")]
    [InlineData(0, "Memory.Scatter(a, c.Index, Memory.Gather(a, c.Index), c.Active);", "ISPC205")]
    [InlineData(0, "Console.WriteLine(c.Base);", "ISPC202")]
    public async Task RejectInvalidManualCode(int lanes, string body, string diagnostic)
    {
        var compilation = GeneratorCachingTests.CreateCompilationFor($$"""
            using System;
            using IspcSharp;
            public static partial class Bad
            {
                [Spmd(GenerateGpu = true, GpuLaneCount = {{lanes}})]
                public static void Test(int[] a, int n) => Spmd.Foreach(n, (in c) => { {{body}} });
            }
            """);
        var diagnostics = await compilation.WithAnalyzers([new GpuDiagnosticsAnalyzer()]).GetAnalyzerDiagnosticsAsync();
        Assert.Equal(diagnostic, Assert.Single(diagnostics).Id);
        var generated = GeneratorCachingTests.CreateDriverFor().RunGenerators(compilation).GetRunResult();
        Assert.DoesNotContain(generated.GeneratedTrees, s => s.FilePath.EndsWith("_Gpu.g.cs", StringComparison.Ordinal));
    }

    [Requires("ISPCSHARP_VULKAN")]
    public void ManualNarrowWideAndBallots()
    {
        using var gpu = GpuDevice.Create();
        const int n = 256;
        byte[] x = [.. Enumerable.Range(0, n * 4).Select(i => (byte)i)];
        var y = new byte[x.Length];
        using var src = gpu.Upload(x);
        using var dst = gpu.Allocate<byte>(x.Length);
        ManualKernels.Narrow_Simd(x, y, n);
        ManualKernels.Narrow_Gpu(gpu, src, dst, n);
        Assert.Equal(y, dst.Download());
        if (gpu.SupportsFloat64)
        {
            float[] a = [.. Enumerable.Range(0, n).Select(i => (i - 127) / 13f)];
            using var input = gpu.Upload(a);
            using var output = gpu.Allocate<float>(n);
            ManualKernels.Wide_Gpu(gpu, input, output, n);
            Assert.Equal(a.Select(v => (float)(Math.Cos(v) + Math.Atan(v))), output.Download(),
                (reference, actual) => Math.Abs(reference - actual) < 0.00001);
        }

        if (gpu.SupportsInt64)
        {
            int[] data = [.. Enumerable.Range(0, n).Select(i => i % 9)];
            var masks = new ulong[n / Spmd.LaneCount];
            var values = new int[n];
            using var ints = gpu.Upload(data);
            using var bits = gpu.Allocate<ulong>(masks.Length);
            using var result = gpu.Allocate<int>(n);
            ManualKernels.Ballots(data, masks, values, n);
            ManualKernels.Ballots_Gpu(gpu, ints, bits, result, n);
            Assert.Equal(masks, bits.Download());
            Assert.Equal(values, result.Download());
        }
    }

    [Requires("ISPCSHARP_VULKAN")]
    public void ManualPackedIntegerAlgorithms()
    {
        using var gpu = GpuDevice.Create();
        const int n = 16781;
        var random = new Random(44);
        byte[] x = new byte[n];
        random.NextBytes(x);
        sbyte[] y = Array.ConvertAll(x, v => unchecked((sbyte)(v + 77)));
        short[] z = Array.ConvertAll(x, v => unchecked((short)(v * 235)));
        using var a = gpu.Upload(x);
        using var b = gpu.Upload(y);
        using var c = gpu.Upload(z);
        Assert.Equal(ManualKernels.PackedDot(x, y), ManualKernels.PackedDot_Gpu(gpu, a, b));
        Assert.Equal(ManualKernels.SignedDot(y, y), ManualKernels.SignedDot_Gpu(gpu, b, b));
        Assert.Equal(ManualKernels.ShortDot(z, z), ManualKernels.ShortDot_Gpu(gpu, c, c));
        ushort[] u = Array.ConvertAll(z, v => unchecked((ushort)v));
        using var d = gpu.Upload(u);
        Assert.Equal(ManualKernels.MixedShortDot(u, z), ManualKernels.MixedShortDot_Gpu(gpu, d, c));

        uint[] words = Array.ConvertAll(x, v => v * 12345671u);
        byte[] lengths = Array.ConvertAll(x, v => (byte)(v % 33));
        byte[] expected = Enumerable.Repeat((byte)171, n * 8).ToArray();
        using var input = gpu.Upload(words);
        using var widths = gpu.Upload(lengths);
        using var output = gpu.Upload(expected);
        Assert.Equal(ManualKernels.Fields(words, lengths, expected), ManualKernels.Fields_Gpu(gpu, input, widths, output));
        Assert.Equal(expected, output.Download());
        widths.Upload(new byte[] { 33 });
        _ = Assert.Throws<ArgumentException>(() => ManualKernels.Fields_Gpu(gpu, input, widths, output));
        Assert.Equal(expected, output.Download());
        if (gpu.SupportsInt64)
        {
            ulong[] wide = Array.ConvertAll(words, v => ((ulong)v << 32) | v);
            lengths = Array.ConvertAll(x, v => (byte)(v % 65));
            widths.Upload(lengths);
            using var w = gpu.Upload(wide);
            using var result = gpu.Allocate<int>(1);
            using var batch = gpu.CreateCommandList();
            ManualKernels.WideFields_Gpu(batch, w, widths, output, result);
            _ = batch.SubmitAndWait();
            Assert.Equal(ManualKernels.WideFields(wide, lengths, expected), result.Download()[0]);
            Assert.Equal(expected, output.Download());
        }
    }

    [Requires("ISPCSHARP_VULKAN")]
    public void ManualLanesAndMasks()
    {
        using var gpu = GpuDevice.Create();
        const int n = 37 * 11;
        float[] x = [.. Enumerable.Range(0, n).Select(i => (float)((i % 19) - 7))];
        using var src = gpu.Upload(x);
        using var dst = gpu.Allocate<float>(n);
        var expected = new float[n];
        ManualKernels.Transform_Simd(x, expected, n);
        ManualKernels.Transform_Gpu(gpu, src, dst, n);
        Assert.Equal(expected, dst.Download(), (a, b) => Math.Abs(a - b) < 0.00001);
        ManualKernels.Row_ParallelSimd(x, expected, 37, 11);
        ManualKernels.Row_Gpu(gpu, src, dst, 37, 11);
        Assert.Equal(expected, dst.Download());
        Half[] halves = Array.ConvertAll(x, v => (Half)v);
        using var half = gpu.Upload(halves);
        using var result = gpu.Allocate<Half>(n);
        ManualKernels.HalfTransform_Gpu(gpu, half, result, n);
        var reference = new Half[n];
        ManualKernels.HalfTransform(halves, reference, n);
        Assert.Equal(reference, result.Download());
    }

    [Requires("ISPCSHARP_VULKAN")]
    public void ManualCollectivesAndControl()
    {
        using var gpu = GpuDevice.Create();
        const int n = 1031;
        int[] x = [.. Enumerable.Range(0, n).Select(i => i % 3)];
        var expected = new int[n];
        var totals = new int[(n + Spmd.LaneCount - 1) / Spmd.LaneCount];
        using var src = gpu.Upload(x);
        using var dst = gpu.Allocate<int>(n);
        using var sums = gpu.Allocate<int>(totals.Length);
        ManualKernels.Exchange_Simd(x, expected, totals, n);
        ManualKernels.Exchange_Gpu(gpu, src, dst, sums, n);
        Assert.Equal(expected, dst.Download());
        Assert.Equal(totals, sums.Download());
        ManualKernels.Warp_Gpu(gpu, dst, sums, n);
        Assert.Equal(Enumerable.Range(0, n).Select(i => (i % 32) + ((i + 1) % 32)), dst.Download());
        Assert.Equal(Enumerable.Repeat(32, 32).Append(7), sums.Download().Take(33));
        using var fallback = GpuDevice.Create(enableSubgroupArithmetic: false);
        using var lanes = fallback.Allocate<int>(n);
        using var groups = fallback.Allocate<int>(totals.Length);
        ManualKernels.Warp_Gpu(fallback, lanes, groups, n);
        Assert.Equal(dst.Download(), lanes.Download());
        Assert.Equal(sums.Download().Take(33), groups.Download().Take(33));
        ManualKernels.Diverge(expected, n);
        ManualKernels.Diverge_Gpu(gpu, dst, n);
        Assert.Equal(expected, dst.Download());
        ManualKernels.Group(x, expected, n);
        ManualKernels.Group_Gpu(gpu, src, dst, n);
        Assert.Equal(expected, dst.Download());
    }

    [Requires("ISPCSHARP_VULKAN")]
    public void ScalarAtomicsUpdateOnceAndBroadcastTheResult()
    {
        const int n = 513;
        int[] counters = [.. Enumerable.Range(0, (n + Spmd.LaneCount - 1) / Spmd.LaneCount)];
        var expected = new int[n];
        using var gpu = GpuDevice.Create();
        using var input = gpu.Upload(counters);
        using var output = gpu.Allocate<int>(n);
        ManualKernels.GangAtomic_Simd(counters, expected, n);
        ManualKernels.GangAtomic_Gpu(gpu, input, output, n);
        Assert.Equal(counters, input.Download());
        Assert.Equal(expected, output.Download());
    }

    [Requires("ISPCSHARP_VULKAN")]
    public void ManualIndirectAndPacked()
    {
        using var gpu = GpuDevice.Create();
        const int n = 513;
        int[] x = [.. Enumerable.Range(0, n).Select(i => i % 17)];
        using var keys = gpu.Upload(x);
        using var output = gpu.Upload(new float[17]);
        using var counts = gpu.Upload(new int[17]);
        using var packed = gpu.Upload(new int[n]);
        using var batch = gpu.CreateCommandList();
        ManualKernels.Scatter_Gpu(batch, keys, output, n);
        ManualKernels.Histogram_Gpu(batch, keys, counts, n);
        ManualKernels.Pack_Gpu(batch, packed, n);
        _ = batch.SubmitAndWait();
        var expected = new float[17];
        ManualKernels.Scatter(x, expected, n);
        Assert.Equal(expected, output.Download());
        Assert.Equal(x.GroupBy(k => k).Select(g => g.Count()), counts.Download());
        var values = new int[n];
        ManualKernels.Pack(values, n);
        Assert.Equal(values, packed.Download());
    }
}
