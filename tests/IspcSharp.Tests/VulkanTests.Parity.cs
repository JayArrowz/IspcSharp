using System;
using System.Linq;
using IspcSharp.Vulkan;
using Xunit;

namespace IspcSharp.Tests;

public static partial class TestKernels
{
    [Spmd(GenerateGpu = true)]
    public static void DoubleSine(double[] x, double[] y, int count)
    {
        foreach (int i in Spmd.Range(count))
            y[i] = Math.Sin(x[i]);
    }
}

public partial class VulkanTests
{
    [Requires("ISPCSHARP_VULKAN")]
    public void ScatterElectsLastLaneAcrossGroupsAndClearsTickets()
    {
        using var gpu = GpuDevice.Create();
        const int n = 1031, size = 43;
        int[] keys = [.. Enumerable.Range(0, n).Select(i => (i * 3) % size)];
        int[] values = [.. Enumerable.Range(0, n).Select(i => i - 517)];
        float[] floats = Array.ConvertAll(values, i => (float)i);
        using var input = gpu.Upload(floats);
        using var indices = gpu.Upload(keys);
        using var output = gpu.Upload(new float[size]);
        using var words = gpu.Upload(values);
        using var bytes = gpu.Upload(new byte[size]);
        using var batch = gpu.CreateCommandList();
        TestKernels.ScatterKernel_Gpu(batch, input, indices, output, n);
        ByteShortKernels.ByteScatterWrite_Gpu(batch, bytes, indices, words, n);
        TestKernels.ScatterKernel_Gpu(batch, input, indices, output, 3);
        _ = batch.SubmitAndWait();
        var expected = new float[size];
        TestKernels.ScatterKernel(floats, keys, expected, n);
        TestKernels.ScatterKernel(floats, keys, expected, 3);
        Assert.Equal(expected, output.Download());
        var narrow = new byte[size];
        ByteShortKernels.ByteScatterWrite(narrow, keys, values, n);
        Assert.Equal(narrow, bytes.Download());
        TestKernels.GatherScatterRoundtrip_Gpu(gpu, input, indices, output, n);
        TestKernels.GatherScatterRoundtrip(floats, keys, expected, n);
        Assert.Equal(expected, output.Download());
        _ = Assert.Throws<ArgumentException>(() => TestKernels.ScatterKernel_Gpu(gpu, input, indices, input, n));

        indices.Upload(new[] { -1, size, int.MaxValue });
        TestKernels.ScatterKernel_Gpu(gpu, input, indices, output, 3);
        Assert.Equal(expected, output.Download());
        if (gpu.SupportsInt64)
        {
            long[] large = Array.ConvertAll(values, i => ((long)i << 35) + 7);
            long[] offsets = Array.ConvertAll(keys, i => (long)i);
            using var a = gpu.Upload(large);
            using var b = gpu.Upload(offsets);
            using var c = gpu.Upload(new long[size]);
            var reference = new long[size];
            LongKernels.ScatterIndexed(large, offsets, reference, n);
            LongKernels.ScatterIndexed_Gpu(gpu, a, b, c, n);
            Assert.Equal(reference, c.Download());
            b.Upload(new long[] { -1, 1L << 32 });
            LongKernels.ScatterIndexed_Gpu(gpu, a, b, c, 2);
            Assert.Equal(reference, c.Download());

            ulong[] table = [.. Enumerable.Range(0, size).Select(i => (ulong)i + (1UL << 40))];
            ulong[] ids = Array.ConvertAll(keys, i => (ulong)i);
            ids[2] = ulong.MaxValue;
            using var source = gpu.Upload(table);
            using var index = gpu.Upload(ids);
            using var dest = gpu.Upload(new ulong[size]);
            var result = new ulong[size];
            PerformanceKernels.Lookup(table, ids, result, n);
            PerformanceKernels.Lookup_Gpu(gpu, source, index, dest, n);
            Assert.Equal(result, dest.Download());
        }

        if (gpu.SupportsFloat64)
        {
            double[] d = Array.ConvertAll(values, i => i * 1.125);
            double[] offsets = Array.ConvertAll(keys, i => i + 0.25);
            using var a = gpu.Upload(d);
            using var b = gpu.Upload(offsets);
            using var c = gpu.Upload(new double[size]);
            var reference = new double[size];
            TestKernels.DoubleScatter(d, offsets, reference, n);
            TestKernels.DoubleScatter_Gpu(gpu, a, b, c, n);
            Assert.Equal(reference, c.Download());
        }
    }

    [Requires("ISPCSHARP_VULKAN")]
    public void UniformRowsAndFlattenedBlocks()
    {
        const int rows = 19, cols = 133;
        using var gpu = GpuDevice.Create();
        float[] data = [.. Enumerable.Range(0, rows * cols).Select(i => i * 0.25f)];
        float[] offsets = [.. Enumerable.Range(0, rows).Select(i => (float)i - 9)];
        var input = new float[rows, cols];
        var expected = new float[rows, cols];
        for (int i = 0; i < data.Length; i++)
            input[i / cols, i % cols] = data[i];
        using var src = gpu.Upload(input);
        using var bias = gpu.Upload(offsets);
        using var dst = gpu.Allocate<float>(data.Length);
        ScaffoldKernels.AddRowBias(input, offsets, expected, rows, cols);
        ScaffoldKernels.AddRowBias_Gpu(gpu, src, bias, dst, rows, cols);
        Assert.Equal(expected.Cast<float>(), dst.Download());
        ScaffoldKernels.ScaleBlocks(data, offsets, rows, cols);
        ScaffoldKernels.ScaleBlocks_Gpu(gpu, src, bias, rows, cols);
        Assert.Equal(data, src.Download());
        _ = Assert.Throws<ArgumentException>(() => ScaffoldKernels.ScaleBlocks_Gpu(gpu, src, bias, rows + 1, cols));
    }

    [Requires("ISPCSHARP_VULKAN")]
    public void ReductionEpiloguesAndHelperLocals()
    {
        using var gpu = GpuDevice.Create();
        const int n = 17003;
        int[] ints = [.. Enumerable.Range(0, n).Select(i => i % 23)];
        float[] x = Array.ConvertAll(ints, i => (float)i - 10);
        using var input = gpu.Upload(x);
        using var stats = gpu.Allocate<Stats>(1);
        using var batch = gpu.CreateCommandList();
        foreach (int length in new[] { 0, 7, 128, n })
        {
            StructKernels.Summarize_Gpu(batch, input, length, stats);
            _ = batch.SubmitAndWait();
            Assert.Equal(StructKernels.Summarize(x, length), stats.Download()[0]);
            Assert.Equal(ConstKernels.ConstWeightedSum(x, length), ConstKernels.ConstWeightedSum_Gpu(gpu, input, length), 3);
        }

        var zeros = new float[n];
        input.Upload(zeros);
        Assert.Equal(ConstKernels.ConstWeightedSum(zeros, n), ConstKernels.ConstWeightedSum_Gpu(gpu, input, n));
        using var a = gpu.Upload(ints);
        using var b = gpu.Allocate<int>(n);
        using var c = gpu.Allocate<int>(n);
        ConstKernels.ConstNameMatchesField_Gpu(gpu, a, b, c, n);
        int[] first = new int[n], second = new int[n];
        ConstKernels.ConstNameMatchesField(ints, first, second, n);
        Assert.Equal(first, b.Download());
        Assert.Equal(second, c.Download());
    }

    [Requires("ISPCSHARP_VULKAN")]
    public void FixedArraysInLocalsUniformsAndHelpers()
    {
        using var gpu = GpuDevice.Create();
        const int n = 259;
        int[] indices = [.. Enumerable.Range(0, n).Select(i => i % 3)];
        float[] x = Array.ConvertAll(indices, i => i - 0.25f);
        var p = new Poly { Bias = -1, Coef = [3, 2, -1], Tag = [4, -7] };
        var narrow = new NarrowFields { Flag = 100, Scale = -300, B = [250, 3, 21], S = [-30000, 32000, -1] };
        using var xs = gpu.Upload(x);
        using var sel = gpu.Upload(indices);
        using var ys = gpu.Allocate<float>(n);
        using var tags = gpu.Allocate<int>(n);
        var expected = new float[n];
        var expectedTags = new int[n];
        StructKernels.ApplyPoly(x, x, x, x, x, expected, n);
        StructKernels.ApplyPoly_Gpu(gpu, xs, xs, xs, xs, xs, ys, n);
        Assert.Equal(expected, ys.Download());
        StructKernels.PolyTags(x, expected, expectedTags, n);
        StructKernels.PolyTags_Gpu(gpu, xs, ys, tags, n);
        Assert.Equal(expected, ys.Download());
        Assert.Equal(expectedTags, tags.Download());
        StructKernels.EvalUniformPoly(x, expected, p, n);
        StructKernels.EvalUniformPoly_Gpu(gpu, xs, ys, p, n);
        Assert.Equal(expected, ys.Download());
        StructKernels.ScaleBySelectedCoef(x, expected, p, 2, n);
        StructKernels.ScaleBySelectedCoef_Gpu(gpu, xs, ys, p, 2, n);
        Assert.Equal(expected, ys.Download());
        StructKernels.PolyThroughLocal(x, expected, p, n);
        StructKernels.PolyThroughLocal_Gpu(gpu, xs, ys, p, n);
        Assert.Equal(expected, ys.Download());
        Assert.Equal(StructKernels.SumCoefs(p), StructKernels.SumCoefs_Gpu(gpu, p));
        StructKernels.SelectCoefPerLane(indices, expected, expectedTags, p, n);
        using var batch = gpu.CreateCommandList();
        StructKernels.SelectCoefPerLane_Gpu(batch, sel, ys, tags, p, n);
        p.Coef[0] = 99;
        _ = batch.SubmitAndWait();
        Assert.Equal(expected, ys.Download());
        Assert.Equal(expectedTags, tags.Download());
        StructKernels.NarrowStructLocal(indices, expectedTags, narrow, n);
        StructKernels.NarrowStructLocal_Gpu(gpu, sel, tags, narrow, n);
        Assert.Equal(expectedTags, tags.Download());
        StructKernels.NarrowStructUniform(indices, expectedTags, narrow, n);
        StructKernels.NarrowStructUniform_Gpu(gpu, sel, tags, narrow, n);
        Assert.Equal(expectedTags, tags.Download());
        p.Coef = [3, 2];
        _ = Assert.Throws<ArgumentException>(() => StructKernels.SumCoefs_Gpu(gpu, p));
    }

    [Requires("ISPCSHARP_VULKAN")]
    public void WideUniformArraysPreserveTypesAndPushAlignment()
    {
        using var gpu = GpuDevice.Create();
        if (!gpu.SupportsInt64 || !gpu.SupportsFloat64)
            return;
        var w = new Wide64 { D = [2.75, -3.5, 1.0000000000001], L = [1L << 45, -33, long.MaxValue], B = [0, 129, 255] };
        var p = new Poly { Bias = -1, Coef = [3, 2, -1], Tag = [4, -7] };
        const int n = 145;
        int[] keys = [.. Enumerable.Range(0, n).Select(i => i % 3)];
        double[] d = Array.ConvertAll(keys, i => (double)i);
        long[] l = Array.ConvertAll(keys, i => (long)i);
        using var i32 = gpu.Upload(keys);
        using var f32 = gpu.Allocate<float>(n);
        using var out32 = gpu.Allocate<int>(n);
        StructKernels.SelectWide32_Gpu(gpu, i32, f32, out32, w, n);
        Assert.Equal(keys.Select(i => (float)w.D[i]), f32.Download());
        Assert.Equal(keys.Select(i => (int)w.L[i]), out32.Download());
        using var i64 = gpu.Upload(l);
        using var l1 = gpu.Allocate<long>(n);
        using var l2 = gpu.Allocate<long>(n);
        using var l3 = gpu.Allocate<long>(n);
        StructKernels.SelectInLongKernel_Gpu(gpu, i64, l1, l2, l3, w, p, n);
        Assert.Equal(keys.Select(i => w.L[i]), l1.Download());
        Assert.Equal(keys.Select(i => (long)p.Tag[i & 1]), l2.Download());
        Assert.Equal(keys.Select(i => (long)w.B[i]), l3.Download());
        using var f64 = gpu.Upload(d);
        using var d1 = gpu.Allocate<double>(n);
        using var d2 = gpu.Allocate<double>(n);
        using var d3 = gpu.Allocate<double>(n);
        StructKernels.SelectInDoubleKernel_Gpu(gpu, f64, d1, d2, d3, w, p, n);
        Assert.Equal(keys.Select(i => w.D[i]), d1.Download());
        Assert.Equal(keys.Select(i => (double)p.Coef[i]), d2.Download());
        Assert.Equal(keys.Select(i => (double)w.B[i]), d3.Download());
    }

    [Requires("ISPCSHARP_VULKAN")]
    public void DoubleTranscendentalsMatchScalar()
    {
        using var gpu = GpuDevice.Create();
        if (!gpu.SupportsFloat64)
            return;
        double[] values = [.. Enumerable.Range(0, 2011).Select(i => (i / 40.0) - 2), 1e4, 1e6];
        using var input = gpu.Upload(values);
        using var output = gpu.Allocate<double>(values.Length);
        TestKernels.DoubleMath_Gpu(gpu, input, output, values.Length);
        var reference = new double[values.Length];
        TestKernels.DoubleMath(values, reference, values.Length);
        Assert.Equal(reference, output.Download(), Close);

        double[] angles = [double.MaxValue, -1e80, 16777216, 16777217, -1e20,
            .. Enumerable.Range(25, 999).Select(e => Math.ScaleB(1.234567890123456, e))];
        using var radians = gpu.Upload(angles);
        TestKernels.DoubleSine_Gpu(gpu, radians, output, angles.Length);
        Assert.Equal(angles.Select(Math.Sin), output.Download().Take(angles.Length),
            (a, b) => Math.Abs(a - b) < 5e-14);

        double[] bases = [-2, -2, -2, -2, 0, 0, 0, 1, 0.25, 3, 2, double.PositiveInfinity, 0.5, 1e-80, -0.0, double.NegativeInfinity, double.NaN, -1];
        double[] powers = [2, 3, -3, 0.5, 2, -1, 0, 0, -2, 0.75, 300, -2, 300, 0.5, -3, 0.5, 0, double.PositiveInfinity];
        using var x = gpu.Upload(bases);
        using var y = gpu.Upload(powers);
        RegressionKernels.PowD_Gpu(gpu, x, y, output, bases.Length);
        Assert.Equal(bases.Zip(powers, Math.Pow), output.Download().Take(bases.Length), Close);

        static bool Close(double a, double b) => a.Equals(b) ||
            (double.IsFinite(a) && double.IsFinite(b) && Math.Abs(a - b) <= 1e-11 * Math.Abs(a));
    }
}
