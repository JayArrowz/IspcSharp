using System;
using System.Linq;
using System.Threading.Tasks;
using IspcSharp.Vulkan;
using Xunit;

namespace IspcSharp.Tests;

public static partial class GpuKernels
{
    [Spmd(GenerateGpu = true)]
    public static void OffsetRoot(float[] input, float[] output, int offset, int n)
    {
        foreach (int i in Spmd.Range(n))
            output[i + offset] = MathF.Cbrt(input[i]);
    }

    [Spmd(GenerateGpu = true, GenerateParallel = false)]
    public static void Move(SamplePoint[] points, SamplePoint[] output, int n)
    {
        foreach (int i in Spmd.Range(n))
        {
            SamplePoint point = points[i];
            point.Id = point.Id + 3;
            output[i] = point;
            output[i].Position = points[i].Position * 2f;
        }
    }

    [Spmd(GenerateGpu = true)]
    public static void Fused(float[] a, float[] b, float[] c, float[] d, float[] e, int n)
    {
        foreach (int i in Spmd.Range(n))
            b[i] = a[i] + c[i];
        foreach (int i in Spmd.Range(n))
            e[i] = b[i] * d[i];
    }
}

public partial class VulkanTests
{
    [Requires("ISPCSHARP_VULKAN")]
    public void GeneratedScansAndFiltersRespectTailOrderAndOffsets()
    {
        using var gpu = GpuDevice.Create();
        using var batch = gpu.CreateCommandList();
        foreach (int n in new[] { 0, 1, 127, 128, 129, 17003 })
        {
            int[] data = [.. Enumerable.Range(0, n).Select(i => (i % 7) - 3)];
            using var values = gpu.Upload(data);
            using var scan = gpu.Allocate<int>(n);
            using var output = gpu.Upload(Enumerable.Repeat(-77, n + 1).ToArray());
            using var count = gpu.Allocate<int>(1);
            batch.PrefixSum(values, scan, n);
            FeatureKernels.FilterInt_Gpu(batch, values, output, n, count);
            _ = batch.SubmitAndWait();
            int total = 0;
            Assert.Equal(data.Select(i => total += i).ToArray(), scan.Download());
            int[] expected = Enumerable.Repeat(-77, n + 1).ToArray();
            Assert.Equal(FeatureKernels.FilterInt(data, expected, n), count.Download()[0]);
            Assert.Equal(expected, output.Download());

            float[] floats = Array.ConvertAll(data, x => (float)x);
            using var input = gpu.Upload(floats);
            using var result = gpu.Allocate<float>(n);
            int written = FeatureKernels.Filter_Gpu(gpu, input, result, 0f, n);
            Assert.Equal(floats.Where(x => x > 0).Select(x => 2 * x), result.Download().Take(written));
        }
    }

    [Requires("ISPCSHARP_VULKAN")]
    public void ScalarWideningMultipleAndTiledReductions()
    {
        using var gpu = GpuDevice.Create();
        const int n = 257 * 67;
        int[] ints = [.. Enumerable.Range(0, n).Select(i => 500000 + i)];
        float[] floats = Array.ConvertAll(ints, i => (float)((i % 17) - 8));
        using var x = gpu.Upload(ints);
        using var y = gpu.Upload(floats);
        using var result = gpu.Allocate<float>(2);
        Assert.Equal(int.MinValue, TestKernels.MaxReturn_Gpu(gpu, x, 0));
        Assert.Equal(ints.Max(), TestKernels.MaxReturn_Gpu(gpu, x, n));
        Assert.Equal(floats.Sum(), TestKernels.SumReturn_Gpu(gpu, y, n));
        TestKernels.SumAndMin_Gpu(gpu, y, result, n);
        Assert.Equal(new[] { floats.Sum(), floats.Min() }, result.Download());
        TestKernels.TiledSum_Gpu(gpu, y, result, 257, 67);
        Assert.Equal(floats.Sum(), result.Download()[0]);
        if (gpu.SupportsInt64)
            Assert.Equal(ints.Sum(i => (long)i), LongKernels.WideSum_Gpu(gpu, x, n));
        if (gpu.SupportsFloat64)
            Assert.Equal(floats.Sum(i => (double)i), TestKernels.PreciseSum_Gpu(gpu, y, n));
    }

    [Requires("ISPCSHARP_VULKAN")]
    public void SeedsCapturesOffsetsAndUniformStructures()
    {
        using var gpu = GpuDevice.Create();
        float[] data = [-8, -2.5f, 0, 2.5f, 27];
        using var input = gpu.Upload(data);
        using var output = gpu.Upload(new float[7]);
        GpuKernels.OffsetRoot_Gpu(gpu, input, output, 2, 5);
        Assert.Equal(new float[] { 0, 0, -2, MathF.Cbrt(-2.5f), 0, MathF.Cbrt(2.5f), 3 },
            output.Download(), (a, b) => Math.Abs(a - b) < 0.00001f);
        _ = Assert.Throws<ArgumentException>(() => GpuKernels.OffsetRoot_Gpu(gpu, input, input, 1, 4));
        RegressionKernels.RoundAwayF_Gpu(gpu, input, output, 5);
        Assert.Equal(new float[] { -8, -3, 0, 3, 27 }, output.Download()[..5]);
        ConstKernels.StaticReadonlyBias_Gpu(gpu, input, output, 5);
        Assert.Equal(data.Select(x => x + 0.75f), output.Download()[..5]);
        Assert.Equal(30f, FastPathKernels.Max_Gpu(gpu, input, 30f, 0, 5));
        using var other = gpu.Allocate<float>(5);
        StructKernels.MulByUniformComplex_Gpu(gpu, input, input, output, other, new Complex { Re = 2, Im = 3 }, 5);
        Assert.Equal(data.Select(x => -x), output.Download()[..5]);
        Assert.Equal(data.Select(x => 5 * x), other.Download());
        if (gpu.SupportsInt64)
        {
            using var bytes = gpu.Upload(Enumerable.Repeat((byte)2, 5011).ToArray());
            Assert.Equal(10017L, OptimizedKernels.Sum_Gpu(gpu, bytes, 11, 5011));
            Assert.Equal(17L, OptimizedKernels.Sum_Gpu(gpu, bytes, 11, 11));
            using var table = gpu.Upload(new long[] { 20, 3 });
            using var indices = gpu.Upload(new long[] { 1, 0, -1, 1L << 32 });
            using var gathered = gpu.Allocate<long>(4);
            LongKernels.GatherIndexed_Gpu(gpu, table, indices, gathered, 4);
            Assert.Equal(new long[] { 6, 40, 0, 0 }, gathered.Download());
        }
    }

    [Requires("ISPCSHARP_VULKAN")]
    public void IntegerAndFloatingPointWidths()
    {
        using var gpu = GpuDevice.Create();
        int[] a = [-921, 20, -33, 97], b = [5, -3, -7, 12];
        using var x = gpu.Upload(a);
        using var y = gpu.Upload(b);
        using var q = gpu.Allocate<int>(4);
        using var r = gpu.Allocate<int>(4);
        TestKernels.IntDivMod_Gpu(gpu, x, y, q, r, 4);
        Assert.Equal(a.Zip(b, (i, j) => i / j), q.Download());
        Assert.Equal(a.Zip(b, (i, j) => i % j), r.Download());
        uint[] u = [0, 100, 1u << 31, uint.MaxValue];
        using var unsigned = gpu.Upload(u);
        using var product = gpu.Allocate<uint>(4);
        FeatureKernels.Unsigned_Gpu(gpu, unsigned, product, 100, 4);
        FeatureKernels.Unsigned(u, u, 100, 4);
        Assert.Equal(u, product.Download());
        Half[] halves = [(Half)0.25f, (Half)(-5.123f), (Half)1.234f];
        using var h = gpu.Upload(halves);
        FeatureKernels.HalfScale_Gpu(gpu, h, h, halves.Length);
        FeatureKernels.HalfScale(halves, halves, halves.Length);
        Assert.Equal(halves, h.Download());
        short[] small = [short.MinValue, -112, 32767];
        using var s = gpu.Upload(small);
        FeatureKernels.MultiplyStreams_Gpu(gpu, s, s, s, 3);
        FeatureKernels.MultiplyStreams(small, small, small, 3);
        Assert.Equal(small, s.Download());
        if (gpu.SupportsInt64)
        {
            long[] longs = [1L << 43, -8, -53];
            using var l = gpu.Upload(longs);
            LongKernels.Scale_Gpu(gpu, l, l, 10000000001L, 3);
            LongKernels.Scale(longs, longs, 10000000001L, 3);
            Assert.Equal(longs, l.Download());
        }

        if (gpu.SupportsFloat64)
        {
            double[] doubles = [0, 1.25, -0.75, 13.5];
            using var d = gpu.Upload(doubles);
            TestKernels.DoubleTonemap_Gpu(gpu, d, d, 0.6123456789, 4);
            TestKernels.DoubleTonemap(doubles, doubles, 0.6123456789, 4);
            Assert.Equal(doubles, d.Download(), (a, b) => Math.Abs(a - b) < 1e-12);
        }
    }

    [Requires("ISPCSHARP_VULKAN")]
    public void AtomicScatterGatherAndControlFlow()
    {
        using var gpu = GpuDevice.Create();
        int[] keys = [.. Enumerable.Range(0, 513).Select(i => i % 7)];
        using var input = gpu.Upload(keys);
        using var bins = gpu.Upload(new int[7]);
        FeatureKernels.Histogram_Gpu(gpu, input, bins, keys.Length);
        int[] counts = new int[7];
        FeatureKernels.Histogram(keys, counts, keys.Length);
        Assert.Equal(counts, bins.Download());
        using var result = gpu.Upload(new int[keys.Length]);
        FeatureKernels.PlainLookup_Gpu(gpu, bins, input, result, 3, keys.Length);
        int[] expected = new int[keys.Length];
        FeatureKernels.PlainLookup(counts, keys, expected, 3, keys.Length);
        Assert.Equal(expected, result.Download());
        FeatureKernels.TileCountdown_Gpu(gpu, input, result, 27, 19);
        FeatureKernels.TileCountdown(keys, expected, 27, 19);
        Assert.Equal(expected, result.Download());
        using var indices = gpu.Upload(new[] { 2, -1, 0, 999, 1 });
        gpu.Scatter(input, indices, bins, 5);
        Assert.Equal(new[] { 2, 4, 0 }, bins.Download()[..3]);
        _ = Assert.Throws<ArgumentException>(() => gpu.Scatter(input, indices, input, 5));
    }

    [Requires("ISPCSHARP_VULKAN")]
    public void FusedLoopsAndStructLayouts()
    {
        using var gpu = GpuDevice.Create();
        float[] a = [.. Enumerable.Range(0, 135).Select(i => i * 0.25f)];
        float[] b = new float[a.Length], c = new float[a.Length];
        using var x = gpu.Upload(a);
        using var y = gpu.Allocate<float>(a.Length);
        using var z = gpu.Allocate<float>(a.Length);
        GpuKernels.Fused_Gpu(gpu, x, y, x, x, z, a.Length);
        GpuKernels.Fused_Simd(a, b, a, a, c, a.Length);
        Assert.Equal(a.Select(i => (i + i) * i), c);
        Assert.Equal(c, z.Download());
        Pair2[] data = [.. a.Select(i => new Pair2 { X = i, Y = -i })];
        using var src = gpu.Upload(data);
        using var dst = gpu.Allocate<Pair2>(a.Length);
        StridedKernels.WholeStruct_Gpu(gpu, src, dst, 0.25f, a.Length);
        StridedKernels.SwapScale_Gpu(gpu, dst, a.Length);
        var expected = new Pair2[a.Length];
        StridedKernels.WholeStruct(data, expected, 0.25f, a.Length);
        StridedKernels.SwapScale(expected, a.Length);
        Assert.Equal(expected, dst.Download());

        SamplePoint[] points = [.. a.Select((x, i) => new SamplePoint { Position = x, Id = i })];
        using var original = gpu.Upload(points);
        using var moved = gpu.Allocate<SamplePoint>(points.Length);
        var cpu = new SamplePoint[points.Length];
        GpuKernels.Move(points, cpu, points.Length);
        GpuKernels.Move_Gpu(gpu, original, moved, points.Length);
        Assert.Equal(cpu, moved.Download());
        var tail = new SamplePoint[7];
        moved.Download(tail, 128);
        Assert.Equal(cpu[128..], tail);
        _ = Assert.Throws<ArgumentException>(() => moved.Download(tail, 1));
    }

    [Requires("ISPCSHARP_VULKAN")]
    public void MatrixTilesAndRadixTwoTransform()
    {
        using var gpu = GpuDevice.Create();
        const int rows = 17, inner = 19, cols = 11;
        var a = new float[rows, inner];
        var b = new float[inner, cols];
        var bt = new float[cols, inner];
        var c = new float[rows, cols];
        for (int k = 0; k < inner; k++)
        {
            for (int i = 0; i < rows; i++)
                a[i, k] = i - k;
            for (int j = 0; j < cols; j++)
                bt[j, k] = b[k, j] = j + k;
        }

        using var left = gpu.Upload(a);
        using var right = gpu.Upload(b);
        using var transposed = gpu.Upload(bt);
        using var output = gpu.Allocate<float>(c.Length);
        ScaffoldKernels.MatMulF(a, b, c, rows, inner, cols);
        ScaffoldKernels.MatMulF_Gpu(gpu, left, right, output, rows, inner, cols);
        Assert.Equal(c.Cast<float>(), output.Download());
        int tile = gpu.TuneMatMul(left, transposed, output, rows, inner, cols, true);
        Assert.True(tile is 8 or 16);
        gpu.MatMul(left, transposed, output, rows, inner, cols, true, tileSize: tile);
        Assert.Equal(c.Cast<float>(), output.Download());
        float[] real = [.. Enumerable.Range(0, 256).Select(i => MathF.Sin(i))];
        float[] imag = new float[real.Length];
        using var re = gpu.Upload(real);
        using var im = gpu.Upload(imag);
        ScaffoldKernels.Fft_Gpu(gpu, re, im, real.Length);
        ScaffoldKernels.Fft(real, imag, real.Length);
        Assert.Equal(real, re.Download(), (a, b) => Math.Abs(a - b) < 0.0001f);
        Assert.Equal(imag, im.Download(), (a, b) => Math.Abs(a - b) < 0.0001f);
        _ = Assert.Throws<ArgumentException>(() => gpu.Fft(re, re));
    }

    [Requires("ISPCSHARP_VULKAN")]
    public async Task AsyncTransfersSurviveListReuseAndDisposal()
    {
        using var gpu = GpuDevice.Create();
        using var x = gpu.Allocate<int>(513);
        using var y = gpu.Allocate<short>(5);
        int[] host = Enumerable.Repeat(1, x.Length).ToArray();
        int[] before = new int[3], sums = new int[x.Length];
        short[] small = new short[3];
        Task<GpuProfile?> pending;
        using (var commands = gpu.CreateCommandList(gpu.SupportsTimestamps))
        {
            commands.Upload(x, host);
            Array.Clear(host);
            commands.Download(x, before, 3);
            commands.PrefixSum(x, x, x.Length);
            commands.Upload(y, new short[] { -1234, 12, 33 }, 1);
            commands.Download(x, sums);
            commands.Download(y, small, 1);
            pending = commands.SubmitAsync();
            using var empty = gpu.CreateCommandList();
            Assert.Null(await empty.SubmitAsync());
        }

        var timing = await pending;
        if (gpu.SupportsTimestamps)
            Assert.Equal(8, timing!.CommandMicroseconds.Count);
        Assert.Equal(new[] { 1, 1, 1 }, before);
        Assert.Equal(Enumerable.Range(1, x.Length), sums);
        Assert.Equal(new short[] { -1234, 12, 33 }, small);
        using var reused = gpu.CreateCommandList();
        reused.Upload(x, new[] { 100 });
        var submitted = reused.SubmitAsync();
        Assert.Equal(100, x.Download()[0]);
        Assert.Null(await submitted);
    }
}
