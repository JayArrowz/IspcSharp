using System;
using System.Linq;
using IspcSharp.Vulkan;
using static IspcSharp.Benchmarks.GeneratedKernels;

namespace IspcSharp.Benchmarks;

public static partial class GeneratedKernels
{
    [Spmd(GenerateGpu = true)]
    public static void LaneMath(float[] x, float[] y, int n) => Spmd.Foreach(n, (in ctx) =>
    {
        var v = VFloat.LoadMasked(x, ctx.Base, ctx.Active);
        var a = VectorMath.Sqrt(VectorMath.Abs(v)) + 1f;
        VFloat.Select(v > 0, a * 2f, -a).StoreMasked(y, ctx.Base, ctx.Active);
    });

    [Spmd(GenerateGpu = true, GpuLaneCount = 32)]
    public static void LaneMath32(float[] x, float[] y, int n) => Spmd.Foreach(n, (in ctx) =>
    {
        var v = VFloat.LoadMasked(x, ctx.Base, ctx.Active);
        var a = VectorMath.Sqrt(VectorMath.Abs(v)) + 1f;
        VFloat.Select(v > 0, a * 2f, -a).StoreMasked(y, ctx.Base, ctx.Active);
    });

    [Spmd(GenerateGpu = true)]
    public static void LaneRotate(float[] x, float[] y, int n) => Spmd.Foreach(n, (in ctx) =>
    {
        var v = VFloat.LoadMasked(x, ctx.Base, ctx.Active);
        Lanes.Rotate(v, 1).StoreMasked(y, ctx.Base, ctx.Active);
    });

    [Spmd(GenerateGpu = true, GpuLaneCount = 32)]
    public static void LaneRotate32(float[] x, float[] y, int n) => Spmd.Foreach(n, (in ctx) =>
    {
        var v = VFloat.LoadMasked(x, ctx.Base, ctx.Active);
        Lanes.Rotate(v, 1).StoreMasked(y, ctx.Base, ctx.Active);
    });

    [Spmd(GenerateGpu = true)]
    public static void LaneScan(float[] x, float[] y, int n) => Spmd.Foreach(n, (in ctx) =>
    {
        var v = VFloat.LoadMasked(x, ctx.Base, ctx.Active);
        Lanes.ExclusiveScanAdd(v).StoreMasked(y, ctx.Base, ctx.Active);
    });

    [Spmd(GenerateGpu = true, GpuLaneCount = 32)]
    public static void LaneScan32(float[] x, float[] y, int n) => Spmd.Foreach(n, (in ctx) =>
    {
        var v = VFloat.LoadMasked(x, ctx.Base, ctx.Active);
        Lanes.ExclusiveScanAdd(v).StoreMasked(y, ctx.Base, ctx.Active);
    });
}

internal static partial class GpuBenchmarks
{
    public static void Manual()
    {
        using var gpu = GpuDevice.Create();
        Console.WriteLine($"{gpu.Name}, native shuffle = {gpu.SubgroupShuffle32Enabled}, SIMD lanes = {Spmd.LaneCount}");
        Console.WriteLine("Median microseconds including submission and completion");
        Console.WriteLine("Kernel,Elements,SIMD,ParallelSIMD,ResidentHostWidth,Resident32");
        foreach (int n in new[] { 262144, 1048576 })
        {
            float[] x = [.. Enumerable.Range(0, n).Select(i => (float)((i % 47) - 22))];
            var y = new float[n];
            using var input = gpu.Upload(x);
            using var output = gpu.Allocate<float>(n);
            void Compare(string name, Action serial, Action parallel, Action device, Action wide, Func<int, int, float> reference)
            {
                void Verify(float[] data, int width)
                {
                    for (int i = 0; i < n; i++)
                    {
                        if (!(Math.Abs(data[i] - reference(i, width)) <= 0.00001f))
                            throw new InvalidOperationException($"{name} mismatch at {i} with {width} lanes.");
                    }
                }

                serial();
                Verify(y, Spmd.LaneCount);
                parallel();
                Verify(y, Spmd.LaneCount);
                device();
                Verify(output.Download(), Spmd.LaneCount);
                wide();
                Verify(output.Download(), 32);
                Measure(name, n, serial, parallel, device, wide);
            }

            Compare("LaneMath", () => LaneMath_Simd(x, y, n), () => LaneMath_ParallelSimd(x, y, n),
                () => LaneMath_Gpu(gpu, input, output, n), () => LaneMath32_Gpu(gpu, input, output, n),
                (i, _) => (MathF.Sqrt(Math.Abs(x[i])) + 1) * (x[i] > 0 ? 2 : -1));
            Compare("LaneRotate", () => LaneRotate_Simd(x, y, n), () => LaneRotate_ParallelSimd(x, y, n),
                () => LaneRotate_Gpu(gpu, input, output, n), () => LaneRotate32_Gpu(gpu, input, output, n),
                (i, w) => x[i - (i % w) + ((i + 1) % w)]);
            Compare("LaneScan", () => LaneScan_Simd(x, y, n), () => LaneScan_ParallelSimd(x, y, n),
                () => LaneScan_Gpu(gpu, input, output, n), () => LaneScan32_Gpu(gpu, input, output, n),
                (i, w) =>
                {
                    float sum = 0;
                    for (int j = i - (i % w); j < i; j++)
                        sum += x[j];
                    return sum;
                });
        }
    }
}
