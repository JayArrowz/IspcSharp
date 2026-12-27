using System;
using System.Linq;
using IspcSharp.Vulkan;
using static IspcSharp.Benchmarks.GeneratedKernels;

namespace IspcSharp.Benchmarks;

[SpmdStruct]
public struct CurveParameters
{
    [SpmdArray(3)] public float[] Coef;
}

public static partial class GeneratedKernels
{
    [Spmd(GenerateGpu = true)]
    public static void Quadratic(float[] input, float[] output, CurveParameters p, int n)
    {
        foreach (int i in Spmd.Range(n))
        {
            float x = input[i];
            output[i] = p.Coef[0] + (x * (p.Coef[1] + (x * p.Coef[2])));
        }
    }

    [Spmd(GenerateGpu = true)]
    public static float ShiftedSum(float[] input, float offset, int n)
    {
        float sum = 0;
        foreach (int i in Spmd.Range(n))
            sum += input[i];
        return sum + offset;
    }

    [Spmd(GenerateGpu = true)]
    public static void Power64(double[] x, double[] y, double[] output, int n)
    {
        foreach (int i in Spmd.Range(n))
            output[i] = Math.Pow(x[i], y[i]);
    }

    [Spmd(GenerateGpu = true, GenerateParallel = false)]
    public static void Permute(float[] input, int[] indices, float[] output, int n)
    {
        foreach (int i in Spmd.Range(n))
#pragma warning disable ISPC102 // Measure the cost of scattered writes.
            output[indices[i]] = input[i];
#pragma warning restore ISPC102
    }
}

internal static partial class GpuBenchmarks
{
    public static void Parity()
    {
        using var gpu = GpuDevice.Create();
        Console.WriteLine($"Vulkan device = {gpu.Name}, CPU threads = {Environment.ProcessorCount}");
        Console.WriteLine("Median microseconds including submission and completion");
        const int N = 1048576;
        float[] x = [.. Enumerable.Range(0, N).Select(i => (float)(i % 15))];
        var y = new float[N];
        var p = new CurveParameters { Coef = [1, -2, 0.25f] };
        using var input = gpu.Upload(x);
        using var output = gpu.Allocate<float>(N);
        using var sum = gpu.Allocate<float>(1);
        Console.WriteLine("Kernel,Elements,SIMD,ParallelSIMD,Resident");
        void Evaluate() => Quadratic_Gpu(gpu, input, output, p, N);
        Quadratic(x, y, p, N);
        Evaluate();
        Check(y, output.Download());
        Measure("Quadratic", N, () => Quadratic_Simd(x, y, p, N),
            () => Quadratic_ParallelSimd(x, y, p, N), Evaluate);

        void Reduce() => ShiftedSum_Gpu(gpu, input, 17, N, sum);
        Reduce();
        Check(new[] { ShiftedSum(x, 17, N) }, sum.Download());
        Measure("ShiftedSum", N, () => _ = ShiftedSum_Simd(x, 17, N),
            () => _ = ShiftedSum_ParallelSimd(x, 17, N), Reduce);

        if (gpu.SupportsFloat64)
        {
            double[] a = Array.ConvertAll(x, v => 0.5 + v);
            double[] b = Array.ConvertAll(x, v => 0.1 * v);
            var result = new double[N];
            using var left = gpu.Upload(a);
            using var right = gpu.Upload(b);
            using var target = gpu.Allocate<double>(N);
            void Power() => Power64_Gpu(gpu, left, right, target, N);
            Power64(a, b, result, N);
            Power();
            double[] actual = target.Download();
            for (int i = 0; i < N; i++)
            {
                if (!double.IsFinite(actual[i]) || Math.Abs(result[i] - actual[i]) > 1e-11 * result[i])
                    throw new InvalidOperationException($"Power64 mismatch at element {i}.");
            }

            Measure("Power64", N, () => Power64_Simd(a, b, result, N),
                () => Power64_ParallelSimd(a, b, result, N), Power);
        }

        // Odd stride modulo a power of two yields a permutation. The GPU still
        // pays for deterministic last-writer election on arbitrary input.
        int[] keys = [.. Enumerable.Range(0, N).Select(i => (i * 257) & (N - 1))];
        using var indices = gpu.Upload(keys);
        void Scatter() => Permute_Gpu(gpu, input, indices, output, N);
        Permute(x, keys, y, N);
        Scatter();
        Check(y, output.Download());
        Console.WriteLine("Kernel,Elements,SIMD,Resident");
        Measure("Permute", N, () => Permute_Simd(x, keys, y, N), Scatter);
    }
}
