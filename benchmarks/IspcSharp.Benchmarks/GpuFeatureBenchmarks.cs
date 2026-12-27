using System;
using System.Linq;
using System.Threading.Tasks;
using IspcSharp.Vulkan;
using static IspcSharp.Benchmarks.GeneratedKernels;

namespace IspcSharp.Benchmarks;

internal static partial class GpuBenchmarks
{
    public static void Features()
    {
        using var gpu = GpuDevice.Create();
        Console.WriteLine($"Vulkan device = {gpu.Name}, CPU threads = {Environment.ProcessorCount}");
        Console.WriteLine("Median microseconds including submission and completion");
        Console.WriteLine(gpu.SupportsLargeMatrixTiles
            ? "Kernel,Size,SIMD,ParallelSIMD,Resident8x8,Resident16x16"
            : "Kernel,Size,SIMD,ParallelSIMD,Resident8x8");
        foreach (int size in new[] { 128, 512 })
        {
            var a = new float[size, size];
            var b = new float[size, size];
            var c = new float[size, size];
            var random = new Random(42);
            for (int i = 0; i < size; i++)
            {
                for (int j = 0; j < size; j++)
                {
                    a[i, j] = random.Next(-8, 9);
                    b[i, j] = random.Next(-8, 9);
                }
            }

            using var left = gpu.Upload(a);
            using var right = gpu.Upload(b);
            using var result = gpu.Allocate<float>(c.Length);
            void Simd() => MatMulT_Simd(a, b, c, size, size, size);
            void ParallelRows() => _ = Parallel.For(0, size, row => MatMulTRow_Simd(a, b, c, row, size, size));
            void Tile8() => MatMulT_Gpu(gpu, left, right, result, size, size, size);
            void Tile16() => gpu.MatMul(left, right, result, size, size, size, true, tileSize: 16);
            Simd();
            Tile8();
            Check(c.Cast<float>().ToArray(), result.Download());
            if (gpu.SupportsLargeMatrixTiles)
            {
                Tile16();
                Check(c.Cast<float>().ToArray(), result.Download());
                Measure("MatMulT", size, Simd, ParallelRows, Tile8, Tile16);
            }
            else
            {
                Measure("MatMulT", size, Simd, ParallelRows, Tile8);
            }
        }

        Console.WriteLine("Kernel,Elements,SIMD,ParallelSIMD,Resident");
        const int Count = 4194304;
        int[] ints = [.. Enumerable.Range(0, Count).Select(i => i % 457)];
        using var input = gpu.Upload(ints);
        using var output = gpu.Allocate<long>(1);
        if (gpu.SupportsInt64)
        {
            void Wide() => WideSum_Gpu(gpu, input, Count, output);
            Wide();
            Check(new[] { WideSum_Simd(ints, Count) }, output.Download());
            Measure("WideSum", Count, () => _ = WideSum_Simd(ints, Count),
                () => _ = WideSum_ParallelSimd(ints, Count), Wide);
        }

        float[] data = Array.ConvertAll(ints, i => (float)i);
        using var values = gpu.Upload(data);
        using var packed = gpu.Allocate<float>(Count);
        using var written = gpu.Allocate<int>(1);
        float[] target = new float[Count];
        void Compact() => Filter_Gpu(gpu, values, packed, 228f, Count, written);
        Compact();
        int expected = Filter_Simd(data, target, 228f, Count);
        Check(new[] { expected }, written.Download());
        Check(target[..expected], packed.Download()[..expected]);
        Console.WriteLine("Kernel,Elements,SIMD,Resident");
        Measure("Filter", Count, () => _ = Filter_Simd(data, target, 228f, Count), Compact);

        Console.WriteLine("Kernel,Elements,SIMD,ParallelSIMD,WithTransfers");
        const int N = 65536;
        float[] source = [.. data.Take(N).Select(x => x / 457)];
        float[] zero = new float[N], real = new float[N], imag = new float[N];
        using var re = gpu.Allocate<float>(N);
        using var im = gpu.Allocate<float>(N);
        using var batch = gpu.CreateCommandList();
        void Cpu(bool parallel)
        {
            source.CopyTo(real, 0);
            zero.CopyTo(imag, 0);
            if (parallel)
                FftBench.ParallelFft(real, imag, N);
            else
                Transform_Simd(real, imag);
        }

        void TransformGpu()
        {
            batch.Upload(re, source);
            batch.Upload(im, zero);
            Transform_Gpu(batch, re, im);
            batch.Download(re, real);
            batch.Download(im, imag);
            _ = batch.SubmitAndWait();
        }

        source.CopyTo(real, 0);
        Transform(real, imag);
        float[] reference = [.. real, .. imag];
        TransformGpu();
        // Scale the error bound by the transform norm. The same relative bound
        // applies to bins near zero and the much larger DC component.
        double norm = Math.Sqrt(reference.Sum(x => (double)x * x));
        double error = Math.Sqrt(real.Concat(imag).Zip(reference)
            .Sum(v => Math.Pow(v.First - v.Second, 2))) / norm;
        if (!(error < 1e-5))
            throw new InvalidOperationException($"FFT relative L2 error {error}.");
        Console.WriteLine($"FFT relative L2 error against scalar = {error:E3}");
        Measure("FFT", N, () => Cpu(false), () => Cpu(true), TransformGpu);
    }
}
