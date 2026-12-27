using System;
using System.Diagnostics;
using System.Linq;
using IspcSharp.Vulkan;
using static IspcSharp.Benchmarks.GeneratedKernels;

namespace IspcSharp.Benchmarks;

/// <summary>Opt-in paired wall-clock measurements. No Vulkan device needed for the default benchmark suite.</summary>
internal static partial class GpuBenchmarks
{
    public static void Run()
    {
        using var gpu = GpuDevice.Create();
        if (gpu.IsSoftware && Environment.GetEnvironmentVariable("ISPCSHARP_REQUIRE_GPU") == "1")
            throw new InvalidOperationException($"Hardware Vulkan required, selected {gpu.Name}.");
        Console.WriteLine($"Vulkan device = {gpu.Name}, software = {gpu.IsSoftware}, CPU threads = {Environment.ProcessorCount}");
        Console.WriteLine("Median microseconds per call, including queue submission and completion");
        Console.WriteLine("Kernel,Elements,SIMD,ParallelSIMD,Resident,WithTransfers");
        foreach (int count in new[] { 4096, 262144, 4194304 })
        {
            FloatKernels(gpu, count);
            IntegerKernel(gpu, count);
            GatherAndReductions(gpu, count);
        }

        Fractal(gpu, 512);
        Fractal(gpu, 1024);
        Console.WriteLine("Chain,Elements,SIMD,ParallelSIMD,Immediate,OneBatch");
        foreach (int count in new[] { 4096, 262144, 4194304 })
            Chain(gpu, count);
    }

    public static void Reductions(bool enableSubgroupArithmetic)
    {
        using var gpu = GpuDevice.Create(enableSubgroupArithmetic);
        Console.WriteLine($"Reduction path = {(gpu.SubgroupArithmeticEnabled ? "subgroup arithmetic" : "shared memory")}");
        Console.WriteLine($"Vulkan device = {gpu.Name}, software = {gpu.IsSoftware}, CPU threads = {Environment.ProcessorCount}");
        Console.WriteLine("Median microseconds per reduction, including submission and completion");
        Console.WriteLine("Kernel,Elements,SIMD,ParallelSIMD,Resident,Batched16,WithTransfers");
        foreach (int count in new[] { 4096, 262144, 4194304, 16777216 })
            CompareReductions(gpu, count);
    }

    private static void CompareReductions(GpuDevice gpu, int n)
    {
        const int Repeats = 16;
        // Ternary inputs keep all partial sums exactly representable up to 2^24 elements.
        var random = new Random(1729);
        float[] a = new float[n], b = new float[n], cpu = new float[1], readback = new float[1];
        for (int i = 0; i < n; i++)
        {
            a[i] = random.Next(-1, 2);
            b[i] = random.Next(-1, 2);
        }

        using var x = gpu.Upload(a);
        using var y = gpu.Upload(b);
        using var result = gpu.Allocate<float>(1);
        using var batch = gpu.CreateCommandList();

        void Compare(string name, Action scalar, Action simd, Action parallel, Action<IGpuDispatcher> dispatch, bool dot)
        {
            void Batched()
            {
                for (int i = 0; i < Repeats; i++)
                    dispatch(batch);
                _ = batch.SubmitAndWait();
            }

            void Transfers()
            {
                x.Upload(a);
                if (dot)
                    y.Upload(b);
                dispatch(gpu);
                result.Download(readback);
            }

            scalar();
            float expected = cpu[0];
            simd();
            Check([expected], cpu);
            parallel();
            Check([expected], cpu);
            Transfers();
            Check(cpu, readback);
            Batched();
            Check(cpu, result.Download());

            var times = Medians(simd, parallel, () => dispatch(gpu), Batched, Transfers);
            times[3] /= Repeats;
            PrintTimes(name, n, times);
            if (gpu.SupportsTimestamps)
            {
                using var profiled = gpu.CreateCommandList(profile: true);
                Profile(name, n, () =>
                {
                    dispatch(profiled);
                    return profiled.SubmitAndWait()!;
                });
            }
        }

        Compare("SumOfSquares", () => SumOfSquares(a, cpu, n), () => SumOfSquares_Simd(a, cpu, n),
            () => SumOfSquares_ParallelSimd(a, cpu, n), d => SumOfSquares_Gpu(d, x, result, n), false);
        Compare("DotProduct", () => DotProduct(a, b, cpu, n), () => DotProduct_Simd(a, b, cpu, n),
            () => DotProduct_ParallelSimd(a, b, cpu, n), d => DotProduct_Gpu(d, x, y, result, n), true);
    }

    private static void FloatKernels(GpuDevice gpu, int n)
    {
        float[] a = [.. Enumerable.Range(0, n).Select(i => i % 1024 / 256f)];
        float[] b = [.. Enumerable.Range(0, n).Select(i => i % 89 / 16f)];
        float[] cpu = new float[n], result = new float[n];
        using var x = gpu.Upload(a);
        using var y = gpu.Upload(b);
        using var z = gpu.Allocate<float>(n);

        void Add() => VectorAdd_Gpu(gpu, x, y, z, n);
        void AddTransfers()
        {
            x.Upload(a);
            y.Upload(b);
            Add();
            z.Download(result);
        }

        VectorAdd(a, b, cpu, n);
        AddTransfers();
        Check(cpu, result);
        Measure("VectorAdd", n, () => VectorAdd_Simd(a, b, cpu, n),
            () => VectorAdd_ParallelSimd(a, b, cpu, n), Add, AddTransfers);

        void MultiplyAdd() => FloatStreams.MultiplyAdd_Gpu(gpu, x, 1.5f, y, z, n);
        void MultiplyAddTransfers()
        {
            x.Upload(a);
            y.Upload(b);
            MultiplyAdd();
            z.Download(result);
        }

        FloatStreams.MultiplyAdd(a, 1.5f, b, cpu, n);
        MultiplyAddTransfers();
        Check(cpu, result);
        Measure("MultiplyAdd", n, () => FloatStreams.MultiplyAdd_Simd(a, 1.5f, b, cpu, n),
            () => FloatStreams.MultiplyAdd_ParallelSimd(a, 1.5f, b, cpu, n), MultiplyAdd, MultiplyAddTransfers);

        void Map() => Tonemap_Gpu(gpu, x, z, 0.8f, n);
        void MapTransfers()
        {
            x.Upload(a);
            Map();
            z.Download(result);
        }

        Tonemap(a, cpu, 0.8f, n);
        MapTransfers();
        for (int i = 0; i < n; i++)
        {
            if (!(MathF.Abs(cpu[i] - result[i]) <= 1e-6f))
                throw new InvalidOperationException($"Tonemap mismatch at {i}.");
        }

        Measure("Tonemap", n, () => Tonemap_Simd(a, cpu, 0.8f, n),
            () => Tonemap_ParallelSimd(a, cpu, 0.8f, n), Map, MapTransfers);

        void Axpy() => Saxpy_Gpu(gpu, x, y, 0.5f, n);
        void AxpyTransfers()
        {
            x.Upload(a);
            y.Upload(b);
            Axpy();
            y.Download(result);
        }

        b.CopyTo(cpu, 0);
        Saxpy(a, cpu, 0.5f, n);
        AxpyTransfers();
        Check(cpu, result);
        Measure("Saxpy", n, () => Saxpy_Simd(a, cpu, 0.5f, n),
            () => Saxpy_ParallelSimd(a, cpu, 0.5f, n), Axpy, AxpyTransfers);
    }

    private static void IntegerKernel(GpuDevice gpu, int n)
    {
        int[] data = [.. Enumerable.Range(0, n).Select(i => unchecked(i * 123456789))];
        int[] cpu = new int[n], result = new int[n];
        using var x = gpu.Upload(data);
        using var y = gpu.Allocate<int>(n);

        void Mix() => IntMix_Gpu(gpu, x, y, n);
        void Transfers()
        {
            x.Upload(data);
            Mix();
            y.Download(result);
        }

        IntMix(data, cpu, n);
        Transfers();
        Check(cpu, result);
        Measure("IntMix", n, () => IntMix_Simd(data, cpu, n),
            () => IntMix_ParallelSimd(data, cpu, n), Mix, Transfers);
    }

    private static void GatherAndReductions(GpuDevice gpu, int n)
    {
        // Small integral values keep even the largest sum exactly representable in FP32.
        float[] a = [.. Enumerable.Range(0, n).Select(i => (float)(i % 3))];
        float[] b = [.. Enumerable.Range(0, n).Select(i => (float)(i % 2))];
        int[] indices = [.. Enumerable.Range(0, n).Select(i => unchecked(i * 123457) & (n - 1))];
        float[] cpu = new float[n], result = new float[n], scalar = new float[1], readback = new float[1];
        using var x = gpu.Upload(a);
        using var y = gpu.Upload(b);
        using var offsets = gpu.Upload(indices);
        using var z = gpu.Allocate<float>(n);
        using var sum = gpu.Allocate<float>(1);

        void Gather() => GatherRead_Gpu(gpu, x, offsets, z, n);
        void GatherTransfers()
        {
            x.Upload(a);
            offsets.Upload(indices);
            Gather();
            z.Download(result);
        }

        GatherRead(a, indices, cpu, n);
        GatherTransfers();
        Check(cpu, result);
        Measure("GatherRead", n, () => GatherRead_Simd(a, indices, cpu, n),
            () => GatherRead_ParallelSimd(a, indices, cpu, n), Gather, GatherTransfers);

        void Squares() => SumOfSquares_Gpu(gpu, x, sum, n);
        void SquaresTransfers()
        {
            x.Upload(a);
            Squares();
            sum.Download(readback);
        }

        SumOfSquares(a, scalar, n);
        SquaresTransfers();
        Check(scalar, readback);
        Measure("SumOfSquares", n, () => SumOfSquares_Simd(a, scalar, n),
            () => SumOfSquares_ParallelSimd(a, scalar, n), Squares, SquaresTransfers);

        void Dot() => DotProduct_Gpu(gpu, x, y, sum, n);
        void DotTransfers()
        {
            x.Upload(a);
            y.Upload(b);
            Dot();
            sum.Download(readback);
        }

        DotProduct(a, b, scalar, n);
        DotTransfers();
        Check(scalar, readback);
        Measure("DotProduct", n, () => DotProduct_Simd(a, b, scalar, n),
            () => DotProduct_ParallelSimd(a, b, scalar, n), Dot, DotTransfers);
    }

    private static void Chain(GpuDevice gpu, int n)
    {
        const int Steps = 8;
        float[] input = [.. Enumerable.Range(0, n).Select(i => i % 1024 / 256f)];
        float[] a = new float[n], b = new float[n];
        using var src = gpu.Upload(input);
        using var x = gpu.Allocate<float>(n);
        using var y = gpu.Allocate<float>(n);
        using var commands = gpu.CreateCommandList();

        void Cpu(bool parallel)
        {
            for (int i = 0; i < Steps; i++)
            {
                float[] from = i == 0 ? input : i % 2 == 1 ? a : b;
                float[] to = i % 2 == 0 ? a : b;
                if (parallel)
                    Tonemap_ParallelSimd(from, to, 0.8f, n);
                else
                    Tonemap_Simd(from, to, 0.8f, n);
            }
        }

        void Run(IGpuDispatcher dispatcher)
        {
            for (int i = 0; i < Steps; i++)
                Tonemap_Gpu(dispatcher, i == 0 ? src : i % 2 == 1 ? x : y, i % 2 == 0 ? x : y, 0.8f, n);
        }

        void Batched()
        {
            Run(commands);
            _ = commands.SubmitAndWait();
        }

        Run(gpu);
        float[] immediate = y.Download();
        Batched();
        Check(immediate, y.Download());
        Cpu(false);
        for (int i = 0; i < n; i++)
        {
            if (!(MathF.Abs(immediate[i] - b[i]) <= 1e-5f))
                throw new InvalidOperationException($"Tonemap chain mismatch at {i}.");
        }

        Measure("Tonemap×8", n, () => Cpu(false), () => Cpu(true), () => Run(gpu), Batched);
        if (!gpu.SupportsTimestamps)
        {
            Console.WriteLine("No compute timestamps available.");
            return;
        }

        // Query writes and result collection are deliberately outside the wall-clock comparison.
        using var profiled = gpu.CreateCommandList(profile: true);
        Profile("Tonemap×8", n, () =>
        {
            Run(profiled);
            return profiled.SubmitAndWait()!;
        });
        Profile("Upload", n, () => src.ProfileUpload(input));
        Profile("Download", n, () => src.ProfileDownload(a));
        Check(input, a);
        using var result = gpu.Allocate<float>(1);
        Profile("DotProduct", n, () =>
        {
            DotProduct_Gpu(profiled, src, x, result, n);
            return profiled.SubmitAndWait()!;
        });
    }

    private static void Profile(string name, int count, Func<GpuProfile> operation)
    {
        const int Samples = 101;
        double[] device = new double[Samples], host = new double[Samples];
        double[] submit = new double[Samples], wait = new double[Samples];
        for (int i = -10; i < Samples; i++)
        {
            long start = Stopwatch.GetTimestamp();
            var sample = operation();
            if (i >= 0)
            {
                host[i] = Stopwatch.GetElapsedTime(start).TotalMicroseconds;
                device[i] = sample.GpuMicroseconds;
                submit[i] = sample.SubmissionElapsed.TotalMicroseconds;
                wait[i] = sample.WaitElapsed.TotalMicroseconds;
            }
        }

        Array.Sort(device);
        Array.Sort(host);
        Array.Sort(submit);
        Array.Sort(wait);
        Console.WriteLine(FormattableString.Invariant($"Profile-{name},{count},HostUs={host[50]:F3},SubmitUs={submit[50]:F3},WaitUs={wait[50]:F3},DeviceUs={device[50]:F3}"));
    }

    private static void Fractal(GpuDevice gpu, int w)
    {
        int n = w * w;
        int[] cpu = new int[n], result = new int[n];
        using var output = gpu.Allocate<int>(n);
        float step = 2.5f / w;
        void Render() => Mandelbrot_Gpu(gpu, output, -2, -1.25f, step, step, 256, w, w);
        void Transfers()
        {
            Render();
            output.Download(result);
        }

        Mandelbrot(cpu, -2, -1.25f, step, step, 256, w, w);
        Transfers();
        Check(cpu, result);
        Measure("Mandelbrot", n, () => Mandelbrot_Simd(cpu, -2, -1.25f, step, step, 256, w, w),
            () => Mandelbrot_ParallelSimd(cpu, -2, -1.25f, step, step, 256, w, w), Render, Transfers);
    }

    private static void Check<T>(T[] reference, T[] actual) where T : IEquatable<T>
    {
        if (!reference.AsSpan().SequenceEqual(actual))
            throw new InvalidOperationException($"GPU mismatch at element {reference.AsSpan().CommonPrefixLength(actual)}.");
    }

    private static void Measure(string name, int n, params Action[] variants)
        => PrintTimes(name, n, Medians(variants));

    private static double[] Medians(params Action[] variants)
    {
        const int Samples = 11;
        var timings = new double[variants.Length][];
        for (int i = 0; i < variants.Length; i++)
        {
            timings[i] = new double[Samples];
            _ = Batch(variants[i]);
            _ = Batch(variants[i]);
        }

        // Rotate order to avoid always measuring one backend immediately after the same workload.
        for (int s = 0; s < Samples; s++)
        {
            for (int j = 0; j < variants.Length; j++)
            {
                int index = (s + j) % variants.Length;
                timings[index][s] = Batch(variants[index]);
            }
        }

        foreach (double[] samples in timings)
            Array.Sort(samples);
        return [.. timings.Select(samples => samples[Samples / 2])];
    }

    private static void PrintTimes(string name, int n, double[] times)
    {
        Console.Write($"{name},{n}");
        foreach (double us in times)
            Console.Write(FormattableString.Invariant($",{us:F3}"));
        Console.WriteLine();
    }

    private static double Batch(Action action)
    {
        long start = Stopwatch.GetTimestamp();
        int calls = 0;
        TimeSpan elapsed;
        do
        {
            action();
            calls++;
            elapsed = Stopwatch.GetElapsedTime(start);
        } while (elapsed.TotalMilliseconds < 20);

        return elapsed.TotalMicroseconds / calls;
    }
}
