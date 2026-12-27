using System;
using System.Diagnostics;
using System.Linq;
using IspcSharp.Vulkan;

namespace IspcSharp.Benchmarks;

internal static class CopyBenchmarks
{
    private static double Median(Action body)
    {
        for (int i = 0; i < 128; i++)
            body();
        var times = new double[501];
        for (int i = 0; i < times.Length; i++)
        {
            long start = Stopwatch.GetTimestamp();
            body();
            times[i] = Stopwatch.GetElapsedTime(start).TotalMicroseconds;
        }

        Array.Sort(times);
        return times[times.Length / 2];
    }

    internal static void WidenControl()
    {
        using var gpu = GpuDevice.Create();
        foreach (int n in new[] { 262144, 1048576 })
        {
            using var input = gpu.Upload(Enumerable.Range(0, n).Select(i => (ushort)i).ToArray());
            using var output = gpu.Allocate<ushort>(n);
            double a = Median(() => GeneratedKernels.WidenWords_Gpu(gpu, input, output, n));
            double b = Median(() => GeneratedKernels.WidenWords32_Gpu(gpu, input, output, n));
            if (!output.Download().SequenceEqual(Enumerable.Range(0, n).Select(i => (ushort)(7 * i + 13))))
                throw new InvalidOperationException("Unexpected widening result.");
            Console.WriteLine(FormattableString.Invariant($"WidenWords,{n},{a:F2},{b:F2}"));
        }
    }

    internal static void Run()
    {
        using var gpu = GpuDevice.Create();
        Console.WriteLine("Words,HostCopyUs,StagedUploadUs,MappedCopyUs");
        foreach (int n in new[] { 4096, 65536, 262144 })
        {
            using var list = gpu.CreateCommandList();
            using var mapped = gpu.AllocateMapped<int>(n);
            using var output = gpu.Allocate<int>(n);
            var host = Enumerable.Range(0, n).ToArray();
            host.CopyTo(gpu.MapStorage(mapped));
            var copy = new int[n];
            double cpu = Median(() => host.CopyTo(copy, 0));
            double staging = Median(() =>
            {
                list.Upload(output, host);
                _ = list.SubmitAndWait();
            });
            output.Upload(new int[n]);
            double direct = Median(() =>
            {
                list.Copy(mapped, output, 0, 0, n);
                _ = list.SubmitAndWait();
            });
            if (!copy.SequenceEqual(output.Download()))
                throw new InvalidOperationException("Copy mismatch.");
            Console.WriteLine(FormattableString.Invariant($"{n},{cpu:F2},{staging:F2},{direct:F2}"));
        }
    }
}
