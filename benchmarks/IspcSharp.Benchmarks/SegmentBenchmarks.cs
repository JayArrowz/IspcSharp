using System;
using System.Buffers.Binary;
using System.Diagnostics;
using System.Linq;
using IspcSharp.Vulkan;

namespace IspcSharp.Benchmarks;

internal static class SegmentBenchmarks
{
    private static double Median(Action action)
    {
        for (int i = 0; i < 30; i++)
            action();
        double[] samples = new double[101];
        for (int i = 0; i < samples.Length; i++)
        {
            long start = Stopwatch.GetTimestamp();
            action();
            samples[i] = Stopwatch.GetElapsedTime(start).TotalMicroseconds;
        }

        Array.Sort(samples);
        return samples[50];
    }

    internal static void Transfers()
    {
        Console.WriteLine("Bytes,Dedicated,CopyUs");
        foreach (bool dedicated in new[] { false, true })
        {
            using var gpu = GpuDevice.Create(enableSubgroupArithmetic: true, enableTransferQueue: dedicated);
            using var list = gpu.CreateCommandList();
            foreach (int bytes in new[] { 64000, 320000, 16000000 })
            {
                int count = bytes / 4;
                using var from = gpu.AllocateMapped<int>(count);
                using var to = gpu.Allocate<int>(count);
                gpu.MapStorage(from).Fill(count);
                double us = Median(() =>
                {
                    list.Copy(from, to, 0, 0, count);
                    _ = list.SubmitAsync().GetAwaiter().GetResult();
                });
                if (to.Download().Any(x => x != count))
                    throw new InvalidOperationException("Transfer mismatch");
                Console.WriteLine(FormattableString.Invariant($"{bytes},{gpu.TransferQueueEnabled},{us:F2}"));
            }
        }
    }

    internal static void Run()
    {
        const int rows = 2000, length = 256, k = 8;
        var random = new Random(42);
        int[] data = [.. Enumerable.Range(0, rows * length).Select(_ => random.Next())];
        int[] widths = [.. data.Select(x => x % 33)];
        int[] flags = [.. data.Select(x => x & 1)];
        int[] offsets = [.. Enumerable.Range(0, rows + 1).Select(x => x * length)];
        int[] result = new int[data.Length], sizes = new int[rows];
        using var gpu = GpuDevice.Create(enableSubgroupArithmetic:
            Environment.GetEnvironmentVariable("ISPCSHARP_PORTABLE_SEGMENTS") != "1");
        Console.Error.WriteLine($"Full 32-lane subgroups: {gpu.FullSubgroups32Enabled}");
        using var values = gpu.Upload(data);
        using var unsigned = gpu.Upload(data.Select(x => (uint)x).ToArray());
        using var mask = gpu.Upload(flags);
        using var bits = gpu.Upload(widths);
        using var cuts = gpu.Upload(offsets);
        using var output = gpu.Allocate<int>(data.Length);
        using var packed = new GpuPackedBytes(gpu, data.Length * 4);
        using var counts = gpu.Allocate<int>(rows);
        using var batch = gpu.CreateCommandList();
        Console.WriteLine("Operation,Rows,Length,ScalarUs,ResidentGpuUs");
        void Compare(string name, Action scalar, Action enqueue)
        {
            double cpu = Median(scalar);
            double device = Median(() => { enqueue(); _ = batch.SubmitAndWait(); });
            var actual = name == "Pack" ? Array.ConvertAll(packed.Words.Download(), x => (int)x) : output.Download();
            if (!counts.Download().SequenceEqual(sizes))
                throw new InvalidOperationException(name);
            for (int row = 0; row < rows; row++)
            {
                int start = row * (name == "Top8" ? k : length);
                int count = name == "Pack" ? (sizes[row] + 3) / 4 : sizes[row];
                if (!result.AsSpan(start, count).SequenceEqual(actual.AsSpan(start, count)))
                    throw new InvalidOperationException(name);
            }

            Console.WriteLine(FormattableString.Invariant($"{name},{rows},{length},{cpu:F2},{device:F2}"));
        }

        Compare("Scan", () =>
        {
            for (int row = 0; row < rows; row++)
            {
                int sum = 0;
                for (int i = offsets[row]; i < offsets[row + 1]; i++)
                    result[i] = sum = unchecked(sum + data[i]);
                sizes[row] = offsets[row + 1] - offsets[row];
            }
        }, () => batch.SegmentedScan(values, cuts, output, counts));
        Compare("Compact", () =>
        {
            for (int row = 0; row < rows; row++)
            {
                int dest = offsets[row];
                for (int i = dest; i < offsets[row + 1]; i++)
                {
                    if (flags[i] != 0)
                        result[dest++] = data[i];
                }

                sizes[row] = dest - offsets[row];
            }
        }, () => batch.SegmentedCompact(values, mask, cuts, output, counts));
        Compare("Top8", () =>
        {
            for (int row = 0; row < rows; row++)
            {
                int start = k * row, n = 0;
                for (int i = offsets[row]; i < offsets[row + 1]; i++)
                {
                    int j = n;
                    while (j > 0 && data[result[start + j - 1]] < data[i])
                    {
                        if (j < k)
                            result[start + j] = result[start + j - 1];
                        j--;
                    }

                    if (j < k)
                        result[start + j] = i;
                    n = Math.Min(n + 1, k);
                }

                sizes[row] = n;
            }
        }, () => batch.SegmentedTopK(values, cuts, k, output, counts));
        Compare("Pack", () =>
        {
            for (int row = 0; row < rows; row++)
            {
                ulong acc = 0;
                int used = 0, dest = offsets[row];
                for (int i = dest; i < offsets[row + 1]; i++)
                {
                    int w = widths[i];
                    acc = (acc << w) | ((uint)data[i] & ((1UL << w) - 1));
                    used += w;
                    if (used >= 32)
                    {
                        used -= 32;
                        result[dest++] = BinaryPrimitives.ReverseEndianness((int)(acc >> used));
                    }
                }

                sizes[row] = (dest - offsets[row]) * 4 + (used + 7) / 8;
                if (used != 0)
                    result[dest] = BinaryPrimitives.ReverseEndianness((int)(acc << (32 - used)));
            }
        }, () => batch.SegmentedPackBits(unsigned, bits, cuts, packed, length * 4, counts));
    }
}
