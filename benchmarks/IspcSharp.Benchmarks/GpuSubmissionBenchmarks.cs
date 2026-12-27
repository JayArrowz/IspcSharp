using System;
using System.Diagnostics;
using System.Linq;
using System.Threading.Tasks;
using IspcSharp.Vulkan;
using static IspcSharp.Benchmarks.GeneratedKernels;

namespace IspcSharp.Benchmarks;

internal static partial class GpuBenchmarks
{
    // Only use APIs available in 2.0 so the same binary can measure both runtimes.
    public static void Submissions()
    {
        using var gpu = GpuDevice.Create();
        Console.WriteLine(gpu.Name);
        Console.WriteLine("Elements,Scalar,SIMD,Immediate,List,Async3,ResidentList");
        foreach (int n in new[] { 4096, 131072 })
        {
            float[] data = [.. Enumerable.Range(0, n).Select(i => (float)(i % 63))];
            float[] expected = [.. data.Select(v => (2 * v * v) + v)];
            float[][] read = [new float[n], new float[n], new float[n]];
            using var input = gpu.Upload(data);
            using var output = gpu.Allocate<float>(n);
            using var list = gpu.CreateCommandList();
            var tasks = new Task<GpuProfile?>[3];

            void Scalar()
            {
                for (int i = 0; i < n; i++)
                    read[0][i] = (2 * data[i] * data[i]) + data[i];
            }

            void Immediate()
            {
                input.Upload(data);
                ComponentDot32_Gpu(gpu, input, output, n);
                output.Download(read[0]);
            }

            void Queue(int index)
            {
                list.Upload(input, data);
                ComponentDot32_Gpu(list, input, output, n);
                list.Download(output, read[index]);
            }

            void Batch()
            {
                Queue(0);
                _ = list.SubmitAndWait();
            }

            void Async()
            {
                for (int j = 0; j < tasks.Length; j++)
                {
                    Queue(j);
                    tasks[j] = list.SubmitAsync();
                }

                Task.WaitAll(tasks);
            }

            void Resident()
            {
                ComponentDot32_Gpu(list, input, output, n);
                _ = list.SubmitAndWait();
            }

            Action[] paths = [Scalar, () => ComponentDot_Simd(data, read[0], n), Immediate, Batch, Async, Resident];
            var timings = paths.Select(_ => new double[15]).ToArray();
            for (int round = -5; round < timings[0].Length; round++)
            {
                for (int j = 0; j < paths.Length; j++)
                {
                    int k = (j + round + paths.Length) % paths.Length;
                    int count = k == 4 ? 3 : 1;
                    int repeats = 30 / count;
                    Array.Fill(read[0], -1f);
                    long start = Stopwatch.GetTimestamp();
                    for (int iteration = 0; iteration < repeats; iteration++)
                        paths[k]();
                    double us = Stopwatch.GetElapsedTime(start).TotalMicroseconds / (count * repeats);
                    if (round >= 0)
                        timings[k][round] = us;
                    if (k == 5)
                        output.Download(read[0]);
                    for (int i = 0; i < count; i++)
                    {
                        if (!expected.SequenceEqual(read[i]))
                            throw new InvalidOperationException($"Wrong result for path {k}.");
                    }
                }
            }

            Console.WriteLine(n + "," + string.Join(",", timings.Select(v => v.Order().ElementAt(7).ToString("F3"))));
        }
    }
}
