using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using IspcSharp.Vulkan;

// Compiled into the diagnostic binary only. Host time includes waiting for
// completion. Vulkan timestamp intervals overlap and must not be added to it.
internal static partial class GpuVisibility
{
    private static readonly List<(int Kind, int Bytes, long HostNs, GpuProfile Profile)> timings = new(2048);
    private static readonly bool batched = Environment.GetEnvironmentVariable("GPU_BATCHED") == "1";
    private static readonly Dictionary<int, int[]> readbacks = new();

    private static void ProfileBatch(int kind, ReadOnlySpan<int> source, int words)
    {
        if (batched)
        {
            // One submission, without timestamp instrumentation. Download
            // takes a whole array, so cache exact sizes for the NPC queries.
            if (!readbacks.TryGetValue(words, out var destination))
                readbacks[words] = destination = words == Masks.Length ? Masks : new int[words];
            using var list = device.CreateCommandList();
            list.Upload(kind == 0 ? players : npcs, source);
            if (kind == 0)
                PlayerMasks_Gpu(list, players, output, words * 32);
            else
                NpcMasks_Gpu(list, npcs, output, words * 32, source.Length - words);
            list.Download(output, destination);
            list.SubmitAndWait();
            if (destination != Masks)
                destination.CopyTo(Masks, 0);
            return;
        }

        long start = Stopwatch.GetTimestamp();
        var upload = (kind == 0 ? players : npcs).ProfileUpload(source);
        long uploaded = Stopwatch.GetTimestamp();
        using var commands = device.CreateCommandList(profile: true);
        if (kind == 0)
            PlayerMasks_Gpu(commands, players, output, words * 32);
        else
            NpcMasks_Gpu(commands, npcs, output, words * 32, source.Length - words);
        var dispatch = commands.SubmitAndWait();
        long dispatched = Stopwatch.GetTimestamp();
        var download = output.ProfileDownload(Masks.AsSpan(0, words));
        long done = Stopwatch.GetTimestamp();

        timings.Add((kind, source.Length * 4, Ns(start, uploaded), upload));
        timings.Add((kind, 0, Ns(uploaded, dispatched), dispatch));
        timings.Add((kind, words * 4, Ns(dispatched, done), download));
    }

    private static long Ns(long start, long end) => Stopwatch.GetElapsedTime(start, end).Ticks * 100;

    private static void WriteTimings()
    {
        if (batched)
            return;
        using var file = new StreamWriter("vulkan.csv");
        file.WriteLine("tick,stage,operation,bytes,host_ns,wait_ns,device_ns");
        string[] operations = ["upload", "dispatch", "download"];
        int[] counts = new int[2];
        foreach (var (kind, bytes, host, profile) in timings)
        {
            int i = counts[kind]++;
            long gpuNs = (long)Math.Round(profile.GpuMicroseconds * 1000);
            file.WriteLine($"{i / 3},{kind},{operations[i % 3]},{bytes},{host},{profile.WaitElapsed.Ticks * 100},{gpuNs}");
        }
    }
}
