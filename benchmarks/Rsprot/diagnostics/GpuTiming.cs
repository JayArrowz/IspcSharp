using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;

// Timestamp each command in the same submission as the uninstrumented path.
internal static partial class GpuVisibility
{
    private static readonly List<(int Kind, long Host, long Wait, long Upload, long Dispatch, long Download)> timings = new(600);

    // Preserve tick alignment even when the player cache satisfied the whole batch.
    private static void CachedBatch() => timings.Add((0, 0, 0, 0, 0, 0));

    private static void ProfileBatch(int kind, ReadOnlySpan<int> source, int words)
    {
        long start = Stopwatch.GetTimestamp();
        Queue(commands, kind, source, words);
        var profile = commands.SubmitAndWait();
        long elapsed = Stopwatch.GetElapsedTime(start).Ticks * 100;
        int count = profile.CommandMicroseconds.Count;
        if (kind == 0 ? count is not (3 or 4) : count != 4)
            throw new InvalidOperationException("Unexpected GPU command list.");
        long Ns(int index) => (long)Math.Round(profile.CommandMicroseconds[index] * 1000);
        int kernel = kind == 0 ? count - 2 : 1;
        timings.Add((kind, elapsed, profile.WaitElapsed.Ticks * 100,
            Ns(0) + (kernel == 2 ? Ns(1) : 0), Ns(kernel), Ns(kernel + 1) + (kind == 1 ? Ns(3) : 0)));
    }

    private static void WriteTimings()
    {
        using var file = new StreamWriter("vulkan.csv");
        file.WriteLine("tick,stage,host_ns,wait_ns,upload_ns,dispatch_ns,download_ns");
        int[] counts = new int[2];
        foreach (var (kind, host, wait, upload, dispatch, download) in timings)
            file.WriteLine($"{counts[kind]++},{kind},{host},{wait},{upload},{dispatch},{download}");

        timings.Clear();
    }
}
