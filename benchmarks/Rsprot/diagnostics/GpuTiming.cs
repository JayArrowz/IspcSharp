using System;
using System.Collections.Generic;
using System.Diagnostics;
using System.IO;
using IspcSharp.Vulkan;

// One submission per stage. Only the device timestamps split the three commands.
internal static partial class GpuVisibility
{
    private static readonly List<(int Kind, long HostNs, GpuProfile Profile)> timings = new(600);

    private static void ProfileBatch(int kind, ReadOnlySpan<int> source, int words)
    {
        long start = Stopwatch.GetTimestamp();
        using var list = device.CreateCommandList(profile: true);
        Queue(list, kind, source, words);
        var profile = list.SubmitAndWait();
        long elapsed = Stopwatch.GetElapsedTime(start).Ticks * 100;
        if (profile.CommandMicroseconds.Count != 3)
            throw new InvalidOperationException("Expected upload, dispatch and readback.");
        timings.Add((kind, elapsed, profile));
    }

    private static void WriteTimings()
    {
        using var file = new StreamWriter("vulkan.csv");
        file.WriteLine("tick,stage,host_ns,wait_ns,upload_ns,dispatch_ns,download_ns");
        int[] counts = new int[2];
        foreach (var (kind, host, profile) in timings)
        {
            long Ns(int index) => (long)Math.Round(profile.CommandMicroseconds[index] * 1000);
            file.WriteLine($"{counts[kind]++},{kind},{host},{profile.WaitElapsed.Ticks * 100},{Ns(0)},{Ns(1)},{Ns(2)}");
        }
    }
}
