using System;
using System.Runtime.InteropServices;
using IspcSharp.Vulkan;

// Owned by the single protocol thread. A mapped row remains borrowed until
// all JVM workers have published it and the next phase starts.
internal sealed unsafe class StreamPipeline : IDisposable
{
    private const int Viewers = 2000;
    private readonly GpuDevice gpu;
    private readonly GpuCommandList commands;
    private readonly GpuBuffer<int> snapshot;
    private readonly GpuPackedBytes packets;
    private readonly GpuBuffer<uint>[] history;
    private readonly GpuKernel[] kernels;
    private readonly int[] ticks = new int[2];
    private static StreamPipeline current;

    private static GpuKernel Load(string name)
    {
        using var module = typeof(StreamPipeline).Assembly.GetManifestResourceStream(name + ".spv")
            ?? throw new InvalidOperationException("Missing " + name);
        var code = new byte[module.Length];
        module.ReadExactly(code);
        return new GpuKernel(MemoryMarshal.Cast<byte, uint>(code), 3, 1, false);
    }

#if GPU_TIMING
    private readonly System.Collections.Generic.List<string> samples = new(600);
#endif

    private StreamPipeline()
    {
        kernels = [Load("players"), Load("npcs")];
        gpu = GpuDevice.Create();
        if (gpu.IsSoftware && Environment.GetEnvironmentVariable("RSPROT_PORTABLE_CHECK") != "1")
            throw new InvalidOperationException("Requires a physical GPU.");
#if GPU_TIMING
        commands = gpu.CreateCommandList(profile: true);
#else
        commands = gpu.CreateCommandList();
#endif
        snapshot = gpu.Allocate<int>(2 * 1024 * 1024);
        packets = new GpuPackedBytes(gpu, Viewers * 41024, mapped: true);
        history = [gpu.Allocate<uint>(Viewers * 2048), gpu.Upload(new uint[Viewers * 10150])];
        Console.Error.WriteLine($"GPU pipeline device={gpu.Name}");
    }

    private uint* Submit(int phase, int* input, int length)
    {
        if ((uint)phase > 1 || input == null || length < (phase == 0 ? 2048 * 88 : 2048 * 12 + 10000 * 12)
            || length > snapshot.Length)
        {
            throw new ArgumentException("Invalid stream snapshot.");
        }

#if GPU_TIMING
        var start = System.Diagnostics.Stopwatch.GetTimestamp();
#endif
        commands.Upload(snapshot, new ReadOnlySpan<int>(input, length));
        commands.Dispatch(kernels[phase], Viewers * 128, 1,
            [ticks[phase] == 0 ? 1u : 0u], snapshot, history[phase], packets.Words);
#if GPU_TIMING
        var timing = commands.SubmitAndWait();
        long elapsed = System.Diagnostics.Stopwatch.GetElapsedTime(start).Ticks * 100;
        var times = timing.CommandMicroseconds;
        samples.Add($"{ticks[phase]},{phase},{length * 4},{elapsed},{timing.WaitElapsed.Ticks * 100},{(long)(times[0] * 1000)},{(long)(times[1] * 1000)}");
#else
        _ = commands.SubmitAndWait();
#endif
        ticks[phase]++;
        fixed (uint* ptr = gpu.MapStorage(packets.Words))
            return ptr;
    }

    [UnmanagedCallersOnly(EntryPoint = "gpu_stream")]
    public static uint* Run(int phase, int* input, int length)
    {
        try
        {
            if (phase == -1)
            {
                current?.Dispose();
                current = null;
                return null;
            }

            current ??= new StreamPipeline();
            return current.Submit(phase, input, length);
        }
        catch (Exception e)
        {
            Console.Error.WriteLine(e);
            return null;
        }
    }

    public void Dispose()
    {
        Console.Error.WriteLine($"GPU packets player batches={ticks[0]} NPC batches={ticks[1]}");
#if GPU_TIMING
        samples.Insert(0, "tick,stage,bytes,host_ns,wait_ns,upload_ns,dispatch_ns");
        System.IO.File.WriteAllLines("target/pipeline-profile.csv", samples);
#endif
        commands.Dispose();
        gpu.Dispose();
    }
}
