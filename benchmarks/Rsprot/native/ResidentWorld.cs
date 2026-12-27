using System;
using System.Runtime.InteropServices;
using IspcSharp.Vulkan;

// Two independent packet outputs stay mapped. The synchronous fixture checks
// Netty reference counts before allowing their reuse. No JVM heap is pinned.
internal sealed unsafe class ResidentWorld : IDisposable
{
    private const int Viewers = 2000, Npcs = 10000, Slots = 2048;
    private readonly GpuDevice gpu;
    private readonly GpuCommandList commands;
    private readonly GpuBuffer<int>[] inputs, local, world;
    private readonly GpuBuffer<uint>[] state;
    private readonly GpuPackedBytes[] packets;
    private readonly GpuKernel clear, playerChanges, npcChanges, zones, playerPacket, npcPacket;
    private readonly uint[] ticks = new uint[2];
    private static ResidentWorld instance;
#if GPU_TIMING
    private readonly System.Collections.Generic.List<string> samples = new(600);
#endif

    private static uint[] Read(string name)
    {
        using var stream = typeof(ResidentWorld).Assembly.GetManifestResourceStream(name + ".spv")
            ?? throw new InvalidOperationException(name);
        var code = new byte[stream.Length];
        stream.ReadExactly(code);
        return MemoryMarshal.Cast<byte, uint>(code).ToArray();
    }

    private static GpuKernel Load(string name, int bindings, int uniforms = 1)
        => new(Read(name), bindings, uniforms, false);

    private GpuKernel Packet(string name)
    {
        // Each workgroup owns one logical viewer, independent of its physical size.
        uint width = name == "players" ? 256u : 128u;
        string variant = "warp";
#if SHADER_STUDY
        variant = Environment.GetEnvironmentVariable("RSPROT_STUDY");
        width = variant switch { "narrow" => 64, "wide" or "fused" => 256, _ => 128 };
        if (!gpu.FullSubgroups32Enabled || gpu.MaxLinearGroupSize < width)
            throw new PlatformNotSupportedException("Workgroup study requires full 32-lane subgroups.");
#endif
        var portable = Read("resident_" + name);
        if (!gpu.FullSubgroups32Enabled || gpu.MaxLinearGroupSize < width)
            return new GpuKernel(portable, 3, 1, false) { LogicalGroupWidth = 1 };
        return new GpuKernel(portable, 3, 1, false)
        {
            LogicalGroupWidth = 1,
            LocalSizeX = width,
            FullSubgroupVariant = Read(variant + "_" + name)
        };
    }

    private ResidentWorld()
    {
        clear = Load("clear", 1);
        playerChanges = Load("player_changes", 3, 2);
        npcChanges = Load("npc_changes", 2, 2);
        zones = Load("zones", 1);
        gpu = GpuDevice.Create(enableSubgroupArithmetic: Environment.GetEnvironmentVariable("RSPROT_PORTABLE_CHECK") != "1");
        playerPacket = Packet("players");
        npcPacket = Packet("npcs");
        if (gpu.IsSoftware && Environment.GetEnvironmentVariable("RSPROT_PORTABLE_CHECK") != "1")
            throw new InvalidOperationException("Requires a physical GPU.");
#if GPU_TIMING
        commands = gpu.CreateCommandList(profile: true);
#else
        commands = gpu.CreateCommandList();
#endif
        inputs = [gpu.AllocateMapped<int>(Slots * 8), gpu.AllocateMapped<int>(Npcs * 8)];
        local = [gpu.Allocate<int>(Slots * 8), gpu.Allocate<int>(Npcs * 8)];
        world = [gpu.Upload(new int[Slots * (24 + 120)]),
            gpu.Upload(new int[Slots * 12 + Npcs * 16 + 4096 * 516])];
        state = [gpu.Allocate<uint>(Viewers * Slots), gpu.Upload(new uint[Viewers * 10150])];
        packets = [new(gpu, Viewers * 41088, mapped: true), new(gpu, Viewers * 41088, mapped: true)];
        Console.Error.WriteLine($"Resident world on {gpu.Name}, full subgroups: {!playerPacket.FullSubgroupVariant.IsEmpty}/{!npcPacket.FullSubgroupVariant.IsEmpty}");
    }

    private void Stage(int phase, int n)
    {
        if (n > 0)
            commands.Copy(inputs[phase], local[phase], 0, 0, n * 8);
        commands.Dispatch(clear, phase == 0 ? Slots : Npcs, 1, [(uint)phase], world[phase]);
        // Keep the command sequence stable on quiet ticks and discard the
        // dummy invocation in the shader before reading the log.
        if (phase == 0)
        {
            commands.Dispatch(playerChanges, Math.Max(n, 1), 1, [ticks[0], (uint)n], world[0], local[0], world[1]);
        }
        else
        {
            commands.Dispatch(npcChanges, Math.Max(n, 1), 1, [ticks[1], (uint)n], world[1], local[1]);
            commands.Dispatch(zones, 4096 * 128, 1, [256u], world[1]);
        }
    }

    private void Submit(int mode, int p, int n)
    {
        if ((uint)p > Viewers || (uint)n > Npcs || (mode == 4 && ticks[0] != ticks[1]))
            throw new ArgumentException("Invalid change list or tick.");
#if GPU_TIMING
        long start = System.Diagnostics.Stopwatch.GetTimestamp();
#endif
        if (mode != 3)
            Stage(0, p);
        if (mode != 2)
            Stage(1, n);

        // Bind disjoint resources. Recording NPCs first resolves the zone
        // dependency before the pair. No barrier separates the packet kernels.
        if (mode != 2)
            commands.Dispatch(npcPacket, Viewers, 1, [ticks[1] + 1], world[1], state[1], packets[1].Words);
        if (mode != 3)
            commands.Dispatch(playerPacket, Viewers, 1, [ticks[0] == 0 ? 1u : 0u], world[0], state[0], packets[0].Words);
#if GPU_TIMING
        var profile = commands.SubmitAndWait();
        long host = System.Diagnostics.Stopwatch.GetElapsedTime(start).Ticks * 100;
        var values = profile.CommandMicroseconds;
        int i = 0;
        long Take() => (long)(values[i++] * 1000);
        long transfer = 0, reset = 0, update = 0, spatial = 0;
        if (mode != 3)
        {
            if (p > 0)
                transfer += Take();
            reset += Take();
            update += Take();
        }

        if (mode != 2)
        {
            if (n > 0)
                transfer += Take();
            reset += Take();
            update += Take();
            spatial = Take();
        }

        long dispatch = Take();
        if (mode == 4)
            dispatch += Take();
        int bytes = ((mode == 3 ? 0 : p) + (mode == 2 ? 0 : n)) * 32;
        samples.Add($"{ticks[mode == 3 ? 1 : 0]},{mode - 2},{bytes},{host},{profile.WaitElapsed.Ticks * 100},{transfer},{reset},{update},{spatial},{dispatch}");
#else
        _ = commands.SubmitAndWait();
#endif
        if (mode != 3)
            ticks[0]++;
        if (mode != 2)
            ticks[1]++;
    }

    private void* Map(int op, int p, int n)
    {
        if (op is 0 or 1)
        {
            fixed (int* ptr = gpu.MapStorage(inputs[op]))
                return ptr;
        }

        if (op is >= 2 and <= 4)
            Submit(op, p, n);
        else if (op != 5)
            throw new ArgumentOutOfRangeException(nameof(op));
        fixed (uint* ptr = gpu.MapStorage(packets[op is 2 or 4 ? 0 : 1].Words))
            return ptr;
    }

    [UnmanagedCallersOnly(EntryPoint = "resident")]
    public static void* Run(int op, int p, int n)
    {
        try
        {
            if (op == -1)
            {
                instance?.Dispose();
                instance = null;
                return null;
            }

            instance ??= new ResidentWorld();
            return instance.Map(op, p, n);
        }
        catch (Exception error)
        {
            Console.Error.WriteLine(error);
            return null;
        }
    }

    public void Dispose()
    {
#if GPU_TIMING
        samples.Insert(0, "tick,stage,bytes,host_ns,wait_ns,upload_ns,reset_ns,changes_ns,spatial_ns,dispatch_ns");
        System.IO.File.WriteAllLines("target/pipeline-profile.csv", samples);
#endif
        commands.Dispose();
        gpu.Dispose();
    }
}
