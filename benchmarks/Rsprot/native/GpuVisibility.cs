using System;
using System.Runtime.InteropServices;
using IspcSharp;
using IspcSharp.Vulkan;

// One 32-bit ballot per 32 candidates. The Kotlin side lays out the columns
// in the same order as Batch.header and Zones.Zone, including build bounds.
#pragma warning disable ISPC211 // All 32 lanes read the same header and adjacent actor columns.
internal static partial class GpuVisibility
{
    [Spmd(GenerateGpu = true, GpuLaneCount = 32)]
    public static void PlayerMasks(int[] input, int[] output, int count) => Spmd.Foreach(count, (in ctx) =>
    {
        int word = ctx.Base / Spmd.LaneCount;
        int id = ctx.Base >> 11;
        int viewer = 8192 + id * 9;
        int start = ctx.Base & 2047;
        var x = VInt.Load(input, start);
        var z = VInt.Load(input, 2048 + start);
        var level = VInt.Load(input, 4096 + start);
        var normal = VInt.Load(input, 6144 + start);
        var bit = VInt.ShiftLeftVariable(VInt.One, VInt.ProgramIndex);
        var priority = normal | (bit & input[26624 + word]);
        var radius = VInt.Select(VInt.Eq(priority, 0), input[viewer + 7], input[viewer + 8]);
        var distance = VectorMath.Max(VectorMath.Abs(x - input[viewer]), VectorMath.Abs(z - input[viewer + 1]));
        var hit = VInt.Eq(level, input[viewer + 2]) & (distance <= radius)
            & (x >= input[viewer + 3]) & (z >= input[viewer + 4])
            & (x <= input[viewer + 5]) & (z <= input[viewer + 6]);
        var visible = (level >= 0) & (hit | VInt.Eq(radius, int.MaxValue));
        output[ctx.Base / Spmd.LaneCount] = (int)visible.ToBitmask();
    });

    [Spmd(GenerateGpu = true, GpuLaneCount = 32)]
    public static void NpcMasks(int[] input, int[] output, int count, int queryBase) => Spmd.Foreach(count, (in ctx) =>
    {
        int query = input[queryBase + ctx.Base / Spmd.LaneCount];
        int viewer = (query >> 20) * 9;
        int start = query & 1048575;
        var x = VInt.Load(input, start);
        var z = VInt.Load(input, start + 32);
        var level = VInt.Load(input, start + 64);
        var radius = VectorMath.Max(VInt.Load(input, start + 96), input[viewer + 7]);
        var distance = VectorMath.Max(VectorMath.Abs(x - input[viewer]), VectorMath.Abs(z - input[viewer + 1]));
        var visible = VInt.Eq(level, input[viewer + 2]) & (distance <= radius)
            & (x >= input[viewer + 3]) & (z >= input[viewer + 4])
            & (x <= input[viewer + 5]) & (z <= input[viewer + 6]);
        output[ctx.Base / Spmd.LaneCount] = (int)visible.ToBitmask();
    });
#pragma warning restore ISPC211

    // One owner on the protocol thread. Viewer workers consume the masks
    // after submission and join before the next batch can overwrite them.
    private const int PlayerWords = 2048 * 64;
    private const int PlayerData = 2048 * (4 + 9);
    private const int NpcWords = 65536;
    private const int NpcData = 2048 * 9 + NpcWords + 4 * 131072;
    private static GpuDevice device;
    private static GpuCommandList commands;
    private static readonly GpuWorkload[] workloads = [new(), new()];

    // Each sample covers one complete eight-tick cycle for the same population.
    [UnmanagedCallersOnly(EntryPoint = "gpu_select")]
    public static int Select(int kind, long ns)
    {
        if ((uint)kind > 1 || ns < 0)
            return -1;
        int actors = kind == 0 ? 2000 : 10000;
        var policy = workloads[kind];
        policy.Record(actors, policy.ChooseGpu(actors), TimeSpan.FromTicks(ns / 100));
        return policy.ChooseGpu(actors) ? 1 : 0;
    }

    private static GpuBuffer<int> players, npcs, output;
    internal static readonly int[] Masks = new int[PlayerWords];
    internal static int Available { get; private set; }
    internal static int Stage { get; private set; } = -1;
    private static bool priorityReady;

    // Negative kind shuts down. Never allow an exception to escape the C ABI.
    [UnmanagedCallersOnly(EntryPoint = "gpu_batch")]
    public static unsafe int Batch(int kind, int* input, int length, int words)
    {
        try
        {
            Stage = -1;
            if (kind == -1)
            {
#if GPU_TIMING
                WriteTimings();
#endif
                commands?.Dispose();
                commands = null;
                foreach (var policy in workloads)
                    policy.Reset();
                device?.Dispose();
                device = null;
                priorityReady = false;
                return 0;
            }

            if (input == null || words <= 0 || kind is < 0 or > 1)
                return -1;
            if (kind == 0 && (words != PlayerWords || (length != PlayerData && length != PlayerData + PlayerWords)))
                return -1;
            if (kind == 1 && (words > NpcWords || length < 2048 * 9 + words || length > NpcData))
                return -1;

            if (device == null)
            {
                device = GpuDevice.Create();
                if (device.IsSoftware)
                    throw new InvalidOperationException("Requires a physical GPU.");
                Console.Error.WriteLine($"GPU device={device.Name}");
                players = device.Allocate<int>(PlayerData + PlayerWords);
                npcs = device.Allocate<int>(NpcData);
                output = device.Allocate<int>(PlayerWords);
                commands = device.CreateCommandList();
            }

            var source = new ReadOnlySpan<int>(input, length);
            if (kind == 0 && length == PlayerData && !priorityReady)
                return -1;
#if GPU_TIMING
            ProfileBatch(kind, source, words);
#else
            Queue(commands, kind, source, words);
            _ = commands.SubmitAndWait();
#endif
            if (kind == 0)
                priorityReady = true;
            Available = words;
            Stage = kind;
            return words;
        }
        catch (Exception e)
        {
            Console.Error.WriteLine(e);
            return -1;
        }
    }

    private static void Queue(GpuCommandList list, int kind, ReadOnlySpan<int> source, int words)
    {
        list.Upload(kind == 0 ? players : npcs, source);
        if (kind == 0)
            PlayerMasks_Gpu(list, players, output, words * 32);
        else
            NpcMasks_Gpu(list, npcs, output, words * 32, source.Length - words);
        list.Download(output, Masks, 0, 0, words);
    }
}
