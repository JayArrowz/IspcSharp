using System;
using System.Runtime.InteropServices;
using IspcSharp;
using IspcSharp.Vulkan;

// Each lane owns one distinct bit. Adding these bits is exactly OR, including
// lane 31. Reduce.Add selects a native 32-lane integer reduction on compatible
// devices and a shared-memory reduction elsewhere, without an Int64 shader.
#pragma warning disable ISPC211 // All 32 lanes read the same header and adjacent actor columns.
internal static partial class GpuVisibility
{
    [Spmd(GenerateGpu = true, GpuLaneCount = 32)]
    public static void PlayerMasks(int[] input, int[] output, int count) => Spmd.Foreach(count, (in ctx) =>
    {
        int word = input[PlayerData + ctx.Base / Spmd.LaneCount];
        int id = word >> 6;
        int viewer = 8192 + id * 9;
        int start = (word & 63) << 5;
        var x = VInt.Load(input, start);
        var z = VInt.Load(input, 2048 + start);
        var level = VInt.Load(input, 4096 + start);
        var normal = VInt.Load(input, 6144 + start);
        var bit = VInt.ShiftLeftVariable(VInt.One, VInt.ProgramIndex);
        var priority = normal | (bit & input[PlayerData + PlayerWords + word]);
        var radius = VInt.Select(VInt.Eq(priority, 0), input[viewer + 7], input[viewer + 8]);
        var distance = VectorMath.Max(VectorMath.Abs(x - input[viewer]), VectorMath.Abs(z - input[viewer + 1]));
        var hit = VInt.Eq(level, input[viewer + 2]) & (distance <= radius)
            & (x >= input[viewer + 3]) & (z >= input[viewer + 4])
            & (x <= input[viewer + 5]) & (z <= input[viewer + 6]);
        var visible = (level >= 0) & (hit | VInt.Eq(radius, int.MaxValue));
        output[ctx.Base / Spmd.LaneCount] = Reduce.Add(VInt.Select(visible, bit, VInt.Zero));
    });

    [Spmd(GenerateGpu = true, GpuLaneCount = 32)]
    public static void NpcMasks(int[] input, int[] output, int[] retained, int count, int queryBase) => Spmd.Foreach(count, (in ctx) =>
    {
        int query = input[queryBase + ctx.Base / Spmd.LaneCount];
        int viewer = (query >>> 21) * 11;
        int start = query & 2097151;
        var x = VInt.Load(input, start);
        var z = VInt.Load(input, start + 32);
        var level = VInt.Load(input, start + 64);
        var radius = VectorMath.Max(VInt.Load(input, start + 96), input[viewer + 7]);
        var distance = VectorMath.Max(VectorMath.Abs(x - input[viewer]), VectorMath.Abs(z - input[viewer + 1]));
        var visible = VInt.Eq(level, input[viewer + 2]) & (distance <= radius)
            & (x >= input[viewer + 3]) & (z >= input[viewer + 4])
            & (x <= input[viewer + 5]) & (z <= input[viewer + 6]);
        // The membership slice is indexed by NPC id, not zone position. Clamp
        // before the gather so padded lanes and newcomers always read in range.
        var ids = VInt.Load(input, start + 128);
        var relative = (ids >> 5) - input[viewer + 8];
        int length = input[viewer + 9];
        var valid = (relative >= 0) & (relative < length);
        var offset = VInt.Select(valid, relative, 0) + input[viewer + 10];
        var bits = Memory.Gather(input, offset);
        var mask = VInt.ShiftLeftVariable(VInt.One, ids & 31);
        var previous = valid & ~VInt.Eq(bits & mask, VInt.Zero);
        var bit = VInt.ShiftLeftVariable(VInt.One, VInt.ProgramIndex);
        output[ctx.Base / Spmd.LaneCount] = Reduce.Add(VInt.Select(visible, bit, VInt.Zero));
        retained[ctx.Base / Spmd.LaneCount] = Reduce.Add(VInt.Select(visible & previous, bit, VInt.Zero));
    });
#pragma warning restore ISPC211

    // One owner on the protocol thread. Viewer workers consume the masks
    // after submission and join before the next batch can overwrite them.
    private const int PlayerWords = 2048 * 64;
    private const int PlayerData = 2048 * (4 + 9);
    private const int NpcWords = 65536;
    private const int NpcData = 2048 * 11 + NpcWords + 5 * 131072 + 1048576;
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

    private static GpuBuffer<int> players, npcs, output, retainedOutput;
    internal static readonly int[] Retained = new int[NpcWords];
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
                Console.Error.WriteLine($"Player tiles={dispatched} batches={batches} overrides={priorityUploads} cached={skipped}");
                dispatched = batches = priorityUploads = skipped = 0;
                Array.Clear(active);
                Array.Clear(Visibility);
                priorityReady = false;
                return 0;
            }

            if (input == null || words <= 0 || kind is < 0 or > 1)
                return -1;
            if (kind == 0 && (words != PlayerWords || (length != PlayerData && length != PlayerData + PlayerWords)))
                return -1;
            if (kind == 1 && (words > NpcWords || length < 2048 * 11 + words || length > NpcData))
                return -1;

            if (device == null)
            {
                // The untimed parity runner can force the portable shared-memory
                // implementation and exercise an independent software driver.
                bool portable = Environment.GetEnvironmentVariable("RSPROT_PORTABLE_CHECK") == "1";
                device = GpuDevice.Create(enableSubgroupArithmetic: !portable);
                if (device.IsSoftware && !portable)
                    throw new InvalidOperationException("Requires a physical GPU.");
                bool native = device.SubgroupShuffle32Enabled && !__PlayerMasksKernel.ShuffleVariant.IsEmpty
                    && !__NpcMasksKernel.ShuffleVariant.IsEmpty;
                Console.Error.WriteLine($"GPU device={device.Name} subgroup32={native}");
                players = device.Allocate<int>(PlayerData + 2 * PlayerWords);
                npcs = device.Allocate<int>(NpcData);
                output = device.Allocate<int>(PlayerWords);
                retainedOutput = device.Allocate<int>(NpcWords);
#if GPU_TIMING
                commands = device.CreateCommandList(profile: true);
#else
                commands = device.CreateCommandList();
#endif
            }

            var source = new ReadOnlySpan<int>(input, length);
            if (kind == 0 && length == PlayerData && !priorityReady)
                return -1;
            int requested = words;
            if (kind == 0)
            {
                bool refresh = length > PlayerData;
                words = BuildQueries(source, refresh);
                batches++;
                dispatched += words;
                if (refresh)
                {
                    commands.Upload(players, source[PlayerData..], PlayerData + PlayerWords);
                    priorityUploads++;
                }

                if (words == 0)
                {
                    if (refresh)
                    {
                        _ = commands.SubmitAndWait();
                        priorityReady = true;
                    }

                    skipped++;
#if GPU_TIMING
                    CachedBatch();
#endif
                    Stage = 0;
                    return requested;
                }

                source = queries.AsSpan(0, PlayerData + words);
            }
#if GPU_TIMING
            ProfileBatch(kind, source, words);
#else
            Queue(commands, kind, source, words);
            _ = commands.SubmitAndWait();
#endif
            if (kind == 0)
            {
                ApplyQueries(words);
                priorityReady = true;
            }

            Available = words;
            Stage = kind;
            return requested;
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
            NpcMasks_Gpu(list, npcs, output, retainedOutput, words * 32, source.Length - words);
        list.Download(output, Masks, 0, 0, words);
        if (kind == 1)
            list.Download(retainedOutput, Retained, 0, 0, words);
    }
}
