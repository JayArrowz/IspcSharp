using System.Buffers.Binary;
using System.Diagnostics;
using System.Numerics;
using IspcSharp;

int group = int.Parse(args[0]);
bool idle = args[1] == "idle";
int warm = int.Parse(args[3]), ticks = int.Parse(args[4]);
int Phase(int i) => idle ? -1 : i % 8;
byte[] reference = File.ReadAllBytes(Path.Combine(args[2], $"{group}-{args[1]}.bin"));
Console.Error.WriteLine($".NET {Environment.Version}, {VInt.LaneCount} lanes");
foreach (bool simd in new[] { false, true })
{
    var world = new World(group, simd);
    int offset = 0;
    for (int i = 0; i < 16; i++)
    {
        _ = world.Players(Phase(i));
        if (i >= 8)
            world.Verify(reference, ref offset, "player", i - 8);
        _ = world.Npcs(Phase(i));
        if (i >= 8)
            world.Verify(reference, ref offset, "NPC", i - 8);
    }

    if (offset != reference.Length)
        throw new InvalidDataException("Extra reference bytes.");
    var rows = new System.Text.StringBuilder();
    for (int i = 0; i < warm + ticks; i++)
    {
        int t = Phase(i);
        long start = Stopwatch.GetTimestamp();
        int p = world.Players(t);
        long mid = Stopwatch.GetTimestamp();
        int n = world.Npcs(t);
        long end = Stopwatch.GetTimestamp();
        if (i >= warm)
            _ = rows.AppendLine($"{(simd ? "IspcSharp" : "Scalar")},{group},{args[1]},{i},{Ns(mid - start)},{Ns(end - mid)},{p},{n}");
    }

    Console.Write(rows);
}

static long Ns(long elapsed) => elapsed * 1_000_000_000 / Stopwatch.Frequency;

// Each column is in protocol order. On this trace nobody leaves their initial
// eight-tile zone or changes plane. Zero-based player row i means wire index i+1.
internal sealed class Actors(int count, int width)
{
    public readonly int[] X = Enumerable.Range(0, count).Select(i => 3200 + i / width * 32 + i % 6).ToArray();
    private readonly int[] z = Enumerable.Range(0, count).Select(i => 3200 + i % 8).ToArray();
    public readonly int[] Step = new int[count];
    public readonly bool[] Say = new bool[count];
    public readonly bool[] WasActive = new bool[count];

    public void Advance(int phase)
    {
        for (int i = 0; i < count; i++)
        {
            WasActive[i] = Step[i] != 0 || Say[i];
            Say[i] = i % 8 == phase;
            int dx = phase < 0 || i % 2 != 0 ? 0 : phase % 2 == 0 ? 1 : -1;
            X[i] += dx;
            Step[i] = dx == 0 ? 0 : dx > 0 ? 4 : 3;
        }
    }

    // Return in-order indices for the scalar writer. Both paths use identical
    // candidate ranges and do a fresh viewport test for every viewer.
    public int Visible(int cx, int cz, int start, int end, int[] output, bool simd)
    {
        int n = 0, i = start;
        if (simd)
        {
            for (; i <= end - VInt.LaneCount; i += VInt.LaneCount)
            {
                var inRange = (VectorMath.Abs(VInt.Load(X, i) - cx) <= 15)
                            & (VectorMath.Abs(VInt.Load(z, i) - cz) <= 15);
                ulong bits = inRange.ToBitmask();
                if (bits == (1UL << VInt.LaneCount) - 1)
                {
                    (VInt.ProgramIndex + i).Store(output, n);
                    n += VInt.LaneCount;
                    continue;
                }

                for (; bits != 0; bits &= bits - 1)
                {
                    output[n++] = i + BitOperations.TrailingZeroCount(bits);
                }
            }
        }

        for (; i < end; i++)
        {
            if ((uint)(X[i] - cx + 15) <= 30 && (uint)(z[i] - cz + 15) <= 30)
                output[n++] = i;
        }

        return n;
    }
}

internal sealed class World
{
    private const int Viewers = 2000, NpcCount = 10000;
    private readonly Actors players, npcs;
    private readonly bool simd;
    private readonly int group;
    private readonly int[] visible = new int[Viewers];
    private readonly byte[][] buffers = Enumerable.Range(0, Viewers).Select(_ => new byte[1024]).ToArray();
    private readonly int[] lengths = new int[Viewers];
    // Each occupied NPC zone contains a contiguous range of IDs in this fixture.
    private readonly (int First, int End)[] zones = new (int, int)[2048];

    public World(int group, bool simd)
    {
        this.group = group;
        this.simd = simd;
        players = new Actors(Viewers, group);
        npcs = new Actors(NpcCount, group * 5);
        for (int i = 0; i < NpcCount; i++)
        {
            ref var range = ref zones[npcs.X[i] >> 3];
            if (range.End == 0)
                range.First = i;
            range.End = i + 1;
        }
    }

    public int Players(int phase)
    {
        players.Advance(phase);
        int total = 0;
        for (int v = 0; v < Viewers; v++)
        {
            int n = players.Visible(players.X[v], 3200 + v % 8, 0, Viewers, visible, simd);
            if (n != group)
                throw new InvalidOperationException("Player membership changed.");
            var bits = new Packet(buffers[v]);
            int blocks = 0;
            for (int pass = 0; pass < 2; pass++)
            {
                int skip = 0;
                for (int k = 0; k < n; k++)
                {
                    int id = visible[k];
                    if (players.WasActive[id] != (pass == 0))
                        continue;
                    int step = players.Step[id];
                    bool say = players.Say[id];
                    if (!say && step == 0)
                    {
                        skip++;
                        continue;
                    }

                    bits.Skip(skip);
                    skip = 0;
                    if (say)
                        blocks++;
                    if (step == 0)
                        bits.Put(0b1100, 4);
                    else
                        bits.Put((say ? 0b1101_000 : 0b1001_000) | step, 7);
                }

                bits.Skip(skip);
                bits.Align();
            }
            // All low-resolution slots stayed idle, including the 47 empty slots.
            // One low pass contains the entire skip run and the other is empty.
            bits.Skip(2047 - n);
            lengths[v] = bits.Finish(blocks, 0x08);
            total += lengths[v];
        }

        return total;
    }

    public int Npcs(int phase)
    {
        npcs.Advance(phase);
        int total = 0;
        for (int v = 0; v < Viewers; v++)
        {
            int cx = players.X[v], zone = cx >> 3;
            // All rows have the same Z zone. Search +/- two X zones.
            int n = 0;
            for (int j = zone - 2; j <= zone + 2; j++)
            {
                var (first, end) = zones[j];
                if (end == 0)
                    continue;
                if (n != 0)
                    throw new InvalidOperationException("Multiple occupied zones.");
                n = npcs.Visible(cx, 3200 + v % 8, first, end, visible, simd);
            }

            if (n != group * 5)
                throw new InvalidOperationException("NPC membership changed.");
            var bits = new Packet(buffers[v]);
            bits.Put(n, 8);
            int blocks = 0;
            for (int k = 0; k < n; k++)
            {
                int id = visible[k];
                int step = npcs.Step[id];
                bool say = npcs.Say[id];
                if (say)
                    blocks++;
                if (step != 0)
                    bits.Put(0b101_000_0 | (step << 1) | (say ? 1 : 0), 7);
                else if (say)
                    bits.Put(4, 3);
                else
                    bits.Put(0, 1);
            }

            if (blocks > 0)
                bits.Put(0xffff, 16);
            lengths[v] = bits.Finish(blocks, 0x80);
            total += lengths[v];
        }

        return total;
    }

    public void Verify(byte[] reference, ref int offset, string kind, int phase)
    {
        for (int v = 0; v < Viewers; v++)
        {
            int n = BinaryPrimitives.ReadUInt16BigEndian(reference.AsSpan(offset));
            var expected = reference.AsSpan(offset + 2, n);
            var actual = buffers[v].AsSpan(0, lengths[v]);
            if (!expected.SequenceEqual(actual))
                throw new InvalidDataException($"{kind} phase {phase} viewer {v + 1} SIMD={simd}, RSProt {Convert.ToHexString(expected)}, got {Convert.ToHexString(actual)}");
            offset += 2 + n;
        }
    }
}

internal struct Packet(byte[] bytes)
{
    private int pos, used;
    private uint buffer;

    public void Put(int value, int width)
    {
        buffer = (buffer << width) | (uint)value;
        used += width;
        while (used >= 8)
        {
            used -= 8;
            bytes[pos++] = (byte)(buffer >> used);
        }
    }

    public void Align()
    {
        if (used != 0)
            Put(0, 8 - used);
    }

    public void Skip(int run)
    {
        if (run == 0)
            return;
        int count = run - 1;
        if (count == 0)
            Put(0, 3);
        else if (count < 32)
            Put(32 | count, 8);
        else if (count < 256)
            Put(512 | count, 11);
        else
            Put(6144 | count, 14);
    }

    public int Finish(int blocks, byte flag)
    {
        Align();
        // The only extended block in this trace is the identical SAY "hi".
        for (int i = 0; i < blocks; i++)
        {
            bytes[pos++] = flag;
            bytes[pos++] = (byte)'h';
            bytes[pos++] = (byte)'i';
            bytes[pos++] = 0;
        }

        return pos;
    }
}
