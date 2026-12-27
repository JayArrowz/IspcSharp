using System;
using System.Diagnostics;
using System.IO;
using System.Numerics;
using BenchmarkDotNet.Attributes;

namespace IspcSharp.Benchmarks;

public static partial class GeneratedKernels
{
    [Spmd(GenerateGpu = true)]
    public static int Filter(float[] input, float[] output, float threshold, int n)
    {
        int written = 0;
        foreach (int i in Spmd.Range(n))
        {
            if (input[i] > threshold)
                output[written++] = input[i];
        }

        return written;
    }

    [Spmd(GenerateGpu = true)]
    public static void SharedLookup(float[] table, int[] indices, float[] output, int n)
    {
#pragma warning disable ISPC211 // Exercise non-contiguous GPU reads.
        foreach (int i in Spmd.Range(n))
            output[i] = table[Spmd.CoherentIndex(indices[i])];
#pragma warning restore ISPC211
    }

    [Spmd(GenerateGpu = true)]
    public static void Branch(float[] input, float[] output, int n)
    {
#pragma warning disable ISPC210 // Exercise divergent GPU control flow.
        foreach (int i in Spmd.Range(n))
        {
            float x = input[i];
            if (Spmd.Coherent(x > 0f))
                output[i] = (x * 2f) + 1f;
            else
                output[i] = x - 1f;
        }
#pragma warning restore ISPC210
    }

    [Spmd(GenerateGpu = true)]
    public static void Unsigned(uint[] input, uint[] output, uint threshold, int n)
    {
        foreach (int i in Spmd.Range(n))
            output[i] = input[i] > threshold ? input[i] >> 1 : input[i] * 3u;
    }
}

public class PackedFilterBench
{
    private const int N = 1 << 20;
    private readonly float[] _input = new float[N];
    private readonly float[] _output = new float[N];
    private float _threshold;

    [Params(1, 50, 99)]
    public int MatchPercent;

    [GlobalSetup]
    public void Setup()
    {
        var random = new Random(42);
        for (int i = 0; i < N; i++)
            _input[i] = random.NextSingle();
        _threshold = 1f - (MatchPercent / 100f);
        int count = Scalar();
        var expected = _output.AsSpan(0, count).ToArray();
        Array.Fill(_output, float.NaN);
        if (MaskWalk() != count || !_output.AsSpan(0, count).SequenceEqual(expected))
            throw new InvalidOperationException("Mask walk changed filter results.");
        Array.Fill(_output, float.NaN);
        if (Packed() != count || !_output.AsSpan(0, count).SequenceEqual(expected))
            throw new InvalidOperationException("Packed store changed filter results.");
    }

    [Benchmark(Baseline = true)]
    public int Scalar()
    {
        int written = 0;
        for (int i = 0; i < N; i++)
        {
            if (_input[i] > _threshold)
                _output[written++] = _input[i];
        }

        return written;
    }

    [Benchmark]
    public int MaskWalk()
    {
        // Sample the input, independently of the benchmark parameter. Keep
        // the sparse loop free of a per-gang full-mask check.
        int full = 0;
        for (int i = 0; i < 8 * VFloat.LaneCount; i += VFloat.LaneCount)
            full += (VFloat.Load(_input, i) > _threshold).AllActive() ? 1 : 0;
        return full >= 4 ? WalkDense() : WalkBatches();
    }

    private int WalkBatches()
    {
        // Four gangs fit in one bitset and N is divisible by every batch size.
        int written = 0;
        int width = VFloat.LaneCount;
        for (int i = 0; i < N; i += 4 * width)
        {
            ulong mask = VMask.CombineBits(
                VFloat.Load(_input, i) > _threshold,
                VFloat.Load(_input, i + width) > _threshold,
                VFloat.Load(_input, i + (2 * width)) > _threshold,
                VFloat.Load(_input, i + (3 * width)) > _threshold);
            while (mask != 0)
            {
                int lane = BitOperations.TrailingZeroCount(mask);
                _output[written++] = _input[i + lane];
                mask &= mask - 1;
            }
        }

        return written;
    }

    private int WalkDense()
    {
        int written = 0;
        for (int i = 0; i < N; i += VFloat.LaneCount)
        {
            var value = VFloat.Load(_input, i);
            ulong mask = (value > _threshold).ToBitmask();
            if (mask == (1UL << VFloat.LaneCount) - 1)
            {
                value.Store(_output, written);
                written += VFloat.LaneCount;
                continue;
            }

            while (mask != 0)
            {
                int lane = BitOperations.TrailingZeroCount(mask);
                _output[written++] = _input[i + lane];
                mask &= mask - 1;
            }
        }

        return written;
    }

    [Benchmark]
    public int Packed() => GeneratedKernels.Filter_Simd(_input, _output, _threshold, N);
}

public class BurstPackedFilterBench
{
    private const int N = 1 << 20;
    private readonly float[] _first = new float[N];
    private readonly float[] _last = new float[N];
    private readonly float[] _output = new float[N];

    [GlobalSetup]
    public void Setup()
    {
        var random = new Random(42);
        for (int i = 0; i < N; i++)
        {
            _first[i] = i < 32 ? 1f : random.NextSingle();
            _last[(i + N - 32) % N] = _first[i];
        }
    }

    [Benchmark(Baseline = true)]
    public int DenseLast() => GeneratedKernels.Filter_Simd(_last, _output, 0.99f, N);

    [Benchmark]
    public int DenseFirst() => GeneratedKernels.Filter_Simd(_first, _output, 0.99f, N);
}

public class CoherentLookupBench
{
    private const int N = 1 << 20;
    private readonly float[] _table = new float[16384];
    private readonly int[] _indices = new int[N];
    private readonly float[] _output = new float[N];

    [Params(0, 10, 25, 50, 75, 90, 100)]
    public int SharedPercent;

    [GlobalSetup]
    public void Setup() => Prepare(42);

    private void Prepare(int seed)
    {
        var random = new Random(seed);
        for (int i = 0; i < _table.Length; i++)
            _table[i] = random.NextSingle();

        for (int i = 0; i < N; i += VInt.LaneCount)
        {
            bool shared = SharedPercent == 100 || (SharedPercent != 0 && random.Next(100) < SharedPercent);
            for (int j = 0; j < VInt.LaneCount; j++)
                _indices[i + j] = shared && j > 0 ? _indices[i] : random.Next(_table.Length);
        }

        Verify(Gather);
        Verify(Coherent);
    }

    private void Verify(Action lookup)
    {
        Array.Fill(_output, float.NaN);
        lookup();
        for (int i = 0; i < N; i++)
        {
            if (_output[i] != _table[_indices[i]])
                throw new InvalidOperationException("Lookup read the wrong key.");
        }
    }

    // Supplement BenchmarkDotNet's separate launches with paired measurements
    // on identical arrays. Alternate order to balance cache and clock effects.
    internal static void WritePairs(string path)
    {
        const int Calls = 8;
        static double Measure(Action lookup)
        {
            long start = Stopwatch.GetTimestamp();
            for (int i = 0; i < Calls; i++)
                lookup();
            return Stopwatch.GetElapsedTime(start).TotalMicroseconds / Calls;
        }

        using var writer = new StreamWriter(path);
        writer.WriteLine("SharedPercent,Seed,Pair,GatherUs,CoherentUs");
        foreach (int percent in new[] { 0, 10, 25, 50, 75, 90, 100 })
        {
            foreach (int seed in new[] { 42, 77, 911 })
            {
                var bench = new CoherentLookupBench { SharedPercent = percent };
                Action gather = bench.Gather, coherent = bench.Coherent;
                bench.Prepare(seed);
                _ = Measure(gather);
                _ = Measure(coherent);
                for (int pair = 0; pair < 12; pair++)
                {
                    bool plainFirst = pair % 2 == 0;
                    double first = Measure(plainFirst ? gather : coherent);
                    double second = Measure(plainFirst ? coherent : gather);
                    double plain = plainFirst ? first : second;
                    double hinted = plainFirst ? second : first;
                    writer.WriteLine(FormattableString.Invariant($"{percent},{seed},{pair},{plain:F4},{hinted:F4}"));
                }
            }
        }
    }

    [Benchmark(Baseline = true)]
    public void Gather() => GeneratedKernels.GatherRead_Simd(_table, _indices, _output, N);

    [Benchmark]
    public void Coherent() => GeneratedKernels.SharedLookup_Simd(_table, _indices, _output, N);
}

public class CoherentBranchBench
{
    private const int N = 1 << 20;
    private readonly float[] _input = new float[N];
    private readonly float[] _output = new float[N];

    [Params(true, false)]
    public bool Grouped;

    [GlobalSetup]
    public void Setup()
    {
        var random = new Random(42);
        for (int i = 0; i < N; i++)
            _input[i] = random.NextSingle() - (Grouped ? (i / 256) % 2 : 0.5f);
    }

    [Benchmark(Baseline = true)]
    public void AnyGuards()
    {
        for (int i = 0; i < N; i += VFloat.LaneCount)
        {
            var x = VFloat.Load(_input, i);
            var mask = x > 0f;
            if (mask.Any())
                VFloat.Select(mask, VFloat.MulAdd(x, 2f, 1f), VFloat.Load(_output, i)).Store(_output, i);
            if ((!mask).Any())
                VFloat.Select(!mask, x - 1f, VFloat.Load(_output, i)).Store(_output, i);
        }
    }

    [Benchmark]
    public void FullBranches() => GeneratedKernels.Branch_Simd(_input, _output, N);
}

public class PairedTrigBench
{
    private const int N = 1 << 20;
    private readonly float[] _input = new float[N];
    private readonly float[] _output = new float[N];

    [GlobalSetup]
    public void Setup()
    {
        var random = new Random(42);
        for (int i = 0; i < N; i++)
            _input[i] = (random.NextSingle() * 20) - 10;
    }

    [Benchmark(Baseline = true)]
    public void Separate()
    {
        for (int i = 0; i < N; i += VFloat.LaneCount)
        {
            var x = VFloat.Load(_input, i);
            (VectorMath.Sin(x) * VectorMath.Cos(x)).Store(_output, i);
        }
    }

    [Benchmark]
    public void Paired() => GeneratedKernels.SinCos_Simd(_input, _output, N);
}

public class UnsignedBench
{
    private const int N = 1 << 20;
    private readonly uint[] _input = new uint[N];
    private readonly uint[] _output = new uint[N];

    [GlobalSetup]
    public void Setup()
    {
        var random = new Random(42);
        for (int i = 0; i < N; i++)
            _input[i] = (uint)random.NextInt64();
    }

    [Benchmark(Baseline = true)]
    public void Scalar()
    {
        for (int i = 0; i < N; i++)
            _output[i] = _input[i] > int.MaxValue ? _input[i] >> 1 : _input[i] * 3u;
    }

    [Benchmark]
    public void UnsignedSimd() => GeneratedKernels.Unsigned_Simd(_input, _output, int.MaxValue, N);
}

public static partial class GeneratedKernels
{
    [Spmd(GenerateGpu = true)]
    public static void RowWork(int[] steps, int[] output, int width, int height)
    {
#pragma warning disable ISPC210 // Exercise divergent GPU control flow.
        foreach (var (x, y) in Spmd.Range2D(width, height))
        {
            int index = (y * width) + x;
            int remaining = steps[index];
            int state = index;
            while (remaining > 0)
            {
                state = (state * 31) + remaining;
                remaining--;
            }

            output[index] = state;
        }
#pragma warning restore ISPC210
    }

    [Spmd(GenerateGpu = true)]
    public static void TileWork(int[] steps, int[] output, int width, int height)
    {
#pragma warning disable ISPC210 // Exercise divergent GPU control flow.
#pragma warning disable ISPC101, ISPC102 // This benchmark measures indexed memory access.
        foreach (var (x, y) in Spmd.Range2DCompact(width, height))
        {
            int index = (y * width) + x;
            int remaining = steps[index];
            int state = index;
            while (remaining > 0)
            {
                state = (state * 31) + remaining;
                remaining--;
            }

            output[index] = state;
        }
#pragma warning restore ISPC101, ISPC102
#pragma warning restore ISPC210
    }
}

public class SpatialWorkBench
{
    private const int Size = 512;
    private readonly int[] _steps = new int[Size * Size];
    private readonly int[] _output = new int[Size * Size];

    [Params("Uniform96", "Stripes", "Mixed0-2", "Mixed0-96", "OneLong")]
    public string Pattern { get; set; } = "";

    [GlobalSetup]
    public void Setup()
    {
        var random = new Random(42);
        for (int i = 0; i < _steps.Length; i++)
        {
            _steps[i] = Pattern switch
            {
                "Stripes" => (i / Spmd.CompactWidth) % 2 == 0 ? 2 : 96,
                "Mixed0-2" => random.Next(3),
                "Mixed0-96" => random.Next(97),
                "OneLong" => i % Spmd.CompactWidth == 0 && (i / Size) % Spmd.CompactHeight == 0 ? 96 : 1,
                _ => 96
            };
        }

        Rows();
        int[] reference = (int[])_output.Clone();
        Array.Clear(_output);
        Compact();
        if (!reference.AsSpan().SequenceEqual(_output))
            throw new InvalidOperationException("Compact and row traversal disagree.");
    }

    [Benchmark(Baseline = true)]
    public void Rows() => GeneratedKernels.RowWork_Simd(_steps, _output, Size, Size);

    [Benchmark]
    public void Compact() => GeneratedKernels.TileWork_Simd(_steps, _output, Size, Size);
}
