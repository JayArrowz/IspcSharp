using System;
using System.Numerics;
using BenchmarkDotNet.Attributes;

namespace IspcSharp.Benchmarks;

public static partial class GeneratedKernels
{
    [Spmd]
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

    [Spmd]
    public static void SharedLookup(float[] table, int[] indices, float[] output, int n)
    {
        foreach (int i in Spmd.Range(n))
            output[i] = table[Spmd.CoherentIndex(indices[i])];
    }

    [Spmd]
    public static void Branch(float[] input, float[] output, int n)
    {
        foreach (int i in Spmd.Range(n))
        {
            float x = input[i];
            if (Spmd.Coherent(x > 0f))
                output[i] = (x * 2f) + 1f;
            else
                output[i] = x - 1f;
        }
    }

    [Spmd]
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
        int written = 0;
        for (int i = 0; i < N; i += VFloat.LaneCount)
        {
            var value = VFloat.Load(_input, i);
            ulong mask = (value > _threshold).ToBitmask();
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

public class CoherentLookupBench
{
    private const int N = 1 << 20;
    private readonly float[] _table = new float[16384];
    private readonly int[] _indices = new int[N];
    private readonly float[] _output = new float[N];

    [Params(true, false)]
    public bool Grouped;

    [GlobalSetup]
    public void Setup()
    {
        var random = new Random(42);
        for (int i = 0; i < _table.Length; i++)
            _table[i] = random.NextSingle();
        for (int i = 0; i < N; i++)
            _indices[i] = Grouped && i % VInt.LaneCount != 0 ? _indices[i - 1] : random.Next(_table.Length);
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
    [Spmd]
    public static void RowWork(int[] steps, int[] output, int width, int height)
    {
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
    }

    [Spmd]
    public static void TileWork(int[] steps, int[] output, int width, int height)
    {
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
    }
}

public class SpatialWorkBench
{
    private const int Size = 512;
    private readonly int[] _steps = new int[Size * Size];
    private readonly int[] _output = new int[Size * Size];

    [Params(true, false)]
    public bool VerticalStripes;

    [GlobalSetup]
    public void Setup()
    {
        for (int i = 0; i < _steps.Length; i++)
            _steps[i] = VerticalStripes && (i / Spmd.CompactWidth) % 2 == 0 ? 2 : 96;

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
