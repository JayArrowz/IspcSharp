using System;
using System.Numerics;
using System.Runtime.InteropServices;
using BenchmarkDotNet.Attributes;

namespace IspcSharp.Benchmarks;

public static partial class CpuKernels
{
    [Spmd(GenerateGpu = true)]
    public static void HalfProduct(Half[] a, Half[] b, Half[] output, int count)
    {
        foreach (int i in Spmd.Range(count))
            output[i] = a[i] * b[i];
    }

    [Spmd(GenerateGpu = true)]
    public static void BitCounts(int[] input, int[] output, int count)
    {
        foreach (int i in Spmd.Range(count))
            output[i] = LaneBits.PopCount(input[i]);
    }

    [Spmd(GenerateGpu = true)]
    public static void Mix(uint[] input, uint[] output, int count)
    {
        foreach (int i in Spmd.Range(count))
        {
            uint x = input[i];
            x ^= x >> 16;
            x *= 0x7feb352du;
            x ^= x >> 15;
            x *= 0x846ca68bu;
            output[i] = x ^ (x >> 16);
        }
    }

    [Spmd(GenerateGpu = true)]
    public static void Hinted(int[] limits, int[] output, int count)
    {
#pragma warning disable ISPC210 // Exercise divergent GPU control flow.
        foreach (int i in Spmd.Range(count))
        {
            int x = 3;
            for (int k = 0; Spmd.Coherent(k < limits[i]); k++)
                x = (x * 31) ^ k;
            output[i] = x;
        }
#pragma warning restore ISPC210
    }

    [Spmd(GenerateGpu = true)]
    public static void Ordinary(int[] limits, int[] output, int count)
    {
#pragma warning disable ISPC210 // Exercise divergent GPU control flow.
        foreach (int i in Spmd.Range(count))
        {
            int x = 3;
            for (int k = 0; k < limits[i]; k++)
                x = (x * 31) ^ k;
            output[i] = x;
        }
#pragma warning restore ISPC210
    }

    [Spmd(GenerateGpu = true)]
    public static void Unmask(float[] input, float[] output, int count)
    {
#pragma warning disable ISPC210 // Exercise divergent GPU control flow.
        foreach (int i in Spmd.Range(count))
        {
            float x = input[i];
            if (x > 0f)
            {
                if (Spmd.Unmasked())
                {
                    x *= 2f;
                    x += 1f;
                    x *= x;
                }

                output[i] = x;
            }
        }
#pragma warning restore ISPC210
    }

    [Spmd(GenerateGpu = true)]
    public static void Mask(float[] input, float[] output, int count)
    {
#pragma warning disable ISPC210 // Exercise divergent GPU control flow.
        foreach (int i in Spmd.Range(count))
        {
            float x = input[i];
            if (x > 0f)
            {
                x *= 2f;
                x += 1f;
                x *= x;
                output[i] = x;
            }
        }
#pragma warning restore ISPC210
    }
}

public class HalfProductBench
{
    private readonly Half[] _a = new Half[262144];
    private readonly Half[] _b = new Half[262144];
    private readonly Half[] _output = new Half[262144];

    [GlobalSetup]
    public void Setup()
    {
        if (Environment.GetEnvironmentVariable("ISPCSHARP_REQUIRE_FP16") == "1" && !HalfMath.IsAccelerated)
            throw new InvalidOperationException("Benchmark process did not load the FP16 kernel.");
        for (int i = 0; i < _a.Length; i++)
        {
            _a[i] = (Half)(i % 256);
            _b[i] = (Half)(i * 0.0001f);
        }
    }

    [Benchmark(Baseline = true)]
    public void Scalar() => CpuKernels.HalfProduct(_a, _b, _output, _a.Length);

    [Benchmark]
    public void HalfArithmetic() => CpuKernels.HalfProduct_Simd(_a, _b, _output, _a.Length);
}

public class PackedDotBench
{
    private readonly sbyte[] _a = new sbyte[262147];
    private readonly sbyte[] _b = new sbyte[262147];

    [GlobalSetup]
    public void Setup()
    {
        var random = new Random(67);
        random.NextBytes(MemoryMarshal.AsBytes(_a.AsSpan()));
        random.NextBytes(MemoryMarshal.AsBytes(_b.AsSpan()));
    }

    [Benchmark(Baseline = true)]
    public int Scalar()
    {
        int sum = 0;
        for (int i = 0; i < _a.Length; i++)
            sum += _a[i] * _b[i];
        return sum;
    }

    [Benchmark]
    public int Dot() => PackedMath.Dot(_a, _b);
}

public class TileProductBench
{
    private readonly sbyte[] _a = new sbyte[1024];
    private readonly sbyte[] _b = new sbyte[1024];
    private readonly int[] _result = new int[256];

    [GlobalSetup]
    public void Setup()
    {
        var random = new Random(87);
        random.NextBytes(MemoryMarshal.AsBytes(_a.AsSpan()));
        random.NextBytes(MemoryMarshal.AsBytes(_b.AsSpan()));
    }

    [Benchmark(Baseline = true)]
    public void Scalar()
    {
        for (int i = 0; i < 256; i++)
        {
            int acc = 0;
            for (int k = 0; k < 64; k++)
                acc += _a[i / 16 * 64 + k] * _b[i % 16 * 64 + k];
            _result[i] = acc;
        }
    }

    [Benchmark]
    public void Tile() => MatrixTile.MultiplyTransposed(_a, _b, _result);
}

public class UnsignedMixBench
{
    private readonly uint[] _input = new uint[262147];
    private readonly uint[] _output = new uint[262147];

    [GlobalSetup]
    public void Setup() => new Random(62).NextBytes(MemoryMarshal.AsBytes(_input.AsSpan()));

    [Benchmark(Baseline = true)]
    public void Scalar() => CpuKernels.Mix(_input, _output, _input.Length);

    [Benchmark]
    public void UnsignedSimd() => CpuKernels.Mix_Simd(_input, _output, _input.Length);
}

public class BitCountsBench
{
    private readonly int[] _input = new int[262147];
    private readonly int[] _output = new int[262147];

    [GlobalSetup]
    public void Setup() => new Random(62).NextBytes(MemoryMarshal.AsBytes(_input.AsSpan()));

    [Benchmark(Baseline = true)]
    public void Scalar() => CpuKernels.BitCounts(_input, _output, _input.Length);

    [Benchmark]
    public void VectorBits() => CpuKernels.BitCounts_Simd(_input, _output, _input.Length);
}

public class CoherentLoopBench
{
    private readonly int[] _counts = new int[65536];
    private readonly int[] _output = new int[65536];

    [GlobalSetup]
    public void Setup()
    {
        for (int i = 0; i < _counts.Length; i++)
            _counts[i] = 64 + (i % 5);
        OrdinaryLoop();
        var expected = (int[])_output.Clone();
        LoopHint();
        if (!_output.AsSpan().SequenceEqual(expected))
            throw new InvalidOperationException("Coherent loop mismatch.");
    }

    [Benchmark(Baseline = true)]
    public void OrdinaryLoop() => CpuKernels.Ordinary_Simd(_counts, _output, _counts.Length);

    [Benchmark]
    public void LoopHint() => CpuKernels.Hinted_Simd(_counts, _output, _counts.Length);
}

public class ExecutionMaskBench
{
    private readonly float[] _input = new float[262144];
    private readonly float[] _output = new float[262144];

    [GlobalSetup]
    public void Setup()
    {
        for (int i = 0; i < _input.Length; i++)
            _input[i] = (i % 11) - 3f;
        Predicated();
        var expected = (float[])_output.Clone();
        Array.Clear(_output);
        AllLanes();
        if (!_output.AsSpan().SequenceEqual(expected))
            throw new InvalidOperationException("Execution mask mismatch.");
    }

    [Benchmark(Baseline = true)]
    public void Predicated() => CpuKernels.Mask_Simd(_input, _output, _input.Length);

    [Benchmark]
    public void AllLanes() => CpuKernels.Unmask_Simd(_input, _output, _input.Length);
}

public class StreamingReadBench
{
    private readonly int[] _data = GC.AllocateArray<int>((1 << 21) + 16, pinned: true);
    private int _start;

    [GlobalSetup]
    public void Setup()
    {
        _start = (int)((64 - (Marshal.UnsafeAddrOfPinnedArrayElement(_data, 0).ToInt64() & 63)) & 63) / 4;
        Array.Fill(_data, 3);
    }

    [Benchmark(Baseline = true)]
    public int Cached()
    {
        var sum = Vector<int>.Zero;
        for (int i = _start; i < _start + (1 << 21); i += Vector<int>.Count)
            sum += new Vector<int>(_data, i);
        return Vector.Sum(sum);
    }

    [Benchmark]
    public int Streaming()
    {
        var sum = Vector<int>.Zero;
        for (int i = _start; i < _start + (1 << 21); i += Vector<int>.Count)
            sum += Memory.LoadStreaming<int>(_data, i);
        return Vector.Sum(sum);
    }
}

public class PrefetchBench
{
    private readonly int[] _table = new int[1 << 24];
    private readonly int[] _indices = new int[1 << 18];

    [GlobalSetup]
    public void Setup()
    {
        var rng = new Random(3);
        Array.Fill(_table, 7);
        for (int i = 0; i < _indices.Length; i++)
            _indices[i] = rng.Next(_table.Length);
    }

    [Benchmark(Baseline = true)]
    public int Plain()
    {
        int sum = 0;
        for (int i = 0; i < _indices.Length; i++)
            sum += _table[_indices[i]];
        return sum;
    }

    [Benchmark]
    public int Hint()
    {
        int sum = 0;
        int i = 0;
        for (; i < _indices.Length - 32; i++)
        {
            Memory.Prefetch<int>(_table, _indices[i + 32]);
            sum += _table[_indices[i]];
        }

        for (; i < _indices.Length; i++)
            sum += _table[_indices[i]];
        return sum;
    }
}

public class TaskGridBench
{
    private const int Size = 65536;
    private readonly int[] _x = new int[Size * 32];
    private readonly int[] _y = new int[Size * 32];

    [GlobalSetup]
    public void Setup() => new Random(5).NextBytes(MemoryMarshal.AsBytes(_x.AsSpan()));

    private void Run(int i)
    {
        int start = i * Size;
        for (int j = start; j < start + Size; j += Vector<int>.Count)
        {
            var v = new Vector<int>(_x, j);
            (v ^ (v >> 7)).CopyTo(_y, j);
        }
    }

    [Benchmark(Baseline = true)]
    public void Serial()
    {
        for (int i = 0; i < 32; i++)
            Run(i);
    }

    [Benchmark]
    public void Launch()
    {
        using var tasks = new SpmdTaskGroup();
        tasks.Launch(8, 4, p => Run(p.Index));
    }
}
