using System;
using System.Runtime.InteropServices;
using BenchmarkDotNet.Attributes;

namespace IspcSharp.Benchmarks;

/// <summary>Exercise the same dispatch on each runner, including the portable fallback.</summary>
public partial class InstructionSetBench
{
    private const int N = 16384;
    private readonly short[] _left = new short[N + 13];
    private readonly short[] _right = new short[N + 13];
    private readonly ushort[] _samples = new ushort[N + 13];
    private readonly short[] _output = new short[N + 13];
    private readonly byte[] _bytes = new byte[N];
    private readonly byte[] _indices = new byte[N];
    private readonly byte[] _result = new byte[N];
    private readonly int[] _input = new int[N];
    private readonly int[] _packed = new int[N];
    private readonly int[] _expanded = new int[N];
    private readonly float[] _values = new float[N];
    private readonly float[] _bounds = new float[N];
    private readonly double[] _positive = new double[N];
    private readonly double[] _logs = new double[N];

    [GlobalSetup]
    public void Setup()
    {
        var random = new Random(37);
        random.NextBytes(MemoryMarshal.AsBytes(_left.AsSpan()));
        random.NextBytes(MemoryMarshal.AsBytes(_right.AsSpan()));
        random.NextBytes(MemoryMarshal.AsBytes(_samples.AsSpan()));
        random.NextBytes(MemoryMarshal.AsBytes(_input.AsSpan()));
        random.NextBytes(_bytes);
        for (int i = 0; i < N; i++)
        {
            _indices[i] = (byte)random.Next(VByte.LaneCount + 1);
            _values[i] = random.NextSingle() - 0.5f;
            _positive[i] = Math.ScaleB(1 + random.NextDouble(), (i % 2046) - 1022);
        }

        int signed = 0, mixed = 0;
        for (int i = 0; i < _left.Length; i++)
        {
            signed = unchecked(signed + (_left[i] * _right[i]));
            mixed = unchecked(mixed + (_samples[i] * _right[i]));
        }

        if (SignedShortDot() != signed || MixedShortDot() != mixed)
            throw new InvalidOperationException("Incorrect dot product.");

        var reference = new short[_left.Length];
        Mix(_left, _left, _right, reference, reference.Length);
        RoundedMix();
        if (!reference.AsSpan().SequenceEqual(_output))
            throw new InvalidOperationException("Incorrect fixed-point mix.");

        LogDouble();
        for (int i = 0; i < N; i++)
        {
            double expected = Math.Log(_positive[i]);
            if (!(Math.Abs(expected - _logs[i]) <= 1e-13 * Math.Max(1, Math.Abs(expected))))
                throw new InvalidOperationException("Incorrect double logarithm.");
        }

        PackAndExpand();
        ByteShuffle();
        MinMax();
        for (int i = 0; i < N; i++)
        {
            int index = _indices[i];
            int start = i - (i % VByte.LaneCount);
            if (_expanded[i] != Math.Max(_input[i], 0) ||
                _result[i] != (index < VByte.LaneCount ? _bytes[start + index] : 0) ||
                _bounds[i] != Math.Clamp(_values[i], -0.25f, 0.25f))
            {
                throw new InvalidOperationException("Incorrect packed, shuffled or bounded value.");
            }
        }

        ByteAverage();
        for (int i = 0; i < N; i++)
        {
            if (_result[i] != (_bytes[i] + _indices[i] + 1) / 2)
                throw new InvalidOperationException("Incorrect rounded average.");
        }
    }

    [Benchmark]
    public int SignedShortDot() => PackedMath.Dot(_left, _right);

    [Benchmark]
    public int MixedShortDot() => PackedMath.Dot(_samples, _right);

    [Spmd(GenerateGpu = true)]
    public static void Mix(short[] acc, short[] x, short[] y, short[] dst, int n)
    {
        foreach (int i in Spmd.Range(n))
            dst[i] = (short)Math.Clamp(acc[i] + (((x[i] * y[i]) + 16384) >> 15), short.MinValue, short.MaxValue);
    }

    [Benchmark]
    public void RoundedMix() => Mix_Simd(_left, _left, _right, _output, _output.Length);

    [Spmd(GenerateGpu = true)]
    public static void Bound(float[] x, float[] dst, int n)
    {
        foreach (int i in Spmd.Range(n))
            dst[i] = MathF.Max(MathF.Min(x[i], 0.25f), -0.25f);
    }

    [Benchmark]
    public void MinMax() => Bound_Simd(_values, _bounds, N);

    [Benchmark]
    public void LogDouble()
    {
        for (int i = 0; i < N; i += VDouble.LaneCount)
            VectorMath.Log(VDouble.Load(_positive, i)).Store(_logs, i);
    }

    [Benchmark]
    public void PackAndExpand()
    {
        for (int i = 0; i < N; i += VInt.LaneCount)
        {
            var values = VInt.Load(_input, i);
            var mask = values > VInt.Zero;
            _ = Memory.PackedStoreActive(_packed, i, values, mask);
            Memory.PackedLoadActive(_packed, i, mask).Store(_expanded, i);
        }
    }

    [Benchmark]
    public void ByteShuffle()
    {
        for (int i = 0; i < N; i += VByte.LaneCount)
            Lanes.Shuffle(VByte.Load(_bytes, i), VByte.Load(_indices, i)).Store(_result, i);
    }

    [Benchmark]
    public void ByteAverage()
    {
        for (int i = 0; i < N; i += VByte.LaneCount)
            VByte.Average(VByte.Load(_bytes, i), VByte.Load(_indices, i)).Store(_result, i);
    }
}
