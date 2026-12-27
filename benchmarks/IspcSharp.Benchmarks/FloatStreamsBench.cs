using System;
using System.Numerics.Tensors;
using BenchmarkDotNet.Attributes;
using Friflo.Vectorization;

namespace IspcSharp.Benchmarks;

public static partial class FloatStreams
{
    [Spmd(GenerateGpu = true)]
    public static void MultiplyAdd(float[] a, float gain, float[] b, float[] dst, int count)
    {
        foreach (int i in Spmd.Range(count))
            dst[i] = a[i] * gain + b[i];
    }

    [Vectorize]
    public static void Sum([Span] ref float dst, [Span] float a, [Span] float b)
    {
        dst = a + b;
    }

    [Vectorize]
    public static void Mix([Span] ref float dst, [Span] float a, float gain, [Span] float b)
    {
        dst = a * gain + b;
    }
}

/// <summary>
/// Small, cache-resident and streaming operations on disjoint float arrays.
/// Friflo 0.4.1 uses its scalar fallback on hosts without AVX, including Apple Silicon.
/// </summary>
[MemoryDiagnoser]
public class FloatStreamsBench
{
    [Params(1024, 65536, 4194304)]
    public int N;

    [Params(false, true)]
    public bool Scale;

    private const float Gain = 1.5f;
    private float[] _a = null!, _b = null!, _dst = null!;

    [GlobalSetup]
    public void Setup()
    {
        var random = new Random(42);
        _a = new float[N];
        _b = new float[N];
        _dst = new float[N];
        for (int i = 0; i < N; i++)
        {
            // Exact products and sums, whether or not the hardware fuses the operations.
            _a[i] = random.Next(-4096, 4096) / 256f;
            _b[i] = random.Next(-4096, 4096) / 256f;
        }

        Scalar();
        var expected = (float[])_dst.Clone();
        foreach (Action run in new Action[] { GeneratedSimd, Tensor, FrifloAvxOrScalar })
        {
            Array.Fill(_dst, float.NaN);
            run();
            if (!expected.AsSpan().SequenceEqual(_dst))
                throw new InvalidOperationException(run.Method.Name);
        }
    }

    [Benchmark(Baseline = true)]
    public void Scalar()
    {
        if (Scale)
            FloatStreams.MultiplyAdd(_a, Gain, _b, _dst, N);
        else
            GeneratedKernels.VectorAdd(_a, _b, _dst, N);
    }

    [Benchmark]
    public void GeneratedSimd()
    {
        if (Scale)
            FloatStreams.MultiplyAdd_Simd(_a, Gain, _b, _dst, N);
        else
            GeneratedKernels.VectorAdd_Simd(_a, _b, _dst, N);
    }

    [Benchmark]
    public void Tensor()
    {
        if (Scale)
            TensorPrimitives.MultiplyAdd(_a, Gain, _b, _dst);
        else
            TensorPrimitives.Add(_a, _b, _dst);
    }

    [Benchmark]
    public void FrifloAvxOrScalar()
    {
        if (Scale)
            FloatStreams.MixVector(_dst, _a, Gain, _b);
        else
            FloatStreams.SumVector(_dst, _a, _b);
    }
}
