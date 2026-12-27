using System;
using BenchmarkDotNet.Attributes;
using BenchmarkDotNet.Configs;

namespace IspcSharp.Benchmarks;

/// <summary>Equal inputs and output storage per pair. Validate every pair before timing.</summary>
[GroupBenchmarksBy(BenchmarkLogicalGroupRule.ByCategory)]
[CategoriesColumn]
public partial class LaneFeatureBench
{
    private const int N = 4096;
    private readonly uint[] _narrow = new uint[N];
    private readonly uint[] _u32 = new uint[N];
    private readonly ulong[] _u64 = new ulong[N];
    private readonly byte[] _width32 = new byte[N];
    private readonly byte[] _width64 = new byte[N];
    private readonly byte[] _full = new byte[N];
    private readonly byte[] _packed = new byte[8 * N];
    private readonly long[] _data = new long[N];
    private readonly long[] _counts = new long[N];
    private readonly long[] _output = new long[N];
    private readonly int[] _scores = new int[N];
    private readonly int[] _indices = new int[N];

    [GlobalSetup]
    public void Setup()
    {
        var rng = new Random(731);
        byte[] pattern = [18, 17, 13];
        for (int i = 0; i < N; i++)
        {
            _data[i] = rng.NextInt64() ^ ((long)(i & 1) << 63);
            _counts[i] = rng.Next(-64, 128);
            _scores[i] = rng.Next(-32768, 32768);
            _u32[i] = (uint)_data[i];
            _u64[i] = (ulong)_data[i];
            _width32[i] = pattern[i % 3];
            _full[i] = 64;
            _width64[i] = (byte)rng.Next(1, 65);
        }

        CheckBytes(Pack32Scalar, Pack32Simd);
        CheckBytes(Pack64Scalar, Pack64Auto);
        CheckBytes(Full64Scalar, Full64Simd);
        CheckBytes(Small64Scalar, Small64Simd);
        CheckOutput(ShiftScalar, ShiftSimd);
        CheckOutput(ShuffleScalar, ShuffleSimd);
        CheckOutput(RotateScalar, RotateSimd);
        CheckOutput(WidenScalar, WidenSimd);
        NarrowScalar();
        var narrow = _narrow.AsSpan().ToArray();
        Array.Clear(_narrow);
        NarrowSimd();
        if (!narrow.AsSpan().SequenceEqual(_narrow))
            throw new InvalidOperationException("Narrowing mismatch");
        CheckOutput(LaneShiftScalar, LaneShiftSimd);
        CheckOutput(ScanScalar, ScanSimd);
        CheckOutput(ArgMinMaxScalar, ArgMinMaxSimd);
        TopKScalar();
        int[] expected = _indices[..8];
        Array.Fill(_indices, -1);
        TopKSimd();
        if (!expected.AsSpan().SequenceEqual(_indices.AsSpan(0, 8)))
            throw new InvalidOperationException("Top-K mismatch");
    }

    private void CheckBytes(Func<int> scalar, Func<int> simd)
    {
        int size = scalar();
        var expected = _packed[..size];
        Array.Fill(_packed, (byte)0xff);
        if (size != simd() || !expected.AsSpan().SequenceEqual(_packed.AsSpan(0, size)))
            throw new InvalidOperationException("Packing mismatch");
    }

    private void CheckOutput(Action scalar, Action simd)
    {
        Array.Clear(_output);
        scalar();
        var expected = _output.AsSpan().ToArray();
        Array.Clear(_output);
        simd();
        if (!expected.AsSpan().SequenceEqual(_output))
            throw new InvalidOperationException(simd.Method.Name);
    }

    [Benchmark(Baseline = true), BenchmarkCategory("Pack32")]
    public int Pack32Scalar() => BitPacking.Pack(_u32, _width32, _packed, useSimd: false);

    [Benchmark, BenchmarkCategory("Pack32")]
    public int Pack32Simd() => BitPacking.Pack(_u32, _width32, _packed);

    [Benchmark(Baseline = true), BenchmarkCategory("Pack64")]
    public int Pack64Scalar() => BitPacking.Pack(_u64, _width64, _packed, useSimd: false);

    [Benchmark, BenchmarkCategory("Pack64")]
    public int Pack64Auto() => BitPacking.Pack(_u64, _width64, _packed);

    [Benchmark(Baseline = true), BenchmarkCategory("Full64")]
    public int Full64Scalar() => BitPacking.Pack(_u64, _full, _packed, useSimd: false);

    [Benchmark, BenchmarkCategory("Full64")]
    public int Full64Simd() => BitPacking.Pack(_u64, _full, _packed);

    [Benchmark(Baseline = true), BenchmarkCategory("Small64")]
    public int Small64Scalar() => BitPacking.Pack(_u64, _width32, _packed, useSimd: false);

    [Benchmark, BenchmarkCategory("Small64")]
    public int Small64Simd() => BitPacking.Pack(_u64, _width32, _packed);

    [Benchmark(Baseline = true), BenchmarkCategory("Shift")]
    public void ShiftScalar()
    {
        for (int i = 0; i < N; i++)
            _output[i] = (_data[i] << (int)_counts[i]) ^ (_data[i] >> (int)_counts[i]);
    }

    [Benchmark, BenchmarkCategory("Shift")]
    public void ShiftSimd() => VariableShift_Simd(_data, _counts, _output, N);

    [Spmd(GenerateGpu = true)]
    public static void VariableShift(long[] input, long[] shifts, long[] result, int count)
    {
        foreach (int i in Spmd.Range(count))
            result[i] = (input[i] << (int)shifts[i]) ^ (input[i] >> (int)shifts[i]);
    }

    [Benchmark(Baseline = true), BenchmarkCategory("Shuffle")]
    public void ShuffleScalar()
    {
        for (int i = 0; i < N; i++)
            _output[i] = _data[i ^ 1];
    }

    [Benchmark, BenchmarkCategory("Shuffle")]
    public void ShuffleSimd()
    {
        var indices = VLong.ProgramIndex ^ 1;
        for (int i = 0; i < N; i += VLong.LaneCount)
            Lanes.Shuffle(VLong.Load(_data, i), indices).Store(_output, i);
    }

    [Benchmark(Baseline = true), BenchmarkCategory("Rotate")]
    public void RotateScalar()
    {
        for (int i = 0; i < N; i += VLong.LaneCount)
        {
            for (int j = 0; j < VLong.LaneCount; j++)
                _output[i + j] = _data[i + ((j + 1) % VLong.LaneCount)];
        }
    }

    [Benchmark, BenchmarkCategory("Rotate")]
    public void RotateSimd()
    {
        for (int i = 0; i < N; i += VLong.LaneCount)
            Lanes.Rotate(VLong.Load(_data, i), 1).Store(_output, i);
    }

    [Benchmark(Baseline = true), BenchmarkCategory("Widen")]
    public void WidenScalar()
    {
        for (int i = 0; i < N; i++)
            _output[i] = (uint)_scores[i];
    }

    [Benchmark, BenchmarkCategory("Widen")]
    public void WidenSimd()
    {
        for (int i = 0; i < N; i += VInt.LaneCount)
        {
            var wide = VLong2.FromUInt(VInt.Load(_scores, i));
            wide.Lower.Store(_output, i);
            wide.Upper.Store(_output, i + VLong.LaneCount);
        }
    }

    [Benchmark(Baseline = true), BenchmarkCategory("Narrow")]
    public void NarrowScalar()
    {
        for (int i = 0; i < N; i++)
            _narrow[i] = (uint)_data[i];
    }

    [Benchmark, BenchmarkCategory("Narrow")]
    public void NarrowSimd()
    {
        for (int i = 0; i < N; i += VInt.LaneCount)
        {
            var pair = new VLong2(VLong.Load(_data, i), VLong.Load(_data, i + VLong.LaneCount));
            pair.ToUInt().CopyTo(_narrow, i);
        }
    }

    [Benchmark(Baseline = true), BenchmarkCategory("LaneShift")]
    public void LaneShiftScalar()
    {
        for (int i = 0; i < N; i += VLong.LaneCount)
        {
            for (int j = 0; j < VLong.LaneCount - 1; j++)
                _output[i + j] = _data[i + j + 1];
            _output[i + VLong.LaneCount - 1] = 0;
        }
    }

    [Benchmark, BenchmarkCategory("LaneShift")]
    public void LaneShiftSimd()
    {
        for (int i = 0; i < N; i += VLong.LaneCount)
            Lanes.ShiftLanes(VLong.Load(_data, i), 1).Store(_output, i);
    }

    [Benchmark(Baseline = true), BenchmarkCategory("Scan")]
    public void ScanScalar()
    {
        for (int i = 0; i < N; i += VInt.LaneCount)
        {
            int sum = 0;
            for (int j = 0; j < VInt.LaneCount; j++)
            {
                _output[i + j] = sum;
                sum += _scores[i + j];
            }
        }
    }

    [Benchmark, BenchmarkCategory("Scan")]
    public void ScanSimd()
    {
        for (int i = 0; i < N; i += VInt.LaneCount)
        {
            var sums = VLong2.FromInt(Lanes.ExclusiveScanAdd(VInt.Load(_scores, i)));
            sums.Lower.Store(_output, i);
            sums.Upper.Store(_output, i + VLong.LaneCount);
        }
    }

    [Benchmark(Baseline = true), BenchmarkCategory("ArgMinMax")]
    public void ArgMinMaxScalar()
    {
        for (int i = 0; i < N; i += VInt.LaneCount)
        {
            int min = 0, max = 0;
            for (int j = 1; j < VInt.LaneCount; j++)
            {
                if (_scores[i + j] < _scores[i + min])
                    min = j;
                if (_scores[i + j] > _scores[i + max])
                    max = j;
            }

            _output[i] = min;
            _output[i + 1] = max;
        }
    }

    [Benchmark, BenchmarkCategory("ArgMinMax")]
    public void ArgMinMaxSimd()
    {
        for (int i = 0; i < N; i += VInt.LaneCount)
        {
            var group = VInt.Load(_scores, i);
            _output[i] = Reduce.ArgMin(group);
            _output[i + 1] = Reduce.ArgMax(group);
        }
    }

    [Benchmark(Baseline = true), BenchmarkCategory("TopK")]
    public void TopKScalar()
    {
        for (int i = 0; i < N; i++)
        {
            if (i >= 8 && _scores[i] <= _scores[_indices[7]])
                continue;
            int p = Math.Min(i, 7);
            while (p > 0 && _scores[_indices[p - 1]] < _scores[i])
            {
                _indices[p] = _indices[p - 1];
                p--;
            }

            _indices[p] = i;
        }
    }

    [Benchmark, BenchmarkCategory("TopK")]
    public void TopKSimd() => _ = Reduce.TopK(_scores, _indices.AsSpan(0, 8));
}
