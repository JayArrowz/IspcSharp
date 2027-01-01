using System;
using System.Linq;
using System.Numerics;
using System.Threading.Tasks;
using Xunit;

namespace IspcSharp.Tests;

public class FeatureTests
{
    [Fact]
    public void AddStreamsHandlesUnalignedStartsTailsAndAliasing()
    {
        const int N = (1 << 21) + 43;
        float[] a = new float[N], b = new float[N], c = new float[N];
        for (int i = 0; i < N; i++)
        {
            a[i] = i;
            b[i] = 7;
        }

        Assert.Equal(3, Memory.AddStreaming(a, b, a, 3, N));
        Assert.Equal(3, Memory.AddStreaming(a, b, c, 3, N + 1));
        int stop = Memory.AddStreaming(a, b, c, 3, N - 1);
        Assert.InRange(stop, 3, N - 1);
        Assert.Equal(0f, c[2]);
        Assert.Equal(0f, c[stop]);
        for (int i = 3; i < stop; i++)
            Assert.Equal(i + 7f, c[i]);
        FeatureKernels.AddStreams_Simd(a, b, c, N);
        FeatureKernels.AddStreams_Simd(a, b, a, N);
        Assert.Equal(a, c);
        Assert.Equal(N + 6f, c[N - 1]);
        Array.Clear(c);
        FeatureKernels.AddStreams_ParallelSimd(a, b, c, N);
        for (int i = 0; i < N; i++)
            Assert.Equal(i + 14f, c[i]);
    }

    [Fact]
    public void HighProductKeepsSignedValuesAndHandlesTails()
    {
        const int N = 8203;
        var random = new Random(77);
        short[] a = new short[N], b = new short[N], c = new short[N];
        for (int i = 0; i < N; i++)
        {
            a[i] = (short)random.Next(65536);
            b[i] = (short)random.Next(65536);
        }

        Assert.Equal(1, Memory.MultiplyHigh(a, b, a.AsSpan(1), 1, N - 1));
        Assert.Equal(1, Memory.MultiplyHigh(a, b, c, 1, N + 1));
        FeatureKernels.MultiplyStreams_Simd(a, b, c, N);
        for (int i = 0; i < N; i++)
            Assert.Equal((short)((a[i] * b[i]) >> 16), c[i]);
    }

    [Fact]
    public void LongShiftsMatchMaskedScalarCounts()
    {
        foreach (long x in new[] { long.MinValue, -97243135327L, -1L, 0L, 1L, long.MaxValue })
        {
            for (int shift = -65; shift <= 128; shift++)
                Assert.Equal(x >> shift, (new VLong(x) >> shift).GetLane(0));
        }
    }

    [Fact]
    public void TrigFoldingPreservesBothSignsAcrossQuadrantBoundaries()
    {
        float[] angles = [0f, -0f, MathF.BitDecrement(MathF.PI / 2), MathF.PI / 2,
            MathF.BitIncrement(MathF.PI / 2), MathF.PI, 1.75f, 2.5f];
        var input = new float[VFloat.LaneCount];
        for (int i = 0; i < angles.Length * 2; i += input.Length)
        {
            for (int j = 0; j < input.Length; j++)
                input[j] = angles[((i + j) / 2) % angles.Length] * (j % 2 == 0 ? 1 : -1);
            var x = VFloat.Load(input, 0);
            var sin = VectorMath.Sin(x);
            var product = VectorMath.SinCosProduct(x);
            for (int j = 0; j < input.Length; j++)
            {
                float expected = MathF.Sin(input[j]);
                Assert.InRange(MathF.Abs(sin.GetLane(j) - expected), 0f, 0.000004f);
                Assert.InRange(MathF.Abs(product.GetLane(j) - (expected * MathF.Cos(input[j]))), 0f, 0.000004f);
            }
        }
    }

    [Fact]
    public void ReducedTrigProductMatchesScalar()
    {
        foreach (float x in new[] { -100000f, -MathF.PI, -0.5f, 0f, 1f, MathF.PI / 2, 2 * MathF.PI, 12345f })
        {
            float product = VectorMath.SinCosProduct(new VFloat(x)).GetLane(0);
            Assert.InRange(MathF.Abs(product - (MathF.Sin(x) * MathF.Cos(x))), 0f, 0.000004f);
        }

        if (System.Runtime.Intrinsics.X86.Fma.IsSupported || System.Runtime.Intrinsics.Arm.AdvSimd.IsSupported)
        {
            foreach (float x in new[] { -10000000f, -1234567.25f, 7654321.5f, 10000000f })
            {
                float product = VectorMath.SinCosProduct(new VFloat(x)).GetLane(0);
                Assert.InRange(MathF.Abs(product - (MathF.Sin(x) * MathF.Cos(x))), 0f, 0.000004f);
            }
        }

        Assert.True(float.IsNaN(VectorMath.SinCosProduct(new VFloat(float.PositiveInfinity)).GetLane(0)));
    }

    [Fact]
    public void CombinedMasksPreserveOrderAcrossGangBoundaries()
    {
        int w = VMask.LaneCount;
        for (int bit = 0; bit < 4 * w; bit++)
        {
            var selected = VInt.Eq(VInt.ProgramIndex, bit % w);
            var masks = new VMask[4];
            masks[bit / w] = selected;
            Assert.Equal(1UL << bit, VMask.CombineBits(masks[0], masks[1], masks[2], masks[3]));
        }

        Assert.Equal(ulong.MaxValue >> (64 - (4 * w)), VMask.CombineBits(VMask.All, VMask.All, VMask.All, VMask.All));
    }

    [Fact]
    public void PackedIoAndScansMatchEveryMask()
    {
        int w = VInt.LaneCount;
        var indices = Enumerable.Range(0, w).ToArray();
        var values = VInt.ProgramIndex + 1;
        for (int bits = 0; bits < (1 << w); bits++)
        {
            var active = indices.Where(i => (bits & (1 << i)) != 0).ToArray();
            var mask = new VMask(new Vector<int>(indices.Select(i => (bits & (1 << i)) != 0 ? -1 : 0).ToArray()));
            int[] packed = Enumerable.Repeat(-1, active.Length + 2).ToArray();
            Assert.Equal(active.Length, Memory.PackedStoreActive(packed, 1, values, mask));
            Assert.Equal(-1, packed[0]);
            Assert.Equal(-1, packed[^1]);
            for (int j = 0; j < active.Length; j++)
                Assert.Equal(active[j] + 1, packed[j + 1]);
            var expanded = Memory.PackedLoadActive(packed.AsSpan(1, active.Length), 0, mask);
            var sum = Lanes.ExclusiveScanAdd(values, mask);
            var and = Lanes.ExclusiveScanAnd(values, mask);
            var or = Lanes.ExclusiveScanOr(values, mask);
            int a = 0, b = -1, c = 0;
            for (int i = 0; i < w; i++)
            {
                Assert.Equal(a, sum.V[i]);
                Assert.Equal(b, and.V[i]);
                Assert.Equal(c, or.V[i]);
                bool selected = (bits & (1 << i)) != 0;
                Assert.Equal(selected ? i + 1 : 0, expanded.V[i]);
                if (selected)
                {
                    a += i + 1;
                    b &= i + 1;
                    c |= i + 1;
                }
            }
        }

        _ = Assert.Throws<ArgumentOutOfRangeException>(() => Memory.PackedStoreActive(new int[w - 1], 0, values, VMask.All));
        _ = Assert.Throws<ArgumentOutOfRangeException>(() => Memory.PackedLoadActive(new float[w - 1], 0, VMask.All));
        var exact = new float[w - 1];
        _ = Memory.PackedStoreActive(exact, 0, new VFloat(-0f), !VMask.FirstN(1));
        Assert.All(exact, v => Assert.True(float.IsNegative(v)));
        Assert.True(float.IsNegative(Memory.PackedLoadActive(exact, 0, !VMask.FirstN(1)).V[1]));
    }

    [Fact]
    public void GroupsEqualityAndTwoInputShuffle()
    {
        var keys = VInt.ProgramIndex & 1;
        var active = !VMask.FirstN(1);
        int groups = 0;
        foreach (var (key, mask) in Spmd.ForeachUnique(keys, active))
        {
            Assert.Equal(1 - groups++, key);
            Assert.True(Reduce.Equal(keys, mask, out int shared));
            Assert.Equal(key, shared);
            foreach (int lane in Spmd.ForeachActive(mask))
            {
                Assert.NotEqual(0, lane);
                Assert.Equal(key, lane & 1);
            }
        }

        Assert.Equal(2, groups);
        Assert.False(Reduce.Equal(keys));
        Assert.False(Reduce.Equal(keys, VMask.None));
        Assert.True(Reduce.Equal(new VFloat(1f)));
        Assert.False(Reduce.Equal(new VFloat(float.NaN)));
        var indices = VInt.ProgramIndex + (VInt.LaneCount - 1);
        var result = Lanes.Shuffle(new VFloat(2f), new VFloat(3f), indices);
        Assert.Equal(2f, result.V[0]);
        Assert.Equal(3f, result.V[1]);
        Assert.Equal(VInt.Zero, Lanes.Shuffle(keys, keys, new VInt(-1)));
        Assert.Equal(VInt.Zero, Lanes.Shuffle(keys, keys, new VInt(VInt.LaneCount * 2)));
        var invalid = new VInt(-1);
        Assert.Equal(new VFloat(9f), Memory.GatherCoherent(Array.Empty<float>(), invalid, VMask.None, 9f));
    }

    [Theory]
    [InlineData(0)]
    [InlineData(3)]
    [InlineData(16387)]
    public void FilteringPreservesOrderAndOffsets(int n)
    {
        float[] inputs = Enumerable.Range(0, n).Select(i => (float)((i * 31) % 17)).ToArray();
        foreach (float t in new[] { -1f, 8f, 16f })
        {
            var expected = inputs.Where(x => x > t).Select(x => x * 2).ToArray();
            var result = new float[expected.Length];
            Assert.Equal(expected.Length, FeatureKernels.Filter_Simd(inputs, result, t, n));
            Assert.Equal(expected, result);
            Array.Clear(result);
            Assert.Equal(expected.Length, FeatureKernels.Filter_ParallelSimd(inputs, result, t, n, 91));
            Assert.Equal(expected, result);
            var alias = inputs.ToArray();
            Assert.Equal(expected.Length, FeatureKernels.Filter_ParallelSimd(alias, alias, t, n, 91));
            Assert.Equal(expected, alias.Take(expected.Length));
        }

        int[] values = inputs.Select(x => (int)x).ToArray();
        int[] expectedInt = new int[n + 1], actual = new int[n + 1];
        Assert.Equal(FeatureKernels.FilterInt(values, expectedInt, n), FeatureKernels.FilterInt_ParallelSimd(values, actual, n, 63));
        Assert.Equal(expectedInt, actual);
    }

    [Fact]
    public void SparseBatchesTransferToDenseGangsAndTailInOrder()
    {
        int w = VFloat.LaneCount;
        int batch = 4 * w;
        for (int n = batch - 1; n <= (5 * batch) + 1; n++)
        {
            // Empty, sparse, exactly 25%, just over 25%, then full.
            var input = Enumerable.Range(0, n).Select(i => (i / batch) switch
            {
                0 => -1f,
                1 => i % batch == batch - 1 ? i : -1f,
                2 => i % 4 == 0 ? i : -1f,
                3 => i % batch <= w ? i : -1f,
                _ => i
            }).ToArray();
            var selected = input.Where(x => x > 0f).ToArray();
            float[] result = new float[selected.Length];
            Assert.Equal(result.Length, FeatureKernels.FilterSpan_Simd(input, result, 0f, n));
            Assert.Equal(selected, result);
            Assert.Equal(result.Length, FeatureKernels.Filter_ParallelSimd(input, result, 0f, n, 2 * batch));
            Assert.Equal(selected.Select(x => x * 2f), result);
            Assert.Equal(result.Length, FeatureKernels.Filter_Simd(input, input, 0f, n));
            Assert.Equal(result, input.Take(result.Length));
        }
    }

    [Fact]
    public void SparseIntegerBatchesRespectStartOffsetAndMaskedDivision()
    {
        int batch = VInt.LaneCount * 4;
        var input = new int[(batch * 17) + 3];
        for (int i = batch; i < input.Length; i += batch)
            input[i] = i / batch;
        int[] actual = new int[18];
        Assert.Equal(actual.Length, FeatureKernels.FilterInt_ParallelSimd(input, actual, input.Length, 2 * batch));
        Assert.Equal(Enumerable.Range(1, 17).Select(i => 100 / i), actual.Skip(1));
        Assert.Equal(0, actual[0]);
    }

    [Fact]
    public void DenseBurstsReturnToSparseProcessingInOrder()
    {
        const int N = (4096 * 5) + 19;
        var values = Enumerable.Range(0, N).Select(i => i % 8200 < 40 || i % 101 == 0 ? i + 1f : -1f).ToArray();
        var expected = values.Where(v => v > 0).ToArray();
        var result = new float[expected.Length];
        Assert.Equal(result.Length, FeatureKernels.Filter_ParallelSimd(values, result, 0, N, 8192));
        Assert.Equal(expected.Select(v => v * 2), result);
        Assert.Equal(result.Length, FeatureKernels.FilterSpan_Simd(values, values, 0, N));
        Assert.Equal(expected, values.Take(result.Length));
    }

    [Fact]
    public void LookupLeavesOverlappingAndInvalidRangesToCheckedLoop()
    {
        int[] keys = new int[1024], table = new int[1024];
        Assert.Equal(3, Memory.Gather(table, keys, keys, 3, 1000));
        Assert.Equal(3, Memory.GatherCoherent(table, keys, table.AsSpan(1), 3, 1000));
        Assert.Equal(3, Memory.Gather(table, keys, new int[999], 3, 1000));
        Assert.Equal(-1, Memory.Gather(table, keys, new int[1024], -1, 1000));
    }

    [Theory]
    [InlineData(1)]
    [InlineData(2)]
    [InlineData(3)]
    [InlineData(127)]
    [InlineData(128)]
    [InlineData(129)]
    public void CoherentSamplingRespectsPartialBlocksAndInteriorKeys(int tailGangs)
    {
        const int Start = 5;
        int w = VInt.LaneCount;
        int end = Start + 32768 + (w * tailGangs);
        int[] table = [17, -43, 25];
        int[] keys = new int[end];
        int[] output = new int[end];
        // All endpoints agree, but the interiors in the second half differ.
        for (int i = Start + 16384; i < end; i += w)
            keys[i + 1] = 2;
        Assert.Equal(end, Memory.GatherCoherent(table, keys, output, Start, end));
        Assert.All(output.Take(Start), value => Assert.Equal(0, value));
        Assert.Equal(keys.Skip(Start).Select(k => table[k]), output.Skip(Start));
        keys[end - 2] = -1;
        _ = Assert.Throws<IndexOutOfRangeException>(() => Memory.GatherCoherent(table, keys, output, Start, end));
    }

    [Fact]
    public void LookupBlocksVerifyAllLanesAndRespectOffsets()
    {
        const int Start = 3, End = Start + 65536 + 19;
        var table = Enumerable.Range(0, 127).Select(i => i * 91).ToArray();
        var keys = Enumerable.Range(0, End).Select(i => i < Start ? -1 :
            (i - Start < 32768 ? (i - Start) / VInt.LaneCount : i) % table.Length).ToArray();
        keys[Start + 2] = 91; // Equal endpoints alone do not imply a shared index.
        int[] expected = new int[End + 1], actual = new int[End + 1];
        FeatureKernels.DirectLookup(table, keys, expected, Start, End);
        FeatureKernels.PlainLookup_Simd(table, keys, actual, Start, End);
        Assert.Equal(expected, actual);
        Array.Clear(actual);
        FeatureKernels.DirectLookup_Simd(table, keys, actual, Start, End);
        Assert.Equal(expected, actual);
        Array.Clear(actual);
        FeatureKernels.DirectLookup_ParallelSimd(table, keys, actual, Start, End, 1000);
        Assert.Equal(expected, actual);

        var floats = table.Select(i => (float)i).ToArray();
        var output = new float[End - Start];
        FeatureKernels.LookupSpan_Simd(floats, keys.AsSpan(Start), output, output.Length);
        Assert.Equal(expected.Skip(Start).Take(output.Length).Select(i => (float)i), output);
        foreach (int position in new[] { Start + 2, Start + 32768 + 2, End - 1 })
        {
            int saved = keys[position];
            foreach (int bad in new[] { -1, table.Length })
            {
                keys[position] = bad;
                _ = Assert.Throws<IndexOutOfRangeException>(() =>
                    FeatureKernels.PlainLookup_Simd(table, keys, actual, Start, End));
                _ = Assert.Throws<IndexOutOfRangeException>(() =>
                    FeatureKernels.DirectLookup_Simd(table, keys, actual, Start, End));
            }

            keys[position] = saved;
        }
    }

    [Fact]
    public void CheapBranchHandlesUniformMixedAndTailLanes()
    {
        int w = VFloat.LaneCount;
        var input = Enumerable.Range(0, (3 * w) + 1).Select(i => i < w ? 3f : i < 2 * w ? -3f : i % 2).ToArray();
        var expected = new float[input.Length];
        FeatureKernels.CheapBranch(input, expected, input.Length);
        FeatureKernels.CheapBranch_Simd(input, input, input.Length);
        Assert.Equal(expected, input);
    }

    [Theory]
    [InlineData(1, 1)]
    [InlineData(17, 13)]
    [InlineData(128, 24)]
    public void CountdownSwitchesTraversalBetweenStrips(int width, int height)
    {
        var counts = Enumerable.Range(0, width * height).Select(i => (i / width / Spmd.CompactHeight % 3) switch
        {
            0 => i % 3,
            1 => 96,
            _ => i % 5 == 0 ? int.MinValue : i % 97
        }).ToArray();
        int[] expected = new int[counts.Length], actual = new int[counts.Length];
        FeatureKernels.TileCountdown(counts, expected, width, height);
        FeatureKernels.TileCountdown_Simd(counts, actual, width, height);
        Assert.Equal(expected, actual);
        Array.Clear(actual);
        FeatureKernels.TileCountdown_ParallelSimd(counts, actual, width, height, 1);
        Assert.Equal(expected, actual);
    }

    [Fact]
    public void LongCountdownKeepsRetiredLanesFrozenAndGuardsDivisors()
    {
        int width = (VInt.LaneCount * 3) + 1;
        int height = Spmd.CompactHeight + 1;
        int[] values = [96, 2, 0, int.MinValue, 3, 77, -1, 0, 17, 18, 19, 20];
        int[] counts = Enumerable.Range(0, width * height).Select(i => values[i % values.Length]).ToArray();
        int[] expected = new int[counts.Length], actual = new int[counts.Length];
        FeatureKernels.TileCountdown(counts, expected, width, height);
        FeatureKernels.TileCountdown_Simd(counts, actual, width, height);
        Assert.Equal(expected, actual);
        Array.Clear(actual);
        FeatureKernels.TileCountdown_ParallelSimd(counts, actual, width, height, 1);
        Assert.Equal(expected, actual);

        // A live counter must preserve even the original negative values.
        FeatureKernels.TileLiveCounter(counts, expected, width, height);
        FeatureKernels.TileLiveCounter_Simd(counts, actual, width, height);
        Assert.Equal(expected, actual);
        Array.Clear(actual);
        FeatureKernels.TileLiveCounter_ParallelSimd(counts, actual, width, height, 1);
        Assert.Equal(expected, actual);

        // An extra counter write invalidates the one-step bound.
        FeatureKernels.TileDoubleDecrement(counts, expected, width, height);
        FeatureKernels.TileDoubleDecrement_Simd(counts, actual, width, height);
        Assert.Equal(expected, actual);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void OrdinaryGatherChecksUnsampledKeysAndPreservesGuards(bool shared)
    {
        const int Start = 3, End = Start + 32768 + 256;
        int[] table = [13, 29, -17];
        int[] keys = [.. Enumerable.Range(0, End).Select(i => shared ? 1 : i % 3)];
        int[] output = new int[End + 1];
        int interior = Start + 8192 + 1;
        keys[interior] = 2;
        Assert.Equal(End, Memory.Gather(table, keys, output, Start, End));
        Assert.All(output.Take(Start), x => Assert.Equal(0, x));
        Assert.Equal(0, output[End]);
        Assert.Equal(keys.Skip(Start).Select(k => table[k]), output[Start..End]);
        keys[interior] = table.Length;
        _ = Assert.Throws<IndexOutOfRangeException>(() => Memory.Gather(table, keys, output, Start, End));
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void LookupHandlesMixedRegionsBetweenUniformSamples(bool coherent)
    {
        const int Start = 5, Length = 4 * 32768;
        int end = Start + Length + VInt.LaneCount - 1;
        int[] keys = new int[end];
        int[] table = [17, 19, 23, 31];
        int[] output = new int[end];
        for (int i = Start + 32768; i < Start + 65536; i++)
            keys[i] = i % table.Length;

        int Gather() => coherent ? Memory.GatherCoherent(table, keys, output, Start, end)
                                 : Memory.Gather(table, keys, output, Start, end);
        Assert.Equal(Start + Length, Gather());
        Assert.Equal(keys.Skip(Start).Take(Length).Select(k => table[k]), output[Start..(Start + Length)]);
        Assert.All(output.Take(Start), x => Assert.Equal(0, x));
        Assert.All(output.Skip(Start + Length), x => Assert.Equal(0, x));
        keys[Start + 40961] = -1;
        _ = Assert.Throws<IndexOutOfRangeException>(() => Gather());
    }

    [Fact]
    public void UnmaskedCoherentLookupChecksEveryIndexBeforeGather()
    {
        int[] integers = [7, -8, 9];
        float[] floats = [1.25f, -2f, 3.5f];
        foreach (int[] indices in new[]
        {
            Enumerable.Repeat(1, VInt.LaneCount).ToArray(),
            Enumerable.Range(0, VInt.LaneCount).Select(i => (i * 2) % 3).ToArray()
        })
        {
            var keys = VInt.Load(indices, 0);
            Assert.Equal(Memory.Gather(integers, keys, VMask.All), Memory.GatherCoherent(integers, keys));
            Assert.Equal(Memory.Gather(floats, keys), Memory.GatherCoherent(floats, keys));
            foreach (int bad in new[] { -1, 3, int.MaxValue })
            {
                indices[^1] = bad;
                var invalid = VInt.Load(indices, 0);
                _ = Assert.Throws<IndexOutOfRangeException>(() => Memory.GatherCoherent(integers, invalid));
                _ = Assert.Throws<IndexOutOfRangeException>(() => Memory.GatherCoherent(floats, invalid));
            }
        }
    }

    [Fact]
    public void CompactLoopsTransitionFromFullToPartialWithoutRepeatingWork()
    {
        int width = (Spmd.CompactWidth * 3) + 1;
        int height = Spmd.CompactHeight + 1;
        int[] counts = Enumerable.Range(0, width * height)
            .Select(i => ((i % width) / Spmd.CompactWidth) switch
            {
                0 => 6,
                1 => 1 + (i % 3),
                _ => i % 4
            }).ToArray();
        int[] expected = new int[counts.Length], actual = new int[counts.Length];
        FeatureKernels.TileSteps(counts, expected, width, height);
        var profile = FeatureKernels.TileSteps_Profile;
        profile.Reset();
        FeatureKernels.TileSteps_ParallelSimd(counts, actual, width, height, 1);
        Assert.Equal(expected, actual);
        Assert.Equal(counts.Length + counts.Sum(), profile.Snapshot().ActiveLanes);
    }

    [Fact]
    public void CoherentMixedAndEmptyGangsAreSafeAndProfiled()
    {
        int w = VInt.LaneCount;
        int[] keys = Enumerable.Range(0, (4 * w) + 1)
            .Select(i => i < w ? 0 : i < 2 * w ? -1 : i < 3 * w ? (i % 2) - 1 : i % 3).ToArray();
        int[] table = [10, 11, 12];
        int[] result = new int[keys.Length];
        var profile = FeatureKernels.Lookup_Profile;
        profile.Reset();
        FeatureKernels.Lookup_Simd(keys, table, result, keys.Length);
        Assert.Equal(keys.Select(k => k < 0 ? 100 / k : table[k]), result);
        var metrics = profile.Snapshot();
        Assert.Equal(1, metrics.Calls);
        Assert.Equal(3, metrics.CoherentBranches);
        Assert.Equal(1, metrics.DivergentBranches);
        Assert.Equal(3, metrics.Gathers);
        Assert.Equal(w, metrics.WastedLaneIterations);
        Assert.Equal(1, metrics.ScalarTail);
        Assert.Equal(100.0 / keys.Length, metrics.ScalarTailPercent);
        FeatureKernels.Lookup_ParallelSimd(keys, table, result, keys.Length, 500);
        Assert.Equal(2, profile.Snapshot().Calls);
        profile.Reset();
        Assert.Equal(default, profile.Snapshot());
    }

    [Theory]
    [InlineData(1, 1)]
    [InlineData(0, 3)]
    [InlineData(13, 7)]
    [InlineData(80, 12)]
    public void CompactTilesHandleEdgesAndReductions(int width, int height)
    {
        int[] visits = new int[width * height];
        Spmd.Foreach2DCompact(width, height, (x, y, mask) =>
        {
            foreach (int lane in Spmd.ForeachActive(mask))
                visits[(y.V[lane] * width) + x.V[lane]]++;
        });
        Assert.All(visits, n => Assert.Equal(1, n));
        int[] src = Enumerable.Range(0, width * height).ToArray();
        int[] expected = new int[src.Length], result = new int[src.Length];
        int total = FeatureKernels.Spatial(src, expected, width, height);
        Assert.Equal(total, FeatureKernels.Spatial_Simd(src, result, width, height));
        Assert.Equal(expected, result);
        Array.Clear(result);
        FeatureKernels.Spatial_Profile.Reset();
        Assert.Equal(total, FeatureKernels.Spatial_ParallelSimd(src, result, width, height, 1));
        Assert.Equal(expected, result);
        var metrics = FeatureKernels.Spatial_Profile.Snapshot();
        Assert.Equal(1, metrics.Calls);
        Assert.Equal(src.Length, metrics.Elements);
        Assert.Equal(src.Length, metrics.ActiveLanes);
        Assert.Equal(metrics.Gathers, metrics.Scatters);
        Assert.Equal(metrics.LaneCapacity, metrics.Gathers * VInt.LaneCount);
    }

    [Fact]
    public void ProfileCountsInactiveLoopLanes()
    {
        int w = VInt.LaneCount;
        int[] input = new int[w];
        input[0] = 3;
        FeatureKernels.CountDown_Profile.Reset();
        FeatureKernels.CountDown_Simd(input, new int[w], w);
        var metrics = FeatureKernels.CountDown_Profile.Snapshot();
        Assert.Equal((w - 1) * 3, metrics.WastedLaneIterations);
        Assert.Equal(100.0 * (w + 3) / (w * 4), metrics.ActiveLanePercent);
    }

    [Fact]
    public void AtomicsHandleRepeatedIndicesAndContention()
    {
        int[] bins = new int[5];
        int[] input = Enumerable.Range(0, 100003).Select(i => (i % 6) - 1).ToArray();
        FeatureKernels.Histogram_ParallelSimd(input, bins, input.Length, 513);
        for (int i = 0; i < bins.Length; i++)
            Assert.Equal(input.Count(k => k == i), bins[i]);
        _ = Parallel.For(0, 1000, i =>
        {
            _ = Atomic.Min(bins, 0, i);
            _ = Atomic.Max(bins, 1, 20000 + i);
        });
        Assert.Equal(0, bins[0]);
        Assert.Equal(20999, Atomic.CompareExchange(bins, 1, 42, 20999));
        Assert.Equal(42, bins[1]);
    }

    [Fact]
    public void BlockedFieldsRoundTripWithPartialBlock()
    {
        var points = new SamplePoint__Soa(11);
        Assert.Equal(2, points.Blocks);
        points.Get_Id(1)[2] = -1;
        points.Get_Position(1)[2] = 3.5f;
        Assert.Equal(3, points.Get_Id(1).Length);
        Assert.Equal(-1, points.Get_Id(1)[2]);
        Assert.Equal(3.5f, points.Get_Position(1)[2]);

        int[] values = Enumerable.Range(0, 33).ToArray();
        var soa = BlockedSoa<int>.FromInterleaved(values, 3, 4);
        Assert.Equal(3, soa.Blocks);
        Assert.Equal(new[] { 26, 29, 32 }, soa.Field(2, 2).ToArray());
        soa.Field(1, 2)[0] = 99;
        int[] result = new int[33];
        soa.ToInterleaved(result);
        values[14] = 99;
        Assert.Equal(values, result);
        _ = Assert.Throws<ArgumentException>(() => BlockedSoa<int>.FromInterleaved(values, 2, 4));
    }

    [Fact]
    public void TrigHalfAndUnsignedMatchScalar()
    {
        const int n = 259;
        float[] input = Enumerable.Range(-129, n).Select(i => i * 0.23f).ToArray();
        float[] output = new float[n], expected = new float[n];
        FeatureKernels.Trig(input, expected, n);
        FeatureKernels.Trig_Simd(input, output, n);
        for (int i = 0; i < n; i++)
            Assert.InRange(Math.Abs(output[i] - expected[i]), 0, 0.00002f);
        var (sin, cos) = VectorMath.SinCos(new VDouble(10.0));
        Assert.Equal(Math.Sin(10), sin.V[0], 12);
        Assert.Equal(Math.Cos(10), cos.V[0], 12);
        Half[] half = input.Select(x => (Half)x).ToArray();
        Half[] e = new Half[n], r = new Half[n];
        FeatureKernels.HalfScale(half, e, n);
        FeatureKernels.HalfScale_Simd(half, r, n);
        Assert.Equal(e, r);
        uint[] u = Enumerable.Range(0, n).Select(i => (uint)i * 2131513347u).ToArray();
        uint[] eu = new uint[n], ru = new uint[n];
        FeatureKernels.Unsigned(u, eu, int.MaxValue, n);
        FeatureKernels.Unsigned_ParallelSimd(u, ru, int.MaxValue, n, 32);
        Assert.Equal(eu, ru);
        ulong[] l = u.Select(x => (ulong)x << 32).ToArray();
        ulong[] el = new ulong[n], rl = new ulong[n];
        FeatureKernels.UnsignedLong(l, el, n);
        FeatureKernels.UnsignedLong_Simd(l, rl, n);
        Assert.Equal(el, rl);
        ushort[] s = u.Select(x => (ushort)x).ToArray();
        ushort[] es = new ushort[n], rs = new ushort[n];
        FeatureKernels.UnsignedShort(s, es, n);
        FeatureKernels.UnsignedShort_Simd(s, rs, n);
        Assert.Equal(es, rs);
    }
}
