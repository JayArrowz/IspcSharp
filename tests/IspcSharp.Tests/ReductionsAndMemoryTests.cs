using System;
using Xunit;

namespace IspcSharp.Tests;

/// <summary>
/// Tests for horizontal reductions (Reduce.Add/Min/Max) and
/// indexed memory access (Memory.Gather/Scatter).
/// </summary>
public class ReductionsAndMemoryTests
{
    [Fact]
    public void Reduce_Add_VFloat_SumsAllLanes()
    {
        int w = VFloat.LaneCount;
        float[] data = new float[w];
        for (int i = 0; i < w; i++)
            data[i] = i + 1;

        VFloat v = VFloat.Load(data, 0);
        float result = Reduce.Add(v);

        float expected = 0;
        for (int i = 0; i < w; i++)
            expected += i + 1;
        Assert.Equal(expected, result, 3);
    }

    [Fact]
    public void Reduce_Add_VFloat_Masked_SumsOnlyActiveLanes()
    {
        int w = VFloat.LaneCount;
        float[] data = new float[w];
        for (int i = 0; i < w; i++)
            data[i] = i + 1;

        VFloat v = VFloat.Load(data, 0);
        VMask mask = VMask.FirstN(3);
        float result = Reduce.Add(v, mask);

        // Only first 3 lanes: 1 + 2 + 3 = 6
        Assert.Equal(6f, result, 3);
    }

    [Fact]
    public void Reduce_Add_VInt_SumsAllLanes()
    {
        int w = VInt.LaneCount;
        int[] data = new int[w];
        for (int i = 0; i < w; i++)
            data[i] = i + 1;

        VInt v = VInt.Load(data, 0);
        int result = Reduce.Add(v);

        int expected = 0;
        for (int i = 0; i < w; i++)
            expected += i + 1;
        Assert.Equal(expected, result);
    }

    [Fact]
    public void Reduce_Min_VFloat_FindsMinimum()
    {
        int w = VFloat.LaneCount;
        float[] data = new float[w];
        Random rng = new Random(42);
        for (int i = 0; i < w; i++)
            data[i] = (float)rng.NextDouble() * 100;

        VFloat v = VFloat.Load(data, 0);
        float result = Reduce.Min(v);

        float expected = float.MaxValue;
        for (int i = 0; i < w; i++)
            expected = Math.Min(expected, data[i]);
        Assert.Equal(expected, result, 3);
    }

    [Fact]
    public void Reduce_Max_VFloat_FindsMaximum()
    {
        int w = VFloat.LaneCount;
        float[] data = new float[w];
        Random rng = new Random(42);
        for (int i = 0; i < w; i++)
            data[i] = (float)rng.NextDouble() * 100;

        VFloat v = VFloat.Load(data, 0);
        float result = Reduce.Max(v);

        float expected = float.MinValue;
        for (int i = 0; i < w; i++)
            expected = Math.Max(expected, data[i]);
        Assert.Equal(expected, result, 3);
    }

    [Fact]
    public void Reduce_Min_Masked_IgnoresInactiveLanes()
    {
        int w = VFloat.LaneCount;
        float[] data = new float[w];
        for (int i = 0; i < w; i++)
            data[i] = i + 1; // 1, 2, 3, ...

        VFloat v = VFloat.Load(data, 0);
        // Only lanes 2..w-1 active; lane 0 (value 1) is inactive.
        VMask mask = VMask.FirstN(w) & !VMask.FirstN(2);
        float result = Reduce.Min(v, mask);

        // Minimum of active lanes: 3 (lane 2)
        Assert.Equal(3f, result, 3);
    }

    [Fact]
    public void Reduce_Max_Masked_IgnoresInactiveLanes()
    {
        int w = VFloat.LaneCount;
        float[] data = new float[w];
        for (int i = 0; i < w; i++)
            data[i] = i + 1;

        VFloat v = VFloat.Load(data, 0);
        // Only first 3 lanes active.
        VMask mask = VMask.FirstN(3);
        float result = Reduce.Max(v, mask);

        Assert.Equal(3f, result, 3);
    }

    [Fact]
    public void Gather_Float_PicksIndexedElements()
    {
        int w = VFloat.LaneCount;
        float[] source = new float[w * 2];
        for (int i = 0; i < source.Length; i++)
            source[i] = i * 10;

        // Indices: 0, 2, 4, 6, ... (every other element)
        int[] idxData = new int[w];
        for (int i = 0; i < w; i++)
            idxData[i] = i * 2;
        VInt indices = VInt.Load(idxData, 0);

        VFloat result = Memory.Gather(source, indices);

        for (int l = 0; l < w; l++)
            Assert.Equal(l * 2 * 10f, result.GetLane(l));
    }

    [Fact]
    public void Gather_Float_Masked_UsesFallbackForInactive()
    {
        int w = VFloat.LaneCount;
        float[] source = new float[w * 2];
        for (int i = 0; i < source.Length; i++)
            source[i] = i;

        int[] idxData = new int[w];
        for (int i = 0; i < w; i++)
            idxData[i] = i;
        VInt indices = VInt.Load(idxData, 0);
        VMask mask = VMask.FirstN(2);

        VFloat result = Memory.Gather(source, indices, mask, fallback: -1f);

        for (int l = 0; l < w; l++)
        {
            float expected = l < 2 ? l : -1f;
            Assert.Equal(expected, result.GetLane(l));
        }
    }

    [Fact]
    public void Scatter_Float_WritesToIndexedPositions()
    {
        int w = VFloat.LaneCount;
        float[] dest = new float[w * 2]; // zero-initialized

        int[] idxData = new int[w];
        for (int i = 0; i < w; i++)
            idxData[i] = i * 2; // write to even positions
        VInt indices = VInt.Load(idxData, 0);

        float[] valData = new float[w];
        for (int i = 0; i < w; i++)
            valData[i] = (i + 1) * 100;
        VFloat values = VFloat.Load(valData, 0);

        Memory.Scatter(dest, indices, values);

        for (int l = 0; l < w; l++)
        {
            Assert.Equal((l + 1) * 100f, dest[l * 2]);
            Assert.Equal(0f, dest[(l * 2) + 1]); // odd positions untouched
        }
    }

    [Fact]
    public void Scatter_Float_Masked_OnlyWritesActiveLanes()
    {
        int w = VFloat.LaneCount;
        float[] dest = new float[w];

        VInt indices = VInt.ProgramIndex;
        VFloat values = new VFloat(42f);
        VMask mask = VMask.FirstN(3);

        Memory.Scatter(dest, indices, values, mask);

        for (int l = 0; l < w; l++)
            Assert.Equal(l < 3 ? 42f : 0f, dest[l]);
    }

    [Fact]
    public void Gather_Int_PicksIndexedElements()
    {
        int w = VInt.LaneCount;
        int[] source = new int[w * 2];
        for (int i = 0; i < source.Length; i++)
            source[i] = i * 3;

        int[] idxData = new int[w];
        for (int i = 0; i < w; i++)
            idxData[i] = i * 2;
        VInt indices = VInt.Load(idxData, 0);

        // int Gather requires explicit mask (no convenience overload without mask).
        VInt result = Memory.Gather(source, indices, VMask.All);

        for (int l = 0; l < w; l++)
            Assert.Equal(l * 2 * 3, result.GetLane(l));
    }

    [Fact]
    public void Gather_Int_Masked_UsesFallbackForInactive()
    {
        int w = VInt.LaneCount;
        int[] source = new int[w * 2];
        for (int i = 0; i < source.Length; i++)
            source[i] = i * 3;

        int[] idxData = new int[w];
        for (int i = 0; i < w; i++)
            idxData[i] = i * 2;
        VInt indices = VInt.Load(idxData, 0);
        VMask mask = VMask.FirstN(2);

        VInt result = Memory.Gather(source, indices, mask, fallback: -1);

        for (int l = 0; l < w; l++)
            Assert.Equal(l < 2 ? l * 2 * 3 : -1, result.GetLane(l));
    }

    [Fact]
    public void Scatter_Int_WritesToIndexedPositions()
    {
        int w = VInt.LaneCount;
        int[] dest = new int[w];

        VInt indices = VInt.ProgramIndex;
        VInt values = new VInt(77);
        VMask mask = VMask.FirstN(w / 2);

        Memory.Scatter(dest, indices, values, mask);

        for (int l = 0; l < w; l++)
            Assert.Equal(l < w / 2 ? 77 : 0, dest[l]);
    }

    [Fact]
    public void GatherThenScatter_RoundTrips()
    {
        int w = VFloat.LaneCount;
        float[] source = new float[w];
        float[] dest = new float[w];
        for (int i = 0; i < w; i++)
            source[i] = (i + 1) * 5;

        VInt indices = VInt.ProgramIndex;
        VFloat gathered = Memory.Gather(source, indices);
        Memory.Scatter(dest, indices, gathered);

        for (int i = 0; i < w; i++)
            Assert.Equal(source[i], dest[i]);
    }

    [Fact]
    public void Reduce_Min_VInt_FindsMinimum()
    {
        int w = VInt.LaneCount;
        int[] data = new int[w];
        Random rng = new Random(7);
        for (int i = 0; i < w; i++)
            data[i] = rng.Next(-1000, 1000);

        int result = Reduce.Min(VInt.Load(data, 0));

        int expected = int.MaxValue;
        for (int i = 0; i < w; i++)
            expected = Math.Min(expected, data[i]);
        Assert.Equal(expected, result);
    }

    [Fact]
    public void Reduce_Max_VInt_FindsMaximum()
    {
        int w = VInt.LaneCount;
        int[] data = new int[w];
        Random rng = new Random(7);
        for (int i = 0; i < w; i++)
            data[i] = rng.Next(-1000, 1000);

        int result = Reduce.Max(VInt.Load(data, 0));

        int expected = int.MinValue;
        for (int i = 0; i < w; i++)
            expected = Math.Max(expected, data[i]);
        Assert.Equal(expected, result);
    }

    [Fact]
    public void Reduce_Min_VInt_Masked_IgnoresInactiveLanes()
    {
        int w = VInt.LaneCount;
        int[] data = new int[w];
        for (int i = 0; i < w; i++)
            data[i] = i - 5; // lane 0 = -5 (global min)

        // Lane 0 inactive: minimum of remaining lanes is -4.
        VMask mask = VMask.FirstN(w) & !VMask.FirstN(1);
        Assert.Equal(-4, Reduce.Min(VInt.Load(data, 0), mask));
    }

    [Fact]
    public void Reduce_Max_VInt_Masked_IgnoresInactiveLanes()
    {
        int w = VInt.LaneCount;
        int[] data = new int[w];
        for (int i = 0; i < w; i++)
            data[i] = i;

        VMask mask = VMask.FirstN(2);
        Assert.Equal(1, Reduce.Max(VInt.Load(data, 0), mask));
    }

    [Fact]
    public void Scatter_Float_SparseMask_OnlyWritesActiveLanes()
    {
        int w = VFloat.LaneCount;
        float[] dest = new float[w];

        // Alternating mask (lane 0 active, lane 1 inactive, ...), exercises the
        // movemask bit-iteration path with holes rather than a solid prefix.
        Span<int> bits = stackalloc int[w];
        for (int i = 0; i < w; i++)
            bits[i] = (i % 2 == 0) ? -1 : 0;
        VMask mask = new VMask(new System.Numerics.Vector<int>(bits));

        float[] valData = new float[w];
        for (int i = 0; i < w; i++)
            valData[i] = i + 1;

        Memory.Scatter(dest, VInt.ProgramIndex, VFloat.Load(valData, 0), mask);

        for (int l = 0; l < w; l++)
            Assert.Equal(l % 2 == 0 ? l + 1 : 0f, dest[l]);
    }

    [Fact]
    public void Scatter_Float_DuplicateIndices_HigherLaneWins()
    {
        int w = VFloat.LaneCount;
        float[] dest = new float[4];

        // All lanes write to index 0, ISPC semantics: the highest active lane wins.
        VInt indices = new VInt(0);
        float[] valData = new float[w];
        for (int i = 0; i < w; i++)
            valData[i] = i + 1;

        Memory.Scatter(dest, indices, VFloat.Load(valData, 0), VMask.All);

        Assert.Equal(w, dest[0]); // last lane's value (w)
    }

    [Fact]
    public void Scatter_Int_SparseMask_OnlyWritesActiveLanes()
    {
        int w = VInt.LaneCount;
        int[] dest = new int[w];

        Span<int> bits = stackalloc int[w];
        for (int i = 0; i < w; i++)
            bits[i] = (i % 2 == 1) ? -1 : 0;
        VMask mask = new VMask(new System.Numerics.Vector<int>(bits));

        int[] valData = new int[w];
        for (int i = 0; i < w; i++)
            valData[i] = (i + 1) * 10;

        Memory.Scatter(dest, VInt.ProgramIndex, VInt.Load(valData, 0), mask);

        for (int l = 0; l < w; l++)
            Assert.Equal(l % 2 == 1 ? (l + 1) * 10 : 0, dest[l]);
    }

    [Fact]
    public void Scatter_Float_NoneActive_WritesNothing()
    {
        int w = VFloat.LaneCount;
        float[] dest = new float[w];

        Memory.Scatter(dest, VInt.ProgramIndex, new VFloat(9f), VMask.None);

        for (int l = 0; l < w; l++)
            Assert.Equal(0f, dest[l]);
    }

    [Fact]
    public void Transpose_Float_Rectangular()
    {
        int rows = 37, cols = 53;   // non-square, not a multiple of the 32 block
        float[,] src = new float[rows, cols];
        Random rng = new Random(1);
        for (int i = 0; i < rows; i++)
        {
            for (int j = 0; j < cols; j++)
                src[i, j] = (float)rng.NextDouble();
        }

        float[,] dst = new float[cols, rows];
        Memory.Transpose(src, dst);

        for (int i = 0; i < rows; i++)
        {
            for (int j = 0; j < cols; j++)
                Assert.Equal(src[i, j], dst[j, i]);
        }
    }

    [Fact]
    public void Transposed_AllocatesAndMatches()
    {
        int rows = 20, cols = 64;
        int[,] src = new int[rows, cols];
        for (int i = 0; i < rows; i++)
        {
            for (int j = 0; j < cols; j++)
                src[i, j] = (i * cols) + j;
        }

        float[,] dstF = new float[rows, cols];   // ensure the double overload exists too
        double[,] srcD = new double[rows, cols];
        for (int i = 0; i < rows; i++)
        {
            for (int j = 0; j < cols; j++)
                srcD[i, j] = i - j;
        }

        double[,] dstD = new double[cols, rows];
        Memory.Transpose(srcD, dstD);

        int[,] dstI = new int[cols, rows];
        Memory.Transpose(src, dstI);

        for (int i = 0; i < rows; i++)
        {
            for (int j = 0; j < cols; j++)
            {
                Assert.Equal(src[i, j], dstI[j, i]);
                Assert.Equal(srcD[i, j], dstD[j, i]);
            }
        }

        _ = dstF;

        float[,] ft = Memory.Transposed(new float[3, 5]);
        Assert.Equal(5, ft.GetLength(0));
        Assert.Equal(3, ft.GetLength(1));
    }

    [Fact]
    public void SoaFloat2_Interleave_RoundTrips()
    {
        float[] xy = [1, 2, 3, 4, 5, 6];
        SoaFloat2 soa = SoaFloat2.FromInterleaved(xy);

        Assert.Equal(3, soa.Length);
        Assert.Equal([1, 3, 5], soa.X);
        Assert.Equal([2, 4, 6], soa.Y);

        float[] back = new float[6];
        soa.ToInterleaved(back);
        Assert.Equal(xy, back);
    }

    [Fact]
    public void SoaFloat3_Interleave_RoundTrips()
    {
        float[] xyz = [1, 2, 3, 4, 5, 6, 7, 8, 9];
        SoaFloat3 soa = SoaFloat3.FromInterleaved(xyz);

        Assert.Equal(3, soa.Length);
        Assert.Equal([1, 4, 7], soa.X);
        Assert.Equal([2, 5, 8], soa.Y);
        Assert.Equal([3, 6, 9], soa.Z);

        float[] back = new float[9];
        soa.ToInterleaved(back);
        Assert.Equal(xyz, back);
    }
}

/// <summary>
/// The scatter overloads that had no coverage before the movemask paths were collapsed onto
/// <c>VMask.ToBitmask</c>/<c>VMaskD.ToBitmask</c>. Each must keep the two invariants the
/// rewrite could plausibly have broken: only active lanes write, and on a duplicate index the
/// *higher* lane wins (ISPC semantics), which depends on walking lanes in ascending order.
/// </summary>
public class ScatterWidthTests
{
    private static VMask Alternating(int w, int phase)
    {
        int[] bits = new int[w];
        for (int i = 0; i < w; i++)
            bits[i] = (i % 2 == phase) ? -1 : 0;
        return new VMask(new System.Numerics.Vector<int>(bits));
    }

    private static VMaskD AlternatingD(int w, int phase)
    {
        long[] bits = new long[w];
        for (int i = 0; i < w; i++)
            bits[i] = (i % 2 == phase) ? -1L : 0L;
        return new VMaskD(new System.Numerics.Vector<long>(bits));
    }

    private static VLong Iota()
    {
        long[] v = new long[VLong.LaneCount];
        for (int i = 0; i < v.Length; i++)
            v[i] = i;
        return VLong.Load(v, 0);
    }

    [Fact]
    public void Scatter_Double_SparseMask_And_DuplicateIndices()
    {
        int w = VDouble.LaneCount;
        double[] vals = new double[w];
        for (int i = 0; i < w; i++)
            vals[i] = i + 1;

        double[] dest = new double[w];
        Memory.Scatter(dest, Iota(), VDouble.Load(vals, 0), AlternatingD(w, 0));
        for (int l = 0; l < w; l++)
            Assert.Equal(l % 2 == 0 ? l + 1 : 0d, dest[l]);

        double[] one = new double[4];
        Memory.Scatter(one, new VLong(0L), VDouble.Load(vals, 0), VMaskD.All);
        Assert.Equal(w, one[0]);            // highest lane wins

        double[] none = new double[w];
        Memory.Scatter(none, Iota(), VDouble.Load(vals, 0), VMaskD.None);
        Assert.All(none, d => Assert.Equal(0d, d));
    }

    [Fact]
    public void Scatter_Long_SparseMask_And_DuplicateIndices()
    {
        int w = VLong.LaneCount;
        long[] vals = new long[w];
        for (int i = 0; i < w; i++)
            vals[i] = (i + 1) * 7;

        long[] dest = new long[w];
        Memory.Scatter(dest, Iota(), VLong.Load(vals, 0), AlternatingD(w, 1));
        for (int l = 0; l < w; l++)
            Assert.Equal(l % 2 == 1 ? (l + 1) * 7 : 0, dest[l]);

        long[] one = new long[4];
        Memory.Scatter(one, new VLong(0L), VLong.Load(vals, 0), VMaskD.All);
        Assert.Equal(w * 7, one[0]);
    }

    [Fact]
    public void Scatter_Byte_TruncatesAndRespectsMask()
    {
        int w = VInt.LaneCount;
        int[] vals = new int[w];
        for (int i = 0; i < w; i++)
            vals[i] = 0x100 + i + 1;   // must truncate to the low byte

        byte[] dest = new byte[w];
        Memory.Scatter(dest, VInt.ProgramIndex, VInt.Load(vals, 0), Alternating(w, 0));
        for (int l = 0; l < w; l++)
            Assert.Equal(l % 2 == 0 ? (byte)(l + 1) : (byte)0, dest[l]);

        byte[] one = new byte[4];
        Memory.Scatter(one, VInt.Zero, VInt.Load(vals, 0), VMask.All);
        Assert.Equal((byte)w, one[0]);
    }

    [Fact]
    public void Scatter_Short_TruncatesAndRespectsMask()
    {
        int w = VInt.LaneCount;
        int[] vals = new int[w];
        for (int i = 0; i < w; i++)
            vals[i] = 0x10000 + i + 1;

        short[] dest = new short[w];
        Memory.Scatter(dest, VInt.ProgramIndex, VInt.Load(vals, 0), Alternating(w, 1));
        for (int l = 0; l < w; l++)
            Assert.Equal(l % 2 == 1 ? (short)(l + 1) : (short)0, dest[l]);

        short[] one = new short[4];
        Memory.Scatter(one, VInt.Zero, VInt.Load(vals, 0), VMask.All);
        Assert.Equal((short)w, one[0]);
    }
}
