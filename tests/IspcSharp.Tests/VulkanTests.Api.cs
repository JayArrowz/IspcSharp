using System;
using System.Linq;
using System.Numerics;
using IspcSharp.Vulkan;
using Xunit;

namespace IspcSharp.Tests;

public static partial class ApiKernels
{
    [Spmd(GenerateGpu = true)]
    public static int Top(int[] x, int[] y)
        => Reduce.TopK(x, y);

    [Spmd(GenerateGpu = true)]
    public static long Total(byte[] x)
        => Reduce.SumBytes(x);

    [Spmd(GenerateGpu = true)]
    public static int Extreme(float[] x, int start, int end, bool maximum, ref float result)
        => Reduce.Extremum(x, start, end, maximum, ref result);

    [Spmd(GenerateGpu = true)]
    public static (int Next, int Written) Pack(float[] x, float[] y, float threshold, int start, int end, int written)
        => Memory.PackGreaterThan(x, y, threshold, start, end, written);

    [Spmd(GenerateGpu = true)]
    public static int Add(float[] x, float[] y, float[] z, int start, int end)
        => Memory.AddStreaming(x, y, z, start, end);

    [Spmd(GenerateGpu = true)]
    public static int Blocks(float[] x, float[] y, float[] z, int start, int end)
        => Memory.AddBlocks(x, y, z, start, end);

    [Spmd(GenerateGpu = true)]
    public static int Scaled(float[] x, float gain, float[] y, float[] z, int start, int end)
        => Memory.MultiplyAddBlocks(x, gain, y, z, start, end);

    [Spmd(GenerateGpu = true)]
    public static int High(short[] x, short[] y, short[] z, int start, int end)
        => Memory.MultiplyHigh(x, y, z, start, end);

    [Spmd(GenerateGpu = true)]
    public static int GatherI(int[] x, int[] keys, int[] y, int start, int end)
        => Memory.Gather(x, keys, y, start, end);

    [Spmd(GenerateGpu = true)]
    public static int GatherF(float[] x, int[] keys, float[] y, int start, int end)
        => Memory.Gather(x, keys, y, start, end);

    [Spmd(GenerateGpu = true)]
    public static int GatherCoherentI(int[] x, int[] keys, int[] y, int start, int end)
        => Memory.GatherCoherent(x, keys, y, start, end);

    [Spmd(GenerateGpu = true)]
    public static int GatherCoherentF(float[] x, int[] keys, float[] y, int start, int end)
        => Memory.GatherCoherent(x, keys, y, start, end);

    [Spmd(GenerateGpu = true)]
    public static void TransposeI(int[,] x, int[,] y)
        => Memory.Transpose(x, y);

    [Spmd(GenerateGpu = true)]
    public static void TransposeL(long[,] x, long[,] y)
        => Memory.Transpose(x, y);

    [Spmd(GenerateGpu = true)]
    public static void TransposeD(double[,] x, double[,] y)
        => Memory.Transpose(x, y);

    [Spmd(GenerateGpu = true)]
    public static void TransposeF(float[,] x, float[,] y)
        => Memory.Transpose(x, y);

    [Spmd(GenerateGpu = true)]
    public static float[,] Copy(float[,] x)
        => Memory.Transposed(x);

    [Spmd(GenerateGpu = true)]
    public static void HalfAdd(Half[] x, Half[] y, Half[] z) => HalfMath.Apply(x, y, z, HalfOperation.Add);

    [Spmd(GenerateGpu = true)]
    public static void HalfSubtract(Half[] x, Half[] y, Half[] z) => HalfMath.Apply(x, y, z, HalfOperation.Subtract);

    [Spmd(GenerateGpu = true)]
    public static void HalfMultiply(Half[] x, Half[] y, Half[] z) => HalfMath.Apply(x, y, z, HalfOperation.Multiply);

    [Spmd(GenerateGpu = true)]
    public static void HalfDivide(Half[] x, Half[] y, Half[] z) => HalfMath.Apply(x, y, z, HalfOperation.Divide);

    [Spmd(GenerateGpu = true)]
    public static void Halves(Half[] x, Half[] y, Half[] z, HalfOperation mode)
        => HalfMath.Apply(x, y, z, mode);

    [Spmd(GenerateGpu = true)]
    public static void Segment(Half[] x, Half[] y, Half[] z, int start, int end, HalfOperation mode)
        => HalfMath.ApplyRange(x, y, z, start, end, mode);

    [Spmd(GenerateGpu = true)]
    public static void Tile(sbyte[] x, sbyte[] y, int[] z)
        => MatrixTile.MultiplyTransposed(x, y, z);

    [Spmd(GenerateGpu = true)]
    public static int Bits(uint[] x, byte[] widths, byte[] y)
        => BitPacking.Pack(x, widths, y, BitOrder.MostSignificantFirst);

    [Spmd(GenerateGpu = true)]
    public static void Compact(int[] output, int width, int height)
        => Spmd.Foreach2DCompact(width, height, (x, y, active) =>
        {
            var value = Spmd.CompactX + (Spmd.CompactY * Spmd.CompactWidth) + Spmd.CompactHeight;
            Memory.Scatter(output, (y * width) + x, value, active);
        });

    [Spmd(GenerateGpu = true)]
    public static void Grid(int[] output, int width, int height)
        => Spmd.ParallelForeach2D(width, height, (in ctx, row) =>
        {
            (ctx.Index + (ctx.IsFullGang ? row : -1)).StoreMasked(output, (row * width) + ctx.Base, ctx.Active);
        });

    [Spmd(GenerateGpu = true)]
    public static void OneGang(float[] input, float[] output, int n) => Spmd.Foreach(n, (in ctx) =>
    {
        var x = VFloat.Load(input);
        var y = new VFloat(Memory.LoadStreaming<float>(input, ctx.Base));
        (new VFloat(x.V) + y).Store(output);
    });

    [Spmd(GenerateGpu = true)]
    public static void UInts(uint[] input, uint[] output, int n) => Spmd.Foreach(n, (in ctx) =>
    {
        var active = Vector.AsVectorUInt32(ctx.Active.Bits);
        var index = UnsignedLanes.Index<uint>(ctx.Base);
        var x = UnsignedLanes.Load<uint>(input, ctx.Base, active);
        var y = UnsignedLanes.Gather<uint>(input, index, active);
        var shifted = UnsignedLanes.Shift(x, index, false);
        var v = LaneBits.Extract(LaneBits.Deposit(shifted, y), y);
        UnsignedLanes.Scatter<uint>(output, index, v, active);
    });

    [Spmd(GenerateGpu = true)]
    public static void Large(ulong[] input, ulong[] output, int n) => Spmd.Foreach(n, (in ctx) =>
    {
        var v = UnsignedLanes.Load<ulong>(input, ctx.Base, Vector<ulong>.AllBitsSet);
        var mask = UnsignedLanes.Index<ulong>(ctx.Base);
        var x = LaneBits.Extract(LaneBits.Deposit(v, mask), mask);
        output[ctx.Base / Spmd.LaneCount] = UnsignedLanes.Min(x) + UnsignedLanes.Max(v) + UnsignedLanes.Sum(x);
    });

    [Spmd(GenerateGpu = true)]
    public static void Words(ushort[] input, ushort[] output, int n) => Spmd.Foreach(n, (in ctx) =>
    {
        if (ctx.IsFullGang)
        {
            var v = UnsignedLanes.Load16(input, ctx.Base);
            UnsignedLanes.Store16(output, ctx.Base, v);
        }
        else
        {
            var v = UnsignedLanes.Load16(input, ctx.Base, ctx.Active.Bits);
            UnsignedLanes.Store16(output, ctx.Base, v, ctx.Active.Bits);
        }
    });

    [Spmd(GenerateGpu = true)]
    public static void Enumerators(int[] output, int n) => Spmd.Foreach(n, (in ctx) =>
    {
        int sum = 0;
        foreach (int i in Spmd.ForeachActive(VMaskS.All))
            sum += i;
        foreach (int i in Spmd.ForeachActive(VMaskD.All))
            sum += i;
        foreach (int i in Spmd.ForeachActive(VMaskB.All))
            sum += i;
        foreach (int i in new ActiveLanes(0x8000000000000005UL))
            sum += i;
        foreach (var (key, group) in Spmd.ForeachUnique(VInt.ProgramIndex & 3))
            sum += key * group.CountActive();
        foreach (var (key, group) in new UniqueKeys(VInt.ProgramIndex, ctx.Active))
            sum += key * group.CountActive();
        var v = VInt.Zero;
        _ = Spmd.While(ctx.Active, m => m, (ref s) =>
        {
            s.Return(s.Active);
            v = v.Blend(s.Exited & s.Returned, 7);
        }, 2);
        (v + sum + Spmd.MultiplyHighUnsigned(ctx.Base, -1)).StoreMasked(output, ctx.Base, ctx.Active);
    });

    [Spmd(GenerateGpu = true)]
    public static void Pairs(int[] output, int n) => Spmd.Foreach(n, (in ctx) =>
    {
        var d = new VDouble2(VDouble.One, new VDouble(2));
        var l = new VLong2(VLong.One, new VLong(3));
        int sum = (int)(d.Lower.GetLane(0) + d.Upper.GetLane(0)) + (int)(l.Lower.GetLane(0) + l.Upper.GetLane(0));
        new VInt(sum).StoreMasked(output, ctx.Base, ctx.Active);
    });

    [Spmd(GenerateGpu = true)]
    public static void Shared(int[] output, int n) => Spmd.Foreach(n, (in ctx) =>
    {
        int total = 0;
        var x1 = new VInt(new VInt(1).V);
        var m1 = new VMask(VMask.All.Bits);
        bool same1 = Reduce.Equal(x1, out var a1);
        bool all1 = Reduce.Equal(x1, m1, out var b1);
        total += (same1 & all1) ? a1 + b1 : -1;
        var x2 = new VFloat(new VFloat(2).V);
        var m2 = new VMask(VMask.All.Bits);
        bool same2 = Reduce.Equal(x2, out var a2);
        bool all2 = Reduce.Equal(x2, m2, out var b2);
        total += (same2 & all2) ? (int)a2 + (int)b2 : -1;
        var x3 = new VDouble(new VDouble(3).V);
        var m3 = new VMaskD(VMaskD.All.Bits);
        bool same3 = Reduce.Equal(x3, out var a3);
        bool all3 = Reduce.Equal(x3, m3, out var b3);
        total += (same3 & all3) ? (int)a3 + (int)b3 : -1;
        var x4 = new VLong(new VLong(4).V);
        var m4 = new VMaskD(VMaskD.All.Bits);
        bool same4 = Reduce.Equal(x4, out var a4);
        bool all4 = Reduce.Equal(x4, m4, out var b4);
        total += (same4 & all4) ? (int)a4 + (int)b4 : -1;
        var x5 = new VShort(new VShort(5).V);
        var m5 = new VMaskS(VMaskS.All.Bits);
        bool same5 = Reduce.Equal(x5, out var a5);
        bool all5 = Reduce.Equal(x5, m5, out var b5);
        total += (same5 & all5) ? a5 + b5 : -1;
        var x6 = new VByte(new VByte(6).V);
        var m6 = new VMaskB(VMaskB.All.Bits);
        bool same6 = Reduce.Equal(x6, out var a6);
        bool all6 = Reduce.Equal(x6, m6, out var b6);
        total += (same6 & all6) ? a6 + b6 : -1;
        bool empty = Reduce.Equal(VInt.One, VMask.None, out int value);
        var local = new SpmdContext(ctx.Base, ctx.Active, ctx.IsFullGang);
        (local.Index + total + (empty ? -1 : value)).StoreMasked(output, ctx.Base, local.Active);
    });

    [Spmd(GenerateGpu = true, GpuLaneCount = 32)]
    public static void SharedTail(int[] x, int[] y, int n) => Spmd.Foreach(n, (in ctx) =>
    {
        var values = Memory.Gather(x, ctx.Index, ctx.Active);
        var mask = ctx.Active & (VInt.ProgramIndex > 0);
        bool equal = Reduce.Equal(values, mask, out int first);
        new VInt(equal ? first : -1).StoreMasked(y, ctx.Base, ctx.Active);
    });

    [Spmd(GenerateGpu = true)]
    public static void Dot3(float[] input, float[] output, int n) => Spmd.Foreach(n, (in ctx) =>
    {
        var x = VFloat.LoadMasked(input, ctx.Base, ctx.Active);
        SoaFloat3.Dot((x, x, x), (x, VFloat.One, x)).StoreMasked(output, ctx.Base, ctx.Active);
    });
}

public partial class VulkanTests
{
    [Requires("ISPCSHARP_VULKAN")]
    public void ApiLanes()
    {
        using var gpu = GpuDevice.Create();
        int n = (Spmd.LaneCount * 12) + 3;
        var expected = new int[n];
        using var output = gpu.Allocate<int>(n);
        if (gpu.SupportsInt64 && gpu.SupportsFloat64)
        {
            ApiKernels.Shared_Simd(expected, n);
            ApiKernels.Shared_Gpu(gpu, output, n);
            Assert.Equal(Enumerable.Range(42, n), expected);
            Assert.Equal(expected, output.Download());
            ApiKernels.Pairs_Simd(expected, n);
            ApiKernels.Pairs_Gpu(gpu, output, n);
            Assert.Equal(expected, output.Download());
            ApiKernels.Enumerators_Simd(expected, n);
            ApiKernels.Enumerators_Gpu(gpu, output, n);
            Assert.Equal(expected, output.Download());
        }

        float[] x = [.. Enumerable.Range(0, n).Select(i => (float)(i - 4))];
        var y = new float[n];
        using var input = gpu.Upload(x);
        using var dest = gpu.Upload(y);
        ApiKernels.OneGang_Gpu(gpu, input, dest, Spmd.LaneCount);
        ApiKernels.OneGang_Simd(x, y, Spmd.LaneCount);
        Assert.Equal(y, dest.Download());
        _ = Assert.Throws<ArgumentException>(() => ApiKernels.OneGang_Gpu(gpu, input, dest, n));
        ApiKernels.Dot3_ParallelSimd(x, y, n);
        ApiKernels.Dot3_Gpu(gpu, input, dest, n);
        Assert.Equal(y, dest.Download());
    }

    [Requires("ISPCSHARP_VULKAN")]
    public void ApiMaskedEqualityAtBothWidths()
    {
        const int n = 193;
        int[] data = [.. Enumerable.Range(0, n).Select(i => i % 32 == 0 || (i & 32) != 0 ? i : 9)];
        var serial = new int[n];
        var parallel = new int[n];
        ApiKernels.SharedTail_Simd(data, serial, n);
        ApiKernels.SharedTail_ParallelSimd(data, parallel, n);
        Assert.Equal(serial, parallel);

        int[] Reference(int width) => [.. data.Chunk(width).SelectMany(group =>
            Enumerable.Repeat(group.Length > 1 && group.Skip(1).All(v => v == group[1]) ? group[1] : -1, group.Length))];
        Assert.Equal(Reference(Spmd.LaneCount), serial);
        foreach (bool native in new[] { true, false })
        {
            using var gpu = GpuDevice.Create(enableSubgroupArithmetic: native);
            using var x = gpu.Upload(data);
            using var y = gpu.Allocate<int>(n);
            ApiKernels.SharedTail_Gpu(gpu, x, y, n);
            Assert.Equal(Reference(32), y.Download());
        }
    }

    [Requires("ISPCSHARP_VULKAN")]
    public void ApiGridAndCompactEdges()
    {
        using var gpu = GpuDevice.Create();
        const int w = 37, h = 13;
        var expected = new int[w * h];
        using var result = gpu.Allocate<int>(expected.Length);
        ApiKernels.Grid_ParallelSimd(expected, w, h);
        ApiKernels.Grid_Gpu(gpu, result, w, h);
        Assert.Equal(expected, result.Download());
        ApiKernels.Compact_Simd(expected, w, h);
        ApiKernels.Compact_Gpu(gpu, result, w, h);
        Assert.Equal(expected, result.Download());
    }

    [Requires("ISPCSHARP_VULKAN")]
    public void ApiUnsignedTails()
    {
        using var gpu = GpuDevice.Create();
        const int n = 513;
        uint[] x = [.. Enumerable.Range(0, n).Select(i => unchecked((uint)(-13 * i)))];
        ushort[] y = [.. x.Select(v => (ushort)v)];
        using var a = gpu.Upload(x);
        using var b = gpu.Upload(y);
        using var dest = gpu.Allocate<uint>(n);
        using var small = gpu.Allocate<ushort>(n);
        var expected = new uint[n];
        ApiKernels.UInts_Simd(x, expected, n);
        ApiKernels.UInts_Gpu(gpu, a, dest, n);
        Assert.Equal(expected, dest.Download());
        ApiKernels.Words_Gpu(gpu, b, small, n);
        Assert.Equal(y, small.Download());
        if (gpu.SupportsInt64)
        {
            int length = Spmd.LaneCount * 13;
            ulong[] z = [.. Enumerable.Range(0, length).Select(i => unchecked(ulong.MaxValue - (ulong)i))];
            using var c = gpu.Upload(z);
            using var sums = gpu.Allocate<ulong>(13);
            var reference = new ulong[13];
            ApiKernels.Large_ParallelSimd(z, reference, length);
            ApiKernels.Large_Gpu(gpu, c, sums, length);
            Assert.Equal(reference, sums.Download());
        }
    }

    [Requires("ISPCSHARP_VULKAN")]
    public void ApiTopAndByteSums()
    {
        using var gpu = GpuDevice.Create();
        uint[] words = [uint.MaxValue, 21, 15, 9];
        byte[] widths = [32, 5, 2, 4];
        using var fields = gpu.Upload(words);
        using var sizes = gpu.Upload(widths);
        var packed = new byte[6];
        using var bytesOut = gpu.Allocate<byte>(6);
        Assert.Equal(ApiKernels.Bits_Simd(words, widths, packed), ApiKernels.Bits_Gpu(gpu, fields, sizes, bytesOut));
        Assert.Equal(packed, bytesOut.Download());

        foreach (int length in new[] { 0, 3, 259, 4097 })
        {
            int[] x = [.. Enumerable.Range(0, length).Select(i => i % 7 == 0 ? int.MinValue : (i * 31) % 13)];
            var expected = Enumerable.Repeat(-1, 11).ToArray();
            using var input = gpu.Upload(x);
            using var output = gpu.Upload(expected);
            Assert.Equal(ApiKernels.Top_Simd(x, expected), ApiKernels.Top_Gpu(gpu, input, output));
            Assert.Equal(expected, output.Download());
            _ = Assert.Throws<ArgumentException>(() => ApiKernels.Top_Gpu(gpu, input, input));
            if (gpu.SupportsInt64)
            {
                byte[] bytes = [.. x.Select(i => (byte)(i + 255))];
                using var b = gpu.Upload(bytes);
                Assert.Equal(ApiKernels.Total_Simd(bytes), ApiKernels.Total_Gpu(gpu, b));
            }
        }
    }

    [Requires("ISPCSHARP_VULKAN")]
    public void ApiBulkRanges()
    {
        using var gpu = GpuDevice.Create();
        const int n = 4111;
        int[] indices = [.. Enumerable.Range(0, n).Reverse()];
        float[] x = [.. indices.Select(i => (float)(i - 1024))];
        short[] data = [.. indices.Select(i => (short)(i * 87))];
        using var floats = gpu.Upload(x);
        using var keys = gpu.Upload(indices);
        using var shorts = gpu.Upload(data);
        using var high = gpu.Upload(new short[n]);
        using var output = gpu.Upload(new float[n]);
        using var ints = gpu.Upload(new int[n]);
        var reference = new int[n];
        int count = ApiKernels.GatherI_Simd(indices, indices, reference, 1, n);
        Assert.Equal(count, ApiKernels.GatherI_Gpu(gpu, keys, keys, ints, 1, n));
        Assert.Equal(reference, ints.Download());
        Assert.Equal(count, ApiKernels.GatherCoherentI_Gpu(gpu, keys, keys, ints, 1, n));
        Assert.Equal(reference, ints.Download());
        var expected = new float[n];
        Assert.Equal(count, ApiKernels.GatherCoherentF_Simd(x, indices, expected, 1, n));
        Assert.Equal(count, ApiKernels.GatherCoherentF_Gpu(gpu, floats, keys, output, 1, n));
        Assert.Equal(expected, output.Download());
        Assert.Equal(count, ApiKernels.GatherF_Gpu(gpu, floats, keys, output, 1, n));
        Assert.Equal(expected, output.Download());
        Assert.Equal(n, ApiKernels.Add_Gpu(gpu, floats, floats, output, 1, n));
        Assert.Equal(x.Select((v, i) => i == 0 ? 0 : v + v), output.Download());
        using (var commands = gpu.CreateCommandList())
        {
            Assert.Equal(n, ApiKernels.Blocks_Gpu(commands, floats, floats, output, 0, n));
            Assert.Equal(n - 1, ApiKernels.Scaled_Gpu(commands, floats, 1.5f, floats, output, 5, n - 1));
            Assert.Equal(5, ApiKernels.Scaled_Gpu(commands, floats, 2f, output, output, 5, n));
            _ = commands.SubmitAndWait();
            Assert.Equal(x.Select((v, i) => i is < 5 or >= n - 1 ? v + v : (v * 1.5f) + v), output.Download());
        }

        Assert.Equal(n, ApiKernels.High_Gpu(gpu, shorts, shorts, high, 2, n));
        Assert.Equal(data.Select((v, i) => i < 2 ? (short)0 : (short)((v * v) >> 16)), high.Download());
        using var value = gpu.Upload(new float[] { -5 });
        Assert.Equal(n, ApiKernels.Extreme_Gpu(gpu, floats, 2, n, true, value));
        Assert.Equal(x[2], value.Download()[0]);
        Assert.Equal(n, ApiKernels.Extreme_Gpu(gpu, floats, 2, n, false, value));
        Assert.Equal(x.Min(), value.Download()[0]);
        floats.Upload([float.NaN], 2);
        _ = ApiKernels.Extreme_Gpu(gpu, floats, 2, n, false, value);
        Assert.True(float.IsNaN(value.Download()[0]));
        floats.Upload(x);
        var selected = x.Skip(4).Where(v => v > 9).ToArray();
        var packed = ApiKernels.Pack_Gpu(gpu, floats, output, 9, 4, n, 2);
        Assert.Equal((n, selected.Length + 2), packed);
        Assert.Equal(selected, output.Download().Skip(2).Take(selected.Length));
        var before = output.Download();
        Assert.Equal((0, 1), ApiKernels.Pack_Gpu(gpu, floats, output, 9, 0, n, 1));
        Assert.Equal(before, output.Download());
    }

    [Requires("ISPCSHARP_VULKAN")]
    public void ApiMatricesAndHalves()
    {
        using var gpu = GpuDevice.Create();
        var input = new float[17, 29];
        for (int i = 0; i < 17; ++i)
        {
            for (int j = 0; j < 29; ++j)
                input[i, j] = (i * 130) + j;
        }

        using var x = gpu.Upload(input);
        using var y = gpu.Allocate<float>(input.Length);
        ApiKernels.Copy_Gpu(gpu, x, y, 17, 29);
        Assert.Equal(ApiKernels.Copy_Simd(input).Cast<float>(), y.Download());
        ApiKernels.TransposeF_Gpu(gpu, x, y, 17, 29);
        Assert.Equal(ApiKernels.Copy(input).Cast<float>(), y.Download());
        _ = Assert.Throws<ArgumentException>(() => ApiKernels.Copy_Gpu(gpu, x, x, 17, 29));
        using var intData = gpu.Upload(new[] { 1, 2, 3, 4, 5, 6 });
        using var intDest = gpu.Allocate<int>(6);
        ApiKernels.TransposeI_Gpu(gpu, intData, intDest, 2, 3);
        Assert.Equal([1, 4, 2, 5, 3, 6], intDest.Download());
        if (gpu.SupportsInt64)
        {
            using var wide = gpu.Upload(new long[] { long.MaxValue, -7, 4, 5 });
            using var dest = gpu.Allocate<long>(4);
            ApiKernels.TransposeL_Gpu(gpu, wide, dest, 2, 2);
            Assert.Equal([long.MaxValue, 4, -7, 5], dest.Download());
            using var real = gpu.Upload(new double[] { 1.5, -7, 4, 5 });
            using var copy = gpu.Allocate<double>(4);
            ApiKernels.TransposeD_Gpu(gpu, real, copy, 2, 2);
            Assert.Equal([1.5, 4, -7, 5], copy.Download());
        }

        sbyte[] tile = [.. Enumerable.Range(0, 1024).Select(i => (sbyte)i)];
        using var left = gpu.Upload(tile);
        using var product = gpu.Allocate<int>(256);
        var expected = new int[256];
        ApiKernels.Tile_Simd(tile, tile, expected);
        ApiKernels.Tile_Gpu(gpu, left, left, product);
        Assert.Equal(expected, product.Download());
        Half[] a = [.. Enumerable.Range(1, 257).Select(i => (Half)(i / 8f))];
        Half[] b = [.. a.Reverse()];
        using var ha = gpu.Upload(a);
        using var hb = gpu.Upload(b);
        using var hc = gpu.Allocate<Half>(a.Length);
        var cpu = new Half[a.Length];
        foreach (var op in Enum.GetValues<HalfOperation>())
        {
            ApiKernels.Halves_Simd(a, b, cpu, op);
            ApiKernels.Halves_Gpu(gpu, ha, hb, hc, op);
            Assert.Equal(cpu, hc.Download());
            switch (op)
            {
                case HalfOperation.Add:
                    ApiKernels.HalfAdd_Gpu(gpu, ha, hb, hc);
                    break;
                case HalfOperation.Subtract:
                    ApiKernels.HalfSubtract_Gpu(gpu, ha, hb, hc);
                    break;
                case HalfOperation.Multiply:
                    ApiKernels.HalfMultiply_Gpu(gpu, ha, hb, hc);
                    break;
                case HalfOperation.Divide:
                    ApiKernels.HalfDivide_Gpu(gpu, ha, hb, hc);
                    break;
            }

            Assert.Equal(cpu, hc.Download());
            ApiKernels.Segment_Simd(b, a, cpu, 1, 256, op);
            ApiKernels.Segment_Gpu(gpu, hb, ha, hc, 1, 256, op);
            Assert.Equal(cpu, hc.Download());
        }
    }
}
