using System;
using System.Linq;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using Xunit;

namespace IspcSharp.Tests;

internal static partial class InstructionKernels
{
    [Spmd]
    public static void Q15(short[] acc, short[] x, short[] y, short[] dst, int n)
    {
        foreach (int i in Spmd.Range(n))
            dst[i] = (short)Math.Clamp(acc[i] + (((x[i] * y[i]) + 16384) >> 15), short.MinValue, short.MaxValue);
    }

    [Spmd]
    public static void Bounds(float[] x, float[] y, float[] dst, int n)
    {
        foreach (int i in Spmd.Range(n))
            dst[i] = MathF.Max(MathF.Min(x[i], y[i]), -1f);
    }
}

public class InstructionSetTests
{
    [Fact]
    public void GeneratedKernelsUseExactQ15PatternAndWideBounds()
    {
        var compilation = GeneratorCachingTests.CreateCompilationFor("""
            using System;
            using IspcSharp;
            public static partial class K
            {
                [Spmd]
                public static void Mix(short[] acc, short[] x, short[] y, short[] dst, int n)
                {
                    foreach (int i in Spmd.Range(n))
                        dst[i] = (short)Math.Clamp(acc[i] + (((x[i] * y[i]) + 16384) >> 15), short.MinValue, short.MaxValue);
                }

                [Spmd]
                public static void Bounds(double[] x, double[] y, double[] dst, int n)
                {
                    foreach (int i in Spmd.Range(n))
                        dst[i] = Math.Max(Math.Min(x[i], y[i]), -1.0);
                }
            }
            """);
        var generated = GeneratorCachingTests.CreateDriverFor().RunGenerators(compilation)
            .GetRunResult().Results.Single().GeneratedSources;
        string Kernel(string name) => generated.Single(s =>
            s.HintName.EndsWith("." + name + "_Spmd.g.cs", StringComparison.Ordinal)).SourceText.ToString();
        Assert.Contains("SimdDispatch.MultiplyAddQ15(", Kernel("Mix"));
        Assert.Contains("Vector512.Max(", Kernel("Bounds"));
        Assert.Contains("Vector256.Min(", Kernel("Bounds"));
    }

    [Fact]
    public void Q15RoundsTiesUpAndSaturatesOnlyAfterAdding()
    {
        short[] values = [short.MinValue, -32767, -16384, -1, 0, 1, 16384, short.MaxValue];
        var triples = (from a in values from x in values from y in values select (a, x, y)).ToArray();
        short[] acc = [.. triples.Select(t => t.a)];
        short[] left = [.. triples.Select(t => t.x)];
        short[] right = [.. triples.Select(t => t.y)];
        foreach (int n in new[] { 3, triples.Length - 1, triples.Length })
        {
            var expected = new short[triples.Length];
            var actual = new short[triples.Length];
            InstructionKernels.Q15(acc, left, right, expected, n);
            InstructionKernels.Q15_Simd(acc, left, right, actual, n);
            Assert.Equal(expected, actual);
        }
    }

    [Fact]
    public void GeneratedMinMaxPreservesSignedZerosAndNaNs()
    {
        float[] values = [float.NaN, -0f, 0f, float.NegativeInfinity, float.PositiveInfinity, -2f, 3f];
        float[] left = [.. Enumerable.Range(0, 259).Select(i => values[i % values.Length])];
        float[] right = [.. Enumerable.Range(0, left.Length).Select(i => values[i / values.Length % values.Length])];
        var expected = new float[left.Length];
        var actual = new float[left.Length];
        InstructionKernels.Bounds(left, right, expected, left.Length);
        InstructionKernels.Bounds_Simd(left, right, actual, left.Length);
        for (int i = 0; i < left.Length; i++)
        {
            if (float.IsNaN(expected[i]))
                Assert.True(float.IsNaN(actual[i]));
            else
                Assert.Equal(BitConverter.SingleToInt32Bits(expected[i]), BitConverter.SingleToInt32Bits(actual[i]));
        }
    }

    [Fact]
    public void DoubleLogCoversNormalExponentRange()
    {
        for (int e = -1022; e <= 1023; e++)
        {
            double x = Math.ScaleB((e & 1) == 0 ? 1.125 : 1.875, e);
            double expected = Math.Log(x);
            double actual = VectorMath.Log(new VDouble(x)).V[0];
            Assert.InRange(Math.Abs(actual - expected), 0, 1e-13 * Math.Max(1, Math.Abs(expected)));
        }
    }

    [Fact]
    public void ByteShuffleZerosAllInvalidIndices()
    {
        int width = VByte.LaneCount;
        byte[] bytes = [.. Enumerable.Range(1, 2 * width).Select(i => (byte)i)];
        byte[] indices = [.. Enumerable.Range(0, 256).Select(i => (byte)((i * 37) & 255))];
        for (int i = 0; i < indices.Length; i += width)
        {
            var result = Lanes.Shuffle(VByte.Load(bytes, 0), VByte.Load(indices, i));
            var pair = Lanes.Shuffle(VByte.Load(bytes, 0), VByte.Load(bytes, width), VByte.Load(indices, i));
            for (int j = 0; j < width; j++)
            {
                int index = indices[i + j];
                Assert.Equal(index < width ? bytes[index] : (byte)0, result.V[j]);
                Assert.Equal(index < 2 * width ? bytes[index] : (byte)0, pair.V[j]);
            }
        }
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void ExtremumHandlesSignedZeroAndNaNInEachBlockPosition(bool maximum)
    {
        if (!Vector256.IsHardwareAccelerated || !Avx.IsSupported)
            return;
        float[] input = Enumerable.Repeat(maximum ? -0f : 0f, 160).ToArray();
        input[53] = maximum ? 0f : -0f;
        float value = maximum ? -1f : 1f;
        Assert.Equal(input.Length, Reduce.Extremum(input, 0, input.Length, maximum, ref value));
        Assert.Equal(maximum ? 0 : int.MinValue, BitConverter.SingleToInt32Bits(value));
        for (int i = 0; i < 32; i++)
        {
            value = 7f;
            input[i] = float.NaN;
            Assert.Equal(0, Reduce.Extremum(input, 0, input.Length, maximum, ref value));
            Assert.Equal(7f, value);
            input[i] = 0f;
        }
    }
}
