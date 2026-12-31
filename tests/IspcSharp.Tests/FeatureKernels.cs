using System;

namespace IspcSharp.Tests;

[SpmdStruct(SoaBlockSize = 8)]
public struct SamplePoint
{
    public float Position;
    public int Id;
}

internal static partial class FeatureKernels
{
    [Spmd]
    public static void AddStreams(float[] a, float[] b, float[] c, int n)
    {
        foreach (int i in Spmd.Range(n))
            c[i] = a[i] + b[i];
    }

    [Spmd(GenerateGpu = true)]
    public static void MultiplyStreams(short[] a, short[] b, short[] c, int n)
    {
        foreach (int i in Spmd.Range(n))
            c[i] = (short)((a[i] * b[i]) >> 16);
    }

    [Spmd(GenerateGpu = true)]
    public static int Filter(float[] input, float[] output, float threshold, int n)
    {
        int written = 0;
        foreach (int i in Spmd.Range(n))
        {
            if (input[i] > threshold)
                output[written++] = input[i] * 2f;
        }

        return written;
    }

    [Spmd(GenerateGpu = true)]
    public static int FilterInt(int[] input, int[] output, int n)
    {
        int written = 1;
        foreach (int i in Spmd.Range(1, n))
        {
            if (input[i] != 0)
                output[written++] = 100 / input[i];
        }

        return written;
    }

    [Spmd]
    public static int FilterSpan(ReadOnlySpan<float> values, Span<float> output, float cutoff, int count)
    {
        int written = 0;
        foreach (int i in Spmd.Range(count))
        {
            if (values[i] > cutoff)
                output[written++] = values[i];
        }

        return written;
    }

    [Spmd(GenerateGpu = true)]
    public static void PlainLookup(int[] table, int[] keys, int[] output, int start, int end)
    {
#pragma warning disable ISPC211 // Exercise non-contiguous GPU reads.
        foreach (int i in Spmd.Range(start, end))
            output[i] = table[keys[i]];
#pragma warning restore ISPC211
    }

    [Spmd]
    public static void DirectLookup(int[] table, int[] keys, int[] output, int start, int end)
    {
        foreach (int i in Spmd.Range(start, end))
            output[i] = table[Spmd.CoherentIndex(keys[i])];
    }

    [Spmd]
    public static void LookupSpan(ReadOnlySpan<float> table, ReadOnlySpan<int> keys, Span<float> output, int end)
    {
        foreach (int i in Spmd.Range(end))
            output[i] = table[Spmd.CoherentIndex(keys[i])];
    }

    [Spmd]
    public static void CheapBranch(float[] input, float[] output, int n)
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

    [Spmd(GenerateGpu = true)]
    public static void TileCountdown(int[] counts, int[] output, int width, int height)
    {
#pragma warning disable ISPC210 // Exercise divergent GPU control flow.
        foreach (var (x, y) in Spmd.Range2DCompact(width, height))
        {
            int index = (y * width) + x;
            int remaining = counts[index];
            int sum = index;
            while (remaining > 0)
            {
                sum += 120 / remaining;
                remaining--;
            }

            output[index] = sum;
        }
#pragma warning restore ISPC210
    }

    [Spmd]
    public static void TileLiveCounter(int[] counts, int[] output, int width, int height)
    {
        foreach (var (x, y) in Spmd.Range2DCompact(width, height))
        {
            int index = (y * width) + x;
            int remaining = counts[index];
            int sum = 0;
            while (remaining > 0)
            {
                sum += remaining;
                remaining--;
            }

            output[index] = sum + remaining;
        }
    }

    [Spmd]
    public static void TileDoubleDecrement(int[] counts, int[] output, int width, int height)
    {
        foreach (var (x, y) in Spmd.Range2DCompact(width, height))
        {
            int index = (y * width) + x;
            int remaining = counts[index];
            int sum = index;
            while (remaining > 0)
            {
                sum += 120 / remaining;
                remaining--;
                remaining--;
            }

            output[index] = sum;
        }
    }

    [Spmd(Instrument = true)]
    public static void TileSteps(int[] counts, int[] output, int width, int height)
    {
        foreach (var (x, y) in Spmd.Range2DCompact(width, height))
        {
            int index = (y * width) + x;
            int remaining = counts[index];
            int sum = 0;
            while (remaining > 0)
            {
                sum += 120 / remaining;
                remaining--;
            }

            output[index] = sum;
        }
    }

    [Spmd(Instrument = true)]
    public static void Lookup(int[] indices, int[] table, int[] output, int n)
    {
        foreach (int i in Spmd.Range(n))
        {
            int key = indices[i];
            if (Spmd.Coherent(key >= 0))
                output[i] = table[Spmd.CoherentIndex(key)];
            else
                output[i] = 100 / key;
        }
    }

    [Spmd(GenerateGpu = true, Instrument = true)]
    public static int Spatial(int[] src, int[] dst, int width, int height)
    {
        int total = 0;
        foreach (var (x, y) in Spmd.Range2DCompact(width, height))
        {
            int i = (y * width) + x;
            int v = src[i] + (y * 7) - x;
            dst[i] = v;
            total += v;
        }

        return total;
    }

    [Spmd(Instrument = true)]
    public static void CountDown(int[] input, int[] output, int n)
    {
        foreach (int i in Spmd.Range(n))
        {
            int v = input[i];
            while (v > 0)
                v--;
            output[i] = v;
        }
    }

    [Spmd(GenerateGpu = true)]
    public static void Histogram(int[] keys, int[] bins, int n)
    {
#pragma warning disable ISPC210 // Exercise divergent GPU control flow.
        foreach (int i in Spmd.Range(n))
        {
            if (keys[i] >= 0)
#pragma warning disable IDE0058 // Exercise an atomic update used as a statement.
                Atomic.Add(bins, keys[i], 1);
#pragma warning restore IDE0058
        }
#pragma warning restore ISPC210
    }

    [Spmd]
    public static void Trig(float[] input, float[] output, int n)
    {
        foreach (int i in Spmd.Range(n))
        {
            float angle = input[i];
            float c = MathF.Cos(angle);
            float s = MathF.Sin(angle);
            output[i] = c - s + (MathF.Sin(angle) * MathF.Cos(angle));
        }
    }

    [Spmd(GenerateGpu = true)]
    public static void HalfScale(ReadOnlySpan<Half> input, Span<Half> output, int n)
    {
#pragma warning disable ISPC210 // Exercise divergent GPU control flow.
        foreach (int i in Spmd.Range(n))
        {
            float x = (float)input[i];
            if (x >= 0f)
                output[i] = (Half)(x * 1.25f);
        }
#pragma warning restore ISPC210
    }

    [Spmd(GenerateGpu = true)]
    public static void Unsigned(uint[] input, uint[] output, uint limit, int n)
    {
        foreach (int i in Spmd.Range(n))
            output[i] = input[i] > limit ? input[i] >> 1 : input[i] * 3u;
    }

    [Spmd(GenerateGpu = true)]
    public static void UnsignedLong(ulong[] input, ulong[] output, int n)
    {
        foreach (int i in Spmd.Range(n))
            output[i] = (input[i] >> 32) ^ input[i];
    }

    [Spmd(GenerateGpu = true)]
    public static void UnsignedShort(ReadOnlySpan<ushort> a, Span<ushort> b, int n)
    {
        foreach (int i in Spmd.Range(n))
            b[i] = (ushort)((a[i] * 3) + 5);
    }
}
