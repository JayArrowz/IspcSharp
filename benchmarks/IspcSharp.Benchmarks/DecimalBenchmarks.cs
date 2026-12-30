using System;
using System.Buffers.Text;
using System.Diagnostics;
using System.Runtime.Intrinsics.X86;
using System.Runtime.InteropServices;
using IspcSharp.Vulkan;

namespace IspcSharp.Benchmarks;

internal static partial class DecimalBenchmarks
{
    private const int N = 65536;

    [Spmd(GenerateGpu = true)]
    private static void Pack(byte[] input, byte[] output, int[] counts, int n) => Spmd.Foreach(n, (in c) =>
    {
        var data = VByte.Load(input, c.Base * 4);
        counts[c.Base / Spmd.LaneCount] = Memory.PackedStoreActive(output, c.Base * 4, data, data < 128);
    });

    [Spmd(GenerateGpu = true)]
    private static void Parts(long[] acc, long[] x, long[] y, long[] low, long[] high, int n) => Spmd.Foreach(n, (in c) =>
    {
        var a = VLong.Load(acc, c.Base / 2);
        var b = VLong.Load(x, c.Base / 2);
        var d = VLong.Load(y, c.Base / 2);
        VLong.MultiplyAdd52Low(a, b, d).Store(low, c.Base / 2);
        VLong.MultiplyAdd52High(a, b, d).Store(high, c.Base / 2);
    });

    public static void Run(bool useGpu)
    {
        using var gpu = useGpu ? GpuDevice.Create() : null;
        Console.WriteLine($"N={N}, IFMA={DecimalUtf8.IsIfmaSupported}, VBMI2={Avx512Vbmi2.IsSupported}, BMI2={Bmi2.X64.IsSupported}, GPU={gpu?.Name ?? "off"}");
        Console.WriteLine();
        Console.WriteLine("| Operation | Reference µs | CPU µs | Resident µs | Round trip µs |");
        Console.WriteLine("|---|---:|---:|---:|---:|");
        var random = new Random(493);
        long[] a = new long[N], x = new long[N], y = new long[N];
        random.NextBytes(MemoryMarshal.AsBytes(a.AsSpan()));
        random.NextBytes(MemoryMarshal.AsBytes(x.AsSpan()));
        random.NextBytes(MemoryMarshal.AsBytes(y.AsSpan()));
        Format(gpu, a);
        Compress(gpu, MemoryMarshal.AsBytes(x.AsSpan()).ToArray());
        Multiply(gpu, a, x, y);
    }

    private static void Format(GpuDevice? gpu, long[] data)
    {
        byte[] expected = new byte[N * 20], output = new byte[expected.Length];
        int[] ends = new int[N], offsets = new int[N], written = new int[1];
        void Reference()
        {
            int pos = 0;
            for (int i = 0; i < data.Length; i++)
            {
                if (!Utf8Formatter.TryFormat(data[i], expected.AsSpan(pos), out int count))
                    throw new InvalidOperationException();
                ends[i] = pos += count;
            }
        }

        using var input = gpu?.Upload(data);
        using var bytes = gpu?.Allocate<byte>(output.Length);
        using var positions = gpu?.Allocate<int>(N);
        using var length = gpu?.Allocate<int>(1);
        Compare("Int64 to UTF-8", Reference,
            () => written[0] = DecimalUtf8.Format(data, output, offsets),
            gpu == null ? null : () => gpu.FormatDecimal(input!, bytes!, positions!, length!),
            () => input!.Upload(data),
            () => { length!.Download(written); bytes!.Download(output.AsSpan(0, written[0])); positions!.Download(offsets); },
            () => written[0] == ends[^1] && offsets.AsSpan().SequenceEqual(ends) &&
                output.AsSpan(0, written[0]).SequenceEqual(expected.AsSpan(0, written[0])));
    }

    private static void Compress(GpuDevice? gpu, byte[] data)
    {
        int width = VByte.LaneCount;
        byte[] expected = new byte[data.Length], output = new byte[data.Length];
        int[] counts = new int[data.Length / width], actual = new int[counts.Length];
        void Reference()
        {
            for (int i = 0; i < data.Length; i += width)
            {
                int pos = i;
                for (int j = i; j < i + width; j++)
                {
                    if (data[j] < 128)
                        expected[pos++] = data[j];
                }

                counts[i / width] = pos - i;
            }
        }

        using var input = gpu?.Upload(data);
        using var bytes = gpu?.Upload(output);
        using var lengths = gpu?.Allocate<int>(counts.Length);
        Compare("Pack bytes below 128", Reference,
            () => Pack_Simd(data, output, actual, data.Length / 4),
            gpu == null ? null : () => Pack_Gpu(gpu, input!, bytes!, lengths!, data.Length / 4),
            () => input!.Upload(data), () => { bytes!.Download(output); lengths!.Download(actual); },
            () => output.AsSpan().SequenceEqual(expected) && actual.AsSpan().SequenceEqual(counts));
    }

    private static void Multiply(GpuDevice? gpu, long[] a, long[] x, long[] y)
    {
        long[] low = new long[N], high = new long[N], expectedLow = new long[N], expectedHigh = new long[N];
        void Reference()
        {
            const ulong Mask = (1UL << 52) - 1;
            for (int i = 0; i < N; i++)
            {
                UInt128 product = (UInt128)((ulong)x[i] & Mask) * ((ulong)y[i] & Mask);
                expectedLow[i] = a[i] + (long)((ulong)product & Mask);
                expectedHigh[i] = a[i] + (long)(product >> 52);
            }
        }

        using var acc = gpu?.Upload(a);
        using var left = gpu?.Upload(x);
        using var right = gpu?.Upload(y);
        using var lo = gpu?.Allocate<long>(N);
        using var hi = gpu?.Allocate<long>(N);
        Compare("MADD52 low + high", Reference,
            () => Parts_Simd(a, x, y, low, high, N * 2),
            gpu == null ? null : () => Parts_Gpu(gpu, acc!, left!, right!, lo!, hi!, N * 2),
            () => { acc!.Upload(a); left!.Upload(x); right!.Upload(y); },
            () => { lo!.Download(low); hi!.Download(high); },
            () => low.AsSpan().SequenceEqual(expectedLow) && high.AsSpan().SequenceEqual(expectedHigh));
    }

    private static void Compare(string name, Action reference, Action cpu, Action? resident, Action upload, Action download, Func<bool> correct)
    {
        double baseline = Median(reference);
        double simd = Median(cpu);
        if (!correct())
            throw new InvalidOperationException($"CPU mismatch in {name}");
        string device = "-", transfers = "-";
        if (resident != null)
        {
            device = Median(resident).ToString("F2", System.Globalization.CultureInfo.InvariantCulture);
            download();
            if (!correct())
                throw new InvalidOperationException($"GPU mismatch in {name}");
            transfers = Median(() => { upload(); resident(); download(); }).ToString("F2", System.Globalization.CultureInfo.InvariantCulture);
            if (!correct())
                throw new InvalidOperationException($"Round trip mismatch in {name}");
        }

        Console.WriteLine(FormattableString.Invariant($"| {name} | {baseline:F2} | {simd:F2} | {device} | {transfers} |"));
    }

    private static double Median(Action action)
    {
        double[] times = new double[31];
        for (int i = -8; i < times.Length; i++)
        {
            long start = Stopwatch.GetTimestamp();
            for (int j = 0; j < 8; j++)
                action();
            if (i >= 0)
                times[i] = Stopwatch.GetElapsedTime(start).TotalMicroseconds / 8;
        }

        Array.Sort(times);
        return times[times.Length / 2];
    }
}
