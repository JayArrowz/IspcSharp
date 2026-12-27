using System;
using System.Diagnostics;
using System.Linq;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Threading.Tasks;
using IspcSharp.Generators.Analyzers;
using IspcSharp.Vulkan;
using Microsoft.CodeAnalysis;
using Microsoft.CodeAnalysis.Diagnostics;
using Xunit;
using ShaderStageFlags = Silk.NET.Vulkan.ShaderStageFlags;
using SubgroupFeatureFlags = Silk.NET.Vulkan.SubgroupFeatureFlags;

namespace IspcSharp.Tests;

public static partial class GpuKernels
{
    [SpmdFunction]
    public static float Energy(float x) => MathF.Pow(x, 2f) + 1f;

    [SpmdFunction]
    public static float LogEnergy(float x) => MathF.Log(Energy(x));

    [Spmd(GenerateGpu = true)]
    public static void Curve(float[] input, float[] output, int n)
    {
        foreach (int i in Spmd.Range(n))
            output[i] = LogEnergy(input[i]) + MathF.Floor(input[i]);
    }

    [Spmd(GenerateGpu = true)]
    public static void Lookup(float[] table, int[] indices, float[] output, int n)
    {
#pragma warning disable ISPC101, ISPC211 // Exercise non-contiguous reads.
        foreach (int i in Spmd.Range(n))
            output[i] = table[indices[i]];
#pragma warning restore ISPC101, ISPC211
    }

    [Spmd(GenerateGpu = true)]
    public static void Dot(float[] x, float[] y, float[] output, int n)
    {
        float sum = 0f;
        foreach (int i in Spmd.Range(n))
            sum += x[i] * y[i];
        output[0] = sum;
    }

    [Spmd(GenerateGpu = true)]
    public static void Weighted(float[] input, float[] output, int n, float scale)
    {
        float sum = 0f;
        foreach (int i in Spmd.Range(n))
        {
            float weight = (i + 1) * scale;
            sum += weight * input[i];
        }

        output[0] = sum;
    }

    [Spmd(GenerateGpu = true)]
    public static void Shift(int[] a, int shift, int n)
    {
        foreach (int i in Spmd.Range(n))
        {
            int x = a[i];
            x ^= x >> shift;
            x *= 31;
            a[i] = x + i;
        }
    }

    [Spmd(GenerateGpu = true)]
    public static void Exposure(float[] input, float[] output, float exposure, int n)
    {
        foreach (int i in Spmd.Range(n))
            output[i] = 1f - MathF.Exp(-input[i] * exposure);
    }
}

public partial class VulkanTests
{
    private sealed class RequiresAttribute : FactAttribute
    {
        public RequiresAttribute(string variable)
        {
            if (Environment.GetEnvironmentVariable(variable) != "1")
                Skip = $"Set {variable}=1 to enable.";
        }
    }

    private static GpuKernel[] Modules => [GpuKernels.__ShiftKernel, GpuKernels.__ExposureKernel,
        TestKernels.__ClampScaleKernel, TestKernels.__Scale2DKernel, TestKernels.__NewtonSqrtKernel,
        TestKernels.__MandelbrotItersKernel, GpuKernels.__CurveKernel, GpuKernels.__LookupKernel,
        GpuKernels.__DotKernel, GpuKernels.__WeightedKernel, TestKernels.__SumOfSquaresKernel];

    [Fact]
    public void GeneratedModulesAreSpirv16()
    {
        foreach (var kernel in Modules)
        {
            CheckVersion(kernel.Spirv);
            if (kernel.Reduction != null)
                CheckVersion(kernel.Reduction.SubgroupSpirv);
        }

        static void CheckVersion(ReadOnlySpan<uint> words)
        {
            Assert.Equal(0x07230203u, words[0]);
            Assert.Equal(0x00010600u, words[1]);
        }
    }

    [Fact]
    public void SubgroupReductionsUseOneWorkgroupBarrierAndTwoCollectives()
    {
        const int ControlBarrier = 224, GroupNonUniformFAdd = 350;
        foreach (var kernel in Modules)
        {
            var shared = kernel.SelectSpirv(false);
            var selected = kernel.SelectSpirv(true);
            Assert.Equal(0, Count(shared, GroupNonUniformFAdd));
            if (kernel.Reduction == null)
            {
                Assert.True(shared.SequenceEqual(selected));
                continue;
            }

            Assert.Equal(7, Count(shared, ControlBarrier));
            Assert.Equal(1, Count(selected, ControlBarrier));
            Assert.Equal(2, Count(selected, GroupNonUniformFAdd));
        }

        static int Count(ReadOnlySpan<uint> words, int opcode)
        {
            int count = 0;
            for (int i = 5; i < words.Length;)
            {
                int length = (int)(words[i] >> 16);
                Assert.InRange(length, 1, words.Length - i);
                if ((words[i] & 0xffff) == opcode)
                    count++;
                i += length;
            }

            return count;
        }
    }

    [Fact]
    public void SubgroupSelectionRequiresComputeAndArithmeticAndKeepsLegacyModules()
    {
        const SubgroupFeatureFlags Both = SubgroupFeatureFlags.BasicBit | SubgroupFeatureFlags.ArithmeticBit;
        Assert.True(GpuDevice.SupportsSubgroupArithmetic(ShaderStageFlags.ComputeBit, Both));
        Assert.False(GpuDevice.SupportsSubgroupArithmetic(ShaderStageFlags.FragmentBit, Both));
        Assert.False(GpuDevice.SupportsSubgroupArithmetic(ShaderStageFlags.ComputeBit, SubgroupFeatureFlags.BasicBit));
        Assert.False(GpuDevice.SupportsSubgroupArithmetic(ShaderStageFlags.ComputeBit, SubgroupFeatureFlags.ArithmeticBit));
        var legacy = new GpuKernel([123u], 2, 1, false, reduction: new GpuReduction(0, 1, 0));
        Assert.True(legacy.SelectSpirv(true).SequenceEqual(legacy.Spirv));
    }

    [Requires("ISPCSHARP_SPIRV_VAL")]
    public void ValidateModulesForVulkan13()
    {
        var modules = new[] { typeof(GpuAlgorithms), typeof(VulkanTests) }.SelectMany(t => t.Assembly.GetTypes())
            .SelectMany(t => t.GetFields(BindingFlags.NonPublic | BindingFlags.Static))
            .Where(f => f.FieldType == typeof(GpuKernel) && !f.DeclaringType!.ContainsGenericParameters)
            .Select(f => (GpuKernel)f.GetValue(null)!);
        foreach (var kernel in modules)
        {
            Validate(kernel.Spirv);
            if (!kernel.ShuffleVariant.IsEmpty)
                Validate(kernel.ShuffleVariant.Span);
            if (!kernel.FullSubgroupVariant.IsEmpty)
                Validate(kernel.FullSubgroupVariant.Span);
            if (kernel.Reduction is { SubgroupSpirv.IsEmpty: false })
                Validate(kernel.Reduction.SubgroupSpirv);
        }
    }

    internal static void Validate(ReadOnlySpan<uint> words)
    {
        using var process = Process.Start(new ProcessStartInfo("spirv-val", "--target-env vulkan1.3 -")
        {
            RedirectStandardInput = true,
            RedirectStandardError = true,
            UseShellExecute = false
        })!;
        process.StandardInput.BaseStream.Write(MemoryMarshal.AsBytes(words));
        process.StandardInput.Close();
        string error = process.StandardError.ReadToEnd();
        process.WaitForExit();
        Assert.True(process.ExitCode == 0, error);
    }

    [Theory]
    [InlineData(true, false)]
    [InlineData(true, true)]
    [InlineData(false, false)]
    public async Task VulkanReferenceIsOnlyRequiredWhenRequested(bool gpu, bool legacy)
    {
        var compilation = GeneratorCachingTests.CreateCompilationFor($$"""
            using IspcSharp;
            {{(legacy ? "namespace IspcSharp.Vulkan { public interface IGpuDispatcher {} public record GpuReduction(int Input, int Output, int Count); }" : "")}}
            public static partial class K
            {
                [Spmd(GenerateGpu = {{(gpu ? "true" : "false")}})]
                public static void Run(float[] a, int n)
                {
                    foreach (int i in Spmd.Range(n)) a[i] = a[i] + 1f;
                }
            }
            """);
        compilation = compilation.RemoveReferences([.. compilation.References.Where(r =>
            r.Display?.EndsWith("IspcSharp.Vulkan.dll", StringComparison.Ordinal) == true)]);
        var result = GeneratorCachingTests.CreateDriverFor().RunGenerators(compilation).GetRunResult();
        var diagnostics = await compilation.WithAnalyzers([new GpuDiagnosticsAnalyzer()]).GetAnalyzerDiagnosticsAsync();
        Assert.Empty(result.Diagnostics);
        if (gpu)
            Assert.Equal("ISPC204", Assert.Single(diagnostics).Id);
        else
            Assert.Empty(diagnostics);
        Assert.Contains(result.GeneratedTrees, tree => tree.FilePath.EndsWith("_Spmd.g.cs", StringComparison.Ordinal));
        Assert.DoesNotContain(result.GeneratedTrees, tree => tree.FilePath.EndsWith("_Gpu.g.cs", StringComparison.Ordinal));
    }

    [Theory]
    [InlineData("ISPC200", "foreach (int i in Spmd.Range(n)) a[i] = b[i]; foreach (int i in Spmd.Range(n)) b[i] = a[n - i - 1];")]
    [InlineData("ISPC205", "foreach (int i in Spmd.Range(n)) a[i + 1] = a[i];")]
    [InlineData("ISPC200", "float sum = 0; foreach (int i in Spmd.Range(n)) sum += b[i]; a[1] = sum;")]
    [InlineData("ISPC201", "foreach (int i in Spmd.Range(n)) a[i] = b[i];", "decimal")]
    [InlineData("ISPC202", "foreach (int i in Spmd.Range(n)) a[i] = System.MathF.IEEERemainder(b[i], 3f);")]
    [InlineData("ISPC211", "foreach (int i in Spmd.Range(n)) a[i] = b[n - 1 - i];")]
    [InlineData("ISPC205", "foreach (int i in Spmd.Range(n)) a[indices[i]] = a[i];")]
    [InlineData("ISPC205", "foreach (int i in Spmd.Range(n)) { a[i] = b[i]; a[indices[i]] = b[i]; }")]
    [InlineData("ISPC200", "for (int row = 0; row < n; row++) { foreach (int i in Spmd.Range(n)) a[i] = b[i]; a[row] = 1; }")]
    [InlineData("ISPC205", "foreach (int i in Spmd.Range(n)) a[0] = b[i];")]
    [InlineData("ISPC205", "foreach (int i in Spmd.Range(n)) a[i] = a[indices[i]];")]
    [InlineData("ISPC210", "foreach (int i in Spmd.Range(n)) if (b[i] > 0) a[i] = b[i];")]
    [InlineData("ISPC211", "foreach (int i in Spmd.Range(n)) a[i] = b[indices[i]];")]
    public async Task ReportsGpuDiagnosticOnceAtSource(string id, string body, string type = "float")
    {
        var compilation = GeneratorCachingTests.CreateCompilationFor($$"""
            using IspcSharp;
            public static partial class K
            {
                [Spmd(GenerateGpu = true)]
                public static void Run({{type}}[] a, {{type}}[] b, int[] indices, int n) { {{body}} }
            }
            """);
        var result = GeneratorCachingTests.CreateDriverFor().RunGenerators(compilation).GetRunResult();
        Assert.Empty(result.Diagnostics);
        var diagnostics = await compilation.WithAnalyzers([new GpuDiagnosticsAnalyzer()]).GetAnalyzerDiagnosticsAsync();
        var diagnostic = Assert.Single(diagnostics);
        Assert.Equal(id, diagnostic.Id);
        Assert.True(diagnostic.Location.IsInSource);
        bool warning = id is "ISPC210" or "ISPC211";
        Assert.Equal(warning ? DiagnosticSeverity.Warning : DiagnosticSeverity.Error, diagnostic.Severity);
        Assert.Equal(warning, result.GeneratedTrees.Any(tree => tree.FilePath.EndsWith("_Gpu.g.cs", StringComparison.Ordinal)));
    }

    [Fact]
    public async Task UniformConditionsDoNotTriggerDivergence()
    {
        var compilation = GeneratorCachingTests.CreateCompilationFor("""
            using IspcSharp;
            public static partial class K
            {
                [Spmd(GenerateGpu = true)]
                public static void Run(float[] a, int n)
                {
                    foreach (int i in Spmd.Range(n))
                    {
                        int threshold = n - 1;
                        if (threshold > 0) a[i] = 42f;
                    }
                }
            }
            """);
        Assert.Empty(await compilation.WithAnalyzers([new GpuDiagnosticsAnalyzer()]).GetAnalyzerDiagnosticsAsync());
    }

    [Fact]
    public void TimestampPeriodAndWraparound()
    {
        Assert.Equal(0.005, GpuDevice.Microseconds((1UL << 36) - 2, 3, 36, 1));
        Assert.Equal(0.010, GpuDevice.Microseconds(ulong.MaxValue - 1, 3, 64, 2));
        Assert.Equal(0.5, GpuDevice.Microseconds(1, 1001, 48, 0.5));
    }

    [Requires("ISPCSHARP_VULKAN")]
    public void DeferredBindingsAreIndependentAndReusable()
    {
        using var gpu = GpuDevice.Create();
        using var commands = gpu.CreateCommandList();
        float[] values = [.. Enumerable.Range(1, 591).Select(i => i / 600f)];
        using var input = gpu.Upload(values);
        using var temp = gpu.Allocate<float>(values.Length);
        using var output = gpu.Upload(values);
        for (int pass = 1; pass <= 3; pass++)
        {
            TestKernels.ClampScale_Gpu(commands, input, temp, pass, values.Length);
            TestKernels.ClampScale_Gpu(commands, temp, output, 0.5f, values.Length);
            if (pass == 1)
                Assert.Equal(values, output.Download());
            Assert.Null(commands.SubmitAndWait());
            Assert.Equal(values.Select(x => Math.Min(1f, x * pass) * 0.5f), output.Download());
        }

        TestKernels.ClampScale_Gpu(commands, input, input, 0f, values.Length);
        TestKernels.ClampScale_Gpu(commands, input, temp, 1f, values.Length);
        temp.Dispose();
        _ = Assert.Throws<ObjectDisposedException>(commands.SubmitAndWait);
        Assert.Null(commands.SubmitAndWait());
        Assert.Equal(values, input.Download());
        commands.Dispose();
        _ = Assert.Throws<ObjectDisposedException>(commands.SubmitAndWait);
    }

    [Requires("ISPCSHARP_VULKAN")]
    public void ProfilesDeviceTimeAndGrowsQueryPool()
    {
        using var gpu = GpuDevice.Create();
        if (!gpu.SupportsTimestamps)
        {
            _ = Assert.Throws<NotSupportedException>(() => gpu.CreateCommandList(profile: true));
            return;
        }

        using var commands = gpu.CreateCommandList(profile: true);
        using var data = gpu.Upload(Enumerable.Range(0, 65536).ToArray());
        var upload = data.ProfileUpload([27, 28, 29], 10);
        int[] slice = new int[3];
        var download = data.ProfileDownload(slice, 10);
        Assert.Equal([27, 28, 29], slice);
        _ = Assert.Single(upload.CommandMicroseconds);
        _ = Assert.Single(download.CommandMicroseconds);
        Assert.Empty(data.ProfileUpload([]).CommandMicroseconds);
        foreach (int count in new[] { 0, 1, 12, 3 })
        {
            for (int i = 0; i < count; i++)
                GpuKernels.Shift_Gpu(commands, data, i, data.Length);
            var profile = commands.SubmitAndWait()!;
            Assert.Equal(count, profile.CommandMicroseconds.Count);
            Assert.All(profile.CommandMicroseconds, t => Assert.True(t >= 0 && double.IsFinite(t)));
            if (count != 0)
            {
                Assert.True(profile.GpuMicroseconds > 0);
                Assert.True(profile.HostElapsed > TimeSpan.Zero);
                Assert.True(profile.SubmissionElapsed + profile.WaitElapsed <= profile.HostElapsed);
            }
        }
    }

    [Requires("ISPCSHARP_VULKAN")]
    public void ReadOnlyGatherAndNestedHelpers()
    {
        using var gpu = GpuDevice.Create();
        using var table = gpu.Upload(new float[] { 1, 2, 3 });
        using var indices = gpu.Upload(new int[] { 2, 0, 2, -1, 3, int.MaxValue, 1 });
        using var output = gpu.Allocate<float>(indices.Length);
        GpuKernels.Lookup_Gpu(gpu, table, indices, output, indices.Length);
        float[] expected = [3, 1, 3, 0, 0, 0, 2];
        Assert.Equal(expected, output.Download());
        _ = Assert.Throws<ArgumentException>(() => GpuKernels.Lookup_Gpu(gpu, table, indices, table, 3));
        using var empty = gpu.Allocate<float>(0);
        _ = Assert.Throws<ArgumentException>(() => GpuKernels.Lookup_Gpu(gpu, empty, indices, output, indices.Length));
        GpuKernels.Curve_Gpu(gpu, output, output, indices.Length);
        GpuKernels.Curve(expected, expected, expected.Length);
        float[] actual = output.Download();
        for (int i = 0; i < actual.Length; i++)
            Assert.InRange(MathF.Abs(actual[i] - expected[i]), 0, 1e-5f);
    }

    [Requires("ISPCSHARP_VULKAN")]
    public void AutomaticAndSharedReductionsAgreeAcrossSubgroupAndPassBoundaries()
    {
        using var automatic = GpuDevice.Create();
        using var shared = GpuDevice.Create(enableSubgroupArithmetic: false);
        Assert.False(shared.SubgroupArithmeticEnabled);
        int[] counts = [0, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 2049, 65537, 4194305];
        var random = new Random(17);
        float[] a = new float[counts[^1]], b = new float[a.Length];
        for (int i = 0; i < a.Length; i++)
        {
            a[i] = random.Next(-1, 2);
            b[i] = random.Next(-1, 2);
        }

        foreach (var gpu in new[] { automatic, shared })
        {
            using var x = gpu.Upload(a);
            using var y = gpu.Upload(b);
            using var result = gpu.Allocate<float>(1);
            float[] expected = new float[1];
            foreach (int n in counts)
            {
                GpuKernels.Dot(a, b, expected, n);
                GpuKernels.Dot_Gpu(gpu, x, y, result, n);
                Assert.Equal(expected, result.Download());
            }
        }
    }

    [Requires("ISPCSHARP_VULKAN")]
    public void ReductionsHandleEmptyTailsAndScratchReuse()
    {
        using var gpu = GpuDevice.Create();
        using var commands = gpu.CreateCommandList();
        foreach (int n in new[] { 0, 1, 127, 128, 129, 2047, 2048, 2049, 4095, 4096, 4097, 16384, 16385, 262145 })
        {
            float[] a = [.. Enumerable.Range(0, n).Select(i => (float)(i % 5))];
            float[] b = [.. Enumerable.Range(0, n).Select(i => (float)(i % 3))];
            using var x = gpu.Upload(a);
            using var y = gpu.Upload(b);
            using var dot = gpu.Upload(new float[] { -1f, -99f });
            using var squares = gpu.Upload(new float[] { -1f });
            GpuKernels.Dot_Gpu(commands, x, y, dot, n);
            TestKernels.SumOfSquares_Gpu(commands, x, squares, n);
            Assert.Null(commands.SubmitAndWait());
            float[] expected = [0, -99f];
            GpuKernels.Dot(a, b, expected, n);
            Assert.Equal(expected, dot.Download());
            TestKernels.SumOfSquares(a, expected, n);
            Assert.Equal(expected[0], squares.Download()[0]);
            TestKernels.SumOfSquares_Gpu(gpu, y, squares, n);
            TestKernels.SumOfSquares(b, expected, n);
            Assert.Equal(expected[0], squares.Download()[0]);
        }
    }

    [Fact]
    public void ReductionDispatchSizesMatchGeneratedAndLegacyShaders()
    {
        var sum = GpuKernels.__DotKernel.Reduction!;
        Assert.Equal(1u, sum.Groups(0));
        Assert.Equal(1u, sum.Groups(2048));
        Assert.Equal(17u, sum.Groups(2049));
        Assert.Equal(128u, sum.Groups(262144));
        Assert.Equal(2048u, sum.Groups(4194304));
        Assert.Equal(2049u, sum.Groups(4194305));
        Assert.Equal(32768u, new GpuReduction(0, 1, 0).Groups(4194304));
    }

    [Requires("ISPCSHARP_VULKAN")]
    public void ReductionPreservesLogicalIndicesAndHonorsShorterCount()
    {
        const int N = 32771;
        float[] data = new float[N + 128];
        data[127] = -1;
        data[128] = 2;
        data[2047] = 0.25f;
        data[2048] = -0.5f;
        data[N - 1] = 1;
        Array.Fill(data, float.NaN, N, 128);
        using var gpu = GpuDevice.Create();
        using var input = gpu.Upload(data);
        using var output = gpu.Allocate<float>(1);
        float[] expected = new float[1];
        GpuKernels.Weighted(data, expected, N, 0.5f);
        GpuKernels.Weighted_Gpu(gpu, input, output, N, 0.5f);
        Assert.Equal(expected, output.Download());
    }

    [Requires("ISPCSHARP_VULKAN")]
    public void PartialSumsCrossThreePassBoundaryInOneBatch()
    {
        const int N = 2048 * 2048;
        float[] data = new float[N + 1];
        for (int i = 0; i < data.Length; i++)
            data[i] = i % 2 == 0 ? 0.5f : -0.5f;
        using var gpu = GpuDevice.Create();
        using var input = gpu.Upload(data);
        using var batch = gpu.CreateCommandList();
        using var before = gpu.Allocate<float>(1);
        using var exact = gpu.Allocate<float>(1);
        using var after = gpu.Allocate<float>(1);
        TestKernels.SumOfSquares_Gpu(batch, input, before, N - 1);
        GpuKernels.Dot_Gpu(batch, input, input, exact, N);
        TestKernels.SumOfSquares_Gpu(batch, input, after, N + 1);
        _ = batch.SubmitAndWait();
        Assert.Equal((N - 1) * 0.25f, before.Download()[0]);
        Assert.Equal(N * 0.25f, exact.Download()[0]);
        Assert.Equal((N + 1) * 0.25f, after.Download()[0]);
    }

    [Requires("ISPCSHARP_VULKAN")]
    public void FractionalReductionsStayCloseToDoublePrecision()
    {
        const int N = 65539;
        var random = new Random(42);
        float[] a = new float[N], b = new float[N];
        double squares = 0, dot = 0;
        for (int i = 0; i < N; i++)
        {
            a[i] = random.NextSingle() - 0.5f;
            b[i] = random.NextSingle() - 0.5f;
            squares += (double)a[i] * a[i];
            dot += (double)a[i] * b[i];
        }

        using var gpu = GpuDevice.Create();
        using var x = gpu.Upload(a);
        using var y = gpu.Upload(b);
        using var result = gpu.Allocate<float>(1);
        TestKernels.SumOfSquares_Gpu(gpu, x, result, N);
        Assert.InRange(Math.Abs(result.Download()[0] - squares), 0, squares * 1e-6);
        GpuKernels.Dot_Gpu(gpu, x, y, result, N);
        Assert.InRange(Math.Abs(result.Download()[0] - dot), 0, 0.0001);
    }

    [Requires("ISPCSHARP_VULKAN")]
    public void BuffersStayResidentAcrossKernelsAndPartialTransfers()
    {
        using var device = GpuDevice.Create();
        float[] data = [.. Enumerable.Range(-30, 261).Select(i => i / 100f)];
        using var input = device.Upload(data);
        using var temp = device.Allocate<float>(data.Length);
        using var output = device.Upload(Enumerable.Repeat(-1f, data.Length).ToArray());
        data[7] = 0.25f;
        input.Upload(data.AsSpan(7, 1), 7);
        int count = data.Length - 2;
        TestKernels.ClampScale_Gpu(device, input, temp, 4f, count);
        TestKernels.NewtonSqrt_Gpu(device, temp, output, count);
        var expected = new float[data.Length];
        TestKernels.ClampScale(data, expected, 4f, count);
        TestKernels.NewtonSqrt(expected, expected, count);
        float[] actual = output.Download();
        for (int i = 0; i < count; i++)
            Assert.Equal(expected[i], actual[i], 5);
        Assert.Equal(-1f, actual[count]);
        GpuKernels.Exposure_Gpu(device, input, output, 0.8f, count);
        output.Download(actual.AsSpan(7, 100), 7);
        for (int i = 7; i < 107; i++)
            Assert.InRange(MathF.Abs(actual[i] - (1f - MathF.Exp(-data[i] * 0.8f))), 0, 1e-6f);
    }

    [Requires("ISPCSHARP_VULKAN")]
    public void Int32InPlaceAndRebinding()
    {
        using var device = GpuDevice.Create();
        foreach (int n in new[] { 0, 1, 127, 128, 129, 4097 })
        {
            int[] expected = [.. Enumerable.Range(0, n).Select(i => unchecked((i - 100) * 987654321))];
            using var data = device.Upload(expected);
            foreach (int shift in new[] { 7, 36, -1 })
            {
                GpuKernels.Shift_Gpu(device, data, shift, n);
                GpuKernels.Shift(expected, shift, n);
            }

            Assert.Equal(expected, data.Download());
        }
    }

    [Requires("ISPCSHARP_VULKAN")]
    public void TwoDimensionalTailsAndDivergence()
    {
        const int W = 133, H = 75;
        using var device = GpuDevice.Create();
        float[] data = [.. Enumerable.Range(0, W * H).Select(i => (float)i)];
        using var input = device.Upload(data);
        using var output = device.Allocate<float>(data.Length);
        TestKernels.Scale2D_Gpu(device, input, output, 0.5f, W, H);
        TestKernels.Scale2D(data, data, 0.5f, W, H);
        Assert.Equal(data, output.Download());

        using var counts = device.Allocate<int>(W * H);
        TestKernels.MandelbrotIters_Gpu(device, counts, -2, -1.25f, 2.5f / W, 2.5f / H, 64, W, H);
        int[] expected = new int[W * H];
        TestKernels.MandelbrotIters(expected, -2, -1.25f, 2.5f / W, 2.5f / H, 64, W, H);
        Assert.Equal(expected, counts.Download());
    }

    [Requires("ISPCSHARP_VULKAN")]
    public void RejectsInvalidAccessAndReleasesOwnedBuffers()
    {
        using var gpu = GpuDevice.Create();
        using var other = GpuDevice.Create();
        using var a = gpu.Allocate<int>(5);
        _ = Assert.Throws<ArgumentException>(() => GpuKernels.Shift_Gpu(other, a, 1, 5));
        _ = Assert.Throws<ArgumentException>(() => GpuKernels.Shift_Gpu(gpu, a, 1, 6));
        _ = Assert.Throws<ArgumentOutOfRangeException>(() => GpuKernels.Shift_Gpu(gpu, a, 1, -1));
        _ = Assert.Throws<ArgumentOutOfRangeException>(() => a.Upload([1, 2], 4));
        _ = Assert.Throws<ArgumentOutOfRangeException>(() => a.Download(new int[1], -1));
        _ = Assert.Throws<NotSupportedException>(() => gpu.Allocate<decimal>(1));
        a.Dispose();
        _ = Assert.Throws<ObjectDisposedException>(() => GpuKernels.Shift_Gpu(gpu, a, 1, 5));
        using var b = gpu.Allocate<float>(3);
        gpu.Dispose();
        _ = Assert.Throws<ObjectDisposedException>(b.Download);
    }
}
