using System;
using System.Linq;
using IspcSharp.Vulkan;
using static IspcSharp.Benchmarks.GeneratedKernels;

namespace IspcSharp.Benchmarks;

public static partial class GeneratedKernels
{
    [Spmd(GenerateGpu = true)]
    public static void WidenWords(ushort[] x, ushort[] y, int n) => Spmd.Foreach(n, (in ctx) =>
    {
        var v = new VInt(UnsignedLanes.Load16(x, ctx.Base, ctx.Active.Bits));
        UnsignedLanes.Store16(y, ctx.Base, ((v * 7) + 13).V, ctx.Active.Bits);
    });

    [Spmd(GenerateGpu = true, GpuLaneCount = 32)]
    public static void WidenWords32(ushort[] x, ushort[] y, int n) => Spmd.Foreach(n, (in ctx) =>
    {
        var v = new VInt(UnsignedLanes.Load16(x, ctx.Base, ctx.Active.Bits));
        UnsignedLanes.Store16(y, ctx.Base, ((v * 7) + 13).V, ctx.Active.Bits);
    });

    [Spmd(GenerateGpu = true)]
    public static void SharedValue(int[] x, int[] y, int n) => Spmd.Foreach(n, (in ctx) =>
    {
        var v = new VInt(UnsignedLanes.Load<int>(x, ctx.Base, ctx.Active.Bits));
        bool same = Reduce.Equal(v, ctx.Active, out var shared);
        new VInt(same ? shared : -1).StoreMasked(y, ctx.Base, ctx.Active);
    });

    [Spmd(GenerateGpu = true, GpuLaneCount = 32)]
    public static void SharedValue32(int[] x, int[] y, int n) => Spmd.Foreach(n, (in ctx) =>
    {
        var v = new VInt(UnsignedLanes.Load<int>(x, ctx.Base, ctx.Active.Bits));
        bool same = Reduce.Equal(v, ctx.Active, out var shared);
        new VInt(same ? shared : -1).StoreMasked(y, ctx.Base, ctx.Active);
    });

    [Spmd(GenerateGpu = true)]
    public static void ComponentDot(float[] x, float[] y, int n) => Spmd.Foreach(n, (in ctx) =>
    {
        var v = VFloat.LoadMasked(x, ctx.Base, ctx.Active);
        SoaFloat3.Dot((v, v, v), (v, VFloat.One, v)).StoreMasked(y, ctx.Base, ctx.Active);
    });

    [Spmd(GenerateGpu = true, GpuLaneCount = 32)]
    public static void ComponentDot32(float[] x, float[] y, int n) => Spmd.Foreach(n, (in ctx) =>
    {
        var v = VFloat.LoadMasked(x, ctx.Base, ctx.Active);
        SoaFloat3.Dot((v, v, v), (v, VFloat.One, v)).StoreMasked(y, ctx.Base, ctx.Active);
    });
}

internal static partial class GpuBenchmarks
{
    public static void Api()
    {
        using var gpu = GpuDevice.Create();
        Console.WriteLine($"{gpu.Name}, native shuffle = {gpu.SubgroupShuffle32Enabled}, SIMD lanes = {Spmd.LaneCount}");
        Console.WriteLine("Kernel,Elements,SIMD,ParallelSIMD,ResidentHostWidth,Resident32");
        foreach (int n in new[] { 262144, 1048576 })
        {
            void Compare<T>(string name, Func<int, T> source, Func<int, T> reference,
                Action<T[], T[], int> serial, Action<T[], T[], int> parallel,
                Action<IGpuDispatcher, GpuBuffer<T>, GpuBuffer<T>, int> hostWidth,
                Action<IGpuDispatcher, GpuBuffer<T>, GpuBuffer<T>, int> wide) where T : unmanaged
            {
                T[] x = [.. Enumerable.Range(0, n).Select(source)];
                T[] expected = [.. Enumerable.Range(0, n).Select(reference)];
                var y = new T[n];
                using var input = gpu.Upload(x);
                using var output = gpu.Allocate<T>(n);
                void Check(T[] data)
                {
                    if (!data.SequenceEqual(expected))
                        throw new InvalidOperationException($"Unexpected {name} result.");
                }

                serial(x, y, n);
                Check(y);
                Array.Clear(y);
                parallel(x, y, n);
                Check(y);
                hostWidth(gpu, input, output, n);
                Check(output.Download());
                output.Upload(new T[n]);
                wide(gpu, input, output, n);
                Check(output.Download());
                Measure(name, n, () => serial(x, y, n), () => parallel(x, y, n),
                    () => hostWidth(gpu, input, output, n), () => wide(gpu, input, output, n));
            }

            Compare<ushort>("WidenWords", i => (ushort)i, i => (ushort)((i * 7) + 13),
                WidenWords_Simd, WidenWords_ParallelSimd, WidenWords_Gpu, WidenWords32_Gpu);
            // Entire 32-element blocks are uniform or strictly increasing at both widths.
            Compare<int>("SharedValue", i => (i & 32) == 0 ? i / 32 : i, i => (i & 32) == 0 ? i / 32 : -1,
                SharedValue_Simd, SharedValue_ParallelSimd, SharedValue_Gpu, SharedValue32_Gpu);
            Compare<float>("ComponentDot", i => i % 63, i => (2 * (i % 63) * (i % 63)) + (i % 63),
                ComponentDot_Simd, ComponentDot_ParallelSimd, ComponentDot_Gpu, ComponentDot32_Gpu);
        }
    }
}
