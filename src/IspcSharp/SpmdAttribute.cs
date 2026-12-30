using System;

namespace IspcSharp;

/// <summary>
/// Marks a method for SPMD vectorization by the IspcSharp.Generators source generator.
/// Use a <c>Spmd.Range</c> loop or an inline <c>Spmd.Foreach</c> driver
/// with the supported C# subset (see README). A vectorized companion method named
/// <c>{Name}_Simd</c> is generated in the same partial class.
/// </summary>
[AttributeUsage(AttributeTargets.Method, AllowMultiple = false, Inherited = false)]
public sealed class SpmdAttribute : Attribute
{
    /// <summary>Also emit a Vulkan compute companion for a supported independent loop.</summary>
    public bool GenerateGpu { get; set; }

    /// <summary>Logical width of manual GPU gangs. Zero preserves the host SIMD
    /// width. Choose 4, 8, 16 or 32 to change lane-dependent results explicitly.</summary>
    public int GpuLaneCount { get; set; }

    /// <summary>
    /// Also generate a {Name}_ParallelSimd variant that splits across cores.
    /// </summary>
    public bool GenerateParallel { get; set; } = true;

    /// <summary>Emit thread-safe performance counters for this kernel.</summary>
    public bool Instrument { get; set; }

    /// <summary>
    /// Request optimized JIT code on the first call to the SIMD kernel and parallel workers.
    /// This trades extra initial compilation time and tiered PGO for faster warmup.
    /// </summary>
    public bool AggressiveOptimization { get; set; }

    /// <summary>
    /// Emit non-temporal (streaming, <c>movntps</c>) stores for the contiguous buffer writes, plus a
    /// store fence after the loop. This bypasses the cache, a win only for large, write-once output
    /// that won't be re-read soon (it avoids read-for-ownership traffic), and a loss if the data is
    /// reused. NT stores need a vector-aligned destination, which a .NET array's first element
    /// usually is not, so the generated loop first runs the scalar body up to the first aligned
    /// element of the output buffer (at most LaneCount - 1 iterations) and streams from there. A
    /// store that still finds itself unaligned falls back to an ordinary store, so it is always
    /// safe. Applies to float/double output buffers written as <c>buf[i] = ...</c>. Off by default.
    /// </summary>
    public bool Streaming { get; set; } = false;

    /// <summary>
    /// Force the vectorized loop or manual Foreach driver's unroll factor (1-4) instead of letting the generator
    /// choose. 0, the default, means choose automatically.
    ///
    /// Unrolling gives each copy its own accumulator set, which breaks the accumulator dependency
    /// chain — worth it when that chain is the bottleneck, a loss when the copies exhaust the
    /// vector registers. The automatic choice budgets for the 16 registers x86 has below AVX-512
    /// and charges a <c>double</c>/<c>long</c> accumulator two registers (it is a VDouble2/VLong2
    /// pair). On AVX-512, where there are 32, a higher factor may pay: the unroll is baked into
    /// the generated source, but the register count is only known when the JIT runs, so the
    /// generator cannot detect that for you. Measure before setting this.
    /// </summary>
    public int Unroll { get; set; } = 0;
}
