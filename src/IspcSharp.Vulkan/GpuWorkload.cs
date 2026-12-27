using System;
using System.Diagnostics;
using System.Numerics;

namespace IspcSharp.Vulkan;

/// <summary>
/// Learns whether CPU or GPU is faster for one repeated operation. Use one
/// instance per workload and producer. Time the entire operation including
/// transfers, waits and host processing. Each call executes only one path.
/// </summary>
public sealed class GpuWorkload
{
    private const int Samples = 9;
    private readonly Bucket?[] _buckets = new Bucket[32];

    private sealed class Bucket
    {
        private readonly long[] _cpu = new long[Samples];
        private readonly long[] _gpu = new long[Samples];
        private int _observations;
        internal bool UseGpu { get; private set; }

        internal void Record(bool gpu, long ticks)
        {
            // Ignore the first two calls on each backend (JIT and pipeline setup).
            if (gpu != UseGpu || _observations >= 2 * (Samples + 2))
                return;
            int sample = _observations++ / 2 - 2;
            if (sample >= 0)
                (gpu ? _gpu : _cpu)[sample] = ticks;
            if (_observations < 2 * (Samples + 2))
            {
                // Reverse each pair to reduce order bias in periodic workloads.
                UseGpu = (_observations & 3) is 1 or 2;
                return;
            }

            Array.Sort(_cpu);
            Array.Sort(_gpu);
            UseGpu = _gpu[Samples / 2] < _cpu[Samples / 2] * 0.95;
        }
    }

    /// <summary>Zero work and unavailable devices always use CPU. Sizes are grouped by powers of two.</summary>
    public bool ChooseGpu(int items, bool gpuAvailable = true)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(items);
        return gpuAvailable && items > 0 && _buckets[BitOperations.Log2((uint)items)]?.UseGpu == true;
    }

    /// <summary>Report the elapsed time of the chosen path. Skip unavailable or failed runs.</summary>
    public void Record(int items, bool gpu, TimeSpan elapsed)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(items);
        ArgumentOutOfRangeException.ThrowIfLessThan(elapsed, TimeSpan.Zero);
        if (items > 0)
            (_buckets[BitOperations.Log2((uint)items)] ??= new Bucket()).Record(gpu, elapsed.Ticks);
    }

    /// <summary>Run a single synchronous operation and return true if the GPU was selected.</summary>
    public bool Run(int items, Action cpu, Action? gpu)
    {
        ArgumentNullException.ThrowIfNull(cpu);
        bool selected = ChooseGpu(items, gpu != null);
        long start = Stopwatch.GetTimestamp();
        if (selected)
            gpu!();
        else
            cpu();
        if (gpu != null)
            Record(items, selected, Stopwatch.GetElapsedTime(start));
        return selected;
    }

    /// <summary>Restart calibration when device, worker count or data residency changes.</summary>
    public void Reset() => Array.Clear(_buckets);
}
