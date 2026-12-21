using System;
using System.Diagnostics;
using System.Numerics;
using System.Threading;

namespace IspcSharp;

/// <summary>Cumulative counters for one instrumented kernel. Snapshot after workers have joined.</summary>
public sealed class SpmdProfile
{
    private long _calls, _ticks, _active, _capacity, _tail, _elements, _uniform, _mixed, _gathers, _scatters;

    public readonly struct Timer(SpmdProfile owner) : IDisposable
    {
        private readonly long _start = Stopwatch.GetTimestamp();

        public void Dispose()
        {
            _ = Interlocked.Add(ref owner._ticks, Stopwatch.GetTimestamp() - _start);
            _ = Interlocked.Increment(ref owner._calls);
        }
    }

    public Timer Measure() => new(this);

    public void Range(long elements, long scalar, long capacity)
    {
        if (elements <= 0)
            return;
        _ = Interlocked.Add(ref _elements, elements);
        _ = Interlocked.Add(ref _tail, scalar);
        _ = Interlocked.Add(ref _active, elements - scalar);
        _ = Interlocked.Add(ref _capacity, capacity);
    }

    public void Branch(ulong taken, ulong active, int width, bool hasElse, bool coherent)
    {
        if (active == 0)
            return;
        if (taken == 0 || taken == active)
            _ = Interlocked.Increment(ref _uniform);
        else
            _ = Interlocked.Increment(ref _mixed);

        // A predicated arm consumes a gang even when all lanes are off.
        // Coherent control flow skips empty arms entirely.
        if (!coherent || taken != 0)
            Loop(taken, width);
        if (hasElse && (!coherent || taken != active))
            Loop(active & ~taken, width);
    }

    public void Loop(ulong active, int width)
    {
        _ = Interlocked.Add(ref _active, BitOperations.PopCount(active));
        _ = Interlocked.Add(ref _capacity, width);
    }

    public T Gather<T>(T mask)
    {
        _ = Interlocked.Increment(ref _gathers);
        return mask;
    }

    public T Scatter<T>(T mask)
    {
        _ = Interlocked.Increment(ref _scatters);
        return mask;
    }

    public SpmdMetrics Snapshot() => new(Interlocked.Read(ref _calls),
        TimeSpan.FromSeconds((double)Interlocked.Read(ref _ticks) / Stopwatch.Frequency),
        Interlocked.Read(ref _active), Interlocked.Read(ref _capacity), Interlocked.Read(ref _tail),
        Interlocked.Read(ref _elements), Interlocked.Read(ref _uniform), Interlocked.Read(ref _mixed),
        Interlocked.Read(ref _gathers), Interlocked.Read(ref _scatters));

    /// <summary>Reset between runs, while no workers are using the profile.</summary>
    public void Reset() => _calls = _ticks = _active = _capacity = _tail = _elements =
        _uniform = _mixed = _gathers = _scatters = 0;
}

public readonly record struct SpmdMetrics(long Calls, TimeSpan Elapsed, long ActiveLanes,
    long LaneCapacity, long ScalarTail, long Elements, long CoherentBranches, long DivergentBranches,
    long Gathers, long Scatters)
{
    public long WastedLaneIterations => LaneCapacity - ActiveLanes;
    public double ActiveLanePercent => LaneCapacity == 0 ? 0 : 100.0 * ActiveLanes / LaneCapacity;
    public double ScalarTailPercent => Elements == 0 ? 0 : 100.0 * ScalarTail / Elements;
}
