using System;
using System.Collections.Generic;
using System.Threading.Tasks;

namespace IspcSharp;

/// <summary>Coordinates in a launch grid. X varies fastest.</summary>
public readonly record struct TaskIndex(int X, int Y, int Z, int SizeX, int SizeY, int SizeZ)
{
    public int Index => (((Z * SizeY) + Y) * SizeX) + X;
    public int Count => SizeX * SizeY * SizeZ;
}

/// <summary>A single producer can launch several independent grids before joining them.
/// Sync waits for every worker, propagates failures and allows another phase.</summary>
public sealed class SpmdTaskGroup : IDisposable
{
    private readonly List<Task> _workers = [];
    private bool _disposed;

    public void Launch(int count, Action<TaskIndex> body) => Launch(count, 1, 1, body);
    public void Launch(int width, int height, Action<TaskIndex> body) => Launch(width, height, 1, body);

    public void Launch(int width, int height, int depth, Action<TaskIndex> body)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        ArgumentNullException.ThrowIfNull(body);
        ArgumentOutOfRangeException.ThrowIfNegative(width);
        ArgumentOutOfRangeException.ThrowIfNegative(height);
        ArgumentOutOfRangeException.ThrowIfNegative(depth);
        if (width == 0 || height == 0 || depth == 0)
            return;
        int count = checked(width * height * depth);
        // Partition the grid into contiguous chunks, without a Task per grid point.
        int workers = Math.Min(Environment.ProcessorCount, count);
        for (int i = 0; i < workers; i++)
        {
            int first = (int)((long)i * count / workers);
            int end = (int)((long)(i + 1) * count / workers);
            _workers.Add(Task.Run(() =>
            {
                for (int j = first; j < end; j++)
                {
                    int row = j / width;
                    body(new TaskIndex(j % width, row % height, row / height, width, height, depth));
                }
            }));
        }
    }

    public void Sync()
    {
        if (_workers.Count == 0)
            return;
        try
        {
            Task.WaitAll([.. _workers]);
        }
        finally
        {
            _workers.Clear();
        }
    }

    public void Dispose()
    {
        _disposed = true;
        Sync();
    }
}
