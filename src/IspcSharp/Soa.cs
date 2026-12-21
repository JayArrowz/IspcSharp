using System;

namespace IspcSharp;

/// <summary>
/// Structure-of-Arrays containers. SIMD wants each field contiguous in memory
/// (x[0..n], y[0..n], z[0..n]) rather than interleaved structs (xyz, xyz, ...),
/// because contiguous fields load with one instruction while interleaved fields
/// need gathers. These helpers make the SoA layout convenient.
/// </summary>
public sealed class SoaFloat2(int length)
{
    public readonly float[] X = new float[length];
    public readonly float[] Y = new float[length];
    public int Length { get; } = length;

    /// <summary>
    /// Load lane-parallel X/Y for the gang starting at <paramref name="offset"/>.
    /// </summary>
    public (VFloat X, VFloat Y) LoadGang(int offset)
        => (VFloat.Load(X, offset), VFloat.Load(Y, offset));

    public void StoreGang(int offset, VFloat x, VFloat y)
    {
        x.Store(X, offset);
        y.Store(Y, offset);
    }

    public void StoreGangMasked(int offset, VFloat x, VFloat y, VMask mask)
    {
        x.StoreMasked(X, offset, mask);
        y.StoreMasked(Y, offset, mask);
    }

    /// <summary>
    /// De-interleave an Array-of-Structs buffer (x,y,x,y,…) into SoA (the explicit,
    /// one-time cost that turns per-field gathers into contiguous loads).
    /// </summary>
    public static SoaFloat2 FromInterleaved(ReadOnlySpan<float> xy)
    {
        int n = xy.Length / 2;
        var soa = new SoaFloat2(n);
        int i = 0;
#if NET11_0_OR_GREATER
        // Two gangs of interleaved pairs un-zip into one gang of X and one of Y.
        int w = System.Numerics.Vector<float>.Count;
        for (; i <= n - w; i += w)
        {
            var (x, y) = System.Numerics.Vector.Unzip(LaneIO.Load(xy, 2 * i), LaneIO.Load(xy, (2 * i) + w));
            LaneIO.Store(x, soa.X, i);
            LaneIO.Store(y, soa.Y, i);
        }
#endif
        for (; i < n; i++)
        { soa.X[i] = xy[2 * i]; soa.Y[i] = xy[(2 * i) + 1]; }

        return soa;
    }

    /// <summary>
    /// Re-interleave SoA back into an AoS buffer (x,y,x,y,…).
    /// </summary>
    public void ToInterleaved(Span<float> xy)
    {
        int i = 0;
#if NET11_0_OR_GREATER
        int w = System.Numerics.Vector<float>.Count;
        for (; i <= Length - w; i += w)
        {
            var (lo, hi) = System.Numerics.Vector.Zip(LaneIO.Load<float>(X, i), LaneIO.Load<float>(Y, i));
            LaneIO.Store(lo, xy, 2 * i);
            LaneIO.Store(hi, xy, (2 * i) + w);
        }
#endif
        for (; i < Length; i++)
        { xy[2 * i] = X[i]; xy[(2 * i) + 1] = Y[i]; }
    }
}

public sealed class SoaFloat3(int length)
{
    public readonly float[] X = new float[length];
    public readonly float[] Y = new float[length];
    public readonly float[] Z = new float[length];
    public int Length { get; } = length;

    public (VFloat X, VFloat Y, VFloat Z) LoadGang(int offset)
        => (VFloat.Load(X, offset), VFloat.Load(Y, offset), VFloat.Load(Z, offset));

    public void StoreGang(int offset, VFloat x, VFloat y, VFloat z)
    {
        x.Store(X, offset);
        y.Store(Y, offset);
        z.Store(Z, offset);
    }

    public void StoreGangMasked(int offset, VFloat x, VFloat y, VFloat z, VMask mask)
    {
        x.StoreMasked(X, offset, mask);
        y.StoreMasked(Y, offset, mask);
        z.StoreMasked(Z, offset, mask);
    }

    /// <summary>
    /// Per-lane 3D dot product.
    /// </summary>
    public static VFloat Dot(
        (VFloat X, VFloat Y, VFloat Z) a,
        (VFloat X, VFloat Y, VFloat Z) b)
        => (a.X * b.X) + (a.Y * b.Y) + (a.Z * b.Z);

    /// <summary>
    /// De-interleave an Array-of-Structs buffer (x,y,z,x,y,z,…) into SoA.
    /// </summary>
    public static SoaFloat3 FromInterleaved(ReadOnlySpan<float> xyz)
    {
        int n = xyz.Length / 3;
        var soa = new SoaFloat3(n);
        for (int i = 0; i < n; i++)
        {
            soa.X[i] = xyz[3 * i];
            soa.Y[i] = xyz[(3 * i) + 1];
            soa.Z[i] = xyz[(3 * i) + 2];
        }

        return soa;
    }

    /// <summary>
    /// Re-interleave SoA back into an AoS buffer (x,y,z,x,y,z,…).
    /// </summary>
    public void ToInterleaved(Span<float> xyz)
    {
        for (int i = 0; i < Length; i++)
        {
            xyz[3 * i] = X[i];
            xyz[(3 * i) + 1] = Y[i];
            xyz[(3 * i) + 2] = Z[i];
        }
    }
}

/// <summary>Blocked SoA storage. Each block contains one contiguous run per field, including final padding.</summary>
public sealed class BlockedSoa<T> where T : unmanaged
{
    private readonly T[] _storage;
    public int Length { get; }
    public int Fields { get; }
    public int BlockSize { get; }
    public int Blocks { get; }

    public BlockedSoa(int length, int fields, int blockSize)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(length);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(fields);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(blockSize);
        Length = length;
        Fields = fields;
        BlockSize = blockSize;
        Blocks = length == 0 ? 0 : 1 + ((length - 1) / blockSize);
        _storage = new T[checked(Blocks * fields * blockSize)];
    }

    /// <summary>The valid elements for one field of a block. Padding is excluded.</summary>
    public Span<T> Field(int block, int field)
    {
        if ((uint)block >= (uint)Blocks)
            throw new ArgumentOutOfRangeException(nameof(block));
        if ((uint)field >= (uint)Fields)
            throw new ArgumentOutOfRangeException(nameof(field));
        return _storage.AsSpan(((block * Fields) + field) * BlockSize, Math.Min(BlockSize, Length - (block * BlockSize)));
    }

    public static BlockedSoa<T> FromInterleaved(ReadOnlySpan<T> source, int fields, int blockSize)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(fields);
        if (source.Length % fields != 0)
            throw new ArgumentException("Incomplete record.", nameof(source));
        var result = new BlockedSoa<T>(source.Length / fields, fields, blockSize);
        for (int b = 0; b < result.Blocks; b++)
        {
            for (int f = 0; f < fields; f++)
            {
                var values = result.Field(b, f);
                for (int i = 0; i < values.Length; i++)
                    values[i] = source[(((b * blockSize) + i) * fields) + f];
            }
        }

        return result;
    }

    public void ToInterleaved(Span<T> destination)
    {
        if (destination.Length < Length * Fields)
            throw new ArgumentException("Destination too small.", nameof(destination));
        for (int b = 0; b < Blocks; b++)
        {
            for (int f = 0; f < Fields; f++)
            {
                var values = Field(b, f);
                for (int i = 0; i < values.Length; i++)
                    destination[(((b * BlockSize) + i) * Fields) + f] = values[i];
            }
        }
    }
}
