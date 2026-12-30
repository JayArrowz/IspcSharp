using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace IspcSharp;

public static partial class Lanes
{
    /// <summary>Permute 64-bit lanes. Invalid indices produce zero.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static VLong Shuffle(VLong value, VLong indices)
    {
        if (VLong.LaneCount == 8)
            return new(Vector512.Shuffle(value.V.AsVector512(), indices.V.AsVector512()).AsVector());
        if (Avx2.IsSupported && VLong.LaneCount == 4)
        {
            // Keep index preparation and bounds testing separate from the
            // permutation so the JIT can hoist them out of repeated shuffles.
            // Each index selects two adjacent 32-bit halves. Check the full
            // 64-bit indices since VPERMD uses only the low three bits.
            var keys = indices.V.AsVector256().AsInt32();
#if NET10_0_OR_GREATER
            var halves = Vector256.Shuffle(keys, Vector256.Create(0, 0, 2, 2, 4, 4, 6, 6));
#else
            var halves = Avx2.Shuffle(keys, 0xA0);
#endif
            var offsets = (halves + halves) | Vector256.Create(0x100000000L).AsInt32();
#if NET10_0_OR_GREATER
            var selected = Vector256.ShuffleNative(value.V.AsVector256().AsInt32(), offsets);
#else
            var selected = Avx2.PermuteVar8x32(value.V.AsVector256().AsInt32(), offsets);
#endif
            var valid = Vector.LessThan(Vector.AsVectorUInt64(indices.V), new Vector<ulong>(4));
            return new(selected.AsInt64().AsVector() & Vector.AsVectorInt64(valid));
        }

        if (VLong.LaneCount == 4)
            return new(Vector256.Shuffle(value.V.AsVector256(), indices.V.AsVector256()).AsVector());
        return new(Vector128.Shuffle(value.V.AsVector128(), indices.V.AsVector128()).AsVector());
    }

    public static VLong Shuffle(VLong a, VLong b, VLong indices)
        => Shuffle(a, indices) | Shuffle(b, indices - VLong.LaneCount);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static VLong Rotate(VLong value, int offset)
    {
        if (VLong.LaneCount == 4)
        {
            var v = value.V.AsVector256();
            return (offset & 3) switch
            {
                1 => new(Vector256.Shuffle(v, Vector256.Create(1L, 2, 3, 0)).AsVector()),
                2 => new(Vector256.Shuffle(v, Vector256.Create(2L, 3, 0, 1)).AsVector()),
                3 => new(Vector256.Shuffle(v, Vector256.Create(3L, 0, 1, 2)).AsVector()),
                _ => value,
            };
        }

        return Shuffle(value, (VLong.ProgramIndex + offset) & (VLong.LaneCount - 1));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static VLong ShiftLanes(VLong value, int offset)
    {
        if (Avx2.IsSupported && VLong.LaneCount == 4)
        {
            var rotated = Rotate(value, offset).V.AsVector256().AsInt32();
            var zero = Vector256<int>.Zero;
            var result = offset switch
            {
                -3 => Avx2.Blend(zero, rotated, 0xc0),
                -2 => Avx2.Blend(zero, rotated, 0xf0),
                -1 => Avx2.Blend(zero, rotated, 0xfc),
                0 => rotated,
                1 => Avx2.Blend(zero, rotated, 0x3f),
                2 => Avx2.Blend(zero, rotated, 0x0f),
                3 => Avx2.Blend(zero, rotated, 0x03),
                _ => zero,
            };
            return new(result.AsInt64().AsVector());
        }

        if (offset >= VLong.LaneCount || offset <= -VLong.LaneCount)
            return VLong.Zero;
        var valid = offset < 0 ? ~VMaskD.FirstN(-offset) : VMaskD.FirstN(VLong.LaneCount - offset);
        return new(Rotate(value, offset).V & valid.Bits);
    }

    public static VLong Broadcast(VLong value, int lane) => new(value.GetLane(lane));

    public static VLong2 Shuffle(VLong2 value, VInt indices)
    {
        var n = VLong2.FromInt(indices);
        return new(Shuffle(value.Lower, value.Upper, n.Lower), Shuffle(value.Lower, value.Upper, n.Upper));
    }

    public static VLong2 Rotate(VLong2 value, int offset)
        => Shuffle(value, (VInt.ProgramIndex + offset) & (VInt.LaneCount - 1));

    public static VLong2 ShiftLanes(VLong2 value, int offset)
        => Shuffle(value, VInt.ProgramIndex + offset);

    public static VLong2 Broadcast(VLong2 value, int lane) => new(value.GetLane(lane));
}
