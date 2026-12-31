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
        if (SimdDispatch.Avx2Gang())
        {
            // VPERMD selects 32-bit halves. Duplicate each low index, then
            // select both halves in order. Reject invalid full-width indices.
            var halves = Avx2.Shuffle(indices.V.AsVector256().AsInt32(), 0xA0);
            var offsets = Avx2.Add(halves, halves) | Vector256.Create(0x100000000L).AsInt32();
            var selected = Avx2.PermuteVar8x32(value.V.AsVector256().AsInt32(), offsets);
            // Only 0..3 have all upper 62 bits clear. A logical shift also
            // rejects negative indices without an unsigned comparison.
            var high = Avx2.ShiftRightLogical(indices.V.AsVector256(), 2);
            var valid = Avx2.CompareEqual(high, Vector256<long>.Zero);
            return new((selected.AsInt64() & valid).AsVector());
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
        if (SimdDispatch.Avx2Gang())
        {
            var v = value.V.AsVector256();
            return (offset & 3) switch
            {
                1 => new(Avx2.Permute4x64(v, 0x39).AsVector()),
                2 => new(Avx2.Permute4x64(v, 0x4e).AsVector()),
                3 => new(Avx2.Permute4x64(v, 0x93).AsVector()),
                _ => value,
            };
        }

        return Shuffle(value, (VLong.ProgramIndex + offset) & (VLong.LaneCount - 1));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static VLong ShiftLanes(VLong value, int offset)
    {
        if (SimdDispatch.Avx2Gang())
        {
            // Fold constant shifts directly. A two-lane shift can zero
            // the vacated half in the permute itself.
            var v = value.V.AsVector256();
            var zero = Vector256<int>.Zero;
            var result = offset switch
            {
                -3 => Avx2.Blend(zero, Avx2.Permute4x64(v, 0x39).AsInt32(), 0xc0),
                -2 => Avx2.Permute2x128(v, v, 0x08).AsInt32(),
                -1 => Avx2.Blend(zero, Avx2.Permute4x64(v, 0x93).AsInt32(), 0xfc),
                0 => v.AsInt32(),
                1 => Avx2.Blend(zero, Avx2.Permute4x64(v, 0x39).AsInt32(), 0x3f),
                2 => Avx2.Permute2x128(v, v, 0x81).AsInt32(),
                3 => Avx2.Blend(zero, Avx2.Permute4x64(v, 0x93).AsInt32(), 0x03),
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
