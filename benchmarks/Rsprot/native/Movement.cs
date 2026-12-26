using System;
using System.Runtime.InteropServices;
using IspcSharp;

internal static unsafe class Movement
{
    private const int Capacity = 6 * 2048;

    // Plain byte widths, including low-resolution passes, need no descriptor
    // conversion. For paired high-resolution passes, split on a byte boundary.
    [UnmanagedCallersOnly(EntryPoint = "pack")]
    public static int Pack(uint* fields, byte* lengths, byte* output, int count, int split, int mode)
    {
        if ((uint)count > Capacity || (uint)split > (uint)count || (uint)mode > 3)
            return -1;

        var values = new ReadOnlySpan<uint>(fields, count);
        var widths = new ReadOnlySpan<byte>(lengths, count);
        if (widths.ContainsAnyExceptInRange((byte)0, (byte)32))
            return -1;

        bool simd = (mode & 1) != 0;
        var bytes = new Span<byte>(output, count * 4);
        int written = split == 0 ? 0 : BitPacking.Pack(values[..split], widths[..split], bytes, useSimd: simd);
        return written + BitPacking.Pack(values[split..], widths[split..], bytes[written..], useSimd: simd);
    }
}
