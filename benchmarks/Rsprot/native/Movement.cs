using System;
using System.Runtime.InteropServices;
using IspcSharp;

internal static unsafe class Movement
{
    private const int Capacity = 6 * 2048;

    // Kotlin submits two columns. Only player commands have the extra
    // two-bit movement prefix in their descriptor. The library handles
    // endian order, arbitrary field widths and unaligned 64-bit pairs.
    [UnmanagedCallersOnly(EntryPoint = "pack")]
    public static int Pack(int* fields, byte* output, int count, int mode)
    {
        if ((uint)count > Capacity || (uint)mode > 3)
            return -1;

        bool simd = (mode & 1) != 0, npc = (mode & 2) != 0;
        var tags = new ReadOnlySpan<int>(fields, count);
        var values = new ReadOnlySpan<int>(fields + Capacity, count);
        Span<byte> widths = stackalloc byte[count];
        Span<int> codes = npc ? default : stackalloc int[count];
        int i = 0;
        if (simd)
        {
            for (; i <= count - VInt.LaneCount; i += VInt.LaneCount)
            {
                VInt tag = VInt.Load(tags, i);
                if (npc)
                {
                    if (!(tag >= VInt.Zero & tag <= 32).AllActive())
                        return -1;
                    tag.StoreNarrow(widths, i);
                    continue;
                }

                VInt width = tag & 255, prefix = tag >> 8;
                VInt length = width + VInt.Select(prefix > VInt.Zero, 2, 0);
                if (!(length <= 32).AllActive())
                    return -1;
                length.StoreNarrow(widths, i);
                (VInt.Load(values, i) | VInt.ShiftLeftVariable(prefix, width)).Store(codes, i);
            }
        }

        for (; i < count; i++)
        {
            int width = tags[i] & 255, prefix = tags[i] >> 8;
            int length = width + (prefix == 0 ? 0 : 2);
            if (length > 32 || (npc && prefix != 0))
                return -1;
            widths[i] = (byte)length;
            if (!npc)
                codes[i] = values[i] | (prefix << width);
        }

        var data = MemoryMarshal.Cast<int, uint>(npc ? values : codes);
        return BitPacking.Pack(data, widths, new Span<byte>(output, count * 4), useSimd: simd);
    }
}
