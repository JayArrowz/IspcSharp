using System;
using System.Buffers.Binary;
using System.Runtime.InteropServices;
using IspcSharp;

internal static unsafe class Movement
{
    // Each pass has at most six writes per player. The low byte of each
    // descriptor is the field width. A nonzero prefix supplies the high-res
    // update and extended-info bits, followed by the RSProt movement code.
    private const int Capacity = 6 * 2048;

    [UnmanagedCallersOnly(EntryPoint = "pack")]
    public static int Pack(int* fields, byte* output, int count, int simd)
    {
        if ((uint)count > Capacity)
            return -1;

        var tags = new ReadOnlySpan<int>(fields, count);
        var values = new ReadOnlySpan<int>(fields + Capacity, count);
        var writer = new Writer(output);
        int i = 0;
        if (simd != 0)
        {
            Span<int> sizes = stackalloc int[VInt.LaneCount];
            Span<int> codes = stackalloc int[VInt.LaneCount];
            var partners = VInt.ProgramIndex ^ 1;
            for (; i <= count - VInt.LaneCount; i += VInt.LaneCount)
            {
                VInt tag = VInt.Load(tags, i);
                VInt width = tag & 255, prefix = tag >> 8;
                VInt length = width + VInt.Select(prefix > VInt.Zero, 2, 0);
                VInt code = VInt.Load(values, i) | VInt.ShiftLeftVariable(prefix, width);
                // Pair adjacent codes in parallel. Keep full-width fields and
                // large teleports separate when any pair would exceed 32 bits.
                VInt otherLength = Lanes.Shuffle(length, partners);
                VInt pairs = length + otherLength;
                if ((pairs <= 32).AllActive())
                {
                    (VInt.ShiftLeftVariable(code, otherLength) | Lanes.Shuffle(code, partners)).Store(codes);
                    pairs.Store(sizes);
                    for (int j = 0; j < VInt.LaneCount; j += 2)
                        writer.Put(sizes[j], (uint)codes[j]);
                }
                else
                {
                    length.Store(sizes);
                    code.Store(codes);
                    for (int j = 0; j < VInt.LaneCount; j++)
                        writer.Put(sizes[j], (uint)codes[j]);
                }
            }
        }

        for (; i < count; i++)
        {
            int width = tags[i] & 255, prefix = tags[i] >> 8;
            writer.Put(width + (prefix == 0 ? 0 : 2), (uint)(values[i] | (prefix << width)));
        }

        return writer.Finish();
    }

    private ref struct Writer(byte* output)
    {
        private ulong bits;
        private int used, bytes;

        public void Put(int width, uint value)
        {
            bits = (bits << width) | value;
            used += width;
            if (used < 32)
                return;
            used -= 32;
            BinaryPrimitives.WriteUInt32BigEndian(new Span<byte>(output + bytes, 4), (uint)(bits >> used));
            bytes += 4;
        }

        public int Finish()
        {
            while (used > 0)
            {
                output[bytes++] = (byte)(used >= 8 ? bits >> (used - 8) : bits << (8 - used));
                used -= 8;
            }

            return bytes;
        }
    }
}
