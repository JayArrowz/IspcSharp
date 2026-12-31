using System;
using System.Buffers.Binary;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace IspcSharp;

/// <summary>Order of both the bits within a field and the bits within each output byte.</summary>
public enum BitOrder { MostSignificantFirst, LeastSignificantFirst }

/// <summary>Allocation-free concatenation of unsigned fields into a byte-aligned stream.</summary>
public static class BitPacking
{
    /// <summary>
    /// Write the low 0..32 bits of each value in order. Return bytes written, with
    /// unused bits of the last byte zeroed. Input and output must not overlap.
    /// Invalid widths or insufficient capacity fail before writing.
    /// </summary>
    public static int Pack(ReadOnlySpan<uint> values, ReadOnlySpan<byte> widths, Span<byte> destination,
        BitOrder order = BitOrder.MostSignificantFirst, bool useSimd = true)
    {
        Validate(values, widths, destination, order);
        var writer = new Writer(destination, order);
        int i = 0;
        if (useSimd && SimdDispatch.AcceleratesVector() && BitConverter.IsLittleEndian)
        {
            var pairs = MemoryMarshal.Cast<uint, long>(values);
            for (; i <= values.Length - VInt.LaneCount; i += VInt.LaneCount)
            {
                writer.PutPairs(VLong.Load(pairs, i / 2), VInt.LoadZeroExtend(widths, i));
            }
        }

        for (; i < values.Length; i++)
            writer.PutMasked(values[i], widths[i]);
        return writer.Finish();
    }

    /// <summary>As for 32-bit inputs, accepting field widths from zero through 64.</summary>
    public static int Pack(ReadOnlySpan<ulong> values, ReadOnlySpan<byte> widths, Span<byte> destination,
        BitOrder order = BitOrder.MostSignificantFirst, bool useSimd = true)
    {
        // The all-64 test proves the widths valid. Avoid a second pass
        // over the widths for the copy and byte-swap paths.
        bool full = useSimd && SimdDispatch.AcceleratesVector() && values.Length >= VInt.LaneCount &&
            !widths.ContainsAnyExcept((byte)64);
        Validate(values, widths, destination, order, full);
        var writer = new Writer(destination, order);
        int i = 0;
        if (useSimd && SimdDispatch.AcceleratesVector() && values.Length >= VInt.LaneCount)
        {
            // Full-width streams only need a copy or a vector byte swap.
            if (full)
            {
                var words = MemoryMarshal.Cast<byte, ulong>(destination);
                if (BitConverter.IsLittleEndian == (order == BitOrder.LeastSignificantFirst))
                    values.CopyTo(words);
                else
                    BinaryPrimitives.ReverseEndianness(values, words);
                return values.Length * 8;
            }

            // Only narrow when every field fits. For wider mixed streams the
            // serial writer avoids a vector mask followed by one store per lane.
            if (BitConverter.IsLittleEndian && !widths.ContainsAnyExceptInRange((byte)0, (byte)32))
            {
                var input = MemoryMarshal.Cast<ulong, long>(values);
                for (; i <= values.Length - VInt.LaneCount; i += VInt.LaneCount)
                {
                    var group = new VLong2(VLong.Load(input, i), VLong.Load(input, i + VLong.LaneCount));
                    writer.PutPairs(new VLong(Vector.AsVectorInt64(group.ToUInt())), VInt.LoadZeroExtend(widths, i));
                }
            }
        }

        for (; i < values.Length; i++)
            writer.PutMasked(values[i], widths[i]);
        return writer.Finish();
    }

    private static void Validate<T>(ReadOnlySpan<T> values, ReadOnlySpan<byte> widths,
        Span<byte> destination, BitOrder order, bool widthsValidated = false) where T : unmanaged
    {
        // Derive the field width from T so all arguments fit in ARM64 registers.
        byte limit = (byte)(Unsafe.SizeOf<T>() * 8);
        if ((uint)order > 1)
            throw new ArgumentOutOfRangeException(nameof(order));
        if (values.Length != widths.Length)
            throw new ArgumentException("Expected one width per value.", nameof(widths));
        if (!widthsValidated && widths.ContainsAnyExceptInRange((byte)0, limit))
            throw new ArgumentOutOfRangeException(nameof(widths));
        if (widths.Overlaps(destination) || MemoryMarshal.AsBytes(values).Overlaps(destination))
            throw new ArgumentException("Input and output overlap.", nameof(destination));
        if (destination.Length < (long)values.Length * (limit / 8))
        {
            long bits = 0;
            foreach (byte width in widths)
                bits += width;
            if (bits > 8L * destination.Length)
                throw new ArgumentException("Output buffer too small.", nameof(destination));
        }
    }

    private ref struct Writer(Span<byte> output, BitOrder order)
    {
        private readonly Span<byte> _output = output;
        private ulong _pending;
        private int _used, _bytes;

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public void PutPairs(VLong input, VInt widths)
        {
            // Each pair fits a 64-bit lane, including two full 32-bit fields.
            var lengths = new VLong(Vector.AsVectorInt64(widths.V));
            var a = lengths & uint.MaxValue;
            var b = VLong.ShiftRightLogical(lengths, 32);
            var lo = input & (VLong.ShiftLeftVariable(VLong.One, a) - 1);
            var hi = VLong.ShiftRightLogical(input, 32) & (VLong.ShiftLeftVariable(VLong.One, b) - 1);
            var merged = order == BitOrder.MostSignificantFirst
                ? VLong.ShiftLeftVariable(lo, b) | hi
                : VLong.ShiftLeftVariable(hi, a) | lo;
            PutLanes(merged, a + b);
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private void PutLanes(VLong values, VLong widths)
        {
            // Constant lane numbers avoid spilling vectors for indexed reads.
            Put((ulong)values.GetLane(0), (int)widths.GetLane(0));
            Put((ulong)values.GetLane(1), (int)widths.GetLane(1));
            if (VLong.LaneCount >= 4)
            {
                Put((ulong)values.GetLane(2), (int)widths.GetLane(2));
                Put((ulong)values.GetLane(3), (int)widths.GetLane(3));
            }

            for (int lane = 4; lane < VLong.LaneCount; lane++)
                Put((ulong)values.GetLane(lane), (int)widths.GetLane(lane));
        }

        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        public void PutMasked(ulong value, int width)
            => Put(SimdDispatch.LowBits(value, width), width);

        // Keep the pending bits at the outgoing end of a word. At most one
        // complete word is emitted per field, even for unaligned 64-bit input.
        [MethodImpl(MethodImplOptions.AggressiveInlining)]
        private void Put(ulong value, int width)
        {
            int free = 64 - _used;
            if (width < free)
            {
                _pending |= order == BitOrder.MostSignificantFirst ? value << (free - width) : value << _used;
                _used += width;
                return;
            }

            int extra = width - free;
            if (order == BitOrder.MostSignificantFirst)
            {
                BinaryPrimitives.WriteUInt64BigEndian(_output[_bytes..], _pending | (value >> extra));
                _pending = extra == 0 ? 0 : value << (64 - extra);
            }
            else
            {
                BinaryPrimitives.WriteUInt64LittleEndian(_output[_bytes..], _pending | (value << _used));
                _pending = extra == 0 ? 0 : value >> free;
            }

            _used = extra;
            _bytes += 8;
        }

        public int Finish()
        {
            if (order == BitOrder.MostSignificantFirst)
                _pending = BinaryPrimitives.ReverseEndianness(_pending);
            for (; _used > 0; _used -= 8)
            {
                _output[_bytes++] = (byte)_pending;
                _pending >>= 8;
            }

            return _bytes;
        }
    }
}
