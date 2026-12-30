using System;
using Xunit;

namespace IspcSharp.Tests;

public class BytePackingTests
{
    [Fact]
    public void PrefixXorIncludesEveryBit()
    {
        var random = new Random(110);
        for (int trial = 0; trial < 4096; trial++)
        {
            ulong bits = trial switch
            {
                < 64 => 1UL << trial,
                64 => 0,
                65 => ulong.MaxValue,
                _ => ((ulong)random.NextInt64() << 1) | (uint)random.Next(2)
            };
            ulong expected = 0, parity = 0;
            for (int i = 0; i < 64; i++)
            {
                parity ^= (bits >> i) & 1;
                expected |= parity << i;
            }

            Assert.Equal(expected, LaneBits.PrefixXor(bits));
        }
    }

    [Fact]
    public void BitStoresCoverEveryShuffleAndRespectBounds()
    {
        int width = VByte.LaneCount;
        var input = new byte[width];
        var expected = new byte[width];
        var actual = new byte[width + 2];
        for (int i = 0; i < width; i++)
            input[i] = (byte)(i + 1);
        var data = VByte.Load(input);
        for (uint mask = 0; mask <= ushort.MaxValue + 2; mask++)
        {
            // Exercise every 16-bit mask in every half with different adjacent counts.
            ulong bits = mask switch
            {
                ushort.MaxValue + 1 => 0,
                ushort.MaxValue + 2 => ulong.MaxValue,
                _ => (mask * 0x0001000100010001UL) ^ 0x5a5aa5a5ffff0000UL
            };
            int count = 0;
            for (int i = 0; i < width; i++)
            {
                if ((bits & (1UL << i)) != 0)
                    expected[count++] = input[i];
            }

            Array.Fill(actual, (byte)99);
            Assert.Equal(count, Memory.PackedStoreBits(actual.AsSpan(0, count + 1), 1, data, bits));
            Assert.True(actual.AsSpan(1, count).SequenceEqual(expected.AsSpan(0, count)));
            Assert.True(actual.AsSpan(1 + count).IndexOfAnyExcept((byte)99) < 0);
            Assert.Equal(99, actual[0]);
            Array.Fill(actual, (byte)99);
            Assert.Equal(count, Memory.PackedStoreBits(actual.AsSpan(0, width + 1), 1, data, bits, true));
            Assert.True(actual.AsSpan(1, count).SequenceEqual(expected.AsSpan(0, count)));
            Assert.Equal(99, actual[0]);
            Assert.Equal(99, actual[^1]);
        }

        _ = Assert.Throws<ArgumentOutOfRangeException>(() => Memory.PackedStoreBits(actual, 3, data, ulong.MaxValue));
        _ = Assert.Throws<ArgumentOutOfRangeException>(() => Memory.PackedStoreBits(actual, 3, data, 1, true));
        _ = Assert.Throws<ArgumentOutOfRangeException>(() => Memory.PackedStoreBits(actual, -1, data, 1, true));
    }
}
