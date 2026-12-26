package bench

import io.netty.buffer.ByteBuf
import net.rsprot.buffer.bitbuffer.UnsafeLongBackedBitBuf
import java.lang.foreign.MemorySegment

// A promotion writes at most six fields per player. Plain widths go straight
// to BitPacking.Pack without tags, prefix scans or a native conversion buffer.
internal class Bits(private val npc: Boolean = false) {
    private val capacity = 6 * Batch.SLOTS
    private val fields = IntArray(capacity)
    private val widths = ByteArray(capacity)
    private val packed = ByteArray(4 * capacity)
    private val input = MemorySegment.ofArray(fields)
    private val lengths = MemorySegment.ofArray(widths)
    private val output = MemorySegment.ofArray(packed)
    private var count = 0

    fun pBits(width: Int, value: Int) {
        widths[count] = width.toByte()
        fields[count++] = value and (-1 ushr (32 - width))
    }

    fun pBits(src: UnsafeLongBackedBitBuf) {
        val width = src.readableBits()
        val bits = src.gBitsLong(src.readerIndex(), width)
        if (width > 32) pBits(width - 32, (bits ushr 32).toInt())
        pBits(minOf(32, width), bits.toInt())
    }

    // The raw movement is read once per avatar per tick, shared by all
    // observers. The two prefix bits still depend on this viewer's masks.
    fun movement(prefix: Int, width: Int, code: Long) {
        if (width <= 30) {
            pBits(width + 2, (prefix shl width) or code.toInt())
        } else {
            val combined = (prefix.toLong() shl width) or code
            pBits(width - 30, (combined ushr 32).toInt())
            pBits(32, combined.toInt())
        }
    }

    inline fun pass(out: ByteBuf, write: (Bits) -> Unit) {
        count = 0
        write(this)
        finish(out, 0)
    }

    // Submit the two high-resolution passes together. They remain separately
    // padded even if the first ends within a byte or either pass is empty.
    inline fun high(out: ByteBuf, write: (Bits, Boolean) -> Unit) {
        count = 0
        write(this, true)
        val boundary = count
        write(this, false)
        finish(out, boundary)
    }

    private fun finish(out: ByteBuf, boundary: Int) {
        if (count >= 32) {
            val bytes = Batch.pack(input, lengths, output, count, boundary, npc)
            out.writeBytes(packed, 0, bytes)
        } else {
            if (boundary > 0) flushShort(out, 0, boundary)
            if (count > boundary) flushShort(out, boundary, count)
        }
    }

    private fun flushShort(out: ByteBuf, start: Int, end: Int) {
        var word = 0L
        var used = 0
        for (i in start until end) {
            val width = widths[i].toInt()
            word = (word shl width) or (fields[i].toLong() and 0xffffffffL)
            used += width
            if (used >= 32) {
                used -= 32
                out.writeInt((word ushr used).toInt())
            }
        }
        while (used > 0) {
            out.writeByte((if (used >= 8) word ushr (used - 8) else word shl (8 - used)).toInt())
            used -= 8
        }
    }
}
