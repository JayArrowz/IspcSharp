package bench

import io.netty.buffer.ByteBuf
import net.rsprot.buffer.bitbuffer.UnsafeLongBackedBitBuf
import java.lang.foreign.MemorySegment

// One aligned pass at a time. A promotion writes at most six fields per
// player. The movement prefix is encoded in the high byte of its descriptor.
internal class Bits(private val npc: Boolean = false) {
    private val capacity = 6 * Batch.SLOTS
    private val fields = IntArray(2 * capacity)
    private val packed = ByteArray(4 * capacity)
    private val input = MemorySegment.ofArray(fields)
    private val output = MemorySegment.ofArray(packed)
    private var count = 0

    fun pBits(width: Int, value: Int) {
        fields[count] = width
        fields[capacity + count++] = value and (-1 ushr (32 - width))
    }

    fun pBits(src: UnsafeLongBackedBitBuf) {
        val width = src.readableBits()
        val bits = src.gBitsLong(src.readerIndex(), width)
        if (width > 32) pBits(width - 32, (bits ushr 32).toInt())
        pBits(minOf(32, width), bits.toInt())
    }

    fun movement(prefix: Int, src: UnsafeLongBackedBitBuf?) {
        val width = src?.readableBits() ?: 2
        if (width > 30) {
            pBits(2, prefix)
            pBits(checkNotNull(src))
        } else {
            fields[count] = (prefix shl 8) or width
            fields[capacity + count++] = src?.gBitsLong(src.readerIndex(), width)?.toInt() ?: 0
        }
    }

    inline fun pass(out: ByteBuf, write: (Bits) -> Unit) {
        count = 0
        write(this)
        if (count >= 32) {
            val bytes = Batch.pack(input, output, count, npc)
            out.writeBytes(packed, 0, bytes)
        } else if (count > 0) {
            flushShort(out)
        }
    }

    // A small pass costs less to finish here than to cross the native boundary.
    private fun flushShort(out: ByteBuf) {
        var word = 0L
        var used = 0
        for (i in 0 until count) {
            val tag = fields[i]
            val width = tag and 255
            val prefix = tag ushr 8
            val bits = fields[capacity + i] or (prefix shl width)
            val length = width + if (prefix == 0) 0 else 2
            word = (word shl length) or (bits.toLong() and 0xffffffffL)
            used += length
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
