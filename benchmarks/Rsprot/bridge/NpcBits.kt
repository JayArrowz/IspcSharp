package bench

import io.netty.buffer.ByteBuf
import net.rsprot.buffer.bitbuffer.BitBuf
import net.rsprot.buffer.bitbuffer.toBitBuf
import net.rsprot.protocol.game.outgoing.codec.npcinfo.DesktopLowResolutionChangeEncoder
import net.rsprot.protocol.internal.game.outgoing.info.CoordGrid
import net.rsprot.protocol.internal.game.outgoing.info.npcinfo.NpcAvatarDetails
import net.rsprot.protocol.internal.game.outgoing.info.npcinfo.encoder.NpcResolutionChangeEncoder

// The count, existing movements, new NPCs and optional terminator form one
// unaligned stream. Other client codecs still write into their original BitBuf.
internal class NpcBits {
    private val fields = Bits(npc = true)
    private var direct: BitBuf? = null

    inline fun pass(out: ByteBuf, encoder: NpcResolutionChangeEncoder, write: (NpcBits) -> Unit) {
        if (encoder is DesktopLowResolutionChangeEncoder) {
            fields.pass(out) { write(this) }
        } else {
            out.toBitBuf().use {
                direct = it
                try { write(this) } finally { direct = null }
            }
        }
    }

    fun pBits(width: Int, value: Int) {
        val target = direct
        if (target == null) fields.pBits(width, value) else target.pBits(width, value)
    }

    fun add(encoder: NpcResolutionChangeEncoder, npc: NpcAvatarDetails, extended: Boolean,
            origin: CoordGrid, large: Boolean, tick: Int) {
        val target = direct
        if (target != null) {
            encoder.encode(target, npc, extended, origin, large, tick)
            return
        }
        // Revision 243 desktop. Coalesce fields up to 32 bits before packing.
        val type = npc.id
        val tag = when {
            type < 4096 -> 0
            type < 16384 -> 1
            type < 131072 -> 2
            else -> 3
        }
        val width = if (large) 8 else 6
        val mask = (1 shl width) - 1
        val jump = if (npc.isTeleWithoutJump() && npc.allocateCycle != tick) 0 else 16
        val flags = jump or (if (extended) 8 else 0) or (npc.direction and 7)
        val dx = (npc.currentCoord.x - origin.x) and mask
        val dz = (npc.currentCoord.z - origin.z) and mask
        val cycle = npc.spawnCycle
        if (tag == 0 && !large && cycle == 0) {
            // Exactly 48 bits. After the index the two type-tag bits and
            // the clock-present bit are zero. Keep the pass unaligned.
            fields.pBits(16, npc.index)
            fields.pBits(32, (type shl 18) or (flags shl 13) or (dx shl 7) or dz)
            return
        }
        fields.pBits(18, (npc.index shl 2) or tag)
        val typeWidth = when (tag) { 0 -> 12; 1 -> 14; 2 -> 17; else -> 24 }
        fields.pBits(typeWidth + 5, (type shl 5) or flags)
        if (cycle == 0) {
            fields.pBits(2 * width + 1, (dx shl (width + 1)) or dz)
        } else {
            val clock = when {
                cycle < 0 || cycle >= (1 shl 20) -> 3
                cycle >= (1 shl 19) -> 2
                cycle >= (1 shl 18) -> 1
                else -> 0
            }
            fields.pBits(width + 3, (dx shl 3) or 4 or clock)
            fields.pBits(if (clock == 3) 32 else clock + 18, cycle)
            fields.pBits(width, dz)
        }
    }
}
