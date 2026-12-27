package bench

import io.netty.buffer.ByteBuf
import io.netty.buffer.Unpooled
import java.lang.foreign.*
import java.lang.foreign.ValueLayout.*
import net.rsprot.protocol.internal.game.outgoing.info.npcinfo.NpcAvatarDetails
import net.rsprot.buffer.bitbuffer.UnsafeLongBackedBitBuf
import net.rsprot.buffer.extensions.toJagByteBuf
import net.rsprot.protocol.game.outgoing.info.AvatarPriority
import net.rsprot.protocol.game.outgoing.info.npcinfo.NpcAvatar
import net.rsprot.protocol.game.outgoing.info.playerinfo.PlayerInfo
import net.rsprot.protocol.game.outgoing.info.util.BuildArea
import net.rsprot.protocol.internal.game.outgoing.info.CoordGrid

// Revision 243 desktop benchmark. One synchronous native submission per phase.
// The protocol thread snapshots shared actor data. Workers only publish completed rows.
internal object Stream {
    const val VIEWERS = 2000
    const val NPCS = 10000
    private const val SLOTS = 2048
    private const val HEADER = 24
    private const val NPC_BASE = SLOTS * 12
    private const val ROW = 41024L
    private val data = IntArray(2 * 1024 * 1024)
    private val source = MemorySegment.ofArray(data)
    private val host = Arena.global().allocate(source.byteSize(), 8)
    private val temporary = Unpooled.buffer(256, 256)
    private val run = Linker.nativeLinker().downcallHandle(Batch.lib.find("gpu_stream").orElseThrow(),
        FunctionDescriptor.of(ADDRESS, JAVA_INT, ADDRESS, JAVA_INT))
    private var rows = MemorySegment.NULL
    private var end = 0

    fun begin(npcs: Boolean) {
        end = if (npcs) NPC_BASE + NPCS * 12 else SLOTS * (HEADER + 64)
        if (!npcs) data.fill(0, (VIEWERS + 1) * HEADER, SLOTS * HEADER)
    }

    private fun view(at: Int, center: CoordGrid, area: BuildArea, radius: Int) {
        data[at] = center.x
        data[at + 1] = center.z
        data[at + 2] = center.level
        data[at + 3] = area.zoneX * 8 + 1
        data[at + 4] = area.zoneZ * 8 + 1
        data[at + 5] = (area.zoneX + area.widthInZones) * 8 - 3
        data[at + 6] = (area.zoneZ + area.heightInZones) * 8 - 3
        data[at + 7] = radius
    }

    // A descriptor is a 24-bit word offset and an 8-bit payload length.
    private inline fun template(write: (ByteBuf) -> Unit): Int {
        val b = temporary.clear()
        write(b)
        val length = b.writerIndex()
        check(length in 1..255)
        val desc = (length shl 24) or end
        var i = 0
        while (i < length) {
            data[end++] = b.getIntLE(i)
            i += 4
        }
        return desc
    }

    fun player(id: Int, info: PlayerInfo, area: BuildArea, overrides: LongArray,
               width: Int, code: Long, low: UnsafeLongBackedBitBuf?) {
        val a = id * HEADER
        val avatar = info.avatar
        view(a, avatar.currentCoord, area, avatar.resizeRange)
        data[a+8] = avatar.preferredResizeRange
        data[a+9] = if (avatar.hidden) 0 else if (avatar.priority == AvatarPriority.NORMAL) 1 else 2
        data[a+10] = width
        data[a+11] = code.toInt()
        data[a+12] = (code ushr 32).toInt()
        val bits = low?.readableBits() ?: 0
        data[a+13] = bits
        data[a+14] = low?.gBitsLong(low.readerIndex(), bits)?.toInt() ?: 0
        val ext = avatar.extendedInfo
        val version = ext.streamVersion()
        data[a+15] = version
        data[a+16] = if (ext.streamChanged()) 1 else 0
        // Known appearance / stale appearance, each retained or newly added.
        // A hit on the local avatar uses the self type.
        for (variant in 0..4) {
            val flags = ext.streamFlags(variant >= 2 && variant < 4)
            val added = variant and 1 != 0
            val previous = when {
                variant == 4 && !ext.streamHit() -> 0
                variant >= 2 && variant < 4 && flags == ext.flags -> variant - 2
                added && !ext.streamSay() -> variant - 1
                else -> -1
            }
            data[a+17+variant] = when {
                previous >= 0 -> data[a+17+previous]
                flags == 0 -> 0
                else -> template { ext.streamWrite(it.toJagByteBuf(), if (variant == 4) id else 0, flags, added) }
            }
        }
        val start = SLOTS * HEADER + id * 64
        for (i in overrides.indices) {
            data[start+2*i] = overrides[i].toInt()
            data[start+2*i+1] = (overrides[i] ushr 32).toInt()
        }
    }

    fun npc(id: Int, avatar: NpcAvatar, tick: Int) {
        val a = NPC_BASE + id * 12
        val d = avatar.details
        check(!d.specific && d.id in 0..4095 && d.spawnCycle == 0)
        data[a] = d.currentCoord.x
        data[a+1] = d.currentCoord.z
        data[a+2] = if (d.inaccessible) -1 else d.currentCoord.level
        data[a+3] = d.renderDistance
        data[a+4] = if (d.isTeleporting() || d.allocateCycle == tick) 1 else 0
        val jump = if (d.isTeleWithoutJump() && d.allocateCycle != tick) 0 else 16
        data[a+5] = (d.id shl 18) or ((jump or (d.direction and 7)) shl 13)
        data[a+6] = when {
            d.movementType and NpcAvatarDetails.RUN != 0 -> 11
            d.movementType and NpcAvatarDetails.WALK != 0 -> 7
            d.movementType and NpcAvatarDetails.CRAWL != 0 -> 8
            avatar.extendedInfo.flags != 0 -> 3
            else -> 1
        }
        data[a+7] = ((d.firstStep and 7) shl 3) or (d.secondStep and 7)
        val ext = avatar.extendedInfo
        val flags = ext.flags
        val promoted = flags or ext.getLowToHighResChangeExtendedInfoFlags()
        data[a+8] = if (flags == 0) 0 else template { ext.streamWrite(it.toJagByteBuf(), flags) }
        data[a+9] = if (promoted == flags) data[a+8] else template { ext.streamWrite(it.toJagByteBuf(), promoted) }
    }

    fun npcView(id: Int, center: CoordGrid, area: BuildArea, radius: Int, reset: Boolean, cap: Int) {
        val at = id * 12
        view(at, center, area, radius)
        data[at+8] = if (reset) 1 else 0
        data[at+9] = end
        data[at+10] = 0
        check(cap in 1..149)
        data[at+11] = cap
    }

    fun zone(id: Int, indices: ShortArray) {
        for (index in indices) {
            if (index.toInt() == -1) break
            check(index.toInt() in 0 until NPCS)
            data[end++] = index.toInt()
        }
        val count = end - data[id*12+9]
        check(count <= 1024)
        data[id*12+10] = count
    }

    fun submit(stage: Int) {
        MemorySegment.copy(source, 0, host, 0, end * 4L)
        val ptr = run.invokeExact(stage, host, end) as MemorySegment
        check(ptr.address() != 0L) { "GPU stream submission failed" }
        rows = ptr.reinterpret(VIEWERS * ROW)
    }

    fun publish(id: Int, out: ByteBuf, ids: ShortArray): Int {
        val at = (id - 1) * ROW
        val len = rows.get(JAVA_INT, at)
        val n = rows.get(JAVA_INT, at + 4)
        check(len in 0..40000 && n in 0..508 && n <= ids.size) { "Invalid row $id length=$len members=$n" }
        MemorySegment.copy(rows, JAVA_SHORT, at + 8, ids, 0, n)
        out.writeBytes(rows.asSlice(at + 1024, len.toLong()).asByteBuffer())
        return n
    }

    fun close() {
        val ptr = run.invokeExact(-1, host, 0) as MemorySegment
        check(ptr.address() == 0L)
        temporary.release()
    }
}
