package bench

import io.netty.buffer.ByteBuf
import net.rsprot.protocol.game.outgoing.info.npcinfo.NpcAvatarRepository
import net.rsprot.protocol.game.outgoing.info.npcinfo.NpcInfoWorldDetails
import net.rsprot.protocol.game.outgoing.info.worldentityinfo.WorldEntityInfo
import net.rsprot.protocol.internal.game.outgoing.info.CoordGrid

// Last successful no-addition pass per shard. Only the movement stream and
// the ordered mask requests are shared. Masks are still filtered per viewer.
@OptIn(ExperimentalUnsignedTypes::class)
internal class RetainedNpcs {
    private var tick = -1L
    private var ids = ShortArray(0)
    private var masks = ShortArray(0)
    private var bytes = ByteArray(0)
    private var size = 0
    private var count = 0
    private var maskCount = 0
    var hits = 0L
        private set

    fun copyIfSame(details: NpcInfoWorldDetails, out: ByteBuf, world: WorldEntityInfo,
                   last: CoordGrid, current: CoordGrid, distance: Int, shard: Batch.Scratch): Boolean {
        if (tick != Zones.tick || count != details.highResolutionNpcIndexCount ||
            !java.util.Arrays.equals(ids, 0, count, details.highResolutionNpcIndices.asShortArray(), 0, count) ||
            world.getWorldEntity(current) != WorldEntityInfo.ROOT_WORLD ||
            !world.isVisible(last, current, distance)) return false
        // Selection already applied the current viewer's visibility, build
        // area, priority caps and specific-NPC flags. Require exact membership.
        for (i in 0 until count) if (!shard.contains(ids[i].toInt() and 0xffff)) return false
        out.writeBytes(bytes, 0, size)
        masks.copyInto(details.extendedInfoIndices.asShortArray(), endIndex = maskCount)
        details.extendedInfoCount = maskCount
        details.pendingObserverIndex = count
        hits++
        return true
    }

    fun remember(details: NpcInfoWorldDetails, out: ByteBuf, world: WorldEntityInfo,
                 repository: NpcAvatarRepository) {
        val n = details.highResolutionNpcIndexCount
        val list = details.highResolutionNpcIndices.asShortArray()
        // For root-to-root updates the search and retention visibility
        // predicates agree. Sub-world transforms require a fresh retention pass.
        for (i in 0 until n) {
            val npc = repository.getOrNull(list[i].toInt() and 0xffff) ?: return
            if (world.getWorldEntity(npc.details.currentCoord) != WorldEntityInfo.ROOT_WORLD) return
        }
        count = n
        maskCount = details.extendedInfoCount
        size = out.writerIndex()
        if (ids.size < count) ids = ShortArray(count)
        if (masks.size < maskCount) masks = ShortArray(maskCount)
        if (bytes.size < size) bytes = ByteArray(size)
        list.copyInto(ids, endIndex = count)
        details.extendedInfoIndices.asShortArray().copyInto(masks, endIndex = maskCount)
        out.getBytes(0, bytes, 0, size)
        tick = Zones.tick
    }
}
