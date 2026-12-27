package bench

import java.lang.foreign.MemorySegment
import java.util.concurrent.ConcurrentHashMap
import net.rsprot.protocol.game.outgoing.info.npcinfo.NpcAvatarRepository

// Zone lists are immutable during compute. Key by array identity, preserve
// the original order and publish all columns together before readers proceed.
internal object Zones {
    private val snapshots = ConcurrentHashMap<ShortArray, Zone>()
    var tick = 0L
        private set
    private val builds = java.util.concurrent.atomic.LongAdder()
    val built: Long get() = builds.sum()

    fun begin() {
        // Bound retention if the zone index replaces arrays over time.
        if (snapshots.size > 256) snapshots.clear()
        tick++
    }

    fun snapshot(ids: ShortArray, repository: NpcAvatarRepository): Zone {
        val zone = snapshots.computeIfAbsent(ids) { Zone() }
        if (zone.tick != tick) zone.refresh(tick, ids, repository)
        return zone
    }

    class Zone {
        var gpuTick = -1L
        var gpuBase = 0
        val data = IntArray(5 * Batch.SLOTS)
        val input = MemorySegment.ofArray(data)
        val priority = IntArray(Batch.SLOTS)
        var commonPriority = 0
            private set
        var specific = false
            private set
        var count = 0
            private set
        @Volatile var tick = -1L
            private set

        @Synchronized fun refresh(now: Long, ids: ShortArray, repository: NpcAvatarRepository) {
            if (tick == now) return
            commonPriority = -1
            specific = false
            var n = 0
            while (n < ids.size) {
                val index = ids[n].toInt() and 0xffff
                if (index == 0xffff) break
                val d = repository.getOrNull(index)?.details
                if (d != null) {
                    priority[n] = d.priorityBitcode
                    commonPriority = commonPriority and d.priorityBitcode
                    specific = specific || d.specific
                }
                data[n] = d?.currentCoord?.x ?: 0
                data[Batch.SLOTS + n] = d?.currentCoord?.z ?: 0
                data[2 * Batch.SLOTS + n] = if (d == null || d.inaccessible) -1 else d.currentCoord.level
                data[3 * Batch.SLOTS + n] = d?.renderDistance ?: 0
                data[4 * Batch.SLOTS + n] = index
                n++
            }
            count = n
            builds.increment()
            tick = now
        }
    }
}
