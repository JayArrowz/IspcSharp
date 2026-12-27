package bench

import java.lang.foreign.Arena
import java.lang.foreign.FunctionDescriptor
import java.lang.foreign.Linker
import java.lang.foreign.MemorySegment
import java.lang.foreign.ValueLayout.*
import net.rsprot.protocol.game.outgoing.info.util.BuildArea
import net.rsprot.protocol.internal.game.outgoing.info.CoordGrid

// Protocol thread only. One persistent host block feeds both device buffers.
// Never pin the JVM heap across a Vulkan fence. The masks stay in native
// memory until all viewer jobs join. See native/GpuVisibility.cs for layout.
internal object GpuBatch : BackendSelector {
    override var usePlayers = false
        private set
    override var useNpcs = false
        private set
    private val select by lazy {
        Linker.nativeLinker().downcallHandle(Batch.lib.find("gpu_select").orElseThrow(),
            FunctionDescriptor.of(JAVA_INT, JAVA_INT, JAVA_LONG))
    }

    override fun forceForParity(players: Boolean, npcs: Boolean) {
        usePlayers = players
        useNpcs = npcs
    }

    override fun observe(players: Long, npcs: Long) {
        fun choose(kind: Int, elapsed: Long): Boolean {
            val result = select.invokeExact(kind, elapsed) as Int
            check(result in 0..1)
            return result == 1
        }
        usePlayers = choose(0, players)
        useNpcs = choose(1, npcs)
    }

    private const val SLOTS = Batch.SLOTS
    private const val VIEWS = SLOTS * 9
    private const val PLAYER_DATA = SLOTS * 4 + VIEWS
    private const val PLAYER_WORDS = SLOTS * 64
    private const val NPC_WORDS = 65536
    private const val NPC_VIEWS = SLOTS * 11
    private const val NPC_DATA = NPC_VIEWS + 5 * 131072 + 1048576
    val zones = Array(SLOTS) { ArrayList<ShortArray>(4) }
    private val data = IntArray(NPC_DATA + NPC_WORDS)
    private val work = IntArray(NPC_WORDS)
    private val source = MemorySegment.ofArray(data)
    private val host = Arena.global().allocate(source.byteSize(), 8)
    private val priorities = LongArray(SLOTS * 32)
    private var changed = true
    private var queries = 0
    private var end = VIEWS
    private var npcCalls = 0L
    private var npcUploads = 0L
    private var npcDownloads = 0L
    private val run = Linker.nativeLinker().downcallHandle(Batch.lib.find("gpu_batch").orElseThrow(),
        FunctionDescriptor.of(JAVA_INT, JAVA_INT, ADDRESS, JAVA_INT, JAVA_INT))

    private fun view(at: Int, center: CoordGrid, area: BuildArea, radius: Int, preferred: Int) {
        data[at] = center.x
        data[at + 1] = center.z
        data[at + 2] = center.level
        data[at + 3] = area.zoneX * 8 + 1
        data[at + 4] = area.zoneZ * 8 + 1
        data[at + 5] = (area.zoneX + area.widthInZones) * 8 - 3
        data[at + 6] = (area.zoneZ + area.heightInZones) * 8 - 3
        data[at + 7] = radius
        data[at + 8] = preferred
    }

    fun beginPlayers() {
        // NPC rows share this array. A vacant viewer must never read a stale
        // NPC header, including on the first GPU tick after a backend switch.
        data.fill(-1, 4 * SLOTS, PLAYER_DATA)
    }

    fun player(id: Int, center: CoordGrid, area: BuildArea, radius: Int, preferred: Int, overrides: LongArray) {
        view(4 * SLOTS + id * 9, center, area, radius, preferred)
        val start = id * 32
        if (!java.util.Arrays.equals(priorities, start, start + 32, overrides, 0, 32)) {
            overrides.copyInto(priorities, start)
            changed = true
        }
    }

    fun players(columns: IntArray) {
        columns.copyInto(data)
        MemorySegment.copy(source, 0, host, 0, PLAYER_DATA * 4L)
        // The priority matrix stays on the GPU across ticks, including NPC dispatches.
        if (changed) MemorySegment.copy(MemorySegment.ofArray(priorities), 0, host, PLAYER_DATA * 4L, PLAYER_WORDS * 4L)
        submit(0, if (changed) PLAYER_DATA + PLAYER_WORDS else PLAYER_DATA, PLAYER_WORDS)
        changed = false
    }

    private var lastMembers: ShortArray? = null
    private var lastCount = 0
    private var lastHeader = 0

    fun beginNpcs() {
        lastMembers = null
        queries = 0
        end = NPC_VIEWS
    }

    @OptIn(ExperimentalUnsignedTypes::class)
    fun npcView(id: Int, center: CoordGrid, area: BuildArea, radius: Int, previous: UShortArray, count: Int): Int {
        zones[id].clear()
        val at = id * 11
        // A lossless, viewer-specific bit set. Store just the span of occupied
        // words. Its index is the NPC id, independent of zone and offer order.
        val members = previous.asShortArray()
        val prior = lastMembers
        if (prior != null && count == lastCount && java.util.Arrays.equals(prior, 0, count, members, 0, count)) {
            view(at, center, area, radius, data[lastHeader + 8])
            data[at + 9] = data[lastHeader + 9]
            data[at + 10] = data[lastHeader + 10]
            return queries
        }
        lastMembers = members
        lastCount = count
        lastHeader = at
        var first = 2048
        var last = -1
        for (k in 0 until count) {
            val word = previous[k].toInt() ushr 5
            first = minOf(first, word)
            last = maxOf(last, word)
        }
        val length = if (count == 0) 0 else last + 1 - first
        check(end + length <= NPC_DATA) { "GPU NPC membership capacity exceeded" }
        view(at, center, area, radius, first)
        data[at + 9] = length
        data[at + 10] = if (length == 0) 0 else end
        data.fill(0, end, end + length)
        for (k in 0 until count) {
            val index = previous[k].toInt()
            val word = end + (index ushr 5) - first
            data[word] = data[word] or (1 shl (index and 31))
        }
        end += length
        return queries
    }

    fun enqueue(id: Int, zone: Zones.Zone) {
        val blocks = (zone.count + 31) ushr 5
        check(queries + blocks <= NPC_WORDS) { "GPU zone query capacity exceeded" }
        // Share each zone across viewers. Padded lanes are discarded during selection.
        if (zone.gpuTick != Zones.tick) {
            check(end + blocks * 160 <= NPC_DATA) { "GPU zone storage capacity exceeded" }
            zone.gpuBase = end
            zone.gpuTick = Zones.tick
            for (block in 0 until blocks) {
                for (column in 0..4) {
                    val from = column * SLOTS + block * 32
                    zone.data.copyInto(data, end, from, from + 32)
                    end += 32
                }
            }
        }
        for (block in 0 until blocks) work[queries++] = (id shl 21) or (zone.gpuBase + block * 160)
    }

    fun npcs() {
        lastMembers = null
        if (queries == 0) return
        // Append just the occupied query descriptors, never the unused capacity.
        work.copyInto(data, end, 0, queries)
        MemorySegment.copy(source, 0, host, 0, (end + queries) * 4L)
        submit(1, end + queries, queries)
    }

    fun offset(id: Int, zone: Zones.Zone, cursor: Int): Int {
        check(zone.gpuTick == Zones.tick && cursor + ((zone.count + 31) ushr 5) <= queries)
        check(zone.count == 0 || work[cursor] == ((id shl 21) or zone.gpuBase))
        return cursor
    }

    private fun submit(kind: Int, size: Int, words: Int) {
        check(run.invokeExact(kind, host, size, words) as Int == words) { "GPU batch failed" }
        if (kind == 1) {
            npcCalls++
            npcUploads += size * 4L
            npcDownloads += words * 8L
        }
    }

    fun close() {
        check(run.invokeExact(-1, MemorySegment.NULL, 0, 0) as Int == 0)
        System.err.println("NPC calls=$npcCalls uploaded=$npcUploads downloaded=$npcDownloads")
    }
}
