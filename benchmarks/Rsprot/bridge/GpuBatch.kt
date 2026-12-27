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
    private const val NPC_DATA = VIEWS + 4 * 131072
    private val data = IntArray(NPC_DATA + NPC_WORDS)
    private val work = IntArray(NPC_WORDS)
    private val source = MemorySegment.ofArray(data)
    private val host = Arena.global().allocate(source.byteSize(), 8)
    private val priorities = LongArray(SLOTS * 32)
    private var changed = true
    private var queries = 0
    private var end = VIEWS
    private val calls = LongArray(2)
    private val uploads = LongArray(2)
    private val downloads = LongArray(2)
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

    fun beginNpcs() {
        queries = 0
        end = VIEWS
    }

    fun npcView(id: Int, center: CoordGrid, area: BuildArea, radius: Int): Int {
        view(id * 9, center, area, radius, 0)
        return queries
    }

    fun enqueue(id: Int, zone: Zones.Zone) {
        val blocks = (zone.count + 31) ushr 5
        check(queries + blocks <= NPC_WORDS) { "GPU zone query capacity exceeded" }
        // Share each zone across viewers. Padded lanes are discarded during selection.
        if (zone.gpuTick != Zones.tick) {
            check(end + blocks * 128 <= NPC_DATA) { "GPU zone storage capacity exceeded" }
            zone.gpuBase = end
            zone.gpuTick = Zones.tick
            for (block in 0 until blocks) {
                for (column in 0..3) {
                    val from = column * SLOTS + block * 32
                    zone.data.copyInto(data, end, from, from + 32)
                    end += 32
                }
            }
        }
        for (block in 0 until blocks) work[queries++] = (id shl 20) or (zone.gpuBase + block * 128)
    }

    fun npcs() {
        if (queries == 0) return
        // Append just the occupied query descriptors, never the unused capacity.
        work.copyInto(data, end, 0, queries)
        MemorySegment.copy(source, 0, host, 0, (end + queries) * 4L)
        submit(1, end + queries, queries)
    }

    fun offset(id: Int, zone: Zones.Zone, cursor: Int): Int {
        check(zone.gpuTick == Zones.tick && cursor + ((zone.count + 31) ushr 5) <= queries)
        check(zone.count == 0 || work[cursor] == ((id shl 20) or zone.gpuBase))
        return cursor
    }

    private fun submit(kind: Int, size: Int, words: Int) {
        check(run.invokeExact(kind, host, size, words) as Int == words) { "GPU batch failed" }
        calls[kind]++
        uploads[kind] += size * 4L
        downloads[kind] += words * 4L
    }

    fun close() {
        check(run.invokeExact(-1, MemorySegment.NULL, 0, 0) as Int == 0)
        for (i in 0..1) {
            System.err.println("GPU stage=$i calls=${calls[i]} uploaded=${uploads[i]} downloaded=${downloads[i]}")
        }
    }
}
