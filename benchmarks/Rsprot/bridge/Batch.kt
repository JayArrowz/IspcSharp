package bench

import io.netty.buffer.ByteBuf
import io.netty.buffer.ByteBufAllocator
import java.lang.foreign.*
import java.lang.foreign.ValueLayout.*
import java.nio.file.Path
import net.rsprot.protocol.game.outgoing.info.AvatarPriority
import net.rsprot.protocol.game.outgoing.info.playerinfo.PlayerInfo
import net.rsprot.protocol.game.outgoing.info.util.BuildArea
import net.rsprot.protocol.game.outgoing.info.npcinfo.NpcAvatarRepository
import net.rsprot.protocol.internal.game.outgoing.info.CoordGrid

// Single synchronous protocol worker. Each JVM holds one simulation.
internal object Batch {
    const val SLOTS = 2048
    const val HEADER = 11
    val result = IntArray(HEADER + 3 * SLOTS)
    private val playerData = IntArray(5 * SLOTS)
    private val npcData = IntArray(5 * SLOTS)
    private val lib = SymbolLookup.libraryLookup(Path.of("target/aot/Visibility.so").toAbsolutePath(), Arena.global())
    private val linker = Linker.nativeLinker()
    private val mode = when (System.getProperty("engine")) {
        "Scalar" -> 0
        "IspcSharp" -> 1
        else -> error("Expected a native benchmark engine")
    }
    // The optional control trial holds player SIMD on while varying only NPCs.
    private val npcMode = if (java.lang.Boolean.getBoolean("scalarNpcs")) 0 else mode
    // Flat primitive arrays are pinned only for the duration of each call.
    private val players = linker.downcallHandle(lib.find("players").orElseThrow(),
        FunctionDescriptor.of(JAVA_INT, ADDRESS, ADDRESS, ADDRESS, ADDRESS, ADDRESS, JAVA_INT),
        Linker.Option.critical(true))
    private val rebuild = linker.downcallHandle(lib.find("rebuild").orElseThrow(),
        FunctionDescriptor.of(JAVA_INT, ADDRESS, ADDRESS, ADDRESS, ADDRESS, JAVA_INT), Linker.Option.critical(true))
    private val npcs = linker.downcallHandle(lib.find("npcs").orElseThrow(),
        FunctionDescriptor.of(JAVA_INT, ADDRESS, ADDRESS, ADDRESS, JAVA_INT), Linker.Option.critical(true))
    private val output = MemorySegment.ofArray(result)
    private val playerInput = MemorySegment.ofArray(playerData)
    private val npcInput = MemorySegment.ofArray(npcData)
    var rootOnly = true
    var playerCalls = 0L
    var npcCalls = 0L

    init {
        val lanes = linker.downcallHandle(lib.find("lanes").orElseThrow(), FunctionDescriptor.of(JAVA_INT))
            .invokeExact() as Int
        check(lanes > 1)
        System.err.println("IspcSharp lanes=$lanes player SIMD=$mode NPC SIMD=$npcMode")
    }

    // Only the recycler can transfer its last reference. The benchmark
    // consumes packets synchronously but the previous tick may still be live.
    private val free = ArrayDeque<ByteBuf>()
    var bufferReuses = 0L
    var maskReuses = 0L

    fun recycle(buffer: ByteBuf): Boolean {
        if (free.size >= SLOTS || buffer.refCnt() != 1) return false
        free.addLast(buffer)
        return true
    }

    fun acquire(allocator: ByteBufAllocator, size: Int): ByteBuf {
        val buffer = free.removeLastOrNull() ?: return allocator.buffer(size, size)
        if (buffer.alloc() !== allocator || buffer.capacity() != size || buffer.maxCapacity() != size) {
            buffer.release()
            return allocator.buffer(size, size)
        }
        bufferReuses++
        return buffer.clear()
    }

    fun drain() {
        while (free.isNotEmpty()) free.removeLast().release()
        check(bufferReuses > 0 && maskReuses > 0)
        System.err.println("Reused buffers=$bufferReuses masks=$maskReuses")
    }

    // One generation per set across all viewers. An NPC index is unsigned.
    private val seen = IntArray(65536)
    private val membership = MemorySegment.ofArray(seen)
    private var epoch = 0

    fun startSet() {
        if (epoch == Int.MAX_VALUE) {
            seen.fill(0)
            epoch = 0
        }
        epoch++
    }

    fun mark(id: Int) { seen[id] = epoch }
    fun contains(id: Int) = seen[id] == epoch

    fun beginPlayers() {
        rootOnly = true
        playerData[4 * SLOTS] = 0
    }

    fun snapshot(i: Int, info: PlayerInfo?, world: Int, moved: Boolean) {
        val avatar = info?.avatar
        if (world != 0) rootOnly = false
        playerData[i] = avatar?.currentCoord?.x ?: 0
        playerData[SLOTS + i] = avatar?.currentCoord?.z ?: 0
        playerData[2 * SLOTS + i] = if (avatar == null || avatar.hidden) -1 else avatar.currentCoord.level
        playerData[3 * SLOTS + i] = if (avatar?.priority == AvatarPriority.NORMAL) 1 else 0
        if (moved) playerData[4 * SLOTS]++
        playerData[4 * SLOTS + i] = if (moved) 1 else 0
    }

    private fun header(center: CoordGrid, area: BuildArea, radius: Int, extra: Int, count: Int, id: Int) {
        result[0] = center.x
        result[1] = center.z
        result[2] = center.level
        result[3] = area.zoneX * 8 + 1
        result[4] = area.zoneZ * 8 + 1
        result[5] = (area.zoneX + area.widthInZones) * 8 - 3
        result[6] = (area.zoneZ + area.heightInZones) * 8 - 3
        result[7] = radius
        result[8] = extra
        result[9] = count
        result[10] = id
    }

    fun plan(info: PlayerInfo, area: BuildArea, order: ShortArray, count: Int, stationary: ByteArray, priority: LongArray) {
        val a = info.avatar
        header(a.currentCoord, area, a.resizeRange, a.preferredResizeRange, count, info.localIndex)
        val n = players.invokeExact(playerInput, output, MemorySegment.ofArray(order),
            MemorySegment.ofArray(stationary), MemorySegment.ofArray(priority), mode) as Int
        check(n == count)
        playerCalls++
    }

    fun visible(index: Int) = result[HEADER + 2 * SLOTS + index] != 0

    fun rebuild(flags: ByteArray, members: LongArray, low: ShortArray, high: ShortArray): Int =
        rebuild.invokeExact(MemorySegment.ofArray(flags), MemorySegment.ofArray(members),
            MemorySegment.ofArray(low), MemorySegment.ofArray(high), mode) as Int

    fun zone(center: CoordGrid, area: BuildArea, radius: Int, ids: ShortArray,
             repository: NpcAvatarRepository) {
        var n = 0
        while (n < ids.size) {
            val index = ids[n].toInt() and 0xffff
            if (index == 0xffff) break
            val npc = repository.getOrNull(index)
            val d = npc?.details
            npcData[n] = d?.currentCoord?.x ?: 0
            npcData[SLOTS + n] = d?.currentCoord?.z ?: 0
            npcData[2 * SLOTS + n] = if (d == null || d.inaccessible) -1 else d.currentCoord.level
            npcData[3 * SLOTS + n] = d?.renderDistance ?: 0
            npcData[4 * SLOTS + n] = index
            n++
        }
        header(center, area, radius, 0, n, epoch)
        val count = npcs.invokeExact(npcInput, output, membership, npcMode) as Int
        check(count == n)
        npcCalls++
    }
}

// One per avatar. Cache only complete, observer-independent desktop masks
// after RSProt has filtered this observer and applied its tracking updates.
internal class MaskCache {
    private var bytes = ByteArray(0)
    private var size = 0
    private var key = -1

    fun reset() { key = -1 }

    fun copyTo(out: ByteBuf, flag: Int): Boolean {
        if (key != flag) return false
        out.writeBytes(bytes, 0, size)
        Batch.maskReuses++
        return true
    }

    fun remember(out: ByteBuf, start: Int, flag: Int) {
        size = out.writerIndex() - start
        if (bytes.size < size) bytes = ByteArray(size)
        out.getBytes(start, bytes, 0, size)
        key = flag
    }
}
