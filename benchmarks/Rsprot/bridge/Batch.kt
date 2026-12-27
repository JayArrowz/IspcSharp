package bench

import io.netty.buffer.ByteBuf
import net.rsprot.buffer.bitbuffer.UnsafeLongBackedBitBuf
import io.netty.buffer.ByteBufAllocator
import java.lang.foreign.*
import java.lang.foreign.ValueLayout.*
import java.nio.file.Path
import net.rsprot.protocol.game.outgoing.info.AvatarPriority
import net.rsprot.protocol.game.outgoing.info.playerinfo.PlayerInfo
import net.rsprot.protocol.game.outgoing.info.util.BuildArea
import net.rsprot.protocol.game.outgoing.info.npcinfo.NpcAvatarRepository
import net.rsprot.protocol.internal.game.outgoing.info.CoordGrid

// The protocol thread publishes one player snapshot, then workers own disjoint viewers.
internal object Batch {
    const val SLOTS = 2048
    const val HEADER = 11
    private const val WORDS = SLOTS / 64
    private val changes = LongArray(1 + 8 * WORDS)
    private val changeInput = MemorySegment.ofArray(changes)
    // One scratch area per shard. A phase barrier separates all writers
    // from the protocol thread that recycles buffers and reads statistics.
    class Scratch {
        val result = IntArray(HEADER + 2 * SLOTS)
        val output = MemorySegment.ofArray(result)
        val bits = Bits()
        val npcBits = NpcBits()
        val retained = RetainedNpcs()
        var lastIds: ShortArray? = null
        var lastZone: Zones.Zone? = null
        val seen = IntArray(65536)
        val membership = MemorySegment.ofArray(seen)
        var epoch = 0
        var visibility = LongArray(0)
        var players = 0L
        var npcs = 0L
        var buffers = 0L
        var masks = 0L
        var passes = 0L
        var overflows = 0L
        val free = ArrayDeque<ByteBuf>()

        fun startSet() {
            if (epoch == Int.MAX_VALUE) {
                seen.fill(0)
                epoch = 0
            }
            epoch++
        }
        fun mark(id: Int) { seen[id] = epoch }
        fun contains(id: Int) = seen[id] == epoch
    }
    private val shards = Array(ViewerWorker.count) { Scratch() }
    val scratch get() = shards[ViewerWorker.index]
    private val playerData = IntArray(4 * SLOTS)
    private val lowWidths = ByteArray(SLOTS)
    private val lowCodes = IntArray(SLOTS)
    val lib = SymbolLookup.libraryLookup(Path.of("target/aot/Visibility.so").toAbsolutePath(), Arena.global())
    private val linker = Linker.nativeLinker()
    private val forced = System.getProperty("engine") == "GPU"
    private val automatic = System.getProperty("engine") == "Auto"
    val gpuPlayers get() = forced || (automatic && GpuBatch.usePlayers)
    val gpuNpcs get() = forced || (automatic && GpuBatch.useNpcs)
    private val mode = when (System.getProperty("engine")) {
        "Scalar" -> 0
        "IspcSharp", "GPU", "Auto" -> 1
        else -> error("Expected a native benchmark engine")
    }
    // The optional control trial holds player SIMD on while varying only NPCs.
    private val npcMode = if (java.lang.Boolean.getBoolean("scalarNpcs")) 0 else mode
    // Flat primitive arrays are pinned only for the duration of each call.
    private val players = linker.downcallHandle(lib.find("plan_players").orElseThrow(),
        FunctionDescriptor.of(JAVA_INT, ADDRESS, ADDRESS, ADDRESS, ADDRESS, ADDRESS, ADDRESS, ADDRESS, JAVA_INT),
        Linker.Option.critical(true))
    private val rebuild = linker.downcallHandle(lib.find("rebuild").orElseThrow(),
        FunctionDescriptor.of(JAVA_INT, ADDRESS, ADDRESS, ADDRESS, ADDRESS, JAVA_INT), Linker.Option.critical(true))
    private val npcs = linker.downcallHandle(lib.find("npcs").orElseThrow(),
        FunctionDescriptor.of(JAVA_INT, ADDRESS, ADDRESS, ADDRESS, JAVA_INT), Linker.Option.critical(true))
    private val packer = linker.downcallHandle(lib.find("pack").orElseThrow(),
        FunctionDescriptor.of(JAVA_INT, ADDRESS, ADDRESS, ADDRESS, JAVA_INT, JAVA_INT, JAVA_INT), Linker.Option.critical(true))
    private val playerInput = MemorySegment.ofArray(playerData)
    var rootOnly = true
    val playerCalls get() = shards.sumOf { it.players }
    val npcCalls get() = shards.sumOf { it.npcs }

    init {
        val lanes = linker.downcallHandle(lib.find("lanes").orElseThrow(), FunctionDescriptor.of(JAVA_INT))
            .invokeExact() as Int
        check(lanes > 1)
        System.err.println("IspcSharp lanes=$lanes player SIMD=$mode NPC SIMD=$npcMode")
    }

    // Only the recycler can transfer its last reference. The benchmark
    // consumes packets synchronously but the previous tick may still be live.
    private var nextShard = 0
    fun recycle(buffer: ByteBuf): Boolean {
        val free = shards[nextShard].free
        nextShard = (nextShard + 1) % shards.size
        if (free.size >= SLOTS / shards.size || buffer.refCnt() != 1) return false
        free.addLast(buffer)
        return true
    }

    fun acquire(allocator: ByteBufAllocator, size: Int): ByteBuf {
        val local = scratch
        val buffer = local.free.removeLastOrNull() ?: return allocator.buffer(size, size)
        if (buffer.alloc() !== allocator || buffer.capacity() != size || buffer.maxCapacity() != size) {
            buffer.release()
            return allocator.buffer(size, size)
        }
        local.buffers++
        return buffer.clear()
    }

    fun drain() {
        if (forced || automatic) GpuBatch.close()
        for (local in shards) while (local.free.isNotEmpty()) local.free.removeLast().release()
        val buffers = shards.sumOf { it.buffers }
        val masks = shards.sumOf { it.masks }
        val passes = shards.sumOf { it.passes }
        check(buffers > 0 && masks > 0)
        if (playerCalls != 0L) {
            check(shards.all { it.players > 0 && it.npcs > 0 })
            check(Zones.built in 1..npcCalls)
        }
        System.err.println("Workers=${shards.size} buffers=$buffers masks=$masks native passes=$passes " +
            "overflows=${shards.sumOf { it.overflows }} retained=${shards.sumOf { it.retained.hits }} zone snapshots=${Zones.built}")
    }

    fun pack(input: MemorySegment, lengths: MemorySegment, output: MemorySegment,
             count: Int, boundary: Int, npc: Boolean): Int {
        val bytes = packer.invokeExact(input, lengths, output, count, boundary, if (npc) (npcMode or 2) else mode) as Int
        check(bytes >= 0)
        scratch.passes++
        return bytes
    }

    fun beginPlayers() {
        if (gpuPlayers) GpuBatch.beginPlayers()
        rootOnly = true
        changes[0]++
        changes.fill(0, 1, 1 + WORDS)
        changes.fill(Long.MAX_VALUE, 1 + WORDS, 1 + 2 * WORDS)
        changes.fill(Long.MIN_VALUE, 1 + 2 * WORDS, 1 + 3 * WORDS)
        changes.fill(0L, 1 + 3 * WORDS, 1 + 4 * WORDS)
        for (axis in 4..6 step 2) {
            changes.fill(Long.MAX_VALUE, 1 + axis * WORDS, 1 + (axis + 1) * WORDS)
            changes.fill(Long.MIN_VALUE, 1 + (axis + 1) * WORDS, 1 + (axis + 2) * WORDS)
        }
    }

    fun snapshot(i: Int, info: PlayerInfo?, world: Int, movement: UnsafeLongBackedBitBuf?) {
        val avatar = info?.avatar
        if (world != 0) rootOnly = false
        val x = avatar?.currentCoord?.x ?: 0
        val z = avatar?.currentCoord?.z ?: 0
        val level = if (avatar == null || avatar.hidden) -1 else avatar.currentCoord.level
        val priority = if (avatar?.priority == AvatarPriority.NORMAL) 1 else 0
        if (x != playerData[i] || z != playerData[SLOTS + i] ||
            level != playerData[2 * SLOTS + i] || priority != playerData[3 * SLOTS + i]) {
            val word = 1 + (i ushr 6)
            changes[word] = changes[word] or (1L shl (i and 63))
            changes[word + WORDS] = minOf(changes[word + WORDS], x.toLong())
            changes[word + 2 * WORDS] = maxOf(changes[word + 2 * WORDS], x.toLong())
        }
        playerData[i] = x
        playerData[SLOTS + i] = z
        playerData[2 * SLOTS + i] = level
        playerData[3 * SLOTS + i] = priority
        val word = 1 + (i ushr 6)
        changes[word + 4 * WORDS] = minOf(changes[word + 4 * WORDS], x.toLong())
        changes[word + 5 * WORDS] = maxOf(changes[word + 5 * WORDS], x.toLong())
        changes[word + 6 * WORDS] = minOf(changes[word + 6 * WORDS], z.toLong())
        changes[word + 7 * WORDS] = maxOf(changes[word + 7 * WORDS], z.toLong())
        if (movement != null) {
            changes[word + 3 * WORDS] = changes[word + 3 * WORDS] or (1L shl (i and 63))
            val width = movement.readableBits()
            check(width in 1..31)
            lowWidths[i] = (width + 1).toByte()
            lowCodes[i] = (1 shl width) or movement.gBitsLong(movement.readerIndex(), width).toInt()
        }
    }

    fun dispatchPlayers() {
        if (gpuPlayers && rootOnly) GpuBatch.players(playerData)
    }

    fun lowMovement(output: Bits, index: Int) {
        output.pBits(lowWidths[index].toInt(), lowCodes[index])
    }

    private fun header(center: CoordGrid, area: BuildArea, radius: Int, extra: Int, count: Int, id: Int) {
        val result = scratch.result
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

    fun plan(info: PlayerInfo, area: BuildArea, members: LongArray, count: Int, stationary: ByteArray, priority: LongArray, state: LongArray) {
        val a = info.avatar
        header(a.currentCoord, area, a.resizeRange, a.preferredResizeRange, count, info.localIndex)
        val local = scratch
        local.visibility = state
        val n = players.invokeExact(playerInput, local.output, MemorySegment.ofArray(members),
            MemorySegment.ofArray(stationary), MemorySegment.ofArray(priority), MemorySegment.ofArray(state),
            changeInput, if (gpuPlayers) 2 else mode) as Int
        check(n == count)
        local.players++
    }

    fun visible(index: Int) = scratch.visibility[index ushr 6] and (1L shl (index and 63)) != 0L

    fun rebuild(flags: ByteArray, members: LongArray, low: ShortArray, high: ShortArray): Int =
        rebuild.invokeExact(MemorySegment.ofArray(flags), MemorySegment.ofArray(members),
            MemorySegment.ofArray(low), MemorySegment.ofArray(high), mode) as Int

    fun zone(center: CoordGrid, area: BuildArea, radius: Int, ids: ShortArray,
             repository: NpcAvatarRepository, capacity: Int, normalFlag: Int, viewer: Int, cursor: Int): Zones.Zone {
        val local = scratch
        val last = local.lastZone
        val zone = if (last != null && ids === local.lastIds && last.tick == Zones.tick) last else {
            Zones.snapshot(ids, repository).also {
                local.lastIds = ids
                local.lastZone = it
            }
        }
        // Only an empty normal-priority selector can accept the preselected slots.
        val cap = if (!zone.specific && zone.commonPriority and normalFlag != 0) capacity else 0
        header(center, area, radius, cap, zone.count, local.epoch)
        val selection = if (gpuNpcs) 2 + GpuBatch.offset(viewer, zone, cursor) else npcMode
        val count = npcs.invokeExact(zone.input, local.output, local.membership, selection) as Int
        check(count == zone.count)
        if (local.result[8] > 0) local.overflows++
        local.npcs++
        return zone
    }
}

// Each shard may independently encode the same avatar. Post-update runs
// after all writers have finished and invalidates every shard's copy.
internal class MaskCache {
    private val entries = Array(ViewerWorker.count) { MaskEntry() }
    fun reset() { for (entry in entries) entry.reset() }
    fun copyTo(out: ByteBuf, flag: Int) = entries[ViewerWorker.index].copyTo(out, flag)
    fun remember(out: ByteBuf, start: Int, flag: Int) = entries[ViewerWorker.index].remember(out, start, flag)
}

private class MaskEntry {
    private var bytes = ByteArray(0)
    private var size = 0
    private var key = -1

    fun reset() { key = -1 }

    fun copyTo(out: ByteBuf, flag: Int): Boolean {
        if (key != flag) return false
        out.writeBytes(bytes, 0, size)
        Batch.scratch.masks++
        return true
    }

    fun remember(out: ByteBuf, start: Int, flag: Int) {
        size = out.writerIndex() - start
        if (bytes.size < size) bytes = ByteArray(size)
        out.getBytes(start, bytes, 0, size)
        key = flag
    }
}
