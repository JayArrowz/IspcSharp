package bench

import io.netty.buffer.ByteBuf
import io.netty.buffer.Unpooled
import java.lang.foreign.Linker
import java.lang.foreign.FunctionDescriptor
import java.lang.foreign.MemorySegment
import java.lang.foreign.ValueLayout.*
import net.rsprot.protocol.internal.game.outgoing.info.CoordGrid
import net.rsprot.protocol.game.outgoing.info.npcinfo.NpcAvatar

// Only the protocol thread mutates actors in the fixture. Setters coalesce into
// one mapped record per changed actor. No heap snapshot or per-viewer zone lists.
internal object Resident {
    const val VIEWERS = 2000
    const val NPCS = 10000
    // Match the two regions in packet.glsl. Reading counts and lists in
    // viewer order no longer touches a fresh 40 KiB row for every header.
    private const val HEADER = 1024L
    private const val STRIDE = 40064L
    private const val PAYLOAD = HEADER * VIEWERS
    val joint = System.getProperty("engine") == "Resident"
    private val call = Linker.nativeLinker().downcallHandle(Batch.lib.find("resident").orElseThrow(),
        FunctionDescriptor.of(ADDRESS, JAVA_INT, JAVA_INT, JAVA_INT))
    private fun address(op: Int, a: Int = 0, b: Int = 0): MemorySegment {
        val ptr = call.invokeExact(op, a, b) as MemorySegment
        check(ptr.address() != 0L) { "Resident operation $op failed" }
        return ptr
    }

    private class Changes(val capacity: Int, val phase: Int) {
        private val slots = IntArray(capacity)
        private val stamp = IntArray(capacity)
        private val flags = IntArray(capacity)
        private val hits = IntArray(capacity)
        private var epoch = 0
        private var memory = MemorySegment.NULL
        var size = 0
            private set

        fun close() { memory = MemorySegment.NULL }

        fun begin() {
            size = 0
            if (++epoch == 0) {
                stamp.fill(0)
                epoch = 1
            }
            // A mapped allocation stays at a fixed address until close().
            if (memory.address() == 0L) memory = address(phase).reinterpret(capacity * 32L)
        }

        fun put(id: Int, flag: Int, field: Int, value: Int) {
            if (stamp[id] != epoch) {
                stamp[id] = epoch
                slots[id] = size++
                flags[id] = flag
                hits[id] = 0
                memory.setAtIndex(JAVA_LONG, slots[id] * 4L, (flag.toLong() shl 32) or id.toLong())
            } else if ((flags[id] or flag) != flags[id]) {
                flags[id] = flags[id] or flag
                memory.setAtIndex(JAVA_INT, slots[id] * 8L + 1, flags[id])
            }
            // Keep read/modify/write on the heap. Never read back mapped input.
            val offset = slots[id] * 8L
            val merged = when (flag) {
                16 -> (hits[id] and -256) or (value and 255)
                128 -> (hits[id] and 255) or value
                else -> value
            }
            if (field == 6) hits[id] = merged
            memory.setAtIndex(JAVA_INT, offset + field, merged)
        }
    }

    private class Rows {
        var memory = MemorySegment.NULL
        private val views = arrayOfNulls<ByteBuf>(VIEWERS)
        fun checkIdle() {
            for (v in views) if (v != null) check(v.refCnt() == 1) { "A packet is still in flight" }
        }
        fun bind(segment: MemorySegment) {
            if (memory.address() == segment.address()) return
            check(memory.address() == 0L)
            memory = segment.reinterpret(PAYLOAD + STRIDE * VIEWERS)
            for (i in views.indices) {
                val view = memory.asSlice(PAYLOAD + i * STRIDE, 40000).asByteBuffer()
                views[i] = Unpooled.wrappedBuffer(view).asReadOnly()
            }
        }
        fun packet(id: Int): ByteBuf {
            val length = memory.get(JAVA_INT, (id - 1) * HEADER)
            check(length in 0..40000) { "Packet capacity exceeded for viewer $id" }
            return checkNotNull(views[id - 1]).setIndex(0, length).retain()
        }
        fun members(id: Int, target: ShortArray): Int {
            val at = (id - 1) * HEADER
            val n = memory.get(JAVA_INT, at + 4)
            check(n in 0..508 && n <= target.size)
            MemorySegment.copy(memory, JAVA_SHORT, at + 8, target, 0, n)
            return n
        }
        fun close() {
            checkIdle()
            for (view in views) view?.release()
            views.fill(null)
            memory = MemorySegment.NULL
        }
    }

    private val changes = arrayOf(Changes(2048, 0), Changes(NPCS, 1))
    private val rows = Array(2) { Rows() }
    private var ready = false
    fun open() {
        changes.forEach { it.begin() }
        ready = true
    }
    fun player(id: Int, coord: CoordGrid) {
        if (ready) changes[0].put(id, 1, 2, coord.x or (coord.z shl 14) or (coord.level shl 28))
    }
    fun hide(id: Int, hidden: Boolean) {
        if (ready) changes[0].put(id, 2, 3, if (hidden) 1 else 0)
    }
    fun seedPlayer(id: Int, coord: CoordGrid, normal: Boolean, priorityId: Int, radius: Int) {
        player(id, coord)
        changes[0].put(id, 4, 3, (priorityId shl 8) or (if (normal) 1 else 2))
        range(id, radius)
    }
    fun range(id: Int, radius: Int) = changes[0].put(id, 8, 7, radius)
    fun npc(a: NpcAvatar, teleport: Boolean, initial: Boolean = false) {
        if (!ready) return
        val d = a.details
        val c = d.currentCoord
        check(!d.specific && !d.inaccessible && d.id in 0..4095 && d.spawnCycle == 0)
        changes[1].put(d.index, if (teleport) 3 else 1, 2, c.x or (c.z shl 14) or (c.level shl 28))
        if (initial) {
            changes[1].put(d.index, 4, 3, (d.id shl 8) or (d.direction and 7))
            changes[1].put(d.index, 4, 7, d.renderDistance)
        }
    }
    fun colour(id: Int, slot: Int, value: Int) {
        check(slot == 0)
        changes[0].put(id, 16, 6, value)
    }
    fun sequence(phase: Int, id: Int, value: Int, delay: Int) {
        changes[phase].put(id, 32, 4, (delay shl 16) or (value and 65535))
    }
    fun say(phase: Int, id: Int, text: String) {
        check(text.length == 2 && text[0].code in 1..127 && text[1].code in 1..127)
        changes[phase].put(id, 64, 5, text[0].code or (text[1].code shl 8))
    }
    fun hit(phase: Int, id: Int, source: Int, self: Int, other: Int, value: Int, delay: Int, limit: Int) {
        check(source < 65536 && self in 0..127 && other in 0..127 && value in 0..127 && delay == 0 && limit == 4)
        changes[phase].put(id, 128, 6, (self shl 8) or (other shl 16) or (value shl 24))
    }

    fun submit(phase: Int) {
        if (joint && phase == 1) return
        rows[phase].checkIdle()
        if (joint) rows[1].checkIdle()
        val ptr = address(if (joint) 4 else phase + 2, changes[0].size, changes[1].size)
        rows[phase].bind(ptr)
        if (joint) rows[1].bind(address(5))
    }

    fun next(phase: Int) {
        if (phase == 0) return
        changes[0].begin()
        changes[phase].begin()
    }
    fun packet(phase: Int, id: Int) = rows[phase].packet(id)
    fun members(phase: Int, id: Int, target: ShortArray) = rows[phase].members(id, target)
    fun close() {
        rows.forEach { it.close() }
        changes.forEach { it.close() }
        ready = false
        val ptr = call.invokeExact(-1, 0, 0) as MemorySegment
        check(ptr.address() == 0L)
    }
}
