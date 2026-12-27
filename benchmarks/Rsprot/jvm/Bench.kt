import io.netty.buffer.ByteBuf
import io.netty.buffer.Unpooled
import io.netty.buffer.PooledByteBufAllocator
import io.netty.buffer.UnpooledByteBufAllocator
import net.rsprot.compression.HuffmanCodec
import net.rsprot.compression.provider.DefaultHuffmanCodecProvider
import net.rsprot.protocol.common.client.OldSchoolClientType
import net.rsprot.protocol.game.outgoing.codec.npcinfo.DesktopLowResolutionChangeEncoder
import net.rsprot.protocol.game.outgoing.codec.npcinfo.extendedinfo.writer.NpcAvatarExtendedInfoDesktopWriter
import net.rsprot.protocol.game.outgoing.codec.playerinfo.extendedinfo.writer.PlayerAvatarExtendedInfoDesktopWriter
import net.rsprot.protocol.game.outgoing.codec.worldentity.DesktopWorldEntityResolutionChangeEncoder
import net.rsprot.protocol.game.outgoing.codec.worldentity.extendedinfo.WorldEntityAvatarExtendedInfoDesktopWriter
import net.rsprot.protocol.game.outgoing.info.InfoProtocols
import net.rsprot.protocol.game.outgoing.info.filter.DefaultExtendedInfoFilter
import net.rsprot.protocol.game.outgoing.info.npcinfo.*
import net.rsprot.protocol.game.outgoing.info.playerinfo.*
import bench.ViewerWorker
import net.rsprot.protocol.game.outgoing.info.worldentityinfo.*
import net.rsprot.protocol.internal.client.ClientTypeMap
import net.rsprot.protocol.internal.game.outgoing.info.util.ZoneIndexStorage
import java.io.DataOutputStream
import java.io.File

// The desktop codecs require a Huffman provider. SAY uses null-terminated ASCII here.
internal class World(val size: Int, scenario: String, pooled: Boolean) {
    private val churn = scenario == "churn"
    private val resize = scenario == "resize"
    // In the stress case every actor moves and sends overhead text.
    // Cover all 80 NPC rooms while keeping seven full player crowds.
    private val full = scenario == "full"
    private val packed = scenario == "packed" || full
    private val crowded = resize || packed
    private val npcWidth = if (crowded) 125 else size * 5
    val protocols: InfoProtocols
    val factory: NpcAvatarFactory
    init {
        val alloc = if (pooled) PooledByteBufAllocator.DEFAULT else UnpooledByteBufAllocator.DEFAULT
        val worker = ViewerWorker
        val huffman = DefaultHuffmanCodecProvider(HuffmanCodec.create(Unpooled.wrappedBuffer(ByteArray(256) { 8 })))
        val storage = ZoneIndexStorage(ZoneIndexStorage.NPC_CAPACITY)
        val supplier = DeferredNpcInfoProtocolSupplier()
        factory = NpcAvatarFactory(alloc, DefaultExtendedInfoFilter(), listOf(NpcAvatarExtendedInfoDesktopWriter()),
            huffman, storage, supplier)
        val npcCodec = ClientTypeMap.of(listOf(DesktopLowResolutionChangeEncoder()), OldSchoolClientType.COUNT) { it.clientType }
        val npc = NpcInfoProtocol(alloc, npcCodec, factory, { _, e -> throw e }, worker, storage)
        supplier.supply(npc)
        val zones = ZoneIndexStorage(ZoneIndexStorage.WORLDENTITY_CAPACITY)
        val worlds = WorldEntityProtocol(alloc, exceptionHandler = { _, e -> throw e },
            factory = WorldEntityAvatarFactory(alloc, zones, listOf(WorldEntityAvatarExtendedInfoDesktopWriter()), huffman),
            resolutionChangeEncoders = ClientTypeMap.of(listOf(DesktopWorldEntityResolutionChangeEncoder()),
                OldSchoolClientType.COUNT) { it.clientType }, zoneIndexStorage = zones)
        val player = PlayerInfoProtocol(alloc, worker, PlayerAvatarFactory(alloc, DefaultExtendedInfoFilter(),
            listOf(PlayerAvatarExtendedInfoDesktopWriter()), huffman))
        protocols = InfoProtocols(player, npc, worlds)
    }

    private fun x(i: Int, width: Int) = 3200 + i / width * 32 + i % 6
    private fun z(i: Int) = 3200 + i % 8
    // Room centres stay 32 tiles apart. A 14x14 grid fits in the default
    // view even when walking or running, then forces automatic range changes.
    // Spread the final 208 viewers round-robin over the remaining 73 rooms.
    private fun room(i: Int) = if (full && i >= 7 * size) 7 + (i - 7 * size) % 73 else i / size
    private fun fullNeighbours(i: Int) =
        if (i < 7 * size) size - 1 else (i - 7 * size) / 73 + (viewers.lastIndex - i) / 73
    private fun playerX(i: Int) = 3200 + room(i) * 32 + if (resize) i % size % 14 else i % 6
    private fun playerZ(i: Int) = if (resize) 3200 + i % size / 14 % 14 else z(i)
    private val viewers = Array(2000) { i ->
        protocols.alloc(i + 1, OldSchoolClientType.DESKTOP).apply {
            updateRootCoord(0, playerX(i), playerZ(i))
            updateRootBuildAreaCenteredOnPlayer(playerX(i), playerZ(i))
            if (packed) playerInfo.avatar.setPreferredPlayerCountLimit(size + 1)
            if (resize && i % 41 == 0) playerInfo.avatar.setHighPriority()
            val login = Unpooled.buffer(5000)
            playerInfo.handleAbsolutePlayerPositions(login)
            login.release()
        }
    }
    private val npcs = Array(10000) { i -> factory.alloc(i, 100, 0, x(i, npcWidth), z(i)) }

    init {
        if (resize) for ((i, viewer) in viewers.withIndex()) {
            val target = i / size * size + (i % size + 97) % size
            viewer.playerInfo.setHighPriority(viewers[target].playerInfo.avatar)
        }
    }

    fun checkLists() {
        for ((i, viewer) in viewers.withIndex()) {
            val high = viewer.playerInfo.getHighResolutionIndices()
            val local = viewer.npcInfo.getHighResolutionIndices(NpcInfo.ROOT_WORLD)
            val base = i / size * size
            if (full && i >= 7 * size) {
                check(i + 1 in high && high.size == 1 + fullNeighbours(i)) { "player $i in room ${room(i)}: $high" }
                check(high.all { room(it - 1) == room(i) })
            } else if (resize) {
                check(viewer.playerInfo.avatar.getResizeRange() < 15 && i + 1 in high)
            } else {
                check(high.size == minOf(size, viewers.size - base) &&
                    high.indices.all { high[it] == base + it + 1 }) { "player $i: $high" }
            }
            check(local.size == npcWidth && local.indices.all { local[it] == room(i) * npcWidth + it }) { "npc $i: $local" }
        }
    }

    // Validate list order as well as payloads. Keep this outside timed code.
    fun lists(out: DataOutputStream) {
        var peakNpcs = 0
        var minOthers = viewers.size
        var maxOthers = 0
        var totalOthers = 0
        var minRange = 15
        var maxRange = 0
        for ((i, viewer) in viewers.withIndex()) {
            val players = viewer.playerInfo.getHighResolutionIndices()
            val local = viewer.npcInfo.getHighResolutionIndices(NpcInfo.ROOT_WORLD)
            peakNpcs = maxOf(peakNpcs, local.size)
            if (crowded) {
                val others = players.size - 1
                check(i + 1 in players)
                if (full) {
                    check(local.size == npcWidth && local.indices.all { local[it] == room(i) * npcWidth + it })
                    check(others == fullNeighbours(i))
                } else if (packed) check(others == minOf(size, viewers.size - i / size * size) - 1)
                minOthers = minOf(minOthers, others)
                maxOthers = maxOf(maxOthers, others)
                totalOthers += others
                val radius = viewer.playerInfo.avatar.getResizeRange()
                minRange = minOf(minRange, radius)
                maxRange = maxOf(maxRange, radius)
                out.writeByte(radius)
            }
            out.writeShort(players.size)
            for (index in players) out.writeShort(index)
            out.writeShort(local.size)
            for (index in local) out.writeShort(index)
        }
        if (crowded) {
            if (resize) check(minRange < 15)
            if (packed) check(maxOthers == 255 && minRange == 15)
            println("density,$minOthers,$totalOthers,$maxOthers,$minRange,$maxRange")
        }
        if (churn) check(peakNpcs == 149) { "NPC cap not exercised: $peakNpcs" }
    }

    private fun record(dump: DataOutputStream?, buf: ByteBuf): Int {
        val n = buf.readableBytes()
        if (dump != null) {
            dump.writeShort(n)
            buf.getBytes(buf.readerIndex(), dump, n)
        }
        return n
    }

    fun players(t: Int, dump: DataOutputStream?): Int {
        for (i in viewers.indices) {
            val dx = if (t >= 0 && (full || i % 2 == 0) && t % 2 == 0) 1 else 0
            if (crowded && t >= 0) {
                val avatar = viewers[i].playerInfo.avatar
                // A rotating sixteenth changes rooms in the adaptive case.
                val shift = if (resize && i % 16 == t) 32 else 0
                val dest = playerX(i) + shift + if (dx != 0 && i % 4 == 0) 2 else dx
                viewers[i].updateRootCoord(0, dest, playerZ(i))
                if (resize) viewers[i].updateRootBuildAreaCenteredOnPlayer(dest, playerZ(i))
                val blocks = avatar.extendedInfo
                if (i % 4 == t % 4) blocks.setColour(0, t + 1)
                if (i % 2 == t % 2) blocks.setSequence(808 + t, 0)
                if (i % 8 == (t + 1) % 8) {
                    val target = i / size * size + (i % size + 1) % minOf(size, viewers.size - i / size * size)
                    blocks.addHitMark(target + 1, 1, 2, 3, 5 + t)
                }
            } else if (churn && t >= 0) {
                val avatar = viewers[i].playerInfo.avatar
                val away = i % 8 == t
                val tile = x(i, size) + dx + if (away) 32 else 0
                // Some transitions also change the coarse region and/or plane.
                val dest = if (away && i % 32 < 8) tile + 8192 else tile
                val level = if (i % 32 == t + 8) 1 else 0
                viewers[i].updateRootCoord(level, dest, z(i))
                viewers[i].updateRootBuildAreaCenteredOnPlayer(dest, z(i))
                avatar.hidden = i % 64 == t + 16
                val blocks = avatar.extendedInfo
                if (i % 2 == t % 2) blocks.setColour(0, t + 1)
                if (i % 4 == t % 4) {
                    blocks.setSequence(808 + t, 0)
                    blocks.addHitMark((i + 1) % viewers.size + 1, 1, 2, 3, 5 + t)
                }
            } else {
                viewers[i].updateRootCoord(0, (if (full) playerX(i) else x(i, size)) + dx, z(i))
            }
            if (t >= 0 && (full || i % 8 == t % 8)) viewers[i].playerInfo.avatar.extendedInfo.setSay("hi")
        }
        protocols.playerInfoProtocol.update()
        var bytes = 0
        for (viewer in viewers) {
            val packet = checkNotNull(viewer.playerInfo.internalPacketResult().getOrNull())
            bytes += record(dump, packet.content())
            packet.consume()
            packet.release()
        }
        return bytes
    }

    fun npcs(t: Int, dump: DataOutputStream?): Int {
        if (t >= 0) {
            if (churn) {
                val width = size * 5
                for ((i, npc) in npcs.withIndex()) {
                    val mobile = i / width % 2 == 0 && i % width < 64
                    if (mobile) {
                        // 32 of 125 NPCs change zones in each direction per pair.
                        val shift = if (i % 2 == t % 2) 32 else 0
                        npc.teleport(0, x(i, width) + shift, z(i), true)
                    } else if (i % 2 == 0) {
                        npc.walk(if (t % 2 == 0) 1 else -1, 0)
                    }
                    if (i % 4 == t % 4) {
                        npc.extendedInfo.setSequence(808 + t, 0)
                        npc.extendedInfo.addHitMark(i % viewers.size + 1, 1, 2, 3 + t)
                    }
                }
            } else {
                for (i in npcs.indices step (if (full) 1 else 2)) npcs[i].walk(if (t % 2 == 0) 1 else -1, 0)
            }
            val speakers = if (full) npcs.indices else (t % 8 until npcs.size step 8)
            for (i in speakers) npcs[i].extendedInfo.setSay("hi")
        }
        protocols.npcInfoProtocol.update()
        var bytes = 0
        for (viewer in viewers) {
            val packet = checkNotNull(viewer.npcInfo.internalPacketResult(NpcInfo.ROOT_WORLD).getOrNull())
            bytes += record(dump, packet.content())
            packet.consume()
            packet.release()
        }
        return bytes
    }
}

fun main(args: Array<String>) {
    val (group, scenario, dir, warm, ticks) = args
    val engine = System.getProperty("engine", "RSProt")
    val fair = System.getProperty("engine") != null
    val churn = scenario == "churn"
    val w = World(group.toInt(), scenario, fair)
    repeat(5) { w.players(-1, null); w.npcs(-1, null) }
    w.checkLists()
    fun phase(i: Int) = if (scenario == "idle") -1 else i % 8
    DataOutputStream(File(dir, "$group-$scenario.bin").outputStream().buffered()).use { out ->
        repeat(16) { i ->
            val dump = if (i < 8) null else out
            w.players(phase(i), dump)
            w.npcs(phase(i), dump)
            if (fair && dump != null) w.lists(dump)
        }
    }
    if (!churn && scenario != "resize") w.checkLists()
    val rows = StringBuilder()
    // Observe compilation outside the per-stage timers. Keep the same
    // warm-up length for all engines because resize has state across ticks.
    val compiler = java.lang.management.ManagementFactory.getCompilationMXBean()
        ?.takeIf { it.isCompilationTimeMonitoringSupported }
    val warmCount = warm.toInt()
    var sampleStart = 0L
    var compileStart = 0L
    var compileTail = 0L
    val auto = if (engine == "Auto") Class.forName("bench.GpuBatch").getField("INSTANCE").get(null)
        as bench.BackendSelector else null
    var playerCycle = 0L
    var npcCycle = 0L
    repeat(warmCount + ticks.toInt()) { i ->
        if (i == maxOf(0, warmCount - 32)) compileTail = compiler?.totalCompilationTime ?: 0L
        if (i == warmCount) {
            compileStart = compiler?.totalCompilationTime ?: 0L
            sampleStart = System.nanoTime()
        }
        val t = phase(i)
        val start = System.nanoTime()
        val p = w.players(t, null)
        val mid = System.nanoTime()
        val n = w.npcs(t, null)
        val end = System.nanoTime()
        if (auto != null && i < warmCount) {
            playerCycle += mid - start
            npcCycle += end - mid
            if (i % 8 == 7) {
                auto.observe(playerCycle, npcCycle)
                playerCycle = 0L
                npcCycle = 0L
            }
        }
        if (i >= warm.toInt()) rows.appendLine("$engine,$group,$scenario,$i,${mid-start},${end-mid},$p,$n")
    }
    val elapsedMs = (System.nanoTime() - sampleStart) / 1_000_000
    if (auto != null) println("selection,${auto.usePlayers},${auto.useNpcs}")
    if (compiler != null) {
        val measuredMs = compiler.totalCompilationTime - compileStart
        println("compilation,$warmCount,${compileStart - compileTail},$measuredMs,$elapsedMs")
    }
    if (fair) {
        DataOutputStream(File(dir, "$group-$scenario-end.bin").outputStream().buffered()).use { out ->
            repeat(8) { i ->
                val t = phase(warm.toInt() + ticks.toInt() + i)
                w.players(t, out)
                w.npcs(t, out)
                w.lists(out)
            }
        }
        if (engine != "RSProt") {
            val batch = Class.forName("bench.Batch")
            val instance = batch.getField("INSTANCE").get(null)
            val calls = batch.getMethod("getPlayerCalls").invoke(instance) as Long
            val zones = batch.getMethod("getNpcCalls").invoke(instance) as Long
            val expected = 2000L * (29 + warm.toInt() + ticks.toInt())
            check(calls == expected && zones > 0) { "Missing native calls: $calls / $zones" }
            batch.getMethod("drain").invoke(instance)
            System.err.println("$engine player calls=$calls NPC zones=$zones")
        }
    }
    ViewerWorker.close()
    print(rows)
}
