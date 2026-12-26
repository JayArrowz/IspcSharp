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
import net.rsprot.protocol.game.outgoing.info.worker.DefaultProtocolWorker
import net.rsprot.protocol.game.outgoing.info.worldentityinfo.*
import net.rsprot.protocol.internal.client.ClientTypeMap
import net.rsprot.protocol.internal.game.outgoing.info.util.ZoneIndexStorage
import java.io.DataOutputStream
import java.io.File
import java.util.concurrent.ForkJoinPool

// The desktop codecs require a Huffman provider. SAY uses null-terminated ASCII here.
private class World(val size: Int, val churn: Boolean, pooled: Boolean) {
    val protocols: InfoProtocols
    val factory: NpcAvatarFactory
    init {
        val alloc = if (pooled) PooledByteBufAllocator.DEFAULT else UnpooledByteBufAllocator.DEFAULT
        val worker = DefaultProtocolWorker(Int.MAX_VALUE, ForkJoinPool.commonPool())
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
    private val viewers = Array(2000) { i ->
        protocols.alloc(i + 1, OldSchoolClientType.DESKTOP).apply {
            updateRootCoord(0, x(i, size), z(i))
            updateRootBuildAreaCenteredOnPlayer(x(i, size), z(i))
            val login = Unpooled.buffer(5000)
            playerInfo.handleAbsolutePlayerPositions(login)
            login.release()
        }
    }
    private val npcs = Array(10000) { i -> factory.alloc(i, 100, 0, x(i, size * 5), z(i)) }

    fun checkLists() {
        for ((i, viewer) in viewers.withIndex()) {
            val high = viewer.playerInfo.getHighResolutionIndices()
            val local = viewer.npcInfo.getHighResolutionIndices(NpcInfo.ROOT_WORLD)
            check(high.size == size && high.indices.all { high[it] == i / size * size + it + 1 }) { "player $i: $high" }
            check(local.size == size * 5 && local.indices.all { local[it] == i / size * size * 5 + it }) { "npc $i: $local" }
        }
    }

    // Validate list order as well as payloads. Keep this outside timed code.
    fun lists(out: DataOutputStream) {
        var peakNpcs = 0
        for (viewer in viewers) {
            val players = viewer.playerInfo.getHighResolutionIndices()
            val local = viewer.npcInfo.getHighResolutionIndices(NpcInfo.ROOT_WORLD)
            peakNpcs = maxOf(peakNpcs, local.size)
            out.writeShort(players.size)
            for (index in players) out.writeShort(index)
            out.writeShort(local.size)
            for (index in local) out.writeShort(index)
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
            val dx = if (t >= 0 && i % 2 == 0 && t % 2 == 0) 1 else 0
            if (churn && t >= 0) {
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
                viewers[i].updateRootCoord(0, x(i, size) + dx, z(i))
            }
            if (t >= 0 && i % 8 == t % 8) viewers[i].playerInfo.avatar.extendedInfo.setSay("hi")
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
                for (i in npcs.indices step 2) npcs[i].walk(if (t % 2 == 0) 1 else -1, 0)
            }
            for (i in t % 8 until npcs.size step 8) npcs[i].extendedInfo.setSay("hi")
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
    val w = World(group.toInt(), churn, fair)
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
    if (!churn) w.checkLists()
    val rows = StringBuilder()
    repeat(warm.toInt() + ticks.toInt()) { i ->
        val t = phase(i)
        val start = System.nanoTime()
        val p = w.players(t, null)
        val mid = System.nanoTime()
        val n = w.npcs(t, null)
        val end = System.nanoTime()
        if (i >= warm.toInt()) rows.appendLine("$engine,$group,$scenario,$i,${mid-start},${end-mid},$p,$n")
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
            System.err.println("$engine player calls=$calls NPC zones=$zones")
        }
    }
    print(rows)
}
