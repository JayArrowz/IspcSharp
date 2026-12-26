import bench.ViewerWorker
import net.rsprot.protocol.game.outgoing.info.npcinfo.NpcInfo
import java.io.DataOutputStream
import java.io.File

// Untimed differential trace against the published desktop codec. Exercise
// the wire-format boundaries and observer exceptions absent in the main runs.
fun main(args: Array<String>) {
    val w = World(16, "mixed", true)
    val npcs = w.protocols.npcInfoProtocol
    val types = intArrayOf(0, 4095, 4096, 16383, 16384, 131071, 131072, 16777215)
    val clocks = intArrayOf(0, 1, 262143, 262144, 524287, 524288, 1048575, 1048576, -1, Int.MIN_VALUE)
    val extra = Array(40) { i ->
        w.factory.alloc(65534 - i, types[i % types.size], 0, 3197 + i % 8, 3197 + i % 7,
            spawnCycle = clocks[i % clocks.size], direction = i % 8, specific = i == 1)
    }
    npcs[2].setSpecific(extra[1])
    npcs[3].setZoneSearchRadius(5)
    npcs[4].setPriorityCaps(NpcInfo.ROOT_WORLD, 40, 10)
    npcs[5].allocateWorld(1500)
    npcs[5].allocateWorld(7)
    DataOutputStream(File(args.single()).outputStream().buffered()).use { out ->
        repeat(10) { tick ->
            when (tick) {
                1 -> npcs[5].destroyWorld(7)
                2 -> {
                    npcs[5].destroyWorld(1500)
                    npcs[2].clearSpecific(extra[1])
                    for (i in extra.indices) extra[i].teleport(0, 3197 + i % 8, 3197 + i % 7, i % 2 == 0)
                }
                3 -> npcs[3].onReconnect()
                4 -> npcs[2].setSpecific(extra[1])
                5 -> npcs[1].setZoneSearchRadius(-1)
                6 -> npcs[1].setZoneSearchRadius(3)
                7 -> extra[2].setInaccessible(true)
                8 -> extra[2].setInaccessible(false)
            }
            val hits = extra[0].extendedInfo
            hits.setSequence(808, 0)
            hits.addHitMark(65536 + 1, 1, 2, 5)
            hits.addHitMark(65536 + 6, -1, 3, 9)
            hits.addHitMark(65536 + 4, 1, -1, 11)
            w.players(-1, null)
            w.npcs(-1, out)
            w.lists(out)
            for (id in intArrayOf(7, 1500)) {
                if (npcs[5].getHighResolutionIndicesOrNull(id) == null) continue
                val packet = checkNotNull(npcs[5].internalPacketResult(id).getOrNull())
                out.writeShort(packet.content().readableBytes())
                packet.content().readBytes(out, packet.content().readableBytes())
                packet.consume()
                packet.release()
            }
        }
    }
    ViewerWorker.close()
}
