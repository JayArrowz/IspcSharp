import bench.ViewerWorker
import java.io.DataOutputStream
import java.io.OutputStream
import java.security.DigestOutputStream
import java.security.MessageDigest
import java.util.HexFormat

// Separate entry point: every byte is consumed, with no hashing in timed trials.
fun main(args: Array<String>) {
    val engine = System.getProperty("engine")
    val w = World(args[0].toInt(), args[1], true)
    val digest = MessageDigest.getInstance("SHA-256")
    DataOutputStream(DigestOutputStream(OutputStream.nullOutputStream(), digest).buffered()).use { out ->
        repeat(5) { w.players(-1, null); w.npcs(-1, null) }
        w.checkLists()
        repeat(16) { w.players(it % 8, null); w.npcs(it % 8, null) }
        val warm = Integer.getInteger("parityWarm", 0)
        repeat(warm) { w.players(it % 8, null); w.npcs(it % 8, null) }
        val selector = if (engine == "Auto") Class.forName("bench.GpuBatch").getField("INSTANCE").get(null)
            as bench.BackendSelector else null
        repeat(64) { i ->
            // Force switches in both directions, including on consecutive ticks.
            if (selector != null) selector.forceForParity(i and 1 != 0, i and 2 != 0)
            val phase = (warm + i) % 8
            w.players(phase, out)
            w.npcs(phase, out)
            w.lists(out)
            out.flush()
            println("parity,$i," + HexFormat.of().formatHex(digest.digest()))
        }
    }
    if (engine != "RSProt") {
        val batch = Class.forName("bench.Batch")
        batch.getMethod("drain").invoke(batch.getField("INSTANCE").get(null))
    }
    ViewerWorker.close()
}
