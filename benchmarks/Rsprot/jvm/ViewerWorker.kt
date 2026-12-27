package bench

import net.rsprot.protocol.game.outgoing.info.worker.ProtocolWorker
import java.util.concurrent.Callable
import java.util.concurrent.Executors

// The stock and accelerated JVMs use exactly this ProtocolWorker. Each
// protocol phase joins before the next phase can read its results.
object ViewerWorker : ProtocolWorker, AutoCloseable {
    val count = System.getProperty("workers", "1").toInt().also { require(it in 1..64) }
    private val current = ThreadLocal.withInitial { 0 }
    val index: Int get() = if (count == 1) 0 else current.get()
    private val pool = if (count == 1) null else Executors.newFixedThreadPool(count) { task ->
        Thread(task, "viewer-worker").apply { isDaemon = true }
    }

    override fun execute(callables: List<Callable<Unit>>) {
        if (pool == null) {
            for (task in callables) task.call()
            return
        }
        val groups = List(count) { shard ->
            Callable {
                current.set(shard)
                val start = callables.size * shard / count
                val end = callables.size * (shard + 1) / count
                for (i in start until end) callables[i].call()
            }
        }
        for (job in pool.invokeAll(groups)) job.get()
    }

    override fun close() { pool?.shutdown() }
}

// The harness also compiles against stock RSProt, without the overlay.
interface BackendSelector {
    val usePlayers: Boolean
    val useNpcs: Boolean
    fun observe(players: Long, npcs: Long)
    fun forceForParity(players: Boolean, npcs: Boolean)
}
