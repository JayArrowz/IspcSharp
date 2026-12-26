import bench.Batch;
import bench.MaskCache;
import bench.ViewerWorker;
import io.netty.buffer.PooledByteBufAllocator;
import kotlin.Unit;

import java.util.ArrayList;
import java.util.concurrent.Callable;
import java.util.concurrent.CyclicBarrier;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicIntegerArray;

// Give every shard a different byte pattern for the same avatar and flag.
// Force simultaneous access to expose accidentally shared scratch or cache state.
class WorkerTest {
    static void check(boolean condition) {
        if (!condition) throw new AssertionError();
    }

    public static void main(String[] args) {
        try (var worker = ViewerWorker.INSTANCE) {
            int workers = worker.getCount();
            check(workers == 4);
            var batch = Batch.INSTANCE;
            var allocator = PooledByteBufAllocator.DEFAULT;
            var mask = new MaskCache();
            var barrier = new CyclicBarrier(workers);
            for (int i = 0; i < workers; i++) {
                check(batch.recycle(allocator.buffer(40_000, 40_000)));
            }
            var jobs = new ArrayList<Callable<Unit>>();
            for (int i = 0; i < workers; i++) {
                int id = i;
                jobs.add(() -> {
                    check(worker.getIndex() == id);
                    var local = batch.getScratch();
                    var buffer = batch.acquire(allocator, 40_000);
                    try {
                        local.startSet();
                        local.mark(id);
                        buffer.writeInt(100 + id);
                        mask.remember(buffer, 0, 7);
                        barrier.await(10, TimeUnit.SECONDS);
                        for (int j = 0; j < workers; j++) check(local.contains(j) == (j == id));
                        buffer.clear();
                        check(mask.copyTo(buffer, 7) && buffer.readInt() == 100 + id);
                    } finally {
                        buffer.release();
                    }
                    return Unit.INSTANCE;
                });
            }
            worker.execute(jobs);
            mask.reset();
            jobs.clear();
            var visits = new AtomicIntegerArray(2039);
            for (int i = 0; i < visits.length(); i++) {
                int viewer = i;
                jobs.add(() -> {
                    int id = worker.getIndex();
                    check(viewer >= visits.length() * id / workers);
                    check(viewer < visits.length() * (id + 1) / workers);
                    check(!mask.copyTo(io.netty.buffer.Unpooled.EMPTY_BUFFER, 7));
                    visits.incrementAndGet(viewer);
                    return Unit.INSTANCE;
                });
            }
            worker.execute(jobs);
            for (int i = 0; i < visits.length(); i++) check(visits.get(i) == 1);
            batch.drain();
        }
        System.out.println("Parallel partitions and cache isolation passed");
    }
}
