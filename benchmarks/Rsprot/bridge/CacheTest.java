import bench.Batch;
import bench.Bits;
import kotlin.Unit;
import bench.MaskCache;
import io.netty.buffer.ByteBuf;
import io.netty.buffer.PooledByteBufAllocator;
import net.rsprot.protocol.game.outgoing.info.ByteBufRecycler;

// Run against the compiled Kotlin overlay. Hold one packet past the next
// cycle to check that reuse waits for the consumer to release its reference.
class CacheTest {
    static void check(boolean condition) {
        if (!condition) throw new AssertionError();
    }

    static void checkPassBoundary() {
        // The same writer crosses the native threshold and must start
        // each pass on a fresh byte, including after a partial last byte.
        Bits writer = new Bits();
        ByteBuf packet = PooledByteBufAllocator.DEFAULT.buffer();
        try {
            for (int count : new int[]{31, 32, 33, 1, 0, 97}) {
                // Independent alignment on either side of the native threshold.
                packet.clear();
                writer.high(packet, (bits, first) -> {
                    if (first) bits.pBits(3, 5);
                    else for (int i = 0; i < count; i++) bits.pBits(8, i);
                    return Unit.INSTANCE;
                });
                check(packet.readableBytes() == count + 1 && packet.readUnsignedByte() == 0xa0);
                for (int i = 0; i < count; i++) check(packet.readUnsignedByte() == i);

                int start = packet.writerIndex();
                writer.pass(packet, bits -> {
                    for (int i = 0; i < count; i++) {
                        if (i % 3 == 0) bits.movement(3, 2, 0L);
                        else bits.pBits(5, i);
                    }
                    return Unit.INSTANCE;
                });
                StringBuilder expected = new StringBuilder();
                for (int i = 0; i < count; i++) {
                    if (i % 3 == 0) expected.append("1100");
                    else expected.append(Integer.toBinaryString(32 | (i & 31)).substring(1));
                }
                while (expected.length() % 8 != 0) expected.append('0');
                check(packet.writerIndex() == start + expected.length() / 8);
                for (int i = 0; i < expected.length(); i += 8) {
                    check(packet.getUnsignedByte(start + i / 8) == Integer.parseInt(expected.substring(i, i + 8), 2));
                }
            }
        } finally {
            packet.release();
        }
    }

    // Recreate the bit string independently, including the 33-bit large
    // teleport and empty passes on both sides of the native threshold.
    static void checkHighMovement() {
        Bits writer = new Bits();
        ByteBuf packet = PooledByteBufAllocator.DEFAULT.buffer();
        int[] widths = {2, 5, 6, 15, 30, 31, 32, 33};
        try {
            for (int firstCount : new int[]{0, 1, 17, 33, 255}) {
                for (int secondCount : new int[]{0, 4, 16, 80}) {
                    StringBuilder expected = new StringBuilder();
                    writer.high(packet.clear(), (bits, first) -> {
                        int size = first ? firstCount : secondCount;
                        for (int i = 0; i < size; i++) {
                            int prefix = 2 + (i & 1);
                            int width = widths[i % widths.length];
                            long code = (0x1fffffffeL - i) & ((1L << width) - 1);
                            bits.movement(prefix, width, code);
                            expected.append(Integer.toBinaryString(prefix));
                            expected.append(Long.toBinaryString((1L << width) | code).substring(1));
                        }
                        while (expected.length() % 8 != 0) expected.append('0');
                        return Unit.INSTANCE;
                    });
                    check(packet.readableBytes() * 8 == expected.length());
                    for (int i = 0; i < expected.length(); i += 8) {
                        check(packet.readUnsignedByte() == Integer.parseInt(expected.substring(i, i + 8), 2));
                    }
                }
            }
        } finally {
            packet.release();
        }
    }

    public static void main(String[] args) {
        checkPassBoundary();
        checkHighMovement();
        var allocator = PooledByteBufAllocator.DEFAULT;
        var recycler = new ByteBufRecycler(50);
        var batch = Batch.INSTANCE;
        ByteBuf held = batch.acquire(allocator, 40_000);
        held.writeInt(123);
        recycler.add(held);
        recycler.cycle();
        ByteBuf next = batch.acquire(allocator, 40_000);
        check(next != held && held.refCnt() == 2);
        next.writeInt(456);
        check(held.getInt(0) == 123);
        held.release();
        recycler.cycle();
        ByteBuf reused = batch.acquire(allocator, 40_000);
        check(reused == held && reused.refCnt() == 1 && reused.writerIndex() == 0);

        var mask = new MaskCache();
        next.writeInt(789);
        mask.remember(next, 4, 5);
        next.setInt(4, 0);
        check(!mask.copyTo(reused, 6) && reused.writerIndex() == 0);
        check(mask.copyTo(reused, 5) && reused.readInt() == 789);
        mask.reset();
        check(!mask.copyTo(reused, 5) && !reused.isReadable());

        next.release();
        recycler.add(reused);
        reused.release();
        recycler.cycle();
        // A different capacity must bypass the spare and release its reference.
        ByteBuf small = batch.acquire(allocator, 200);
        check(small.capacity() == 200 && small.maxCapacity() == 200);
        recycler.add(small);
        small.release();
        recycler.cycle();
        batch.drain();
        check(small.refCnt() == 0);

        // RSProt's timeout rule still applies if a consumer never releases.
        ByteBufRecycler expiring = new ByteBufRecycler(1);
        ByteBuf late = batch.acquire(allocator, 40_000);
        expiring.add(late);
        expiring.cycle();
        check(late.refCnt() == 2);
        expiring.cycle();
        check(late.refCnt() == 0);
        System.out.println("Packet ownership and mask cache checks passed");
    }
}
