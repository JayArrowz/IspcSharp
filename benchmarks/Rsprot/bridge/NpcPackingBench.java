import bench.Bits;
import io.netty.buffer.ByteBuf;
import io.netty.buffer.Unpooled;
import kotlin.Unit;

import java.util.Arrays;
import java.util.Random;

// Compare two layouts for the same unaligned batch of revision 243 additions.
// Includes filling the descriptor arrays, the native call and the packet copy.
class NpcPackingBench {
    private static final int COUNT = 149;
    private static final int REPEATS = 30_000;
    private final Bits writer = new Bits(true);
    private final ByteBuf packet = Unpooled.buffer(1024);
    private final int[] index = new int[COUNT], type = new int[COUNT], flags = new int[COUNT];
    private final int[] dx = new int[COUNT], dz = new int[COUNT];

    NpcPackingBench() {
        Random rng = new Random(243);
        for (int i = 0; i < COUNT; i++) {
            index[i] = rng.nextInt(65535);
            type[i] = rng.nextInt(4096);
            flags[i] = rng.nextInt(32);
            dx[i] = rng.nextInt(64);
            dz[i] = rng.nextInt(64);
        }
    }

    private void encode(boolean compact) {
        writer.pass(packet.clear(), bits -> {
            bits.pBits(11, 7);
            for (int i = 0; i < COUNT; i++) {
                if (compact) {
                    bits.pBits(16, index[i]);
                    bits.pBits(32, (type[i] << 18) | (flags[i] << 13) | (dx[i] << 7) | dz[i]);
                } else {
                    bits.pBits(18, index[i] << 2);
                    bits.pBits(17, (type[i] << 5) | flags[i]);
                    bits.pBits(13, (dx[i] << 7) | dz[i]);
                }
            }
            return Unit.INSTANCE;
        });
    }

    private long measure(boolean compact) {
        long start = System.nanoTime();
        for (int i = 0; i < REPEATS; i++) encode(compact);
        return System.nanoTime() - start;
    }

    private void run() {
        encode(false);
        byte[] reference = new byte[(11 + COUNT * 48 + 7) / 8];
        if (packet.readableBytes() != reference.length) throw new AssertionError("size");
        packet.readBytes(reference);
        encode(true);
        if (packet.readableBytes() != reference.length) throw new AssertionError("size");
        for (int i = 0; i < reference.length; i++)
            if (packet.getByte(i) != reference[i]) throw new AssertionError("byte " + i);

        long[][] samples = new long[2][15];
        for (int trial = -3; trial < samples[0].length; trial++) {
            for (int position = 0; position < 2; position++) {
                int layout = (trial + position) & 1;
                long elapsed = measure(layout == 1);
                if (trial >= 0) samples[layout][trial] = elapsed;
            }
        }
        for (int layout = 0; layout < 2; layout++) {
            Arrays.sort(samples[layout]);
            System.out.printf(java.util.Locale.ROOT, "%s %s %.1f ns/batch%n",
                    System.getProperty("engine"), layout == 0 ? "18/17/13" : "16/32",
                    samples[layout][7] / (double) REPEATS);
        }
    }

    public static void main(String[] args) {
        var bench = new NpcPackingBench();
        try {
            bench.run();
        } finally {
            bench.packet.release();
        }
    }
}
