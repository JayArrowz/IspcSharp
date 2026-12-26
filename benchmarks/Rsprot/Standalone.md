# Earlier standalone C# subset benchmark

The JVM harness calls the published [RSProt revision 243 desktop library](https://repo.maven.apache.org/maven2/net/rsprot/osrs-243-desktop/1.0.0-ALPHA-20261211/). The C# harness implements the subset of the protocol exercised by these workloads. It runs the same packet writer twice, changing only visibility filtering between scalar C# and IspcSharp.

## Results

Times in milliseconds per world tick across all 2,000 viewers on a Ryzen 9 5900X, pinned to logical CPU 4. The first three timing columns are medians. Combined times use the sum within each tick before calculating percentiles.

| Other players / NPCs | Activity | Engine | Players | NPCs | Combined | Combined p95 |
|---|---|---|---:|---:|---:|---:|
| 15 / 80 | idle | RSProt | 46.124 | 19.285 | 65.703 | 86.861 |
| 15 / 80 | idle | Scalar | 2.999 | 0.423 | 3.417 | 3.459 |
| 15 / 80 | idle | IspcSharp | 0.821 | 0.286 | 1.108 | 1.157 |
| 15 / 80 | mixed | RSProt | 45.810 | 19.738 | 65.773 | 88.964 |
| 15 / 80 | mixed | Scalar | 2.903 | 0.485 | 3.386 | 3.606 |
| 15 / 80 | mixed | IspcSharp | 0.864 | 0.349 | 1.213 | 1.246 |
| 24 / 125 | mixed | RSProt | 43.779 | 28.547 | 72.776 | 107.861 |
| 24 / 125 | mixed | Scalar | 3.016 | 0.707 | 3.726 | 3.764 |
| 24 / 125 | mixed | IspcSharp | 0.978 | 0.517 | 1.499 | 1.569 |

With 15 other players and 80 NPCs visible in the mixed scenario, SIMD improved player throughput by **3.36×** and NPC throughput by **1.39×** against the same C# implementation. The combined gain was **2.79×**. The NPC zone index already excludes most candidates, leaving less work for SIMD.

The gap between RSProt and C# also reflects differences in scope, layout, buffer management and runtime. RSProt runs its general update protocols, including observer tracking, priority selection, cache management and Netty packet allocation and release. The C# implementation reuses buffers and specialises in stable membership on one plane, one occupied NPC zone per viewport, contiguous IDs and identical SAY payloads. It folds unchanged low-resolution player slots into a single skip run. These measurements cannot predict the speedup of a complete RSProt port.

## Workload and checks

- The world contains 125 groups of 16 players and 80 NPCs, or 80 groups of 25 players and 125 NPCs. Group origins are 32 tiles apart. Each group fits within an eight-tile zone. Player counts in the table exclude the viewer.
- Idle actors stand still. In mixed ticks, half the players and NPCs walk east and west on alternate ticks. A rotating eighth of each population sends the overhead text `hi` every tick. The sequence repeats after eight ticks.
- The JVM harness initialises login coordinates and establishes local lists before measurement. It checks membership and ordering for every viewer. Each C# path compares the lengths and bytes of 32,000 payloads per scenario against RSProt across eight ticks before timing. The summary also checks aggregate player and NPC bytes for each measured phase.
- Both C# paths scan all 2,000 players per viewer and search neighbouring NPC zones. The SIMD path tests eight coordinate pairs per vector on this machine. Fully visible batches store consecutive indices directly. Mixed batches enumerate the matching lanes in order. Mask handling and bit writing remain scalar.
- Timing includes submitting movement and SAY updates, computing each protocol and reading packet lengths. RSProt also consumes and releases its packets. Reference capture, byte comparison, login, network transport, packet framing, game logic and world entity updates are outside the timed region. The workload does not exercise appearance changes, hits, teleports or local-list churn.

## Reproduce

Use JDK 25, Maven 3.9, Python 3, the .NET 11 SDK and .NET 10 runtime. The first build requires Maven Central and NuGet access. From this directory run the following on Linux, selecting an available CPU, or omit CPU to allow normal scheduling.

```sh
CPU=4 ./run.sh
```

The recorded run used JBR 25.0.3, Maven 3.9.11, .NET SDK 11.0.100 and runtime 10.0.10. Each scenario used two fresh JVMs and two fresh .NET processes with 96 warm-up and 160 timed ticks per path per process. Measurements pool 320 samples per row. RSProt used a synchronous protocol worker, the unpooled Netty allocator and a 1–2 GiB Java heap. The .NET run used Release with tiered compilation disabled. The recorded runs measured the JVM batches first and then C#. The script interleaves the processes and allows overrides through RUNS, WARM and TICKS.

The runner writes reference packets and the per-tick CSV to the ignored target directory. Use `python3 summarize.py target/results.csv` to regenerate the table. The benchmark is independent of the main solution and adds no JVM dependencies to the library.
