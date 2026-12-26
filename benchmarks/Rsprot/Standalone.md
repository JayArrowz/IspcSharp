# Standalone C# subset benchmark

The JVM harness calls the published [RSProt revision 243 desktop library](https://repo.maven.apache.org/maven2/net/rsprot/osrs-243-desktop/1.0.0-ALPHA-20261211/). The C# harness implements the subset of the protocol exercised by these workloads. It runs the same packet writer twice, changing only visibility filtering between scalar C# and IspcSharp.

## Scope

The [integrated benchmark](README.md) runs RSProt's general update protocols, including observer tracking, priority selection, cache management and Netty packet allocation and release. The C# implementation reuses buffers and specialises in stable membership on one plane, one occupied NPC zone per viewport, contiguous IDs and identical SAY payloads. It folds unchanged low-resolution player slots into a single skip run. Use this experiment to compare visibility filters under these assumptions.

## Workload and checks

- The world contains 125 groups of 16 players and 80 NPCs, or 80 groups of 25 players and 125 NPCs. Group origins are 32 tiles apart. Each group fits within an eight-tile zone. Reported neighbour counts exclude the viewer.
- Idle actors stand still. In mixed ticks, half the players and NPCs walk east and west on alternate ticks. A rotating eighth of each population sends the overhead text `hi` every tick. The sequence repeats after eight ticks.
- The JVM harness initialises login coordinates and establishes local lists before measurement. It checks membership and ordering for every viewer. Each C# path compares the lengths and bytes of 32,000 payloads per scenario against RSProt across eight ticks before timing. The summary also checks aggregate player and NPC bytes for each measured phase.
- Both C# paths scan all 2,000 players per viewer and search neighbouring NPC zones. The SIMD path tests eight coordinate pairs per vector on this machine. Fully visible batches store consecutive indices directly. Mixed batches enumerate the matching lanes in order. Mask handling and bit writing remain scalar.
- Timing includes submitting movement and SAY updates, computing each protocol and reading packet lengths. RSProt also consumes and releases its packets. Reference capture, byte comparison, login, network transport, packet framing, game logic and world entity updates are outside the timed region. The workload does not exercise appearance changes, hits, teleports or local-list churn.

## Reproduce

Use JDK 25, Maven 3.9, Python 3, the .NET 11 SDK and .NET 10 runtime. The first build requires Maven Central and NuGet access. From this directory run the following on Linux, selecting an available CPU, or omit CPU to allow normal scheduling.

```sh
CPU=4 ./run.sh
```

By default the script runs two fresh JVMs and two fresh .NET processes per scenario with 192 warm-up and 160 timed ticks per path. RSProt runs with `-Xbatch`, a synchronous protocol worker, the unpooled Netty allocator and a 1–2 GiB Java heap. The .NET run uses Release with tiered compilation disabled. Use `RUNS`, `WARM` and `TICKS` to change the sample counts.

The runner writes reference packets and the per-tick CSV to the ignored target directory. Use `python3 summarize.py target/results.csv` to regenerate the table. The benchmark is independent of the main solution and adds no JVM dependencies to the library.
