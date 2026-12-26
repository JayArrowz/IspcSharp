# RSProt player and NPC updates in crowds

This benchmark runs **2,000 player sessions and 10,000 NPCs** through RSProt revision 243 on one synchronous worker. It measures player and NPC time separately. The accelerated builds use IspcSharp and .NET NativeAOT alongside the actual RSProt state, priority rules, filters, desktop codecs, Netty buffers and packet lifecycle.

**RSProt** is the unmodified library. **Scalar** and **IspcSharp** share the same Kotlin integration and C# kernels. Only IspcSharp enables the vector paths. Compare those two to isolate the SIMD gain.

## How many players can a viewer see?

RSProt counts the viewer in the high-resolution list. Its default target is **250 including self**. When the preceding count reaches that target, the viewer's range shrinks by one tile per update down to zero. After enough quieter ticks RSProt tries to expand it again. Density, movement and priority exceptions let the list exceed 255 other players. This is a result about RSProt's server-side list. The benchmark does not test client rendering.

The pinned [Maven sources](https://repo.maven.apache.org/maven2/net/rsprot/osrs-243-model/1.0.0-ALPHA-20261211/osrs-243-model-1.0.0-ALPHA-20261211-sources.jar) contain the implementation in `PlayerAvatar.resize`. See also [the resizing code on GitHub](https://github.com/blurite/rsprot/blob/accd0e79f8cc1970fc0e886233563d0e665c87a5/protocol/osrs-243/osrs-243-model/src/main/kotlin/net/rsprot/protocol/game/outgoing/info/playerinfo/PlayerAvatar.kt#L282-L306).

- **Packed** holds 255 other players in view for 1,792 viewers in seven full rooms. The remaining 208 viewers see 207 others. This test deliberately sets the preferred count to 257 so the default resizing policy cannot lower the load.
- **Resize** starts five rooms with 400 players each, leaving the default target and radius unchanged. A rotating sixteenth moves 32 tiles east each tick, returning on the next tick. Each viewer prioritises one other player, and every 41st avatar gets global priority.

The [untimed captures](results/density.csv) show the following counts over 32 snapshots per scenario, covering all 2,000 viewers. Minima and maxima describe the captured ticks only.

| Case | Minimum others | Mean others | Maximum others | Observed radius |
|---|---:|---:|---:|---:|
| Packed | 207 | 250.01 | 255 | 15 |
| Resize | 9 | 225.17 | 372 | 4–11 |

These workloads produced **9.31–9.34 MB** of player payload per timed tick in packed rooms and **11.30–13.50 MB** with resizing, summed across all viewers. The mixed trace produced 38–42 kB per tick. Sizes exclude network framing.

Both tests include walking, running, animation changes on half the players, appearance changes on a quarter, overhead speech on an eighth and observer-dependent hits on another eighth. The 10,000 NPCs stay active in groups of 125 spread across 80 zones. Only the groups near players contribute local NPC payloads. The churn case below separately exercises the 149-NPC local limit.

## Crowded results

Times are milliseconds per world tick. Players, NPCs and combined times are medians. Combined median and nearest-rank p95 use the sum within each tick.

| Players per room / NPCs | Activity | Engine | Players | NPCs | Combined | Combined p95 |
|---|---|---|---:|---:|---:|---:|
| 256 / 125 | packed | RSProt | 80.276 | 30.793 | 111.254 | 137.407 |
| 256 / 125 | packed | Scalar | 43.693 | 18.655 | 61.729 | 70.939 |
| 256 / 125 | packed | IspcSharp | 28.415 | 16.137 | 44.924 | 58.815 |
| 400 / 125 | resize | RSProt | 98.977 | 34.333 | 133.452 | 175.215 |
| 400 / 125 | resize | Scalar | 68.208 | 20.242 | 89.248 | 95.251 |
| 400 / 125 | resize | IspcSharp | 49.931 | 19.704 | 69.967 | 80.040 |

IspcSharp was **2.48× faster than stock in packed rooms** and **1.91× faster with resizing**. Enabling SIMD reduced combined time by 27.2% and 21.6% respectively relative to scalar. Most of that gain came from player updates. With resizing, NPC time differed by only 0.54 ms.

## Implementation

| Area | Implementation |
|---|---|
| Resized views | [Visibility.cs](native/Visibility.cs) expands the observer's priority bits, combines them with global priority and selects each lane's radius. It checks plane, Chebyshev distance and build-area bounds in the same loop. The equal-range fast path remains available. |
| Nearby players | The native planner runs before the two high-resolution passes. They reuse its visibility decisions after RSProt's self, hidden, logout and reallocation checks. The planner preserves both low-resolution skip passes and wire order. |
| Movement | [The Kotlin overlay](bridge/attach.py) combines the update bit, extended-info bit and ordinary high-resolution player movement into one write. Large teleports use a separate movement write. |
| Masks | [MaskCache](bridge/Batch.kt) copies a complete desktop mask from the first real encoding of an avatar that tick. It checks the effective flags after filtering, appearance bookkeeping and chat tracking. It only accepts combinations of player SAY, sequence, appearance, move speed and face flags, or NPC SAY and sequence. Observer-specific hits, health bars and tinting use RSProt's writer. The key expires in post-update. |
| Packet buffers | The recycler transfers its last reference to a bounded queue. Acquisition checks the allocator and capacity and clears the indices. The original timeout path remains for outstanding references. The benchmark drains the spare queue at shutdown. |

The single-worker queue holds at most 2,048 spare 40,000-byte buffers, about 78 MiB of logical capacity, plus allocator overhead. This exchanges memory for fewer allocations. The shared scratch arrays, queue and mask caches require the synchronous worker used here. Multiple concurrent protocol workers would require separate scratch storage and coordination of mask publication and buffer ownership.

## Mixed and churn workloads

**Mixed** has 15 other players and 80 NPCs nearby, with walking and overhead text. **Churn** starts at 24 other players and 125 NPCs. It adds teleports across regions and planes, hidden avatars, appearance changes, hits, animations and NPC group transfers. The busiest NPC zones reach 157 candidates for 149 slots.

| Initial neighbours / NPCs | Activity | Engine | Players | NPCs | Combined | Combined p95 |
|---|---|---|---:|---:|---:|---:|
| 15 / 80 | mixed | RSProt | 50.135 | 21.846 | 72.031 | 78.308 |
| 15 / 80 | mixed | Scalar | 24.047 | 14.431 | 38.597 | 41.986 |
| 15 / 80 | mixed | IspcSharp | 7.211 | 14.855 | 22.044 | 24.924 |
| 24 / 125 | churn | RSProt | 73.049 | 48.989 | 122.521 | 139.315 |
| 24 / 125 | churn | Scalar | 52.337 | 36.366 | 88.849 | 104.627 |
| 24 / 125 | churn | IspcSharp | 33.360 | 32.233 | 65.829 | 74.624 |

The mixed rows use [96 warm-up ticks](results/mixed-long.csv) because the JVM was still warming up after 32 ticks. In the [shorter run](results/updated.csv), the combined SIMD median was 42.72 ms, above scalar's 39.21 ms. The other three workloads used 32 warm-up ticks.

## Validation and timing

[Bench.kt](jvm/Bench.kt) drives a deterministic eight-tick input sequence. The adaptive range is stateful and can vary across repeats. Before warm-up and after timing, each JVM captures eight consecutive ticks of length-prefixed payloads and ordered high-resolution lists for every viewer. Crowd captures also store the individual view radii. The runners require byte-for-byte equality with stock, check timed player and NPC byte totals for every tick and check that the native calls actually ran.

[Native checks](bridge/test_native.py) cover visibility, priority exceptions, skip planning, list rebuilding, range boundaries, stale NPC membership, unsigned IDs and vector tails. [CacheTest.java](bridge/CacheTest.java) holds a packet across a recycle cycle, verifies its bytes, releases it and checks reuse. It also tests buffer capacity changes, forced expiry, mask keys, copying and invalidation.

Both suites used a Ryzen 9 5900X pinned to logical CPU 4, eight AVX2 lanes, JBR 25.0.3, a 1–2 GiB heap, Maven 3.9.11, .NET SDK 11.0.100 and NativeAOT 10.0.10. Each case ran in two fresh JVMs per engine in opposite orders. Packed, resize and churn pool 48 timed ticks per JVM for 96 samples per row. Mixed pools 96 timed ticks per JVM for 192 samples per row. Two forks give limited evidence about variation on other machines.

All captures matched across engines and both forks. The timers include movement and mask submission, batch preparation, foreign calls, protocol work, packet consumption and release. They exclude login, captures, game logic, network framing and transport, and a separate world-entity tick. Exact capture parity covers these traces. Other clients, layouts, masks and multi-world behaviour need separate verification.

## Reproduce

Use Linux x64, JDK 25, Maven 3.9, Python 3, curl, the .NET 11 SDK and .NET 10 NativeAOT prerequisites. The initial build needs Maven Central and NuGet. Choose an available logical CPU for pinning.

```sh
# From benchmarks/Rsprot
./build.sh
CPU=4 WARM=32 TICKS=48 RUNS=2 ./compare.sh --no-build
CPU=4 python3 crowds.py
CPU=4 MIXED_ONLY=1 WARM=96 TICKS=96 RUNS=2 RESULT_SUFFIX=-long ./compare.sh --no-build
```

The [crowd runner](crowds.py) and [mixed and churn runner](compare.sh) accept `WARM`, `TICKS` and `RUNS`. To check the [crowded samples](results/crowds.csv), [mixed and churn samples](results/updated.csv) and [longer mixed samples](results/mixed-long.csv) with Python alone, run the following commands.

```sh
python3 summarize.py results/crowds.csv 2 48
python3 summarize.py results/updated.csv 2 48
python3 summarize.py results/mixed-long.csv 2 96 --mixed-only
```
