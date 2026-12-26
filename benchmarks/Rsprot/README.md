# RSProt player and NPC updates

**2,000 player sessions and 10,000 NPCs** on one Ryzen 9 5900X. Each comparison uses the same number of protocol workers, the same scheduler and the same CPU affinity for every engine. The baseline is RSProt revision 243 desktop. The accelerated builds reuse its movement decisions, mask writers, priority rules and packet lifecycle. They implement the desktop NPC addition bit layout in a buffered writer.

- **RSProt** uses the unmodified published library.
- **Scalar** uses the Kotlin overlay with scalar C# loops.
- **IspcSharp** enables SIMD in the same overlay and NativeAOT library.

The native kernels reference [IspcSharp `3f18eca`](https://github.com/JayArrowz/IspcSharp/commit/3f18eca0321b41044ad86f6811bffb7d3527a0c3). See the [13 scalar comparisons](../FeatureResults.md#bit-packing-and-lane-operations) for individual library operations. The tables below measure the protocol pipeline, including work shared by the two accelerated engines.

**Player speedups over stock were 3.07–9.59× on one worker and 2.81–10.07× on four workers.** The combined speedups were 3.60–8.47× and 2.68–6.10× respectively. The comparison includes all overlay changes. To estimate the effect of enabling SIMD, compare the Scalar and IspcSharp rows within each workload.

Times are milliseconds per world tick across all viewers. Players, NPCs and Combined are medians. The combined measurement adds player and NPC time within the same tick. Each p95 is the 122nd observation in ascending order (nearest rank), and each speedup divides the corresponding stock median by the row's median for that stage and worker count. Each row pools 128 observations from two fresh JVMs. [Raw timings](results/benchmark.csv) and [compilation counters](results/compilation.csv) are available.

Both charts use the same scale. The dashed line marks stock RSProt at 1× for the same worker count. Each pair shows Scalar above IspcSharp. Longer bars mean faster updates.

## Single thread

![One worker. IspcSharp combined speedups over RSProt are 4.11× packed, 3.60× resize, 8.47× mixed and 4.65× churn.](results/speedup-1.svg)

| Workload | Engine | Players | Player p95 | Player speedup | NPCs | NPC p95 | NPC speedup | Combined | Combined p95 | Combined speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Packed | RSProt | 76.652 | 85.086 | — | 30.275 | 33.901 | — | 106.969 | 118.181 | — |
| Packed | Scalar | 30.272 | 31.599 | 2.53× | 3.707 | 3.943 | 8.17× | 33.952 | 35.653 | 3.15× |
| Packed | IspcSharp | 22.716 | 24.083 | 3.37× | 3.324 | 3.561 | 9.11× | 26.003 | 28.026 | 4.11× |
| Resize | RSProt | 104.446 | 110.036 | — | 33.879 | 34.923 | — | 138.274 | 145.170 | — |
| Resize | Scalar | 43.904 | 54.044 | 2.38× | 5.118 | 5.920 | 6.62× | 49.109 | 61.838 | 2.82× |
| Resize | IspcSharp | 33.989 | 36.449 | 3.07× | 4.414 | 4.694 | 7.67× | 38.437 | 40.973 | 3.60× |
| Mixed | RSProt | 40.622 | 42.715 | — | 20.733 | 21.768 | — | 61.486 | 64.147 | — |
| Mixed | Scalar | 11.016 | 11.652 | 3.69× | 3.492 | 3.843 | 5.94× | 14.488 | 15.592 | 4.24× |
| Mixed | IspcSharp | 4.237 | 4.974 | 9.59× | 3.017 | 3.648 | 6.87× | 7.262 | 8.535 | 8.47× |
| Churn | RSProt | 71.541 | 74.863 | — | 47.933 | 51.052 | — | 119.289 | 125.150 | — |
| Churn | Scalar | 24.902 | 25.481 | 2.87× | 11.826 | 12.514 | 4.05× | 36.756 | 38.143 | 3.25× |
| Churn | IspcSharp | 14.494 | 16.034 | 4.94× | 11.064 | 12.111 | 4.33× | 25.644 | 28.003 | 4.65× |

## Parallel (4 workers)

![Four workers. IspcSharp combined speedups over RSProt are 2.91× packed, 2.89× resize, 6.10× mixed and 2.68× churn.](results/speedup-4.svg)

| Workload | Engine | Players | Player p95 | Player speedup | NPCs | NPC p95 | NPC speedup | Combined | Combined p95 | Combined speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Packed | RSProt | 26.272 | 30.183 | — | 8.595 | 12.550 | — | 34.843 | 40.284 | — |
| Packed | Scalar | 10.811 | 12.487 | 2.43× | 2.657 | 3.798 | 3.23× | 13.522 | 16.129 | 2.58× |
| Packed | IspcSharp | 9.144 | 9.967 | 2.87× | 2.729 | 3.626 | 3.15× | 11.981 | 12.896 | 2.91× |
| Resize | RSProt | 32.203 | 38.255 | — | 9.733 | 12.091 | — | 42.154 | 48.670 | — |
| Resize | Scalar | 14.459 | 16.717 | 2.23× | 3.428 | 4.426 | 2.84× | 17.877 | 20.495 | 2.36× |
| Resize | IspcSharp | 11.477 | 14.071 | 2.81× | 3.167 | 3.753 | 3.07× | 14.590 | 17.005 | 2.89× |
| Mixed | RSProt | 20.463 | 22.369 | — | 7.242 | 8.583 | — | 27.505 | 30.746 | — |
| Mixed | Scalar | 3.699 | 4.222 | 5.53× | 2.611 | 3.595 | 2.77× | 6.406 | 7.476 | 4.29× |
| Mixed | IspcSharp | 2.032 | 2.420 | 10.07× | 2.437 | 3.262 | 2.97× | 4.509 | 5.568 | 6.10× |
| Churn | RSProt | 24.879 | 27.826 | — | 15.005 | 17.250 | — | 39.855 | 44.494 | — |
| Churn | Scalar | 9.896 | 11.415 | 2.51× | 8.025 | 10.461 | 1.87× | 18.036 | 21.337 | 2.21× |
| Churn | IspcSharp | 6.794 | 9.944 | 3.66× | 8.127 | 11.118 | 1.85× | 14.859 | 20.635 | 2.68× |

## What changed for players

The scalar and SIMD overlays use the same world snapshots, masks, buffers and wire order of two high-resolution passes followed by two low-resolution passes. Enabling SIMD on top of the scalar overlay gave 1.29–2.60× player speedups on one worker and 1.18–1.82× on four workers.

1. **Skip quiet groups of 64.** Before high-resolution processing changes the membership list, [Visibility.cs](native/Visibility.cs) intersects the low-resolution membership mask with the visible and moved masks. For a word with no events, two population counts extend the skip runs for the two passes. Runs continue across word boundaries, and the reserved player index zero stays excluded.
2. **Prune visibility and plan sparse events.** [Batch.kt](bridge/Batch.kt) builds horizontal and vertical bounds once per group per tick. A group outside both priority ranges can be cleared even when the viewer moved. Unchanged words reuse cached visibility. Sparse changes update individual bits and dense changes use vector comparisons. Set-bit iteration emits promotions and movements in ascending order within each stationary pass.
3. **Compact both resolution lists.** Uniform groups use contiguous vector stores. In mixed groups, an exclusive prefix sum gives the high-resolution output position. Subtracting that offset from the lane index gives the low-resolution position. Masked stores preserve order in both lists. The scalar control appends in index order.
4. **Pack low-resolution updates directly.** The JVM reads each coarse movement once per tick and stores the prefixed code and its final width. [Bits.kt](bridge/Bits.kt) supplies byte widths and 32-bit values to [the native packer](native/Movement.cs). There is no per-viewer tag scan, prefix conversion or scratch copy of the input fields.
5. **Batch high-resolution movement.** [The Kotlin overlay](bridge/attach.py) reads each avatar's movement bits once during preparation. Observer-specific mask prefixes stay local. For batches of at least 32 fields, the two stationary passes share one native call and one packet copy while retaining separate byte padding. Batches below 32 fields use a JVM accumulator. The desktop NPC path also uses the direct-width writer.

The biggest player speedup was in mixed rooms. On four workers, the median went from 20.463 ms in stock to 3.699 ms in Scalar and 2.032 ms in IspcSharp. Mixed keeps its small movement packets in the JVM. Its player SIMD work is confined to planning and rebuilding the lists. In packed rooms, 1,792 viewers each see 255 other players. The instrumented run spent a median 18.954 ms per tick outside the three native player stages, including mask and packet handling.

IspcSharp had a lower player p95 than both other engines across all eight comparisons. Churn had the widest relative spread on four workers at 6.794 ms median and 9.944 ms p95. Its combined p95 was 20.635 ms, close to Scalar's 21.337 ms.

### Native stage profile

[Separate single-worker runs](diagnostics/README.md) timed individual native calls. Instrumentation adds overhead. These medians describe the cost of the stages inside the diagnostic, separate from the main comparison. The three packing experiments hold every other SIMD setting fixed. Paired calls are the median number of native calls per SIMD tick carrying two nonempty high-resolution passes. Mixed has no native player packing during measurement.

| Workload | SIMD planning ms | SIMD list rebuild ms | Scalar player packing ms | SIMD player packing ms | Paired calls per tick |
|---|---:|---:|---:|---:|---:|
| Packed | 1.242 | 1.878 | 1.039 | 0.619 | 1,000.0 |
| Resize | 2.513 | 3.585 | 2.737 | 1.947 | 1,980.0 |
| Mixed | 0.954 | 1.648 | — | — | 0.0 |
| Churn | 3.451 | 1.873 | 2.376 | 1.453 | 462.5 |

In packed rooms, 32,000 of 64,000 native player packing calls across the 32 SIMD ticks carried two nonempty high-resolution passes. With churn, switching only the native player packer to SIMD reduced its median cost from 2.376 to 1.453 ms. Resize also packed faster, but the full player medians in this diagnostic were within 0.05 ms of each other. Adaptive resizing changes the number of fields between cycles.

## Isolating NPC churn

The [control](npc_control.py) keeps player SIMD enabled and switches only NPC selection and packing. It runs two fresh JVMs per setting in reversed order with 192 warm-up and 64 timed ticks each. Each run checks stock captures and timed byte counts. All times are NPC milliseconds per world tick.

| Workers | NPC path | Fork 1 | Fork 2 | Pooled median |
|---|---|---:|---:|---:|
| [1](results/npc-control-1.csv) | Scalar | 11.656 | 11.789 | 11.704 |
| [1](results/npc-control-1.csv) | IspcSharp | 11.125 | 10.823 | 11.025 |
| [4](results/npc-control.csv) | Scalar | 8.395 | 7.471 | 8.043 |
| [4](results/npc-control.csv) | IspcSharp | 6.580 | 7.508 | 7.224 |

On one worker, enabling NPC SIMD lowered the churn median in both forks. On four workers, the pooled control favoured SIMD (7.224 vs 8.043 ms), but the second fork was nearly even and slightly favoured Scalar. The main four-worker comparison had a small Scalar advantage in both churn (8.025 vs 8.127 ms) and packed rooms (2.657 vs 2.729 ms). These results give no consistent four-worker NPC winner for churn.

In a separate [mixed run](diagnostics/measurements.txt) with one worker and player SIMD held constant, the median native NPC search took 0.162 ms with SIMD versus 0.521 ms with Scalar. Neither path invoked native NPC packing during those ticks. The NPC stage medians were 3.098 and 3.465 ms respectively.

### Packing common NPC additions

A [separate benchmark](bridge/NpcPackingBench.java) sends 149 desktop additions after an 11-bit prefix. It verifies byte equality, then times descriptor preparation, the native call and packet copy. Both layouts produce 896 bytes. Each result is the median of 15 alternating measurements of 30,000 batches after three warm-ups per layout on CPU 4. These times exclude candidate selection and mask work.

| Engine | Three fields (18/17/13) ns | Two fields (16/32) ns | Speedup |
|---|---:|---:|---:|
| Scalar | 989.2 | 659.8 | 1.50× |
| IspcSharp | 1559.0 | 852.1 | 1.83× |

Here the speedup compares layouts within each engine. Scalar was faster than SIMD for both layouts in this isolated test. Both engines use the two-field layout for eligible additions in the full comparison. It saves one descriptor per NPC. The full comparison also covers movement streams whose offsets do not line up on byte boundaries.

## NPC profile

Java Flight Recorder sampled the single-worker IspcSharp path separately from the timed comparison. The profiler used a 2 ms execution sampling period, a 5 s recording delay, 192 warm-up ticks and 144 measured ticks per scenario. The recordings can include startup, warm-up and verification. The [sample counter](npc_samples.py) counts a stack once per matching stage. Stages overlap, and Java execution samples give limited visibility into native calls.

In the [current profile](results/npc-samples.csv), candidate selection accounted for 244 of 554 (44.0%) packed NPC samples and 289 of 1,923 (15.0%) churn samples. Under churn the addition pass accounted for 259 of 1,923 (13.5%) and mask handling for 324 of 1,923 (16.8%). These are inclusive sample shares. Use the matched comparison for elapsed time.

In the single-worker comparison the packed overlay reused 565,728 NPC movement streams out of 570,000 viewer updates (99.3%). Churn reused 7,680 (1.3%). Both counts include setup and verification. Membership changes prevent reuse and force the encoder to handle additions and removals.

## How many players can a viewer see?

RSProt counts the viewer in the high-resolution list. Its default target is **250 including self**. When the preceding count reaches that target, the viewer's range shrinks by one tile per update down to zero. After enough quieter ticks RSProt tries to expand it again. Density, movement and priority exceptions let the list exceed 255 other players. This is a result about RSProt's server-side list. The benchmark does not test client rendering.

The pinned [Maven sources](https://repo.maven.apache.org/maven2/net/rsprot/osrs-243-model/1.0.0-ALPHA-20261211/osrs-243-model-1.0.0-ALPHA-20261211-sources.jar) contain the implementation in `PlayerAvatar.resize`. See also [the resizing code on GitHub](https://github.com/blurite/rsprot/blob/accd0e79f8cc1970fc0e886233563d0e665c87a5/protocol/osrs-243/osrs-243-model/src/main/kotlin/net/rsprot/protocol/game/outgoing/info/playerinfo/PlayerAvatar.kt#L282-L306).

- **Packed** holds 255 other players in view for 1,792 viewers in seven full rooms. The remaining 208 viewers see 207 others. This test deliberately sets the preferred count to 257 so the default resizing policy cannot lower the load.
- **Resize** starts five rooms with 400 players each, leaving the default target and radius unchanged. A rotating sixteenth moves 32 tiles east each tick, returning on the next tick. Each viewer prioritises one other player, and every 41st avatar gets global priority.

The [untimed captures](results/density.csv) show the following counts over 32 snapshots per scenario, covering all 2,000 viewers. Minima and maxima describe the captured ticks only.

| Case | Minimum others | Mean others | Maximum others | Observed radius |
|---|---:|---:|---:|---:|
| Packed | 207 | 250.01 | 255 | 15 |
| Resize | 9 | 221.91 | 372 | 4–11 |

Payload sizes are summed over all viewers per timed tick and exclude network framing.

| Workload | Players | NPCs |
|---|---:|---:|
| Packed | 9.315–9.338 MB | 256.928–264.912 kB |
| Resize | 11.240–13.575 MB | 428.550–435.550 kB |
| Mixed | 38.000–42.000 kB | 166.000–172.000 kB |
| Churn | 2.633–2.636 MB | 1.289–1.291 MB |

Packed and resize include walking, running, animation changes on half the players, appearance changes on a quarter, overhead speech on an eighth and observer-dependent hits on another eighth. The 10,000 NPCs are placed in groups of 125 spread across 80 zones. Only the groups near players contribute local NPC payloads. The churn case below separately exercises the 149-NPC local limit.

**Mixed** has 15 other players and 80 NPCs nearby, with walking and overhead text. **Churn** starts at 24 other players and 125 NPCs. It adds teleports across regions and planes, hidden avatars, appearance changes, hits, animations and NPC group transfers. The busiest NPC zones reach 157 candidates for 149 slots.

## Scheduling, NPCs and masks

- **Viewer scheduling.** [ViewerWorker.kt](jvm/ViewerWorker.kt) implements RSProt's protocol worker interface. One worker runs inline. Four workers split the same ordered task list into four contiguous ranges in a fixed pool. All jobs finish before the next phase starts. Avatar setup, some NPC preparation, packet consumption and recycling stay on the protocol thread. There is no nested worker pool in the native kernels.
- **Active worlds.** [The overlay](bridge/attach.py) maintains a sorted list on world allocation, destruction and reconnect. The compute, observer registration, mask and cleanup phases visit allocated worlds in the same order as the indexed array. Registration still follows all removals.
- **NPC bitstream.** [NpcBits.kt](bridge/NpcBits.kt) packs the count, movement chunks, additions and optional terminator as a single pass through the same writer used by players. The desktop path combines type, jump, mask, direction, coordinate and optional spawn-clock fields. For 12-bit types with small offsets and no spawn clock, the 48-bit addition becomes a 16-bit index followed by a 32-bit word. Two leading zero type bits and a zero clock flag keep the layout identical even when the addition starts mid-byte. Larger types, extended offsets and spawn clocks use the general layout. A different encoder receives the original bit buffer.
- **Retained NPCs.** [RetainedNpcs.kt](bridge/RetainedNpcs.kt) saves the last unchanged root-world movement stream and ordered mask requests per worker for the current tick. Reuse requires an identical ordered prior list, identical current membership, valid viewer movement, no custom NPC filter and the default zero normal-priority soft cap. Additions and removals cannot seed the cache. Every observer still gets separate mask processing and a separate packet buffer.
- **Shared NPC snapshots.** [Zones.kt](bridge/Zones.kt) builds immutable coordinate, plane, distance, priority and index columns once per queried zone array per tick. Workers share the published snapshot and remember the last zone lookup for the tick. With no specific-only NPCs, custom filter or closest-first policy, the priority selector reads the snapshot directly. Each viewer still gets independent filtering, prior membership, priority selection and local ordering. The NPC membership table, packet scratch arrays and movement writer belong to a worker partition. Over 285 ticks including setup and verification, each packed trial with the overlay built 2,280 snapshots for 570,000 zone queries.
- **NPC priority.** When an empty normal-priority selector receives a zone with up to 16 excess candidates and the first slots are all visible, [Visibility.cs](native/Visibility.cs) identifies the earliest replaceable slots. SIMD uses [`Reduce.TopK`](../../src/IspcSharp/Selection.cs) on the replacement scores. Scalar scans for those slots directly. Retained candidates replace newcomers in RSProt order. This ran 262,360 times across 534,405 zone calls per churn trial, including setup and verification. Mixed priorities, observer filters, specific-only NPCs, closest-first ordering and other ineligible cases keep the general selector.
- **Masks and buffers.** The overlay caches observer-independent desktop masks per avatar and partition after filtering and tracking. It computes persistent flags needed on NPC additions once on demand per tick, allowing concurrent first reads. NPC hit masks can share the common variant for non-source observers. Any player who dealt one of the hits uses the original writer, as do health bars and tinting. The phase barrier protects cache invalidation. Only buffers with the recycler's last reference enter a spare queue. Across partitions, the queues retain at most 2,048 buffers of 40,000 bytes, about 78 MiB of logical capacity. There is additional memory per worker for mask entries and scratch arrays. The overlay assumes one world simulation per JVM, with no zone mutation during a protocol phase.

## Validation and timing

[Bench.kt](jvm/Bench.kt) drives a deterministic eight-tick input sequence. The adaptive range is stateful and can vary across repeats. Before warm-up and after timing, each JVM captures eight consecutive ticks of length-prefixed payloads and ordered high-resolution lists for every viewer. Crowd captures also store the individual view radii. The runners require byte-for-byte equality with stock, check timed player and NPC byte totals for every tick and check that the native calls actually ran.

[Native checks](bridge/test_native.py) cover visibility, priority exceptions, skip planning through a 2,047-slot run, list rebuilding, range boundaries, stale NPC membership, unsigned IDs, ordered overflow replacements, hidden candidates, both NPC field layouts and vector tails. [CacheTest.java](bridge/CacheTest.java) holds a packet across a recycle cycle, verifies its bytes, releases it and checks reuse. It also tests buffer capacity changes, forced expiry, mask keys, copying, invalidation, the 32-field transition between JVM and native bit packing, separate padding of paired passes, empty passes and 33-bit teleports.

[NpcCheck.kt](jvm/NpcCheck.kt) adds a ten-tick differential trace against stock. It checks high unsigned NPC indices, all desktop type and spawn-clock widths, both coordinate widths, no-jump teleports, source-specific and hidden hits, specific-only NPCs, changes to world allocation, reconnects, priority caps and visibility transitions. The [test runner](bridge/check_npcs.sh) compares packet bytes and ordered lists from single-worker stock with four-worker Scalar and IspcSharp.

[WorkerTest.java](bridge/WorkerTest.java) exercises concurrent mask writes and NPC membership checks on four partitions, then verifies that an uneven task list visits each viewer exactly once. The native tests compare incremental results with fresh full scans, and compare packed bytes with an independent bit-string writer including vector tails and wide fields.

- Single-thread trials ran on logical CPU 4. Parallel trials ran on CPUs 4, 1, 2 and 3, all distinct physical cores. Each process had the matching JVM active processor count. Trials ran sequentially, with the worker and engine order reversed in the second fork.
- Each fresh JVM runs 192 warm-up ticks and 64 measured ticks. The trace repeats every eight ticks. Equal warm-up lengths preserve the stateful resize history. The two forks give limited evidence about other machines or longer sessions.
- All engines use `-Xbatch` to avoid background JIT compilation competing with the worker. Late synchronous compilation is still charged to the measured tick. [CompilationMXBean counters](results/compilation.csv) show 0–22 ms during the final 32 warm-up ticks and 2–27 ms across the entire 64-tick measurement window. The largest ratio of reported compilation time to elapsed time was 2.42% (7 ms over 289 ms). These JVM counters are diagnostic. The report keeps the full elapsed times. Rows follow trial order, with the second fork reversing engine and worker order.
- The host used eight AVX2 lanes, JBR 25.0.3, a 1–2 GiB heap, Maven 3.9.11, .NET SDK 11.0.100 and NativeAOT 10.0.10.
- The timers include movement and mask submission, snapshots, native calls, scheduling, protocol processing, packet consumption and release. Login, verification, game logic, network framing, sockets and separate world-entity updates are excluded.

All 48 JVM trials in the main comparison passed. Against single-threaded stock, the other five configurations matched **2,560,000 captured packet payloads** in total, plus their ordered lists and the crowd radii. The 3,072 timed samples also matched in aggregate byte counts per tick. The captures cover the tested traces. Other clients, world types, masks and thread schedules need additional validation.

## Reproduce

Use Linux x64, JDK 25, Maven 3.9, Python 3, curl, taskset, the .NET 11 SDK and .NET 10 NativeAOT prerequisites. The initial build needs Maven Central and NuGet. From this directory choose four available logical CPUs on different physical cores. The first CPU is used for the single-thread case.

```sh
./compare.sh --cpus 4,1,2,3 --workers 1 4
```

Use `--no-build` as the first argument to reuse a current build. The [runner](benchmark.py) accepts `--crowds`, `--warm`, `--runs`, `--ticks` and individual worker counts. Generated samples and captures go to `target/benchmark/`. Regenerate the tables from the [committed timings](results/benchmark.csv) with Python alone.

```sh
python3 summarize.py results/benchmark.csv 2 64 --workers 1 4
```

After updating the tables, run `python3 ../charts.py` from this directory to redraw the charts from the published values. The script uses the Python 3.10+ standard library.

To record NPC profiles separately after building, run the following command. [profile.sh](profile.sh) writes the JFR files, stacks and sample counts to `target/profile-1/`. Use a CPU available on the host.

```sh
CPU=4 WORKERS=1 ./profile.sh --npc
```

After the full comparison, reproduce the separate [NPC controls](npc_control.py) with player SIMD enabled in both engines. Run the layout benchmark from the same directory.

```sh
CPU=4 python3 npc_control.py
CPU=4,1,2,3 python3 npc_control.py
for engine in Scalar IspcSharp; do
    taskset -c 4 java --enable-native-access=ALL-UNNAMED -Dworkers=1 -Dengine="$engine" \
        -cp "target/patched:target/classes:$(cat target/cp)" bridge/NpcPackingBench.java
done
```
