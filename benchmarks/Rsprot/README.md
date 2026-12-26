# RSProt player and NPC updates

**2,000 player sessions and 10,000 NPCs** on one Ryzen 9 5900X. Each comparison uses the same number of protocol workers, the same scheduler and the same CPU affinity for every engine. The baseline is RSProt revision 243 desktop. The accelerated builds reuse its movement decisions, mask writers, priority rules and packet lifecycle. They implement the desktop NPC addition bit layout in a buffered writer.

- **RSProt** uses the unmodified published library.
- **Scalar** uses the Kotlin overlay with scalar C# loops.
- **IspcSharp** enables SIMD in the same overlay and NativeAOT library.

The native kernels reference [IspcSharp `3f18eca`](https://github.com/JayArrowz/IspcSharp/commit/3f18eca0321b41044ad86f6811bffb7d3527a0c3). See the [13 scalar comparisons](https://github.com/JayArrowz/IspcSharp/blob/3f18eca/benchmarks/FeatureResults.md#bit-packing-and-lane-operations) for individual library operations. The tables below measure the protocol pipeline, including work shared by the two accelerated engines.

Times are milliseconds per world tick across all viewers. Players, NPCs and combined times are medians. Combined time is the sum within each tick. Both p95 columns use nearest rank. Each speedup divides the stock median by that row’s median for the same stage, workload and worker count.

## Single thread

| Workload | Engine | Players | NPCs | NPC p95 | NPC speedup | Combined | Combined p95 | Combined speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Packed | RSProt | 74.225 | 28.653 | 36.626 | — | 103.593 | 124.959 | — |
| Packed | Scalar | 38.383 | 3.759 | 8.058 | 7.62× | 42.431 | 68.120 | 2.44× |
| Packed | IspcSharp | 25.135 | 3.556 | 6.513 | 8.06× | 29.489 | 56.603 | 3.51× |
| Resize | RSProt | 96.831 | 31.373 | 39.589 | — | 128.807 | 152.844 | — |
| Resize | Scalar | 60.724 | 5.590 | 11.289 | 5.61× | 67.068 | 81.281 | 1.92× |
| Resize | IspcSharp | 40.109 | 4.574 | 8.971 | 6.86× | 45.918 | 55.367 | 2.81× |
| Mixed | RSProt | 44.724 | 19.488 | 22.268 | — | 64.192 | 71.068 | — |
| Mixed | Scalar | 20.372 | 3.909 | 5.710 | 4.99× | 24.472 | 31.495 | 2.62× |
| Mixed | IspcSharp | 15.389 | 6.607 | 9.243 | 2.95× | 22.281 | 26.423 | 2.88× |
| Churn | RSProt | 75.707 | 48.589 | 69.709 | — | 125.659 | 168.524 | — |
| Churn | Scalar | 38.168 | 13.122 | 25.871 | 3.70× | 51.358 | 86.821 | 2.45× |
| Churn | IspcSharp | 25.833 | 13.720 | 28.781 | 3.54× | 39.666 | 83.128 | 3.17× |

## Parallel (4 workers)

| Workload | Engine | Players | NPCs | NPC p95 | NPC speedup | Combined | Combined p95 | Combined speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Packed | RSProt | 28.471 | 10.191 | 14.715 | — | 39.185 | 50.653 | — |
| Packed | Scalar | 13.443 | 3.413 | 4.745 | 2.99× | 17.176 | 21.662 | 2.28× |
| Packed | IspcSharp | 9.879 | 3.190 | 4.862 | 3.19× | 13.561 | 17.988 | 2.89× |
| Resize | RSProt | 35.602 | 10.868 | 16.424 | — | 47.244 | 58.288 | — |
| Resize | Scalar | 18.940 | 3.579 | 5.189 | 3.04× | 22.724 | 28.006 | 2.08× |
| Resize | IspcSharp | 14.216 | 3.460 | 5.587 | 3.14× | 17.992 | 23.034 | 2.63× |
| Mixed | RSProt | 18.834 | 9.243 | 12.548 | — | 28.457 | 36.773 | — |
| Mixed | Scalar | 6.994 | 3.395 | 4.435 | 2.72× | 10.484 | 14.020 | 2.71× |
| Mixed | IspcSharp | 3.437 | 3.302 | 5.112 | 2.80× | 6.909 | 11.156 | 4.12× |
| Churn | RSProt | 26.570 | 16.707 | 23.198 | — | 43.800 | 59.182 | — |
| Churn | Scalar | 13.404 | 8.276 | 11.326 | 2.02× | 21.937 | 28.045 | 2.00× |
| Churn | IspcSharp | 9.091 | 7.409 | 11.362 | 2.25× | 16.898 | 22.408 | 2.59× |

## Interpretation

With one worker, IspcSharp reduced the combined median by a factor of **2.81–3.51×** versus stock across the four scenarios. The NPC stage alone was **2.95–8.06×** faster. With four workers, the corresponding speedups were **2.59–4.12×** combined and **2.25–3.19×** for NPCs.

The stock comparison includes scheduling costs, snapshot and buffer reuse, batched movement encoding, mask caching and SIMD. Compare the Scalar and IspcSharp rows to see how much enabling SIMD changed the same overlay. The timings include JVM and native execution, so a single change in a library kernel cannot explain the full difference.

**Single thread.** The scalar overlay beat IspcSharp on NPC time in mixed (3.909 vs 6.607 ms) and churn (13.122 vs 13.720 ms). IspcSharp had the lowest combined median in all four scenarios. On mixed, the result persisted across both forks. Almost all mixed passes stayed in the JVM or reused a stream. Each accelerated mixed trial made only 4,000 native packing calls across 346,000 viewer updates including setup and verification, and the overflow selector never ran. The packing microbenchmark alone cannot predict that result.

**Four workers.** IspcSharp had the lowest combined and NPC medians in all four scenarios. Churn NPC time was 7.409 ms versus scalar's 8.276 ms. The two IspcSharp forks measured 6.706 and 8.172 ms, so the variation between runs exceeded the pooled gap. The scalar overlay also had lower NPC p95s in every four-worker scenario.

### Isolating NPC churn

The [control](npc_control.py) keeps player SIMD enabled and switches only NPC selection and packing. It runs two fresh JVMs per setting in reversed order with 48 measured ticks each. Each run must match stock captures and timed byte counts. All times are NPC milliseconds per world tick.

| Workers | NPC path | Fork 1 | Fork 2 | Pooled median |
|---|---|---:|---:|---:|
| [1](results/npc-control-1.csv) | Scalar | 13.845 | 13.676 | 13.716 |
| [1](results/npc-control-1.csv) | IspcSharp | 14.241 | 12.863 | 13.349 |
| [4](results/npc-control.csv) | Scalar | 7.074 | 9.191 | 8.082 |
| [4](results/npc-control.csv) | IspcSharp | 7.303 | 8.955 | 8.069 |

With player SIMD fixed, enabling NPC SIMD changed the pooled median by 0.367 ms on one worker and 0.013 ms on four. The winning NPC path reversed between forks at both worker counts. These runs do not establish a consistent NPC-only speedup. Packing accounts for only part of an update, and candidate selection, masks and the shared JVM work remain significant.

### Packing common NPC additions

A [separate benchmark](bridge/NpcPackingBench.java) sends 149 desktop additions after an 11-bit prefix. It verifies byte equality, then times descriptor preparation, the native call and packet copy. Both layouts produce 896 bytes. Each result is the median of 15 alternating measurements of 30,000 batches after three warm-ups per layout on CPU 4. These times exclude candidate selection and mask work.

| Engine | Three fields (18/17/13) ns | Two fields (16/32) ns | Speedup |
|---|---:|---:|---:|
| Scalar | 1593.4 | 1110.0 | 1.44× |
| IspcSharp | 818.4 | 626.0 | 1.31× |

Both engines use the two-field layout for eligible additions in the full comparison. It saves one descriptor per NPC. The full comparison also covers movement streams whose offsets do not line up on byte boundaries.

## NPC profile

Java Flight Recorder sampled the single-worker IspcSharp path separately from the timed comparison. The profiler used a 2 ms execution sampling period, a 5 s recording delay, 48 warm-up ticks and 144 measured ticks per scenario. The recordings can include startup, warm-up and verification. The [sample counter](npc_samples.py) counts a stack once per matching stage. Stages overlap, and Java execution samples give limited visibility into native calls.

In the [current profile](results/npc-samples.csv), candidate selection accounted for 137 of 317 (43.2%) packed NPC samples and 203 of 1,246 (16.3%) churn samples. The existing-NPC pass accounted for 2 of 317 (0.6%) packed samples. Under churn the addition pass accounted for 159 of 1,246 (12.8%) and mask handling for 190 of 1,246 (15.2%). These are inclusive sample shares. Use the matched timings above for elapsed time.

The number of cache hits depends on how many viewers share a local list and how they are distributed across workers. Across 109 ticks including setup and verification, the single-worker packed run reused 215,136 movement streams in 218,000 viewer updates (98.7%). Churn reused only 7,680 (3.5%) over the same number of updates. These counts include initial stationary ticks. They illustrate why the same shortcut helps much less during transfers.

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

**NPC payload per timed tick** ranged from 257 to 265 kB in packed rooms, 429–436 kB with resizing and 166–172 kB in the mixed trace. Churn generated 1.289–1.291 MB. This extra traffic makes churn the more demanding test of the NPC addition encoder.

Both tests include walking, running, animation changes on half the players, appearance changes on a quarter, overhead speech on an eighth and observer-dependent hits on another eighth. The 10,000 NPCs are placed in groups of 125 spread across 80 zones. Only the groups near players contribute local NPC payloads. The churn case below separately exercises the 149-NPC local limit.

**Mixed** has 15 other players and 80 NPCs nearby, with walking and overhead text. **Churn** starts at 24 other players and 125 NPCs. It adds teleports across regions and planes, hidden avatars, appearance changes, hits, animations and NPC group transfers. The busiest NPC zones reach 157 candidates for 149 slots.

## Implementation

- **Viewer scheduling.** [ViewerWorker.kt](jvm/ViewerWorker.kt) implements RSProt's protocol worker interface. One worker runs inline. Four workers split the same ordered task list into four contiguous ranges in a fixed pool. All jobs finish before the next phase starts. Avatar setup, some NPC preparation, packet consumption and recycling stay on the protocol thread. There is no nested worker pool in the native kernels.
- **Incremental visibility.** [Batch.kt](bridge/Batch.kt) records which players changed position, plane, hidden state or priority. [Visibility.cs](native/Visibility.cs) caches visibility and priority in words of 64 players per viewer. Unchanged words can be reused. Sparse changes update individual bits and dense changes use SIMD. A viewer position, plane, build area or radius change, a different viewer ID, or a skipped tick invalidates the cached view. The high-resolution checks and both ordered low-resolution passes share these decisions.
- **Buffered movement encoding.** [Bits.kt](bridge/Bits.kt) collects each player pass in worker-local arrays. RSProt supplies per-avatar movement codes. [Movement.cs](native/Movement.cs) adds the player prefixes and calls [`BitPacking.Pack`](../../src/IspcSharp/BitPacking.cs) in most-significant-bit-first order. In SIMD mode it combines adjacent fields in 64-bit lanes using per-lane shifts, so even two 32-bit fields fit. The scalar control uses the same API with `useSimd: false`. Each pass ends on a byte boundary. Passes below 32 fields stay in the JVM.
- **Active worlds.** [The overlay](bridge/attach.py) maintains a sorted list on world allocation, destruction and reconnect. The compute, observer registration, mask and cleanup phases visit allocated worlds in the same order as the indexed array. Registration still follows all removals.
- **NPC bitstream.** [NpcBits.kt](bridge/NpcBits.kt) packs the count, movement chunks, additions and optional terminator as a single pass through the same writer used by players. The desktop path combines type, jump, mask, direction, coordinate and optional spawn-clock fields. For 12-bit types with small offsets and no spawn clock, the 48-bit addition becomes a 16-bit index followed by a 32-bit word. Two leading zero type bits and a zero clock flag keep the layout identical even when the addition starts mid-byte. Larger types, extended offsets and spawn clocks use the general layout. A different encoder receives the original bit buffer.
- **Retained NPCs.** [RetainedNpcs.kt](bridge/RetainedNpcs.kt) saves the last unchanged root-world movement stream and ordered mask requests per worker for the current tick. Reuse requires an identical ordered prior list, identical current membership, valid viewer movement, no custom NPC filter and the default zero normal-priority soft cap. Additions and removals cannot seed the cache. Every observer still gets separate mask processing and a separate packet buffer.
- **Shared NPC snapshots.** [Zones.kt](bridge/Zones.kt) builds immutable coordinate, plane, distance, priority and index columns once per queried zone array per tick. Workers share the published snapshot and remember the last zone lookup for the tick. With no specific-only NPCs, custom filter or closest-first policy, the priority selector reads the snapshot directly. Each viewer still gets independent filtering, prior membership, priority selection and local ordering. The NPC membership table, packet scratch arrays and movement writer belong to a worker partition. Over 109 ticks including setup and verification, each packed trial with the overlay built 872 snapshots for 218,000 zone queries.
- **NPC priority.** When an empty normal-priority selector receives a zone with up to 16 excess candidates and the first slots are all visible, [Visibility.cs](native/Visibility.cs) identifies the earliest replaceable slots. SIMD uses [`Reduce.TopK`](../../src/IspcSharp/Selection.cs) on the replacement scores. Scalar scans for those slots directly. Retained candidates replace newcomers in RSProt order. This ran 97,448 times across 204,779 zone calls per churn trial, including setup and verification. Mixed priorities, observer filters, specific-only NPCs, closest-first ordering and other ineligible cases keep the general selector.
- **Masks and buffers.** The overlay caches observer-independent desktop masks per avatar and partition after filtering and tracking. It computes persistent flags needed on NPC additions once on demand per tick, allowing concurrent first reads. NPC hit masks can share the common variant for non-source observers. Any player who dealt one of the hits uses the original writer, as do health bars and tinting. The phase barrier protects cache invalidation. Only buffers with the recycler's last reference enter a spare queue. Across partitions, the queues retain at most 2,048 buffers of 40,000 bytes, about 78 MiB of logical capacity. There is additional memory per worker for mask entries and scratch arrays. The overlay assumes one world simulation per JVM, with no zone mutation during a protocol phase.

## Validation and timing

[Bench.kt](jvm/Bench.kt) drives a deterministic eight-tick input sequence. The adaptive range is stateful and can vary across repeats. Before warm-up and after timing, each JVM captures eight consecutive ticks of length-prefixed payloads and ordered high-resolution lists for every viewer. Crowd captures also store the individual view radii. The runners require byte-for-byte equality with stock, check timed player and NPC byte totals for every tick and check that the native calls actually ran.

[Native checks](bridge/test_native.py) cover visibility, priority exceptions, skip planning, list rebuilding, range boundaries, stale NPC membership, unsigned IDs, ordered overflow replacements, hidden candidates, both NPC field layouts and vector tails. [CacheTest.java](bridge/CacheTest.java) holds a packet across a recycle cycle, verifies its bytes, releases it and checks reuse. It also tests buffer capacity changes, forced expiry, mask keys, copying, invalidation and the 32-field transition between JVM and native bit packing.

[NpcCheck.kt](jvm/NpcCheck.kt) adds a ten-tick differential trace against stock. It checks high unsigned NPC indices, all desktop type and spawn-clock widths, both coordinate widths, no-jump teleports, source-specific and hidden hits, specific-only NPCs, changes to world allocation, reconnects, priority caps and visibility transitions. The [test runner](bridge/check_npcs.sh) compares packet bytes and ordered lists from single-worker stock with four-worker Scalar and IspcSharp.

[WorkerTest.java](bridge/WorkerTest.java) exercises concurrent mask writes and NPC membership checks on four partitions, then verifies that an uneven task list visits each viewer exactly once. The native tests compare incremental results with fresh full scans, and compare packed bytes with an independent bit-string writer including vector tails and wide fields.

- Single-thread trials ran on logical CPU 4. Parallel trials ran on CPUs 4, 1, 2 and 3, all distinct physical cores. Each process had the matching JVM active processor count. Trials ran sequentially, with the worker and engine order reversed in the second fork.
- Each row pools 48 measured ticks in each of two fresh JVMs. Warm-up used 96 ticks for mixed and 32 for the other workloads. The input repeats every eight ticks, so the samples describe these synthetic workloads. Two forks give limited evidence about other machines or longer sessions.
- The host used eight AVX2 lanes, JBR 25.0.3, a 1–2 GiB heap, Maven 3.9.11, .NET SDK 11.0.100 and NativeAOT 10.0.10.
- The timers include movement and mask submission, snapshots, native calls, scheduling, protocol processing, packet consumption and release. Login, verification, game logic, network framing, sockets and separate world-entity updates are excluded.

All 48 JVM trials in the main comparison passed. Against single-threaded stock, the other five configurations matched **2,560,000 captured packet payloads** in total, plus their ordered lists and the crowd radii. The 2,304 timed samples also matched in aggregate byte counts per tick. The captures cover the tested traces. Other clients, world types, masks and thread schedules need additional validation.

## Reproduce

Use Linux x64, JDK 25, Maven 3.9, Python 3, curl, taskset, the .NET 11 SDK and .NET 10 NativeAOT prerequisites. The initial build needs Maven Central and NuGet. From this directory choose four available logical CPUs on different physical cores. The first CPU is used for the single-thread case.

```sh
./compare.sh --cpus 4,1,2,3 --workers 1 4
```

Use `--no-build` as the first argument to reuse a current build. The [runner](benchmark.py) accepts `--crowds`, `--warm`, `--runs`, `--ticks` and individual worker counts. Generated samples and captures go to `target/benchmark/`. Regenerate the tables from the [committed timings](results/benchmark.csv) with Python alone.

```sh
python3 summarize.py results/benchmark.csv 2 48 --workers 1 4
```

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
