# RSProt player and NPC updates

**2,000 player sessions and 10,000 NPCs** on one Ryzen 9 5900X. Each comparison uses the same number of protocol workers, the same scheduler and the same CPU affinity for every engine. The baseline is RSProt revision 243 desktop. The accelerated builds reuse its movement decisions, mask writers, priority rules and packet lifecycle. They implement the desktop NPC addition bit layout in a buffered writer.

- **RSProt** uses the unmodified published library.
- **Scalar** uses the Kotlin overlay with scalar C# loops.
- **IspcSharp** enables SIMD in the same overlay and NativeAOT library.

Times are milliseconds per world tick across all viewers. Players, NPCs and combined times are medians. Combined time is the sum within each tick. Both p95 columns use nearest rank. Each speedup divides the stock median by that row’s median for the same stage, workload and worker count.

## Single thread

| Workload | Engine | Players | NPCs | NPC p95 | NPC speedup | Combined | Combined p95 | Combined speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Packed | RSProt | 78.461 | 30.339 | 45.077 | — | 109.374 | 145.010 | — |
| Packed | Scalar | 39.491 | 4.264 | 9.091 | 7.11× | 44.115 | 54.338 | 2.48× |
| Packed | IspcSharp | 26.554 | 3.996 | 7.531 | 7.59× | 30.710 | 46.191 | 3.56× |
| Resize | RSProt | 109.533 | 34.857 | 51.916 | — | 145.097 | 184.904 | — |
| Resize | Scalar | 60.697 | 6.075 | 12.049 | 5.74× | 67.058 | 77.759 | 2.16× |
| Resize | IspcSharp | 43.591 | 5.316 | 10.607 | 6.56× | 49.322 | 61.749 | 2.94× |
| Mixed | RSProt | 45.990 | 21.362 | 22.867 | — | 67.494 | 77.898 | — |
| Mixed | Scalar | 21.463 | 4.566 | 6.464 | 4.68× | 26.019 | 31.940 | 2.59× |
| Mixed | IspcSharp | 8.735 | 4.530 | 10.970 | 4.72× | 13.478 | 29.229 | 5.01× |
| Churn | RSProt | 73.983 | 49.304 | 61.530 | — | 123.868 | 149.520 | — |
| Churn | Scalar | 38.776 | 14.866 | 25.852 | 3.32× | 53.640 | 69.366 | 2.31× |
| Churn | IspcSharp | 25.221 | 14.558 | 30.483 | 3.39× | 39.977 | 83.531 | 3.10× |

## Parallel (4 workers)

| Workload | Engine | Players | NPCs | NPC p95 | NPC speedup | Combined | Combined p95 | Combined speedup |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Packed | RSProt | 31.646 | 11.881 | 15.507 | — | 43.302 | 51.032 | — |
| Packed | Scalar | 16.315 | 4.375 | 6.213 | 2.72× | 20.819 | 27.192 | 2.08× |
| Packed | IspcSharp | 11.380 | 3.725 | 6.481 | 3.19× | 15.587 | 21.948 | 2.78× |
| Resize | RSProt | 35.476 | 12.711 | 18.167 | — | 48.367 | 63.141 | — |
| Resize | Scalar | 20.628 | 4.184 | 6.369 | 3.04× | 25.373 | 30.260 | 1.91× |
| Resize | IspcSharp | 15.674 | 4.115 | 6.036 | 3.09× | 20.175 | 24.861 | 2.40× |
| Mixed | RSProt | 19.101 | 8.539 | 12.792 | — | 28.230 | 36.956 | — |
| Mixed | Scalar | 8.034 | 3.930 | 5.291 | 2.17× | 12.325 | 15.562 | 2.29× |
| Mixed | IspcSharp | 3.963 | 3.509 | 5.131 | 2.43× | 7.705 | 10.574 | 3.66× |
| Churn | RSProt | 28.315 | 18.494 | 25.066 | — | 47.200 | 54.979 | — |
| Churn | Scalar | 14.038 | 8.987 | 12.752 | 2.06× | 23.728 | 28.637 | 1.99× |
| Churn | IspcSharp | 10.146 | 10.109 | 14.149 | 1.83× | 20.528 | 25.763 | 2.30× |

## Interpretation

NPC updates were **3.39–7.59× faster on one worker** and **1.83–3.19× faster on four** with IspcSharp compared with stock. Combined player and NPC updates were 2.94–5.01× faster on one worker and 2.30–3.66× faster on four.

Most of the NPC improvement is already present in the scalar overlay. In four-worker churn the scalar NPC median was **8.987 ms**, ahead of IspcSharp at **10.109 ms**. IspcSharp still had the lower combined median, 20.528 ms versus 23.728 ms.

A [separate control](results/npc-control.csv) kept player SIMD enabled and switched only NPC selection and packing between scalar and SIMD. Across two fresh JVMs per setting, with reversed order and 48 timed ticks each, the scalar NPC median was **8.627 ms** versus **9.376 ms** with SIMD. Scalar won both runs. For this workload, the scalar NPC setting merits testing alongside SIMD players. All four control runs matched stock captures and timed sizes.

For packed rooms, the two single-worker IspcSharp NPC medians were 3.98 and 4.00 ms. With four workers they were 3.58 and 4.01 ms. That spread is larger than the pooled difference between worker counts. The stronger conclusion here is the speedup over stock at each worker count.

The scalar and SIMD builds share the same scheduling, caches, snapshots and buffered writers. Their difference includes vectorisation in the native kernels and measurement noise. The comparison with stock measures all of these changes together. It cannot isolate the contribution of a single optimisation.

## NPC profile

Java Flight Recorder sampled the single-worker IspcSharp path separately from the timed comparison. The profiler used a 2 ms execution sampling period, a 5 s recording delay, 48 warm-up ticks and 144 measured ticks per scenario. The recordings can include startup, warm-up and verification. The [sample counter](npc_samples.py) counts a stack once per matching stage. Stages overlap, and Java execution samples give limited visibility into native calls.

In the [starting implementation](https://github.com/JayArrowz/IspcSharp/tree/492d6a4/benchmarks/Rsprot), the existing-NPC pass appeared in **454 of 1,600** packed NPC samples. Under churn the addition pass appeared in **1,540 of 3,991** samples. Individual RSProt bit writes appeared in **1,517** churn samples, often inside that same pass. This led to batching the whole bitstream, including additions. Four loops also visited 2,048 world slots per viewer, or 16,384,000 slot checks per tick, even in a root-only world.

In the [final profile](results/npc-samples.csv), the addition pass accounted for **176 of 1,668** churn NPC samples (10.6%, down from 38.6%). The existing-NPC pass accounted for 1 of 371 packed samples. The remaining work includes candidate selection (158 of 371 packed samples) and mask processing (253 of 1,668 churn samples). These are inclusive sample shares. Use the matched timings above for elapsed time.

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
- **Buffered movement encoding.** [Bits.kt](bridge/Bits.kt) collects each player pass in worker-local arrays. RSProt supplies the per-avatar movement codes. [Movement.cs](native/Movement.cs) adds the update and mask bits, combines adjacent fields in SIMD lanes when the pairs fit, and writes big-endian 32-bit words from a 64-bit accumulator. Wider pairs stay separate and the end of each pass is byte-aligned. Passes below 32 fields use a JVM accumulator to avoid a native call.
- **Active worlds.** [The overlay](bridge/attach.py) maintains a sorted list on world allocation, destruction and reconnect. The compute, observer registration, mask and cleanup phases visit allocated worlds in the same order as the indexed array. Registration still follows all removals.
- **NPC bitstream.** [NpcBits.kt](bridge/NpcBits.kt) packs the count, movement chunks, additions and optional terminator as a single pass through the same writer used by players. The desktop path combines type, jump, mask, direction, coordinate and optional spawn-clock fields. A different encoder receives the original bit buffer.
- **Retained NPCs.** [RetainedNpcs.kt](bridge/RetainedNpcs.kt) saves the last unchanged root-world movement stream and ordered mask requests per worker for the current tick. Reuse requires an identical ordered prior list, identical current membership, valid viewer movement, no custom NPC filter and the default zero normal-priority soft cap. Additions and removals cannot seed the cache. Every observer still gets separate mask processing and a separate packet buffer.
- **Shared NPC snapshots.** [Zones.kt](bridge/Zones.kt) builds immutable coordinate, plane, distance, priority and index columns once per queried zone array per tick. Workers share the published snapshot and remember the last zone lookup for the tick. With no specific-only NPCs, custom filter or closest-first policy, the priority selector reads the snapshot directly. Each viewer still gets independent filtering, prior membership, priority selection and local ordering. The NPC membership table, packet scratch arrays and movement writer belong to a worker partition. Over 109 ticks including setup and verification, each packed trial with the overlay built 872 snapshots for 218,000 zone queries.
- **Masks and buffers.** The overlay caches observer-independent desktop masks per avatar and partition after filtering and tracking. It computes persistent flags needed on NPC additions once on demand per tick, allowing concurrent first reads. NPC hit masks can share the common variant for non-source observers. Any player who dealt one of the hits uses the original writer, as do health bars and tinting. The phase barrier protects cache invalidation. Only buffers with the recycler's last reference enter a spare queue. Across partitions, the queues retain at most 2,048 buffers of 40,000 bytes, about 78 MiB of logical capacity. There is additional memory per worker for mask entries and scratch arrays. The overlay assumes one world simulation per JVM, with no zone mutation during a protocol phase.

## Validation and timing

[Bench.kt](jvm/Bench.kt) drives a deterministic eight-tick input sequence. The adaptive range is stateful and can vary across repeats. Before warm-up and after timing, each JVM captures eight consecutive ticks of length-prefixed payloads and ordered high-resolution lists for every viewer. Crowd captures also store the individual view radii. The runners require byte-for-byte equality with stock, check timed player and NPC byte totals for every tick and check that the native calls actually ran.

[Native checks](bridge/test_native.py) cover visibility, priority exceptions, skip planning, list rebuilding, range boundaries, stale NPC membership, unsigned IDs and vector tails. [CacheTest.java](bridge/CacheTest.java) holds a packet across a recycle cycle, verifies its bytes, releases it and checks reuse. It also tests buffer capacity changes, forced expiry, mask keys, copying, invalidation and the 32-field transition between JVM and native bit packing.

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

After the full comparison, reproduce the separate [four-worker NPC control](npc_control.py) with player SIMD enabled in both engines.

```sh
CPU=4,1,2,3 python3 npc_control.py
```
