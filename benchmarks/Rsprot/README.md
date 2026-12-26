# RSProt player and NPC updates

**2,000 player sessions and 10,000 NPCs** on one Ryzen 9 5900X. Each comparison uses the same number of protocol workers, the same scheduler and the same CPU affinity for every engine. All variants run the RSProt revision 243 desktop codecs, filters, priority rules and packet lifecycle.

- **RSProt** uses the unmodified published library.
- **Scalar** uses the Kotlin overlay with scalar C# loops.
- **IspcSharp** enables SIMD in the same overlay and NativeAOT library.

Times are milliseconds per world tick across all viewers. Players, NPCs and combined times are medians. The combined median and nearest-rank p95 use the sum within each tick. Speedups use the stock median in the same workload and worker configuration.

## Single thread

| Workload | Engine | Players | NPCs | Combined | Combined p95 | vs stock |
|---|---|---:|---:|---:|---:|---:|
| Packed | RSProt | 74.543 | 30.626 | 105.485 | 134.695 | — |
| Packed | Scalar | 39.397 | 17.435 | 56.594 | 65.245 | 1.86× |
| Packed | IspcSharp | 26.296 | 16.092 | 42.602 | 51.180 | 2.48× |
| Resize | RSProt | 106.775 | 34.322 | 141.335 | 170.224 | — |
| Resize | Scalar | 57.180 | 22.141 | 79.774 | 89.462 | 1.77× |
| Resize | IspcSharp | 41.844 | 20.798 | 62.570 | 71.030 | 2.26× |
| Mixed | RSProt | 46.696 | 22.400 | 68.823 | 82.905 | — |
| Mixed | Scalar | 21.211 | 14.903 | 36.304 | 42.099 | 1.90× |
| Mixed | IspcSharp | 8.364 | 14.557 | 23.144 | 35.161 | 2.97× |
| Churn | RSProt | 68.281 | 42.537 | 110.985 | 134.587 | — |
| Churn | Scalar | 39.302 | 37.157 | 77.549 | 90.785 | 1.43× |
| Churn | IspcSharp | 25.674 | 37.803 | 64.218 | 78.515 | 1.73× |

## Parallel (4 workers)

| Workload | Engine | Players | NPCs | Combined | Combined p95 | vs stock |
|---|---|---:|---:|---:|---:|---:|
| Packed | RSProt | 29.709 | 10.833 | 40.356 | 50.609 | — |
| Packed | Scalar | 15.085 | 8.981 | 24.305 | 31.671 | 1.66× |
| Packed | IspcSharp | 10.971 | 9.034 | 20.599 | 24.503 | 1.96× |
| Resize | RSProt | 35.688 | 12.780 | 48.800 | 57.061 | — |
| Resize | Scalar | 19.860 | 10.954 | 31.393 | 39.041 | 1.55× |
| Resize | IspcSharp | 16.030 | 11.242 | 28.256 | 34.023 | 1.73× |
| Mixed | RSProt | 19.955 | 8.447 | 28.333 | 34.721 | — |
| Mixed | Scalar | 7.936 | 8.741 | 17.177 | 21.806 | 1.65× |
| Mixed | IspcSharp | 4.062 | 8.654 | 12.692 | 16.695 | 2.23× |
| Churn | RSProt | 25.403 | 16.795 | 42.986 | 53.762 | — |
| Churn | Scalar | 13.908 | 17.959 | 31.837 | 40.026 | 1.35× |
| Churn | IspcSharp | 9.570 | 16.519 | 26.823 | 35.777 | 1.60× |

## Interpretation

With **255 neighbours in each full packed room**, IspcSharp reduced the combined median by 59.6% on one worker and 49.0% on four, each against stock at the matching worker count. Under automatic resizing those reductions were 55.7% and 42.1%.

Switching from one to four workers made IspcSharp **2.07× faster in packed rooms** and **2.21× faster with resizing**. Stock also benefits from parallelism. The speedups in the tables always compare within the same worker count.

To estimate the contribution from vectorisation, compare Scalar to IspcSharp. In packed rooms, SIMD reduced combined time by 24.7% on one worker and 15.2% on four. With resizing it reduced time by 21.6% and 10.0%. The rest of the difference from stock includes snapshots, caching, buffer reuse, the bit writer, foreign calls and the changed Kotlin code. These runs do not isolate the individual cost of each change.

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

**Mixed** has 15 other players and 80 NPCs nearby, with walking and overhead text. **Churn** starts at 24 other players and 125 NPCs. It adds teleports across regions and planes, hidden avatars, appearance changes, hits, animations and NPC group transfers. The busiest NPC zones reach 157 candidates for 149 slots.

## Implementation

- **Viewer scheduling.** [ViewerWorker.kt](jvm/ViewerWorker.kt) implements RSProt's protocol worker interface. One worker runs inline. Four workers split the same ordered task list into four contiguous ranges in a fixed pool. All jobs finish before the next phase starts. Avatar setup, some NPC preparation, packet consumption and recycling stay on the protocol thread. There is no nested worker pool in the native kernels.
- **Incremental visibility.** [Batch.kt](bridge/Batch.kt) records which players changed position, plane, hidden state or priority. [Visibility.cs](native/Visibility.cs) caches visibility and priority in words of 64 players per viewer. Unchanged words can be reused. Sparse changes update individual bits and dense changes use SIMD. A viewer position, plane, build area or radius change, a different viewer ID, or a skipped tick invalidates the cached view. The high-resolution checks and both ordered low-resolution passes share these decisions.
- **Buffered movement encoding.** [Bits.kt](bridge/Bits.kt) collects each player pass in worker-local arrays. RSProt supplies the per-avatar movement codes. [Movement.cs](native/Movement.cs) adds the update and mask bits, combines adjacent fields in SIMD lanes when the pairs fit, and writes big-endian 32-bit words from a 64-bit accumulator. Wider pairs stay separate and the end of each pass is byte-aligned. Passes below 32 fields use a JVM accumulator to avoid a native call.
- **Shared NPC snapshots.** [Zones.kt](bridge/Zones.kt) builds immutable coordinate, plane, distance and index columns once per queried zone array per tick. Workers share the published snapshot. Each viewer still gets independent filtering, prior membership, priority selection and local ordering. The NPC membership table, packet scratch arrays and movement writer belong to a worker partition. Over 109 ticks including setup and verification, each packed trial with the overlay built 872 snapshots for 218,000 zone queries.
- **Masks and buffers.** [The overlay](bridge/attach.py) caches complete observer-independent desktop masks per avatar and partition after filtering and tracking. Observer-dependent hits, health bars and tinting use the original writer. The phase barrier protects cache invalidation. Only buffers with the recycler's last reference enter a spare queue. Across partitions, the queues retain at most 2,048 buffers of 40,000 bytes, about 78 MiB of logical capacity. There is additional memory per worker for mask entries and scratch arrays. The overlay assumes one world simulation per JVM, with no zone mutation during a protocol phase.

## Validation and timing

[Bench.kt](jvm/Bench.kt) drives a deterministic eight-tick input sequence. The adaptive range is stateful and can vary across repeats. Before warm-up and after timing, each JVM captures eight consecutive ticks of length-prefixed payloads and ordered high-resolution lists for every viewer. Crowd captures also store the individual view radii. The runners require byte-for-byte equality with stock, check timed player and NPC byte totals for every tick and check that the native calls actually ran.

[Native checks](bridge/test_native.py) cover visibility, priority exceptions, skip planning, list rebuilding, range boundaries, stale NPC membership, unsigned IDs and vector tails. [CacheTest.java](bridge/CacheTest.java) holds a packet across a recycle cycle, verifies its bytes, releases it and checks reuse. It also tests buffer capacity changes, forced expiry, mask keys, copying, invalidation and the 32-field transition between JVM and native bit packing.

[WorkerTest.java](bridge/WorkerTest.java) exercises concurrent mask writes and NPC membership checks on four partitions, then verifies that an uneven task list visits each viewer exactly once. The native tests compare incremental results with fresh full scans, and compare packed bytes with an independent bit-string writer including vector tails and wide fields.

- Single-thread trials ran on logical CPU 4. Parallel trials ran on CPUs 4, 1, 2 and 3, all distinct physical cores. Each process had the matching JVM active processor count. Trials ran sequentially, with the worker and engine order reversed in the second fork.
- Each row pools 48 measured ticks in each of two fresh JVMs. Warm-up used 96 ticks for mixed and 32 for the other workloads. The input repeats every eight ticks, so the samples describe these synthetic workloads. Two forks give limited evidence about other machines or longer sessions.
- The host used eight AVX2 lanes, JBR 25.0.3, a 1–2 GiB heap, Maven 3.9.11, .NET SDK 11.0.100 and NativeAOT 10.0.10.
- The timers include movement and mask submission, snapshots, native calls, scheduling, protocol processing, packet consumption and release. Login, verification, game logic, network framing, sockets and separate world-entity updates are excluded.

All 48 JVM trials passed. Against single-threaded stock, the other five configurations matched **2,560,000 captured packet payloads** in total, plus their ordered lists and the crowd radii. The 2,304 timed samples also matched in aggregate byte counts per tick. The captures cover the tested traces. Other clients, world types, masks and thread schedules need additional validation.

## Reproduce

Use Linux x64, JDK 25, Maven 3.9, Python 3, curl, taskset, the .NET 11 SDK and .NET 10 NativeAOT prerequisites. The initial build needs Maven Central and NuGet. From this directory choose four available logical CPUs on different physical cores. The first CPU is used for the single-thread case.

```sh
./compare.sh --cpus 4,1,2,3 --workers 1 4
```

Use `--no-build` as the first argument to reuse a current build. The [runner](benchmark.py) accepts `--crowds`, `--warm`, `--runs`, `--ticks` and individual worker counts. Generated samples and captures go to `target/benchmark/`. Regenerate the tables from the [committed timings](results/benchmark.csv) with Python alone.

```sh
python3 summarize.py results/benchmark.csv 2 48 --workers 1 4
```
