# Earlier RSProt comparison at commit `603aa1f`

This historical report describes the first integrated version. For the current implementation, crowded workloads and reproduction commands see the [latest report](README.md).

This benchmark measures the cost of replacing parts of RSProt's player and NPC updating with IspcSharp. All variants use the same revision 243 desktop codecs, pooled Netty buffers, protocol workers, avatar state and packet lifecycle. The two native variants call a .NET 10 NativeAOT library through the JDK foreign function API. This is a single-worker benchmark integration. A standalone implementation of the entire RSProt library is outside its scope.

| Engine | What runs |
|---|---|
| RSProt | Published [revision 243 library](https://repo.maven.apache.org/maven2/net/rsprot/osrs-243-model/1.0.0-ALPHA-20261211/), unmodified |
| Scalar | RSProt with the Kotlin overlay and scalar C# kernels |
| IspcSharp | The same overlay and C# kernels with SIMD enabled |

Use Scalar versus IspcSharp to measure the effect of enabling the vector paths. The stock comparison also includes new data layouts, list and membership algorithms, combined bit writes, recompiled Kotlin call sites and foreign call costs. The earlier [standalone subset experiment](Standalone.md) handles fewer protocol features and has separate timings.

## Measured results

All times are milliseconds per world tick, including all 2,000 viewers. The first three columns of times are medians. The combined median and nearest-rank p95 use per-tick sums.

| Initial neighbours / NPCs | Activity | Engine | Players | NPCs | Combined | Combined p95 |
|---|---|---|---:|---:|---:|---:|
| 15 / 80 | mixed | RSProt | 45.155 | 19.639 | 64.821 | 73.728 |
| 15 / 80 | mixed | Scalar | 27.866 | 16.282 | 44.038 | 57.090 |
| 15 / 80 | mixed | IspcSharp | 8.847 | 15.268 | 24.074 | 46.694 |
| 24 / 125 | churn | RSProt | 64.671 | 42.197 | 107.255 | 121.299 |
| 24 / 125 | churn | Scalar | 47.594 | 29.470 | 76.859 | 83.250 |
| 24 / 125 | churn | IspcSharp | 35.129 | 33.868 | 68.284 | 77.226 |

Against stock, the combined median fell **62.9% in mixed activity** and **36.3% under churn**. Against the same integration with scalar kernels, SIMD reduced the combined median by **45.3%** and **11.2%** respectively. The largest saving was in player updates. Under churn the NPC phase alone was slower with SIMD in both forks.

The [earlier SIMD run](results/before.csv) measured 36.474 ms mixed and 86.116 ms churn. The [revised run](results/after.csv) measured 24.074 and 68.284 ms, respectively. Stock also moved from 59.515 to 64.821 ms mixed and from 114.644 to 107.255 ms churn. Use the within-run comparisons above to judge the gains. Two forks give limited information about variation across runs.

### NPC control

To isolate the NPC switch, [npc_control.py](npc_control.py) repeated the churn workload with player SIMD always enabled. Each JVM used the same warm-up, sample count and CPU as the main run. Both orders were tested, and all captures and measured payload sizes matched stock. The [control samples](results/npc-control.csv) give the following medians in milliseconds.

| NPC kernel | NPC fork 1 | NPC fork 2 | NPC pooled | Player pooled |
|---|---:|---:|---:|---:|
| Scalar | 38.330 | 37.786 | 38.060 | 40.141 |
| IspcSharp | 36.659 | 33.857 | 35.501 | 34.376 |

The NPC ordering reversed relative to the main comparison. Even the unchanged player phase varied by 5.8 ms, more than the 2.6 ms NPC difference. These runs do **not** establish a consistent end-to-end NPC benefit from SIMD alone. Both variants improved over stock in the main run, and both use the faster membership algorithm and batched writes. The benchmark keeps the vector NPC path available for further testing.

## What changed after profiling

Java Flight Recorder (JFR) samples from the earlier IspcSharp run highlighted two loops that still did substantial work. In mixed activity, `PlayerInfo.postUpdate` accounted for 16.2% of sampled Java methods and `UnsortedTopKArray.contains` for 7.2%. In churn, `WrappedBitBuf.pBitsUnsafe(int, int)` accounted for 13.7%. These percentages apply only to the sampled Java frames. JFR can attribute time to Java frames near native calls and cannot break down the C# kernels.

| Work | Change | Why |
|---|---|---|
| Player visibility | Compare contiguous coordinate, level and boundary columns in vectors. | Every viewer classifies up to 2,047 slots. Hidden and absent players have a sentinel level. |
| Player skip runs | Count stationary and active lanes separately in consecutive quiet groups. Set their flags with one vector store. | A focused eight-lane test cut a quiet planner call from about 4.1 to 1.9 µs. With frequent movement the group tests cost more than they saved. The planner bypasses grouping at 256 coarse changes on this CPU. |
| Player list rebuilding | Rotate activity flags and emit packed IDs for all-low or all-high groups. | Most groups have a single resolution. Mixed groups use a scalar loop to preserve ordering. Slot zero is reserved. |
| NPC eligibility | Batch each occupied zone, test level, accessibility, build area and distance, then gather membership by unsigned NPC ID. | The zone index already limits candidates. Each viewer now builds the previous membership set once and shares it across zones. |
| NPC removals and additions | Reuse a generation-stamped table for the selected set and then the retained set. | Constant-time membership avoids rescanning the priority or high-resolution arrays. RSProt still decides selection and tie order. Both native variants benefit. |
| Movement codes | Join the player update bit to its movement and combine successive NPC codes into writes of up to 31 bits. | Code widths depend on prior events. Fewer calls to the scalar writer retain wire order and byte alignment. |

The focused planner test timed nine batches of 4,000 native calls through Python ctypes on CPU 4. Each call had 2,031 ordered low-resolution IDs and no moves or promotions. A second input with one quarter of IDs moving exposed the cost of unconditional group tests. The 256-change threshold is a heuristic of one change per eight slots. Other CPUs and movement patterns may favour a different threshold.

### Limits and remaining work

The player planner processes both low-resolution passes in wire order. It keeps scalar handling for gaps, promotions, explicit moves, differing priority ranges and extreme radii. If a player belongs to a non-root world, RSProt handles the low-resolution passes. NPC distance tests for non-root zones and arrays larger than 2,048 slots use the original path.

RSProt still handles high-resolution player decisions, priority limits, observer-specific masks, appearance caches, extended blocks, packet buffers and recycling. The mask bits control different, variable-length writes per observer. Parallel encoding would need to track output offsets and preserve packet order. This benchmark does not establish a benefit for that change. Neither the profile nor these two traces can rule out further gains.

A follow-up profile put `NpcAvatarExtendedInfo.pExtendedInfo` and Netty run allocation among the leading mixed-activity Java frames. Under churn, bit writes and byte access were still prominent. Neither `UnsortedTopKArray.contains` nor the old `PlayerInfo.postUpdate` loop appeared in the top 15 Java methods on either trace. The NativeAOT work is included in the wall-clock results.

[Visibility.cs](native/Visibility.cs) contains the native kernels. [Batch.kt](bridge/Batch.kt) marshals the protocol data. [attach.py](bridge/attach.py) verifies the published source archive and creates four modified Kotlin classes under the ignored target directory. Only the two native variants load those classes. The bridge has one set of scratch buffers per process and requires the synchronous worker supplied by the harness.

## Workloads and verification

[Bench.kt](jvm/Bench.kt) drives the same deterministic eight-tick sequence in each JVM.

- **Mixed** starts with groups of 16 players and 80 NPCs. Half walk east or west each tick. A rotating eighth of both populations sends overhead text.
- **Churn** starts with groups of 25 players and 125 NPCs. A rotating eighth of players teleports. Some cross 8,192-tile boundaries or change planes. Visibility changes, half the players change appearance each tick, and a quarter of both populations receive hit marks and animations. NPCs switch zones in pairs of groups, creating crowds of 157 candidates and exercising the 149-NPC cap. Observer-specific hits and the resulting removals and additions use the stock codecs.

Before warm-up and again after measurement, the harness writes eight ticks of length-prefixed player and NPC payloads and the ordered high-resolution lists of every viewer. The runner compares these files byte for byte against stock for each fork. It also checks that all native player calls occurred, NPC batches ran, and the measured packet byte totals agree for each tick. Both native variants passed all comparisons. Each matched 256,000 captured payloads across the two scenarios and forks. The byte captures and comparisons are untimed. Coverage is limited to these traces. Additional native tests exercise range boundaries, priority overrides, both skip passes, list rebuilding, stale NPC membership, unsigned NPC IDs and SIMD tails.

## Reproduce

Use Linux x64, JDK 25, Maven 3.9, Python 3, curl, the .NET 11 SDK with .NET 10 NativeAOT support and its native build prerequisites. Initial builds require access to Maven Central and NuGet. The compiled library targets the build CPU. From this directory select an available logical CPU or omit CPU to allow normal scheduling.

```sh
# Recalculate from the committed samples
python3 summarize.py results/after.csv 2 96

# Build and benchmark on this host
CPU=4 ./compare.sh
python3 summarize.py target/fair/results.csv 2 96
# Optional NPC control after the default comparison
CPU=4 python3 npc_control.py

# Optional separate JFR recordings after the build
CPU=4 ./profile.sh
```

The recorded run used a Ryzen 9 5900X on CPU 4, JBR 25.0.3 with a 1–2 GiB heap, Maven 3.9.11, .NET SDK 11.0.100, NativeAOT 10.0.10 and eight AVX2 lanes. Each case used two fresh JVMs per engine, reversing engine order on the second fork, 64 warm-up ticks and 96 measured ticks per fork. The runner supports `WARM`, `TICKS` and `RUNS` overrides. Use `./compare.sh --no-build` only with current compiled outputs. Results and captures go to `target/fair/`. The optional profiler writes to `target/profile/` and requires the JDK `jfr` command.

The timers include movement and mask submission, batch preparation, JVM/native calls, protocol processing and packet consumption. Login, network framing, sockets, game logic and a separate world-entity tick are excluded. These timings are single-worker measurements on one host.
