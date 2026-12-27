# RSProt player and NPC updates with IspcSharp Vulkan

**[Latest resident GPU comparison](Resident.md)** includes separate Vulkan timings and the all-actor workload.

**2,000 players · 10,000 NPCs · Ryzen 9 5900X · GeForce RTX 3080**

**[See the newer end-to-end GPU pipeline results](Pipeline.md)** for GPU membership, movement, packet packing and mask assembly. The results below cover the earlier visibility-only implementation and its automatic selector.

**For the visibility-only implementation, use CPU SIMD by default on this machine.** Across the four primary workloads with one worker, churn was the one case where forcing the GPU improved combined time. Player time fell from 14.143 to 13.211 ms and combined time from 25.396 to 24.821 ms. Auto sent only players to the GPU in that case and reached 24.251 ms. CPU SIMD had a lower NPC median in all eight primary comparisons. See the [all-actor stress test](#when-all-12000-actors-change) for the separate 1 ms question.

With four workers the rewritten GPU path reduced mixed time by **20.8%** versus the original GPU kernels on the same runtime. It still took 5.649 ms versus 4.379 ms for CPU SIMD. Four-worker churn regressed against the original kernels and varied considerably across JVMs. See the [control comparison](#kernel-comparison) and [longer runs](#longer-runs).

![Forced GPU speedup over CPU SIMD, split by worker count and update stage](results/gpu/speedup.svg)

## What the comparison measures

| Mode | Work performed |
|---|---|
| Stock | Published RSProt revision 243 desktop implementation |
| SIMD | [Accelerated overlay](README.md#rsprot-maintainer-guide) with CPU SIMD |
| GPU | Same overlay with Vulkan player visibility and NPC visibility plus membership scoring |
| Auto | The same two paths, selected separately for players and NPCs from complete update timings during warm-up |

**GPU vs SIMD** measures what moving these tasks to the GPU buys on this host. Values above 1× favour the GPU. The other ratios divide stock time by the corresponding mode’s median. They include the full set of CPU optimisations shared by the accelerated modes. Combined time adds both stages within each tick before computing statistics.

- **Packed** keeps 255 neighbours in view for 1,792 players and 207 for the rest.
- **Resize** puts 400 players in each of five rooms. Players move in and out of range and RSProt adjusts each viewer’s radius.
- **Mixed** has 15 neighbours and 80 nearby NPCs, with walking and overhead text.
- **Churn** starts at 24 neighbours and 125 nearby NPCs. Teleports, hidden actors and group changes put up to 157 candidates in contention for 149 NPC slots.

See [workload details](README.md#how-many-players-can-a-viewer-see), [captured densities](results/gpu/density.csv), [raw timings](results/gpu/results.csv) and [JVM compilation counters](results/gpu/compilation.csv).

## Single thread

Times are median / p95 in milliseconds. Ratios compare medians.

| Workload | Stage | Stock | SIMD | GPU | Auto | GPU vs SIMD | SIMD vs stock | GPU vs stock | Auto vs stock |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Packed | Players | 75.694 / 83.012 | 22.707 / 26.183 | 23.809 / 29.886 | 21.064 / 23.632 | 0.95× | 3.33× | 3.18× | 3.59× |
| Packed | NPCs | 29.993 / 30.762 | 3.507 / 4.408 | 3.926 / 6.116 | 3.239 / 3.940 | 0.89× | 8.55× | 7.64× | 9.26× |
| Packed | Combined | 105.831 / 113.523 | 26.408 / 30.281 | 27.914 / 34.072 | 24.299 / 27.038 | 0.95× | 4.01× | 3.79× | 4.36× |
| Resize | Players | 101.683 / 108.712 | 32.909 / 36.155 | 33.260 / 36.000 | 32.830 / 35.158 | 0.99× | 3.09× | 3.06× | 3.10× |
| Resize | NPCs | 33.450 / 34.218 | 4.601 / 4.980 | 4.898 / 6.716 | 4.433 / 4.672 | 0.94× | 7.27× | 6.83× | 7.55× |
| Resize | Combined | 134.893 / 142.687 | 37.518 / 40.974 | 38.249 / 41.486 | 37.219 / 39.823 | 0.98× | 3.60× | 3.53× | 3.62× |
| Mixed | Players | 40.484 / 41.988 | 4.051 / 4.516 | 4.159 / 5.476 | 4.063 / 4.424 | 0.97× | 9.99× | 9.73× | 9.96× |
| Mixed | NPCs | 20.651 / 21.379 | 3.025 / 3.398 | 3.484 / 4.712 | 3.006 / 3.361 | 0.87× | 6.83× | 5.93× | 6.87× |
| Mixed | Combined | 61.165 / 63.269 | 7.114 / 8.108 | 7.723 / 9.724 | 7.071 / 7.971 | 0.92× | 8.60× | 7.92× | 8.65× |
| Churn | Players | 68.773 / 73.102 | 14.143 / 15.284 | 13.211 / 14.015 | 13.187 / 14.589 | 1.07× | 4.86× | 5.21× | 5.22× |
| Churn | NPCs | 47.670 / 49.267 | 11.259 / 12.954 | 11.516 / 12.702 | 10.971 / 12.082 | 0.98× | 4.23× | 4.14× | 4.34× |
| Churn | Combined | 116.161 / 121.537 | 25.396 / 28.464 | 24.821 / 26.944 | 24.251 / 26.104 | 1.02× | 4.57× | 4.68× | 4.79× |

## Parallel (4 workers)

Times are median / p95 in milliseconds. Ratios compare medians.

| Workload | Stage | Stock | SIMD | GPU | Auto | GPU vs SIMD | SIMD vs stock | GPU vs stock | Auto vs stock |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Packed | Players | 26.543 / 30.330 | 9.202 / 10.726 | 9.106 / 12.044 | 8.104 / 12.711 | 1.01× | 2.88× | 2.91× | 3.28× |
| Packed | NPCs | 8.640 / 12.876 | 2.723 / 3.414 | 3.313 / 5.084 | 2.394 / 3.667 | 0.82× | 3.17× | 2.61× | 3.61× |
| Packed | Combined | 35.242 / 41.303 | 12.059 / 13.817 | 12.523 / 15.658 | 10.515 / 16.798 | 0.96× | 2.92× | 2.81× | 3.35× |
| Resize | Players | 33.927 / 40.957 | 11.924 / 15.024 | 11.860 / 17.275 | 12.013 / 15.384 | 1.01× | 2.85× | 2.86× | 2.82× |
| Resize | NPCs | 10.050 / 13.051 | 3.208 / 4.020 | 3.898 / 5.989 | 2.946 / 4.408 | 0.82× | 3.13× | 2.58× | 3.41× |
| Resize | Combined | 43.471 / 52.281 | 15.177 / 18.921 | 15.834 / 23.804 | 15.027 / 18.616 | 0.96× | 2.86× | 2.75× | 2.89× |
| Mixed | Players | 19.490 / 22.401 | 2.007 / 2.552 | 2.472 / 4.121 | 2.149 / 3.305 | 0.81× | 9.71× | 7.88× | 9.07× |
| Mixed | NPCs | 7.299 / 11.098 | 2.327 / 3.101 | 3.068 / 5.328 | 2.842 / 4.212 | 0.76× | 3.14× | 2.38× | 2.57× |
| Mixed | Combined | 27.044 / 32.303 | 4.379 / 5.591 | 5.649 / 9.449 | 5.001 / 7.533 | 0.78× | 6.18× | 4.79× | 5.41× |
| Churn | Players | 26.498 / 30.370 | 5.980 / 7.181 | 8.315 / 12.962 | 6.197 / 10.042 | 0.72× | 4.43× | 3.19× | 4.28× |
| Churn | NPCs | 16.259 / 19.644 | 7.433 / 10.287 | 11.002 / 15.715 | 6.909 / 10.793 | 0.68× | 2.19× | 1.48× | 2.35× |
| Churn | Combined | 43.559 / 48.510 | 13.489 / 18.193 | 19.555 / 27.246 | 13.137 / 20.241 | 0.69× | 3.23× | 2.23× | 3.32× |

## When all 12,000 actors change

**The complete update did not approach 1 ms.** With four workers it took 20.760 ms on forced GPU, 20.316 ms on SIMD and 20.004 ms on Auto. Auto selected SIMD for both stages in all four JVMs. A sub-millisecond median would require more than a 20× improvement over the fastest measured configuration.

In this separate stress test every player and NPC moves and sends overhead text on every measured tick. Players also use the packed workload’s colour, sequence and hit masks. Seven rooms of 256 players exercise the 255-neighbour limit for 1,792 viewers. The other 208 viewers are spread over the remaining 73 rooms. Every room has 125 NPCs. Captures validate each viewer’s NPC IDs, so all 10,000 NPCs have observers. The resulting tick covers 457,354 other-player observations and 250,000 NPC observations.

The median payload total was **11,235,359 bytes across 4,000 packets**. Producing that in 1 ms would require 11.24 GB/s of final payload writes alone, before reading state or handling membership, masks and packet ownership. The measurement leaves open what a different architecture could achieve. A GPU implementation targeting that latency would need to handle much more of the packet pipeline and avoid repeated host round trips.

This scenario was added after the primary comparison and run separately with the same warm-up, sampling and worker settings. All 16 JVMs matched stock captures and timed payload sizes. See [timings](results/gpu/full.csv), [density](results/gpu/full-density.csv), [compilation](results/gpu/full-compilation.csv) and [backend decisions](results/gpu/full-selection.csv).

### One worker

Times are median / p95 in milliseconds. Ratios compare medians.

| Workload | Stage | Stock | SIMD | GPU | Auto | GPU vs SIMD | SIMD vs stock | GPU vs stock | Auto vs stock |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Full | Players | 85.266 / 92.824 | 25.329 / 27.062 | 25.166 / 27.114 | 21.675 / 23.795 | 1.01× | 3.37× | 3.39× | 3.93× |
| Full | NPCs | 39.195 / 44.235 | 9.824 / 13.797 | 11.274 / 13.584 | 9.697 / 11.152 | 0.87× | 3.99× | 3.48× | 4.04× |
| Full | Combined | 124.685 / 135.616 | 35.291 / 39.679 | 36.522 / 42.771 | 31.401 / 37.674 | 0.97× | 3.53× | 3.41× | 3.97× |

### Four workers

Times are median / p95 in milliseconds. Ratios compare medians.

| Workload | Stage | Stock | SIMD | GPU | Auto | GPU vs SIMD | SIMD vs stock | GPU vs stock | Auto vs stock |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Full | Players | 31.985 / 37.408 | 11.044 / 13.577 | 11.169 / 15.803 | 10.533 / 11.647 | 0.99× | 2.90× | 2.86× | 3.04× |
| Full | NPCs | 16.068 / 19.205 | 9.231 / 11.359 | 9.584 / 13.229 | 9.396 / 13.768 | 0.96× | 1.74× | 1.68× | 1.71× |
| Full | Combined | 48.944 / 55.763 | 20.316 / 27.281 | 20.760 / 29.038 | 20.004 / 24.717 | 0.98× | 2.41× | 2.36× | 2.45× |

## What Auto chose

The harness passes one sample per complete eight-tick cycle to an independent [GpuWorkload](../../src/IspcSharp.Vulkan/GpuWorkload.cs) for each stage. Each sample includes CPU preparation, the GPU wait if applicable, encoding, packet consumption and release. Two cycles per backend warm up each path. Nine more per backend determine the median, reversing the order after each pair. The GPU must cut elapsed time by more than 5% to win. The decision is fixed after tick 176 of warm-up. Shorter custom runs may still be calibrating when timing starts. Only one backend runs per stage in each measured tick.

Across 16 Auto JVMs, both one-worker churn runs chose GPU for players and SIMD for NPCs. The other 14 chose SIMD for both. Those two GPU choices agree with the 6.6% reduction in the one-worker churn player median. Four-worker packed and resize player medians were about 1% lower on GPU, below the selection margin.

[Decisions for each JVM](results/gpu/selection.csv) come from the selector. Auto and a fixed mode can use the same backend and still show different times because their warm-up histories and JVM compilation differ. A lower Auto median by itself does not establish a benefit from GPU execution.

## What changed in the library

The [updated Vulkan runtime](../SubmissionResults.md) keeps staging buffers mapped, pools completed transfers and reuses compatible command buffers. The bridge submits each stage as one command list, with a single wait and partial readbacks into reusable arrays. A player tick with no queries or priority changes skips submission. The same command list is reused after completion. The earlier immediate path waited separately for upload, dispatch and download.

The runtime also supports three queued submissions with ordered asynchronous completion. The [library benchmark](../SubmissionResults.md) tests that throughput separately. RSProt waits once for each stage because the current packet needs this tick’s visibility. Deferring those masks until the next tick would change the result.

## Kernel comparison

I ran the [original visibility kernels with the updated library](https://github.com/JayArrowz/IspcSharp/blob/a2263acf46e9f6da3d782200200909e12be86309/benchmarks/Rsprot/GPU.md) before changing the kernels and bridge. Both runs used the same hardware, workers, scenarios and sampling protocol. The table compares the [control samples](https://github.com/JayArrowz/IspcSharp/blob/a2263acf46e9f6da3d782200200909e12be86309/benchmarks/Rsprot/results/gpu/results.csv) with this run. Times are combined medians. Negative changes mean less time. The stage changes refer to forced GPU. SIMD and stock show the change in their own combined medians between runs.

| Workload | Workers | Dense GPU (ms) | Rewritten GPU (ms) | Players Δ | NPCs Δ | Combined Δ | SIMD Δ | Stock Δ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Packed | 1 | 27.734 | 27.914 | +1.0% | -2.3% | +0.7% | +4.6% | -1.8% |
| Packed | 4 | 13.470 | 12.523 | -6.3% | -6.9% | -7.0% | +5.9% | -0.7% |
| Resize | 1 | 38.775 | 38.249 | -1.1% | -4.7% | -1.4% | -4.2% | -3.0% |
| Resize | 4 | 16.635 | 15.834 | -4.7% | -2.6% | -4.8% | -0.5% | +1.7% |
| Mixed | 1 | 8.279 | 7.723 | -8.1% | -6.8% | -6.7% | -1.1% | +0.3% |
| Mixed | 4 | 7.129 | 5.649 | -24.0% | -18.5% | -20.8% | +0.7% | +2.0% |
| Churn | 1 | 26.068 | 24.821 | -4.5% | -4.8% | -4.8% | -0.5% | -2.2% |
| Churn | 4 | 15.949 | 19.555 | +21.3% | +21.2% | +22.6% | +0.2% | +6.1% |

Combined GPU time fell in six of eight cases. Packed with one worker was 0.7% slower, within the observed variation of the CPU controls. Four-worker churn was 22.6% slower. The two rewritten GPU trials had medians of 15.12 and 23.36 ms and recorded 14 and 87 ms of JVM compilation during measurement. Compilation counters alone cannot explain the difference. The GPU medians for four-worker resize also varied, from 15.17 to 17.02 ms, reversing a small lead over SIMD in the first trial. These are separate JVM runs of the full pipeline, so small changes cannot be attributed confidently to a single optimisation.

## Where the time goes

**Could the complete tick take less than 1 ms?** Optimising only these GPU calls could not get the measured one-worker pipeline there. In the mixed case the player and NPC device dispatches took 18.0 and 24.6 µs respectively. Even removing the *entire* cost of both native GPU calls would leave a measured median of 7.627 ms elsewhere.

These are one-worker millisecond medians from the [instrumented GPU replay](results/gpu/profile.csv). For each tick the last column subtracts both batch calls from the combined time *before* taking the median. It includes JVM preparation, view maintenance, list rebuilding, selection, packet encoding and release. It is a limit for this division of work. A different architecture could change those costs. Instrumented and uninstrumented timings are separate.

| Workload | Wall time | Inside both batch calls | Outside both batch calls |
|---|---:|---:|---:|
| Packed | 26.487 | 0.889 | 25.979 |
| Resize | 38.465 | 1.142 | 37.187 |
| Mixed | 8.491 | 0.845 | 7.627 |
| Churn | 25.982 | 1.077 | 24.730 |

The following **microseconds per tick** isolate native player planning and NPC selection. The GPU columns for planning and selection measure the CPU work still needed after readback. Batch columns cover the complete native GPU calls, including query building and merging for players. For mixed NPCs the selection loop saves about 61 µs, but the added batch costs about 422 µs before counting JVM preparation. Single-worker churn players save about 1,484 µs in planning, enough to cover their 544 µs batch.

| Workload | SIMD plan | GPU plan | Player batch | SIMD NPC selection | GPU NPC selection | NPC batch |
|---|---:|---:|---:|---:|---:|---:|
| Packed | 1282.5 | 657.5 | 491.4 | 256.0 | 144.7 | 396.8 |
| Resize | 2710.0 | 1228.0 | 560.1 | 360.6 | 198.9 | 438.4 |
| Mixed | 913.1 | 661.5 | 418.3 | 160.5 | 99.8 | 421.8 |
| Churn | 3627.6 | 2143.8 | 544.3 | 495.9 | 371.2 | 506.1 |

The [separate timing build](diagnostics/GpuTiming.cs) uses Vulkan timestamps for each command. Values are **median microseconds per tick** on one worker. The host clock covers staging through readback. The player query builder and the host mask update fall outside this interval. Fence wait overlaps device execution. The device intervals include intervening barriers. NPC readback covers both output buffers. The columns are independent medians and should not be summed. [Native timings](results/gpu/profile.csv) and [device timestamps](results/gpu/vulkan.csv) come from separate instrumented runs.

| Workload | Stage | Host | Fence wait | Upload | Dispatch | Readback |
|---|---|---:|---:|---:|---:|---:|
| Packed | Players | 489.5 | 460.8 | 35.7 | 31.7 | 10.4 |
| Packed | NPCs | 512.5 | 472.9 | 33.8 | 22.5 | 11.7 |
| Resize | Players | 734.3 | 681.4 | 56.5 | 108.5 | 24.6 |
| Resize | NPCs | 674.2 | 576.0 | 38.8 | 41.0 | 19.4 |
| Mixed | Players | 424.9 | 407.3 | 19.0 | 18.0 | 6.6 |
| Mixed | NPCs | 515.8 | 480.2 | 72.3 | 24.6 | 8.7 |
| Churn | Players | 511.9 | 446.0 | 28.9 | 22.0 | 8.5 |
| Churn | NPCs | 594.8 | 497.6 | 61.3 | 24.6 | 12.2 |

## How the kernels changed

The JVM reuses a single off-heap transfer block. The native bridge retains four Vulkan buffers across ticks, with **8.69 MiB** of capacity before staging and driver allocations. It sends the active prefix of the input, with a separate transfer when priority overrides change. The [kernels](native/GpuVisibility.cs) pack 32 decisions into a word. Each lane contributes either zero or a unique bit. Their sum gives the exact mask, including bit 31. IspcSharp emits a native 32-lane integer reduction on the RTX 3080 and a shared-memory implementation on the portable path. Neither predicate uses floating point.

### Players

The original shader tested every pair of 2,048 slots and returned 512 KiB for every tick. [PlayerTiles.cs](native/PlayerTiles.cs) now compares the current columns and viewer headers with the last GPU snapshot. This matters when Auto has run several CPU ticks in between.

1. For each group of 32 targets, build a bounding box over the visible candidates. Split a box wider than 128 tiles on its longest axis so a long teleport does not force every intervening viewer to check the group.
2. Use CPU SIMD to intersect these boxes with the viewer’s build area and largest applicable radius. Unbounded priority bypasses this rejection. Remove stale words when groups leave the view. A viewer change invalidates the row, a target change invalidates its group and an override change refreshes every row. Vacant viewer slots never dispatch.
3. Upload one index per pending word. Each GPU group resolves exact plane, visibility, priority override and radius tests. The 512 KiB override matrix stays resident. Each forced trial uploaded it once.
4. Merge the compact readback into the persistent **host** visibility cache. Viewer workers need this mask for both resolution passes. Keeping it on the host lets them use unchanged words without another GPU read.

### NPCs

[The overlay](bridge/attach.py) collects each viewer’s occupied zones in RSProt order once, then reuses that list during packet construction. [GpuBatch.kt](bridge/GpuBatch.kt) packs a zone once for all its viewers. The fifth column holds NPC IDs so an NPC moving between zones keeps its identity.

Each viewer supplies the occupied span of its previous membership bitset. Consecutive viewers with identical lists share a slice after an exact comparison. The shader checks distance, plane and build bounds, looks up each ID and returns two words per 32 candidates. One marks visible NPCs and the other marks visible previous members. [The native consumer](native/Visibility.cs) derives the original scores of 0, 1 and 2 from those bits. Padding never participates in selection.

The CPU retains observer filters, priority queues, tie-breaking at the 149-slot cap, ordered list updates, packet encoding and buffer ownership. These operations are part of the timed result. Moving them to the GPU would require preserving the exact order of replacements, movement and extended masks.

### Transfers

The following are averages in **KiB per tick** for forced GPU runs, including setup and verification. Player counts include cached ticks, the query indices and the initial priority upload amortised over 285 ticks. The last column compares dispatched player pairs with the dense 2,048² baseline. [Transfer counters](results/gpu/transfers.csv) exclude driver traffic and host copies.

| Workload | Player upload | Player readback | NPC upload | NPC readback | Player pairs skipped |
|---|---:|---:|---:|---:|---:|
| Packed | 172.06 | 67.72 | 139.40 | 62.50 | 86.8% |
| Resize | 287.24 | 181.44 | 154.86 | 89.36 | 64.6% |
| Mixed | 115.86 | 11.52 | 347.27 | 46.88 | 97.7% |
| Churn | 122.29 | 17.95 | 328.56 | 58.61 | 96.5% |

The benchmark covers root-world players and root-world NPC zones of up to 2,048 slots. Other worlds and oversized zones retain their prior paths. The NPC input reserves 65,536 block queries, 131,072 padded candidate slots and 1,048,576 additional membership words in a shared capacity. A capacity overrun stops the trial.

## Byte compatibility

The [untimed replay](jvm/Parity.kt) starts a fresh world with the same setup and runs 64 consecutive ticks per workload. It hashes the length-prefixed player packets, NPC packets, ordered lists and crowd radii for all 2,000 viewers each tick. All **320 per-tick SHA-256 digests** matched the single-worker stock references for the [four primary workloads](results/gpu/parity.csv) and the [all-actor workload](results/gpu/full-parity.csv) in each of these configurations.

| Linux x64 path | Workers | Modes checked | Matched ticks per mode |
|---|---:|---|---:|
| CPU | 4 | Scalar and AVX2 | 320 / 320 |
| NVIDIA RTX 3080, 32-lane subgroup reduction | 4 | Forced GPU and switching | 320 / 320 |
| Mesa llvmpipe, shared-memory reduction | 1 | Forced GPU and switching | 320 / 320 |

The switching test changes the player backend every tick and the NPC backend every two ticks, exercising all four combinations. The timed Auto mode uses measured costs instead. The software driver is a portability check only. Both Vulkan implementations ran on the same Linux x64 host. ARM64, other physical GPUs and other operating systems remain unverified. [The checker](diagnostics/parity.py) can compare another compatible host against these reference digests.

## Validation and timing

- The [runner](benchmark.py) used [IspcSharp 4aa7716](https://github.com/JayArrowz/IspcSharp/commit/4aa771656a93f23bbc89096ef1bf6d0d5721c12d), Linux x64, NVIDIA driver 620.85.02, JBR 25.0.3 with `-Xbatch`, .NET SDK 11.0.100 and eight AVX2 lanes. CPU affinity was logical CPU 4 for one worker and CPUs 4, 1, 2 and 3 for four workers, on distinct physical cores. Worker counts refer to protocol workers.
- All 64 primary JVM trials ran sequentially. Each configuration used two fresh JVMs with execution order reversed on the second pass. Each JVM ran 192 warm-up ticks and 64 measured ticks. Each table cell pools 128 observations and uses the 122nd sorted value for p95. The timers cover the [whole update](README.md#validation-and-timing), excluding device startup, verification, network transport and unrelated game logic.
- All eight scenario/fork groups matched the single-worker stock trial byte-for-byte for the eight consecutive ticks captured before and eight after timing. Captures include ordered player and NPC lists plus crowd radii. The 4,096 timed samples check aggregate payload sizes per stage per tick. Full packet comparisons run outside the timers. Separate fixtures check priority overrides, membership above ID 32,767, movement and field boundaries, observer-specific hits, worlds, cache invalidation and worker ownership.

## Longer runs

Both four-worker checks used two fresh JVMs per mode with 128 measured ticks each. Mixed used 768 warm-up ticks and churn used 384. Captured packets and lists matched stock, as did timed payload sizes. Auto chose SIMD for both stages throughout the measured ticks. These runs stay separate from the primary tables. Values are median / p95 in milliseconds.

| Workload | Stage | Stock | SIMD | GPU | Auto | GPU vs SIMD | SIMD vs stock | GPU vs stock | Auto vs stock |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Mixed | Players | 18.243 / 22.480 | 2.044 / 2.575 | 2.746 / 4.393 | 2.030 / 3.179 | 0.74× | 8.93× | 6.64× | 8.99× |
| Mixed | NPCs | 7.041 / 11.043 | 2.428 / 3.081 | 3.549 / 5.145 | 2.649 / 4.200 | 0.68× | 2.90× | 1.98× | 2.66× |
| Mixed | Combined | 25.349 / 30.724 | 4.522 / 5.437 | 6.491 / 9.233 | 4.634 / 7.937 | 0.70× | 5.61× | 3.91× | 5.47× |
| Churn | Players | 23.492 / 24.607 | 6.361 / 7.110 | 6.340 / 8.209 | 6.004 / 8.665 | 1.00× | 3.69× | 3.71× | 3.91× |
| Churn | NPCs | 14.355 / 15.214 | 6.761 / 8.827 | 8.075 / 11.028 | 7.255 / 10.194 | 0.84× | 2.12× | 1.78× | 1.98× |
| Churn | Combined | 37.882 / 39.461 | 13.158 / 15.910 | 14.750 / 18.298 | 13.343 / 16.898 | 0.89× | 2.88× | 2.57× | 2.84× |

The GPU churn medians were 14.88 and 14.56 ms. The 23.36 ms second trial in the main comparison did not repeat. CPU SIMD still took less time than GPU for combined updates on both workloads. Longer warm-up did not eliminate all compilation during timing.

- Mixed [samples](results/gpu/warmup.csv), [compilation](results/gpu/warmup-compilation.csv) and [decisions](results/gpu/warmup-selection.csv)
- Churn [samples](results/gpu/churn-warmup.csv), [compilation](results/gpu/churn-warmup-compilation.csv) and [decisions](results/gpu/churn-warmup-selection.csv)

## Reproduce

Use the [Linux prerequisites](README.md#reproduce) and a physical Vulkan 1.3 device. Run from `benchmarks/Rsprot` and choose four available CPU cores. Timed GPU trials require a physical device. Omitting `--gpu` retains the original CPU-only comparison.

```sh
set -o pipefail
./compare.sh --gpu --cpus 4,1,2,3 --workers 1 4 2>&1 | tee comparison.log
python3 diagnostics/transfers.py comparison.log
python3 summarize.py target/gpu/results.csv 2 64 --workers 1 4
python3 benchmark.py --gpu --scenario full --cpus 4,1,2,3 --workers 1 4 --warm 192 --ticks 64 --runs 2
python3 benchmark.py --gpu --scenario mixed --cpus 4,1,2,3 --workers 4 --warm 768 --ticks 128 --runs 2
python3 benchmark.py --gpu --scenario churn --cpus 4,1,2,3 --workers 4 --warm 384 --ticks 128 --runs 2
CPU=4 bash diagnostics/profile_gpu.sh
python3 diagnostics/parity.py --workers 4
python3 diagnostics/parity.py --full --workers 4
VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json python3 diagnostics/parity.py --portable --workers 1 --engines GPU Auto
VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json python3 diagnostics/parity.py --full --portable --workers 1 --engines GPU Auto
```

Use `results/gpu/results.csv` as input to regenerate the published tables and run `python3 ../charts.py` after updating this report. [The diagnostic runner](diagnostics/README.md) writes its output to `target/gpu/`. It uses 64 measured ticks per JVM, one JVM per scenario and mode, after the same 192 warm-up ticks. The timestamp runs require device timestamp support. The NativeAOT build raised trimming and single-file warnings for GPU layout reflection and Silk.NET loader paths. The tested Linux configuration loaded the driver successfully.
