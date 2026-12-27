# RSProt updates with a GPU-resident world

**2,000 players · 10,000 NPCs · RSProt 243 desktop · Ryzen 9 5900X · RTX 3080 · Linux x64**

With all 12,000 actors moving and speaking, **joint GPU submission with four workers** produced all 4,000 packets in **2.175 ms** at the median. With the same worker count, stock RSProt took **50.866 ms** and CPU SIMD took **20.590 ms**. That gives a **23.39×** speedup over stock. The same configuration had the lowest p95 at **2.707 ms**.

**All 20 combinations of workload, submission mode and worker count improved at both median and p95** compared with the previous resident build. The joint GPU commands took **0.685 ms** at the Full median and **0.711 ms** at p95 in a separate Vulkan profile. The complete Full update still exceeded 1 ms. [Regression checks](#correctness-and-regression-checks) · [Hardware counters](#hardware-counters) · [JVM profile](#jvm-publication)

![GPU speedups over CPU SIMD with one and four workers. Individual stages use separate GPU submissions and combined results use a joint submission.](results/resident/speedup.svg)

## What the comparison measures

Each tick starts with actor mutations and ends after the 2,000 player and 2,000 NPC packets have been published and released. This includes mapped input writes, submission, synchronization, GPU writes to host-visible memory, copying ordered membership lists and Netty publication. Timed consumers read packet lengths. Separate correctness runs read every payload byte. Socket transmission, encryption and subsequent network reads are outside the timers.

| Column | Implementation |
|---|---|
| Stock | Unmodified RSProt JAR |
| SIMD | Existing IspcSharp AVX2 implementation with CPU packet generation |
| Pipeline | [Previous GPU implementation](Pipeline.md) rerun here with JVM snapshots, shared mask templates and a copy into Netty |
| Serial | Resident implementation with separate player and NPC submissions and waits |
| Joint | Same resident implementation with a single submission and wait for both packets |

**Serial** describes GPU scheduling. The protocol workers still run with the indicated CPU budget. **Joint** performs the NPC mutations before GPU submission. Splitting it at the original JVM method boundary would attribute most NPC work to players. The dashes mark unavailable timings. Each speedup is the reference median divided by **Serial** for player and NPC rows or **Joint** for combined rows. Higher than 1× favours the new implementation.

Each timing is **median / p95 in milliseconds** for all viewers. Combined times come from individual ticks before aggregation. The p95 uses nearest rank. Ratios use unrounded values.

### Workloads

- **Packed** places 1,792 viewers in rooms with 255 other players and the remaining 208 with 207 others. Each sees 125 NPCs. Player colours, animations, hits and overhead text exercise the mask encoders.
- **Resize** starts with five rooms of 400 players. A rotating sixteenth moves between rooms. Adaptive radii and priority overrides exercise promotion and removal. The 255-neighbour target can be exceeded during transitions.
- **Mixed** keeps 15 neighbours and 80 NPCs nearby. Half of each population walks and one eighth speaks each tick.
- **Churn** starts with 24 neighbours and 125 nearby NPCs. Players switch rooms, regions, planes and visibility. NPCs teleport between zones. Up to 157 candidates compete for 149 places, with priority for retained NPCs.
- **Full** moves all 2,000 players and 10,000 NPCs and gives each overhead text on every tick, plus the crowded player masks. Seven full rooms and 73 smaller rooms cover all NPC groups. Visibility remains local.

## Single thread

| Workload | Stage | Stock | SIMD | Pipeline | Serial | Joint | Resident vs SIMD | Resident vs stock | Resident vs Pipeline |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Packed | Players | 76.290 / 85.518 | 22.336 / 23.962 | 4.871 / 6.553 | 1.225 / 1.579 | — | 18.24× | 62.28× | 3.98× |
| Packed | NPCs | 30.059 / 31.152 | 3.463 / 3.802 | 3.158 / 3.484 | 0.747 / 1.243 | — | 4.64× | 40.24× | 4.23× |
| Packed | Combined | 106.213 / 116.414 | 25.776 / 27.561 | 8.065 / 10.024 | 2.011 / 2.748 | 1.874 / 2.400 | 13.75× | 56.68× | 4.30× |
| Resize | Players | 105.014 / 113.172 | 35.283 / 37.807 | 4.924 / 6.408 | 1.337 / 1.582 | — | 26.40× | 78.56× | 3.68× |
| Resize | NPCs | 34.503 / 36.967 | 4.704 / 5.399 | 3.090 / 3.745 | 0.741 / 1.139 | — | 6.35× | 46.56× | 4.17× |
| Resize | Combined | 139.775 / 149.400 | 39.970 / 42.930 | 8.051 / 10.178 | 2.083 / 2.637 | 2.043 / 2.556 | 19.56× | 68.41× | 3.94× |
| Mixed | Players | 41.883 / 53.718 | 4.328 / 4.808 | 1.771 / 2.215 | 0.750 / 0.941 | — | 5.77× | 55.85× | 2.36× |
| Mixed | NPCs | 21.073 / 29.032 | 3.285 / 3.699 | 2.536 / 3.248 | 0.727 / 1.046 | — | 4.52× | 29.00× | 3.49× |
| Mixed | Combined | 63.234 / 75.053 | 7.643 / 8.441 | 4.344 / 5.404 | 1.483 / 2.034 | 1.419 / 1.789 | 5.39× | 44.57× | 3.06× |
| Churn | Players | 73.202 / 95.960 | 14.948 / 15.953 | 4.238 / 5.863 | 0.941 / 1.301 | — | 15.89× | 77.81× | 4.50× |
| Churn | NPCs | 48.970 / 76.800 | 11.935 / 13.388 | 4.347 / 5.709 | 0.908 / 1.279 | — | 13.15× | 53.94× | 4.79× |
| Churn | Combined | 122.333 / 168.196 | 26.992 / 29.533 | 8.700 / 10.605 | 1.874 / 2.393 | 1.748 / 2.259 | 15.44× | 69.99× | 4.98× |
| Full | Players | 86.913 / 110.341 | 26.274 / 27.522 | 5.590 / 6.845 | 1.404 / 1.948 | — | 18.72× | 61.92× | 3.98× |
| Full | NPCs | 39.619 / 59.014 | 10.520 / 13.355 | 5.025 / 7.904 | 0.977 / 1.433 | — | 10.77× | 40.54× | 5.14× |
| Full | Combined | 126.385 / 161.214 | 36.884 / 41.574 | 10.757 / 13.836 | 2.410 / 3.219 | 2.187 / 3.026 | 16.86× | 57.78× | 4.92× |

## Parallel (4 workers)

| Workload | Stage | Stock | SIMD | Pipeline | Serial | Joint | Resident vs SIMD | Resident vs stock | Resident vs Pipeline |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Packed | Players | 26.768 / 36.469 | 9.049 / 11.221 | 4.314 / 6.593 | 1.132 / 1.493 | — | 8.00× | 23.66× | 3.81× |
| Packed | NPCs | 8.604 / 13.474 | 2.555 / 3.105 | 3.809 / 4.933 | 0.835 / 1.519 | — | 3.06× | 10.30× | 4.56× |
| Packed | Combined | 35.706 / 48.441 | 11.805 / 14.054 | 8.262 / 13.956 | 1.974 / 2.888 | 1.813 / 2.373 | 6.51× | 19.70× | 4.56× |
| Resize | Players | 33.579 / 39.008 | 12.192 / 13.862 | 4.620 / 6.365 | 1.265 / 1.485 | — | 9.64× | 26.55× | 3.65× |
| Resize | NPCs | 10.016 / 11.563 | 3.044 / 3.604 | 3.949 / 5.957 | 0.805 / 1.335 | — | 3.78× | 12.44× | 4.91× |
| Resize | Combined | 43.625 / 49.147 | 15.275 / 17.143 | 8.689 / 15.448 | 2.058 / 2.837 | 2.002 / 2.467 | 7.63× | 21.80× | 4.34× |
| Mixed | Players | 19.266 / 29.354 | 2.280 / 2.813 | 2.322 / 4.039 | 0.747 / 1.006 | — | 3.05× | 25.78× | 3.11× |
| Mixed | NPCs | 8.187 / 14.175 | 2.838 / 3.772 | 3.532 / 4.650 | 0.831 / 1.350 | — | 3.42× | 9.85× | 4.25× |
| Mixed | Combined | 27.314 / 42.866 | 5.151 / 6.334 | 5.902 / 8.509 | 1.582 / 2.306 | 1.641 / 2.198 | 3.14× | 16.64× | 3.60× |
| Churn | Players | 30.803 / 38.556 | 6.845 / 8.230 | 3.788 / 5.395 | 1.122 / 1.533 | — | 6.10× | 27.46× | 3.38× |
| Churn | NPCs | 20.644 / 25.448 | 8.364 / 10.869 | 5.710 / 7.299 | 1.398 / 1.890 | — | 5.98× | 14.77× | 4.09× |
| Churn | Combined | 51.514 / 62.585 | 15.306 / 19.424 | 9.434 / 13.882 | 2.570 / 3.356 | 2.388 / 2.981 | 6.41× | 21.57× | 3.95× |
| Full | Players | 34.080 / 37.056 | 11.217 / 13.622 | 5.314 / 8.318 | 1.228 / 2.295 | — | 9.14× | 27.76× | 4.33× |
| Full | NPCs | 16.611 / 19.225 | 9.201 / 19.638 | 6.800 / 13.705 | 1.088 / 2.224 | — | 8.46× | 15.27× | 6.25× |
| Full | Combined | 50.866 / 54.754 | 20.590 / 36.864 | 12.150 / 28.861 | 2.326 / 4.361 | 2.175 / 2.707 | 9.47× | 23.39× | 5.59× |

## Where the time goes

[Separate profiling run](diagnostics/profile_resident.py) · [Per-tick data](results/resident/profile.csv)

One worker, one fresh JVM per workload and mode, 192 warm-up and 64 measured ticks. The instrumented library uses Vulkan timestamps around the commands. Values are medians in ms unless specified. Input is decimal kB of changed records or snapshot data copied to device-local storage. Packets includes visibility, history, selection, bit packing, mask assembly and writes into mapped output. Command intervals include dependencies and may overlap other work. The joint packet column covers both dispatches together.

GPU time spans the command intervals. Native time includes command setup, submission, waiting and timestamp retrieval. The fence wait overlaps GPU execution. Outside native is the tick time minus that native interval, including JVM actor mutations, bridge calls, list publication and release. These columns describe nested measurements. Totals use per-tick sums before taking medians. The headline benchmark disables timestamp collection.

| Workload | Path | Input kB | Upload | Reset | Changes | Zones | Packets | GPU median / p95 | Native | Outside native |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Packed | Pipeline | 2453.2 | 0.115 | 0.000 | 0.000 | 0.000 | 1.978 | 2.096 / 3.589 | 2.801 | 6.154 |
| Packed | Serial | 232.0 | 0.014 | 0.006 | 0.018 | 0.006 | 0.734 | 0.778 / 0.816 | 0.885 | 1.325 |
| Packed | Joint | 232.0 | 0.003 | 0.008 | 0.018 | 0.006 | 0.703 | 0.738 / 0.778 | 0.813 | 1.198 |
| Resize | Pipeline | 2890.7 | 0.130 | 0.000 | 0.000 | 0.000 | 1.859 | 1.986 / 3.315 | 2.715 | 5.971 |
| Resize | Serial | 238.9 | 0.013 | 0.006 | 0.018 | 0.006 | 0.720 | 0.764 / 0.808 | 0.872 | 1.146 |
| Resize | Joint | 238.9 | 0.003 | 0.008 | 0.018 | 0.006 | 0.825 | 0.861 / 0.906 | 0.954 | 1.211 |
| Mixed | Pipeline | 1946.2 | 0.110 | 0.000 | 0.000 | 0.000 | 1.085 | 1.195 / 1.209 | 1.357 | 2.630 |
| Mixed | Serial | 216.0 | 0.016 | 0.007 | 0.014 | 0.006 | 0.486 | 0.530 / 0.569 | 0.648 | 1.036 |
| Mixed | Joint | 216.0 | 0.003 | 0.014 | 0.013 | 0.006 | 0.426 | 0.464 / 0.502 | 0.559 | 0.946 |
| Churn | Pipeline | 2450.8 | 0.177 | 0.000 | 0.000 | 0.000 | 1.643 | 1.812 / 2.217 | 2.502 | 5.781 |
| Churn | Serial | 282.7 | 0.015 | 0.007 | 0.019 | 0.008 | 0.541 | 0.590 / 0.623 | 0.694 | 1.185 |
| Churn | Joint | 282.7 | 0.003 | 0.010 | 0.020 | 0.009 | 0.558 | 0.600 / 0.628 | 0.666 | 1.218 |
| Full | Pipeline | 2619.2 | 0.148 | 0.000 | 0.000 | 0.000 | 2.341 | 2.471 / 3.808 | 3.208 | 7.996 |
| Full | Pipeline Players | 1000.9 | 0.058 | 0.000 | 0.000 | 0.000 | 1.697 | 1.755 / 3.053 | 2.112 | 3.895 |
| Full | Pipeline NPCs | 1618.3 | 0.090 | 0.000 | 0.000 | 0.000 | 0.655 | 0.742 / 0.757 | 1.121 | 4.111 |
| Full | Serial | 384.0 | 0.019 | 0.007 | 0.022 | 0.006 | 0.686 | 0.740 / 0.761 | 0.897 | 1.545 |
| Full | Serial Players | 64.0 | 0.003 | 0.004 | 0.016 | 0.000 | 0.554 | 0.577 / 0.592 | 0.631 | 0.765 |
| Full | Serial NPCs | 320.0 | 0.016 | 0.003 | 0.006 | 0.006 | 0.131 | 0.162 / 0.169 | 0.221 | 0.781 |
| Full | Joint | 384.0 | 0.003 | 0.010 | 0.022 | 0.006 | 0.644 | 0.685 / 0.711 | 0.757 | 1.461 |

The Full joint profile spent **0.644 ms** in packet work. Its median input was 384 kB for all actors, compared with 2,619.2 kB for the previous pipeline. The median output was 11,235,359 bytes. The joint upload interval includes overlapping commands and is unsuitable for estimating isolated PCIe bandwidth.

## What changed on the GPU

The player kernel assigns **eight slots per lane** to 256 lanes. The previous layout assigned 16 slots to each of 128 lanes. Both cover the complete 2,048-slot history. A workgroup still owns exactly one viewer. The JVM neither ranks NPCs nor assembles packet bits on this path.

- [IspcSharp's workgroup functions](../../src/IspcSharp.Vulkan/Shaders/Workgroup.glsl) compute an exclusive sum inside each subgroup and combine one shared total per subgroup. The segmented carry uses relative shuffles to propagate quiet runs across tile boundaries. The player pass still starts at index one and aligns to a byte boundary after each pass.
- [Player classification](native/Shaders/players.comp) spreads strided event reads across shared-memory banks by permuting the low index bits. Each subgroup contributes a bit mask of nonempty passes. Every lane takes the same skip decision. Pass zero always runs to publish the ordered membership list.
- The player dispatch interleaves eight groups of 250 viewers. Long packet writes can proceed while other workgroups prepare short rows. History and output use the same viewer index. Each warp writes adjacent words into a payload starting on a 128-byte boundary. The mapping is a permutation, so packet order stays unchanged. The hardware counters cannot establish how much scheduling overlap occurred.
- [NPC selection](native/Shaders/select.glsl) uses the same prefix implementation with 128 lanes, in ordinary viewer order. Wider groups helped players more consistently and would consume extra lanes for short NPC rows.
- The [runtime](native/ResidentWorld.cs) checks for fixed full 32-lane subgroups, arithmetic, relative shuffle and the device's maximum linear workgroup size. The 128-lane shared-memory path remains available for either packet type independently. The two existing nonresident packet binaries are unchanged.
- Input changes stay on the ordered compute queue. In the [library experiment](../StreamResults.md#full-subgroups-and-copy-queues), a dedicated asynchronous copy queue cost 48.5 vs 40.2 µs for 64 kB and 55.9 vs 47.4 µs for 320 kB. Those numbers include queue submission and completion. The resident mode keeps copies and dispatches together.

### Workgroup selection

[Two instrumented runs per variant](results/resident/widths.csv) on CPU 8 measured median packet dispatches in milliseconds. Each cell is the midpoint of the two per-run medians, with 192 warm-up ticks and 64 samples per run. The first five variants ran in reverse order on the second pass. The 256-lane skip variant was a follow-up. The screen preceded the final JVM cleanup change. Each run also checked the binary captures against stock. The skip test changes only the player shader.

| Lanes and scheduling | Full players | Churn players | Full NPCs | Churn NPCs |
|---|---:|---:|---:|---:|
| 128 in order | 0.881 | 0.513 | 0.142 | 0.147 |
| 128 interleaved | 0.807 | 0.533 | 0.153 | 0.141 |
| 64 interleaved | 1.050 | 0.774 | 0.162 | 0.140 |
| 256 interleaved | 0.662 | 0.404 | 0.137 | 0.150 |
| 128 interleaved, skip empty passes | 0.716 | 0.517 | 0.149 | 0.138 |
| 256 interleaved, skip empty passes | 0.599 | 0.402 | 0.137 | 0.139 |

### Hardware counters

![RTX 3080 hardware counters before and after optimisation.](results/resident/counters.svg)

[Full joint submission samples](results/resident/counters.csv) from NVIDIA Nsight Systems 2026.5.2 on the RTX 3080. Both traces used one protocol worker. The former trace came from the previous profiling session at [7cdc48f](https://github.com/JayArrowz/IspcSharp/commit/7cdc48f98737cd54665add42f77fb492950ded12). The current trace uses the final shaders and fused JVM path.

| Metric | Previous | Current |
|---|---:|---:|
| GPU interval | 1.154 ms | **0.722 ms** |
| SM activity | 95.0% | 96.9% |
| Compute warp slots occupied | 30.4% | 54.5% |
| SM instruction issue | 15.5% | 23.5% |
| SM ALU pipe throughput | 12.6% | 21.8% |
| Active threads per warp | 22.8 | 24.1 |
| Register allocation | 27.8% | 69.5% |
| Shared memory allocation | 27.1% | 20.0% |
| PCIe write throughput | 44.1% | 69.4% |

The shorter tiles put more warps in flight. Total register allocation rose even as throughput improved. These measurements do not demonstrate lower register pressure per thread. A [diagnostic patch](diagnostics/shared-base.patch) moved pass totals to shared memory to shorten their live ranges. Both stock captures matched. [That trace](results/resident/register-test.csv) showed 80.5% register allocation, 55.3% warp occupancy and 0.801 ms GPU time. The experiment added barriers and was slower overall. The selected kernel keeps the totals local. PCIe writes now consume a larger fraction of available bandwidth. Any device-local staging experiment needs to include the final transfer back to the host.

The [extractor](diagnostics/hardware_counters.py) averages samples at least 20 µs inside each Vulkan window and takes the median across 64 measured ticks. The GA10x set was sampled at 50 kHz. SM activity uses 100% minus idle SM unused warp slots. Device-wide counters can include work from other processes. Instruction issue measures how often the schedulers issue instructions. It does not measure a percentage of individual CUDA cores. See [NVIDIA's metric definitions](https://docs.nvidia.com/nsight-systems/UserGuide/index.html#gpu-metrics). Timestamp profiles and counter traces are separate experiments.

## JVM publication

[One-worker Full profile](results/resident/publication.csv) from the [instrumented Kotlin overlay](diagnostics/profile_publication.py). Each cell is the median of 64 per-tick sums over the two phases in milliseconds. The JVM timers enclose some of the GPU work, so do not add them to the Vulkan table.

| Work | Separate | Joint |
|---|---:|---:|
| Mutations and adaptive resize | 0.321 | 0.330 |
| Ownership checks, native call and wait | 0.907 | 0.776 |
| Publish packets and finish each viewer | 0.743 | 0.805 |
| Remaining global cleanup | 0.144 | 0.157 |
| Consume and release | 0.030 | 0.032 |

The bridge keeps dirty flags and the shared colour/hit field in JVM arrays. Only the first change allocates a slot in the tick log. The mapping lives until world shutdown. Each output now starts with 2,000 consecutive 1 KiB headers containing lengths, counts and member IDs. Payloads use a 40,064-byte stride. Reading the headers no longer requires jumping across the payload region.

After the fence, each worker publishes a viewer's list and Netty view and completes that viewer's update in a single traversal. Global repository cleanup still follows the worker join. The overlay also drops a duplicate reset of the player's extended information. The reference-count check still rejects a row retained across ticks. For a real server, add explicit send-completion ownership before reusing the mapped storage.


## Implementation and limits

1. **Incremental input.** The [resident overlay](bridge/resident_overlay.py) intercepts RSProt setters. The [JVM bridge](bridge/Resident.kt) coalesces changed fields into one 32-byte mapped record per affected actor. It seeds the world once and sends only the populated prefixes thereafter. The CPU still runs the game's mutation loops and RSProt's adaptive radius logic. Device passes still reset transient fields and classify viewers each tick.
2. **Buffer transfers.** [IspcSharp.Vulkan on main](../StreamResults.md#copies-between-gpu-buffers) adds typed, range-checked buffer copies with dependency tracking. The [native bridge](native/ResidentWorld.cs) reuses mapped input and device-local world buffers. The RSProt data layout and shaders live on the benchmark branch.
3. **Movement and masks.** The [change kernels](native/Shaders/changes.comp) generate movement codes, low-resolution region transitions and the fixture's desktop mask bytes. They cache appearance versions, encode hits for the player and other viewers, and omit speech on player promotion. This removes the JVM packet templates and per-tick world snapshot.
4. **Spatial index.** [Zone updates](native/Shaders/zones.comp) compact surviving IDs only in dirty NPC zones and order arrivals by ID to match this fixture's mutation order. Each viewer walks a 7×7 zone window on the GPU. The table has 4,096 slots and up to 256 occupants per zone. Hash collisions and overflows invalidate the packet.
5. **Parallel packet work.** [Player lanes](native/Shaders/players.comp) use a segmented prefix scan for skip runs. [NPC lanes](native/Shaders/select.glsl) compact candidates, replace lower-priority newcomers with retained members in order and trim trailing removals. [Packet writes](native/Shaders/packet.glsl) use 8 KiB windows. Each packet dispatch uses 2,000 workgroups.
6. **Joint execution.** Separate player and NPC history and output buffers let the two final dispatches run without an intervening dependency barrier. They share one Vulkan queue. This removes a host wait and permits overlap. These timings cannot establish simultaneous hardware execution.
7. **Direct publication.** Workers retain read-only Netty views of the two mapped outputs, reserving about 156.7 MiB across the pair. They copy ordered member IDs and check reference counts before reuse. The synchronous consumer releases packets within the tick. An asynchronous network server would need ownership until send completion, additional buffers or a copy fallback.

This is an opt-in benchmark adapter for a fixed root world. It assumes dense IDs, one static player priority override at most per viewer, the default appearance with colour slot zero changing, two ASCII characters of speech, a single small hit with an NPC source, the tested sequences and normal NPC priority. NPCs use the fixture's one-step walks and jump teleports. Limits include 1,024 candidates per viewer, 149 NPC members, 508 published IDs per row, an 8 KiB bit section and 40,000 bytes per packet. Dynamic logins, other desktop masks, arbitrary equipment, multiple worlds, client variants, custom filters, asynchronous sends and external CPU observer state need additional integration and parity tests. Existing CPU and GPU modes remain independently selectable.

## Correctness and regression checks

[Replay results](results/resident/parity.csv) cover **1,920/1,920 matched ticks** on this revision. Each replay hashes the length-prefixed player and NPC payloads, ordered local lists and applicable radii after five setup ticks and sixteen exercise ticks. It compares each digest with the archived stock reference. Both resident modes were tested on the same fixtures.

| Device and path | Workers | Separate | Joint |
|---|---:|---:|---:|
| RTX 3080, full subgroups | 1 | 320/320 | 320/320 |
| RTX 3080, full subgroups | 4 | 320/320 | 320/320 |
| Mesa llvmpipe, shared memory | 4 | 320/320 | 320/320 |

The matched benchmark also compares eight-tick binary captures before warm-up and after measurement with single-worker stock. Across 140 fresh JVMs, all 8,960 timed rows matched the stock player and NPC lengths and density observations. Reading every payload byte happens in the separate replay and binary captures. The timed consumer reads lengths and releases the packets.

### Paired performance comparison

The reference is the [previous resident build](https://github.com/JayArrowz/IspcSharp/commit/7cdc48f98737cd54665add42f77fb492950ded12) including its original classes and native image. Each row gives median / p95 milliseconds per combined update. Negative changes mean lower latency. [All stage changes](results/resident/changes.csv) include player and NPC results for separate submissions.

| Workload | Workers | Mode | Previous ms | Current ms | Median change | p95 change |
|---|---:|---|---:|---:|---:|---:|
| Packed | 1 | Joint | 2.604 / 3.614 | 1.874 / 2.400 | -28.04% | -33.60% |
| Packed | 1 | Separate | 2.482 / 3.401 | 2.011 / 2.748 | -18.98% | -19.18% |
| Resize | 1 | Joint | 2.438 / 3.367 | 2.043 / 2.556 | -16.19% | -24.07% |
| Resize | 1 | Separate | 2.679 / 3.489 | 2.083 / 2.637 | -22.25% | -24.40% |
| Mixed | 1 | Joint | 1.692 / 2.234 | 1.419 / 1.789 | -16.13% | -19.88% |
| Mixed | 1 | Separate | 1.716 / 2.558 | 1.483 / 2.034 | -13.57% | -20.47% |
| Churn | 1 | Joint | 2.020 / 2.603 | 1.748 / 2.259 | -13.45% | -13.23% |
| Churn | 1 | Separate | 2.084 / 2.569 | 1.874 / 2.393 | -10.05% | -6.85% |
| Full | 1 | Joint | 2.841 / 4.110 | 2.187 / 3.026 | -23.00% | -26.37% |
| Full | 1 | Separate | 2.970 / 4.502 | 2.410 / 3.219 | -18.86% | -28.50% |
| Packed | 4 | Joint | 2.825 / 7.623 | 1.813 / 2.373 | -35.82% | -68.87% |
| Packed | 4 | Separate | 2.824 / 4.366 | 1.974 / 2.888 | -30.08% | -33.85% |
| Resize | 4 | Joint | 2.623 / 4.847 | 2.002 / 2.467 | -23.71% | -49.11% |
| Resize | 4 | Separate | 2.417 / 4.613 | 2.058 / 2.837 | -14.87% | -38.49% |
| Mixed | 4 | Joint | 1.826 / 3.094 | 1.641 / 2.198 | -10.11% | -28.93% |
| Mixed | 4 | Separate | 2.055 / 3.701 | 1.582 / 2.306 | -22.99% | -37.69% |
| Churn | 4 | Joint | 2.709 / 4.877 | 2.388 / 2.981 | -11.84% | -38.88% |
| Churn | 4 | Separate | 2.744 / 6.332 | 2.570 / 3.356 | -6.32% | -46.99% |
| Full | 4 | Joint | 2.701 / 5.369 | 2.175 / 2.707 | -19.48% | -49.59% |
| Full | 4 | Separate | 3.007 / 4.769 | 2.326 / 4.361 | -22.64% | -8.56% |

All 20 combined medians and all 20 combined p95s decreased. Each separate player and NPC median also decreased. Of the 20 stage p95s, 19 improved. The exception was the four-worker Full NPC phase, from 2.2204 to 2.2240 ms (+0.16%). The four-worker Churn separate median was 5.0% higher on the first comparison, then fell in the reversed pair. Pooling the two pairs gave a 6.32% reduction.

### Longer controls

These extra four-worker Full checks used two alternating pairs with 384 warm-up and 128 measured ticks in each fresh JVM. Each pair compared pre-run and post-run captures, lengths and density across builds. They test the small NPC p95 change and check the CPU SIMD path when loading the new native library. They are separate from the 192/64 stock comparison above.

| Path | Previous median / p95 ms | Current median / p95 ms | Median change | p95 change |
|---|---:|---:|---:|---:|
| CPU SIMD combined | 19.401 / 21.921 | 18.344 / 20.063 | -5.45% | -8.48% |
| Separate NPCs | 1.270 / 1.791 | 1.015 / 1.840 | -20.09% | +2.73% |
| Separate combined | 3.109 / 4.338 | 2.243 / 3.413 | -27.85% | -21.33% |

[CPU samples](results/resident/simd-check-results.csv) · [CPU compiler counters](results/resident/simd-check-compilation.csv) · [Separate samples](results/resident/residentserial-check-results.csv) · [Separate compiler counters](results/resident/residentserial-check-compilation.csv)

The 384-tick control measured higher NPC p95 on both pairs. JVM compilation during the measured window ranged from 38 to 53 ms on the new build and was 14 ms on the previous one. We repeated the Full four-worker separate submission control with four alternating pairs, 768 warm-up ticks and 512 measured ticks per process. All 2,048 samples per build are included. [Sustained samples](results/resident/sustained-results.csv) · [Compiler counters](results/resident/sustained-compilation.csv)

| Sustained check | Previous median / p95 ms | Current median / p95 ms | Median change | p95 change |
|---|---:|---:|---:|---:|
| Players | 1.649 / 2.361 | 1.338 / 1.730 | -18.88% | -26.74% |
| NPCs | 1.215 / 1.800 | 1.117 / 1.457 | -7.99% | -19.06% |
| Combined | 2.871 / 4.111 | 2.460 / 3.261 | -14.34% | -20.67% |

With the longer warm-up, pooled NPC p95 fell by 19.06%. Three of four pairs improved. In the third pair, NPC p95 rose from 1.357 to 1.541 ms. The shorter runs and that pair show that individual runs can still have slower tails. Compiler time also varied between builds, so these measurements cannot isolate its contribution.

Use the saved runtime described below to repeat either control. For the sustained run use `--runs 4 --warm 768 --ticks 512`. Set `ENGINE` to `ResidentSerial` or `IspcSharp`.

```bash
python3 diagnostics/simd_control.py "$BASE" --candidate target/resident-run --engine "$ENGINE" --scenario full --cpus 4,1,2,3 --runs 2 --warm 384 --ticks 128
```

## Method and raw data

Linux x64, Ryzen 9 5900X, RTX 3080, NVIDIA 620.85.02, JBR 25.0.3, .NET 10 NativeAOT and RSProt 243 desktop. One worker uses CPU 4. Four workers use CPUs 4, 1, 2 and 3. All modes use the same affinity, protocol worker implementation and matching JVM active processor count. GPU execution is additional to that CPU budget.

Each timing cell pools two fresh JVMs with five setup ticks, 16 exercise and capture ticks, 192 warm-ups, 64 measured ticks and eight final capture ticks each. The JVM uses `-Xbatch`. The resident comparison was staged in stock, CPU SIMD and GPU blocks, reversing the order within blocks for the second fork. The GPU block ran Pipeline followed by adjacent old/new pairs of separate and joint submissions in its first fork. The reversed fork ran the updated build first. The CPU blocks ran during development with some other work on the machine. The timed GPU matrix ran after the hardware and fallback replays finished. JVM compilation, OS scheduling, display use and GPU clock changes can affect the tails. No individual ticks were removed. The GPU traces are separate from the uninstrumented timings.

| Evidence | Primary workloads | Full |
|---|---|---|
| Timings and byte counts | [CSV](results/resident/results.csv) | [CSV](results/resident/full.csv) |
| Earlier resident build, same fixture | [CSV](results/resident/baseline.csv) | [CSV](results/resident/full-baseline.csv) |
| Compiler time | [CSV](results/resident/compilation.csv) | [CSV](results/resident/full-compilation.csv) |
| Neighbour counts and radii | [CSV](results/resident/density.csv) | [CSV](results/resident/full-density.csv) |
| Stock reference digests | [CSV](results/gpu/parity.csv) | [CSV](results/gpu/full-parity.csv) |

## Reproduce

Use the [Linux prerequisites](README.md#reproduce) and a physical Vulkan 1.3 GPU with compute timestamps. From a built copy of the previous revision, copy its `benchmarks/Rsprot/target/resident-run` directory with `cp -rL` to a separate location and set `BASE` to that copy. Run the commands below from the current `benchmarks/Rsprot`. Omit `--previous-resident "$BASE"` and the regression summary if only the stock and current engines are needed. The standard runner interleaves all engines and reverses the entire order on the second fork. Adjust CPU affinity for your hardware.

```bash
bash native/Shaders/build.sh
bash build.sh
for extra in '' '--full'; do
  for workers in 1 4; do
    python3 diagnostics/parity.py --engines Resident ResidentSerial --workers "$workers" $extra
  done
  VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json python3 diagnostics/parity.py --portable --engines Resident ResidentSerial $extra
done
python3 benchmark.py --resident --cpus 4,1,2,3 --workers 1 4 --warm 192 --ticks 64 --runs 2 --previous-resident "$BASE"
python3 benchmark.py --resident --scenario full --cpus 4,1,2,3 --workers 1 4 --warm 192 --ticks 64 --runs 2 --previous-resident "$BASE"
python3 diagnostics/compare_resident.py target/resident target/resident-full
python3 diagnostics/profile_resident.py --cpu 4
python3 diagnostics/summarize_resident.py target/resident-profile/profile.csv
python3 diagnostics/profile_publication.py --cpu 4
python3 diagnostics/tune_resident.py
```

The [diagnostics guide](diagnostics/README.md#hardware-counter-capture) includes the Nsight commands. After replacing the displayed tables from the benchmark summaries, regenerate the diagrams with `python3 ../charts.py`.
