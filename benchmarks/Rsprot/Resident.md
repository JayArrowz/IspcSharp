# RSProt updates with a GPU-resident world

**2,000 players · 10,000 NPCs · RSProt 243 desktop · Ryzen 9 5900X · RTX 3080 · Linux x64**

**The fastest median with all 12,000 actors changing was 2.618 ms** using four workers and separate submissions. That compares with 48.716 ms for stock, 18.547 ms for SIMD and 11.504 ms for the previous GPU pipeline. One worker with separate submissions gave a lower p95 of **3.352 ms**. The fastest individual full tick in either resident mode took **2.359 ms**. No measured update reached 1 ms.

Across the five workloads, joint submissions beat the previous pipeline by **2.25–4.08×** with one worker and **2.91–4.28×** with four. The biggest gain came from changing the work performed on each side of the bridge. Combining submissions alone had mixed results. It improved the median in five of ten comparisons and raised p95 in five. For Full, separate submissions had a lower median and p95 at both worker counts.

![GPU speedups over CPU SIMD with one and four workers. Individual stages use separate GPU submissions and combined results use a joint submission.](results/resident/speedup.svg)

## What the comparison measures

Each tick starts with actor mutations and ends after the 2,000 player and 2,000 NPC packets have been published and released. This includes mapped input writes, submission, synchronization, GPU writes to host-visible memory, copying ordered membership lists and Netty publication. Timed consumers read packet lengths. Separate correctness runs read every payload byte. Socket transmission, encryption and subsequent network reads are outside the timers.

| Column | Implementation |
|---|---|
| Stock | Unmodified RSProt JAR |
| SIMD | Existing IspcSharp AVX2 implementation with CPU packet generation |
| Pipeline | [Previous GPU implementation](Pipeline.md) rerun here with JVM snapshots, shared mask templates and a copy into Netty |
| Serial | New resident implementation with separate player and NPC submissions and waits |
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
| Packed | Players | 72.430 / 76.098 | 21.843 / 22.886 | 4.873 / 5.990 | 1.593 / 1.973 | — | 13.71× | 45.46× | 3.06× |
| Packed | NPCs | 29.316 / 30.498 | 3.417 / 3.644 | 3.206 / 4.071 | 0.860 / 1.216 | — | 3.98× | 34.10× | 3.73× |
| Packed | Combined | 101.613 / 106.047 | 25.210 / 26.711 | 8.119 / 10.627 | 2.471 / 3.255 | 2.304 / 2.865 | 10.94× | 44.10× | 3.52× |
| Resize | Players | 98.694 / 104.125 | 32.650 / 34.575 | 4.757 / 5.896 | 1.515 / 1.920 | — | 21.55× | 65.14× | 3.14× |
| Resize | NPCs | 33.493 / 34.158 | 4.542 / 4.766 | 3.084 / 3.365 | 0.887 / 1.383 | — | 5.12× | 37.77× | 3.48× |
| Resize | Combined | 132.272 / 137.965 | 37.201 / 39.586 | 7.876 / 9.151 | 2.407 / 3.035 | 2.206 / 2.722 | 16.87× | 59.97× | 3.57× |
| Mixed | Players | 40.381 / 41.893 | 3.883 / 4.305 | 1.569 / 1.933 | 0.827 / 1.041 | — | 4.69× | 48.82× | 1.90× |
| Mixed | NPCs | 20.599 / 22.861 | 2.971 / 3.324 | 2.167 / 2.828 | 0.771 / 0.959 | — | 3.85× | 26.71× | 2.81× |
| Mixed | Combined | 60.953 / 64.640 | 6.826 / 7.572 | 3.767 / 4.688 | 1.605 / 2.024 | 1.677 / 1.993 | 4.07× | 36.35× | 2.25× |
| Churn | Players | 69.543 / 73.914 | 13.572 / 14.285 | 3.810 / 6.478 | 1.048 / 1.255 | — | 12.95× | 66.37× | 3.64× |
| Churn | NPCs | 47.356 / 48.876 | 10.977 / 11.870 | 4.246 / 5.982 | 0.920 / 1.230 | — | 11.94× | 51.49× | 4.62× |
| Churn | Combined | 116.758 / 122.037 | 24.529 / 26.121 | 8.102 / 11.905 | 1.968 / 2.454 | 1.985 / 2.550 | 12.36× | 58.81× | 4.08× |
| Full | Players | 81.273 / 83.444 | 24.870 / 25.584 | 5.640 / 6.423 | 1.658 / 1.899 | — | 15.00× | 49.03× | 3.40× |
| Full | NPCs | 38.802 / 40.155 | 10.017 / 11.473 | 5.067 / 6.644 | 1.021 / 1.372 | — | 9.81× | 38.01× | 4.96× |
| Full | Combined | 120.132 / 124.076 | 34.935 / 37.091 | 10.823 / 12.745 | 2.695 / 3.352 | 2.747 / 3.723 | 12.72× | 43.73× | 3.94× |

## Parallel (4 workers)

| Workload | Stage | Stock | SIMD | Pipeline | Serial | Joint | Resident vs SIMD | Resident vs stock | Resident vs Pipeline |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Packed | Players | 26.268 / 28.875 | 8.374 / 8.972 | 4.256 / 5.616 | 1.537 / 2.228 | — | 5.45× | 17.09× | 2.77× |
| Packed | NPCs | 8.281 / 10.753 | 2.475 / 2.736 | 3.955 / 8.495 | 0.914 / 2.072 | — | 2.71× | 9.06× | 4.33× |
| Packed | Combined | 34.720 / 38.882 | 10.865 / 11.753 | 8.230 / 14.315 | 2.449 / 4.085 | 2.294 / 5.430 | 4.74× | 15.14× | 3.59× |
| Resize | Players | 30.847 / 33.199 | 11.553 / 14.739 | 4.584 / 7.017 | 1.424 / 2.057 | — | 8.11× | 21.66× | 3.22× |
| Resize | NPCs | 9.565 / 10.199 | 3.090 / 3.639 | 3.989 / 11.462 | 0.905 / 2.813 | — | 3.41× | 10.56× | 4.41× |
| Resize | Combined | 40.611 / 43.267 | 14.642 / 18.116 | 8.592 / 19.670 | 2.339 / 4.266 | 2.346 / 3.660 | 6.24× | 17.31× | 3.66× |
| Mixed | Players | 18.311 / 18.976 | 1.953 / 2.324 | 1.965 / 3.146 | 0.950 / 1.535 | — | 2.06× | 19.28× | 2.07× |
| Mixed | NPCs | 7.226 / 9.561 | 2.561 / 3.620 | 3.378 / 4.326 | 0.983 / 2.076 | — | 2.60× | 7.35× | 3.44× |
| Mixed | Combined | 25.448 / 28.202 | 4.580 / 5.799 | 5.407 / 7.648 | 1.935 / 3.282 | 1.859 / 3.791 | 2.46× | 13.69× | 2.91× |
| Churn | Players | 23.686 / 26.294 | 6.324 / 6.925 | 3.564 / 4.895 | 1.291 / 1.971 | — | 4.90× | 18.34× | 2.76× |
| Churn | NPCs | 14.929 / 19.196 | 6.943 / 8.815 | 5.833 / 6.708 | 1.370 / 2.213 | — | 5.07× | 10.90× | 4.26× |
| Churn | Combined | 38.270 / 45.380 | 13.325 / 16.603 | 9.451 / 11.375 | 2.676 / 4.411 | 2.541 / 3.847 | 5.24× | 15.06× | 3.72× |
| Full | Players | 32.165 / 34.499 | 10.810 / 12.103 | 4.977 / 6.579 | 1.532 / 2.202 | — | 7.06× | 21.00× | 3.25× |
| Full | NPCs | 16.582 / 19.698 | 7.772 / 9.438 | 6.307 / 13.503 | 1.088 / 2.083 | — | 7.14× | 15.24× | 5.80× |
| Full | Combined | 48.716 / 55.499 | 18.547 / 23.904 | 11.504 / 27.906 | 2.618 / 4.049 | 2.688 / 4.806 | 6.90× | 18.12× | 4.28× |

## Where the time goes

[Separate profiling run](diagnostics/profile_resident.py) · [Per-tick data](results/resident/profile.csv)

One worker, one fresh JVM per workload and mode, 192 warm-up and 64 measured ticks. The instrumented library uses Vulkan timestamps around the commands. Values are medians in ms unless specified. Input is decimal kB of changed records or snapshot data copied to device-local storage. Packets includes visibility, history, selection, bit packing, mask assembly and writes into mapped output. Command intervals include dependencies and may overlap other work. The joint packet column covers both dispatches together.

GPU time spans the command intervals. Native time includes command setup, submission, waiting and timestamp retrieval. The fence wait overlaps GPU execution. Outside native is the tick time minus that native interval, including JVM actor mutations, bridge calls, list publication and release. These columns describe nested measurements. Totals use per-tick sums before taking medians. The headline benchmark disables timestamp collection.

| Workload | Path | Input kB | Upload | Reset | Changes | Zones | Packets | GPU median / p95 | Native | Outside native |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Packed | Pipeline | 2453.2 | 0.116 | 0.000 | 0.000 | 0.000 | 2.146 | 2.255 / 3.403 | 2.957 | 5.395 |
| Packed | Serial | 232.0 | 0.014 | 0.006 | 0.018 | 0.006 | 1.035 | 1.079 / 1.105 | 1.188 | 1.282 |
| Packed | Joint | 232.0 | 0.003 | 0.008 | 0.018 | 0.006 | 1.036 | 1.070 / 1.761 | 1.147 | 1.328 |
| Resize | Pipeline | 2890.7 | 0.121 | 0.000 | 0.000 | 0.000 | 2.068 | 2.188 / 2.742 | 2.888 | 5.462 |
| Resize | Serial | 238.9 | 0.013 | 0.006 | 0.018 | 0.006 | 1.040 | 1.084 / 1.133 | 1.184 | 1.285 |
| Resize | Joint | 238.9 | 0.003 | 0.008 | 0.018 | 0.006 | 0.980 | 1.015 / 1.247 | 1.087 | 1.301 |
| Mixed | Pipeline | 1946.2 | 0.110 | 0.000 | 0.000 | 0.000 | 1.116 | 1.226 / 1.238 | 1.462 | 2.590 |
| Mixed | Serial | 216.0 | 0.016 | 0.006 | 0.013 | 0.006 | 0.610 | 0.651 / 0.659 | 0.748 | 0.905 |
| Mixed | Joint | 216.0 | 0.003 | 0.015 | 0.013 | 0.006 | 0.603 | 0.639 / 0.645 | 0.698 | 0.854 |
| Churn | Pipeline | 2450.8 | 0.177 | 0.000 | 0.000 | 0.000 | 1.742 | 1.917 / 2.499 | 2.610 | 5.791 |
| Churn | Serial | 282.7 | 0.016 | 0.006 | 0.018 | 0.008 | 0.741 | 0.789 / 0.800 | 0.880 | 1.148 |
| Churn | Joint | 282.7 | 0.003 | 0.009 | 0.018 | 0.008 | 0.729 | 0.769 / 0.780 | 0.828 | 1.067 |
| Full | Pipeline | 2619.2 | 0.123 | 0.000 | 0.000 | 0.000 | 2.014 | 2.137 / 6.798 | 2.884 | 7.508 |
| Full | Pipeline Players | 1000.9 | 0.057 | 0.000 | 0.000 | 0.000 | 1.443 | 1.500 / 5.702 | 1.844 | 3.733 |
| Full | Pipeline NPCs | 1618.3 | 0.066 | 0.000 | 0.000 | 0.000 | 0.550 | 0.639 / 1.130 | 1.004 | 3.763 |
| Full | Serial | 384.0 | 0.019 | 0.007 | 0.020 | 0.006 | 1.198 | 1.251 / 1.479 | 1.351 | 1.463 |
| Full | Serial Players | 64.0 | 0.003 | 0.004 | 0.015 | 0.000 | 1.036 | 1.058 / 1.292 | 1.107 | 0.640 |
| Full | Serial NPCs | 320.0 | 0.016 | 0.003 | 0.006 | 0.006 | 0.161 | 0.191 / 0.212 | 0.247 | 0.808 |
| Full | Joint | 384.0 | 0.003 | 0.010 | 0.020 | 0.006 | 1.086 | 1.126 / 1.805 | 1.196 | 1.433 |

### Can a complete tick fit in 1 ms?

**Full stayed above 1 ms on the GPU alone.** The joint GPU median fell from the previous pipeline's 2.137 ms to 1.126 ms. The fastest joint device interval was 1.101 ms. Mixed and Churn ran below 1 ms on the device on all 64 profiled ticks each, and Resize did so on 13 ticks. Their end-to-end times remained above 1 ms.

Full reduced median input from 2,619.2 to 384.0 kB. It still wrote a median **11,235,359 bytes** of final payloads across 4,000 packets. The joint packet interval was **1.086 ms**. Isolating each type in Serial shows the larger opportunity in player packets at 1.036 ms versus 0.161 ms for NPCs. The old pipeline spent 7.508 ms outside the native interval and Joint spent 1.433 ms there. The end-to-end gain therefore exceeds the improvement in GPU time alone.

Timestamp boundaries can charge overlapping transfers to later commands. For example, the joint upload interval of 0.003 ms cannot be used as a standalone bandwidth measurement. The serial transfer intervals total a median of 0.019 ms. Eliminating that cost alone would still leave the packet and JVM work. A useful next experiment would time actor setters, ordered list copies and Netty publication individually, and compare player packet assembly into device-local versus mapped memory while charging any required readback to the final result.

## Implementation and limits

1. **Incremental input.** The [resident overlay](bridge/resident_overlay.py) intercepts RSProt setters. The [JVM bridge](bridge/Resident.kt) coalesces changed fields into one 32-byte mapped record per affected actor. It seeds the world once and sends only the populated prefixes thereafter. The CPU still runs the game's mutation loops and RSProt's adaptive radius logic. Device passes still reset transient fields and classify viewers each tick.
2. **Buffer transfers.** [IspcSharp.Vulkan on main](../StreamResults.md#copies-between-gpu-buffers) adds typed, range-checked buffer copies with dependency tracking. The [native bridge](native/ResidentWorld.cs) reuses mapped input and device-local world buffers. The RSProt data layout and shaders live on the benchmark branch.
3. **Movement and masks.** The [change kernels](native/Shaders/changes.comp) generate movement codes, low-resolution region transitions and the fixture's desktop mask bytes. They cache appearance versions, encode hits for the player and other viewers, and omit speech on player promotion. This removes the JVM packet templates and per-tick world snapshot.
4. **Spatial index.** [Zone updates](native/Shaders/zones.comp) compact surviving IDs only in dirty NPC zones and order arrivals by ID to match this fixture's mutation order. Each viewer walks a 7×7 zone window on the GPU. The table has 4,096 slots and up to 256 occupants per zone. Hash collisions and overflows invalidate the packet.
5. **Parallel packet work.** [Player lanes](native/Shaders/players.comp) use a segmented prefix scan for skip runs. [NPC lanes](native/Shaders/select.glsl) compact candidates, replace lower-priority newcomers with retained members in order and trim trailing removals. [Packet writes](native/Shaders/packet.glsl) use 8 KiB windows. Each protocol dispatch uses 2,000 workgroups of 128 invocations.
6. **Joint execution.** Separate player and NPC history and output buffers let the two final dispatches run without an intervening dependency barrier. They share one Vulkan queue. This removes a host wait and permits overlap. These timings cannot establish simultaneous hardware execution.
7. **Direct publication.** Workers retain read-only Netty views of the two mapped outputs, reserving about 156.5 MiB across the pair. They copy ordered member IDs and check reference counts before reuse. The synchronous consumer releases packets within the tick. An asynchronous network server would need ownership until send completion, additional buffers or a copy fallback.

This is an opt-in benchmark adapter for a fixed root world. It assumes dense IDs, one static player priority override at most per viewer, the default appearance with colour slot zero changing, two ASCII characters of speech, a single small hit with an NPC source, the tested sequences and normal NPC priority. NPCs use the fixture's one-step walks and jump teleports. Limits include 1,024 candidates per viewer, 149 NPC members, 508 published IDs per row, an 8 KiB bit section and 40,000 bytes per packet. Dynamic logins, other desktop masks, arbitrary equipment, multiple worlds, client variants, custom filters, asynchronous sends and external CPU observer state need additional integration and parity tests. Existing CPU and GPU modes remain independently selectable.

## Correctness and regression checks

Both resident modes passed all [50 scenario replays](results/resident/parity.csv). The [replay](diagnostics/parity.py) hashes all 4,000 ordered length-prefixed payloads, ordered player and NPC membership lists and the applicable viewing radii on each tick. Each row covers five workloads × 64 ticks **per mode**.

| Driver | Workers | Reference | Serial | Joint |
|---|---|---|---:|---:|
| RTX 3080 | 1 | Stored stock digests after setup | 320/320 | 320/320 |
| RTX 3080 | 4 | Stored stock digests after setup | 320/320 | 320/320 |
| RTX 3080 | 1 | Fresh stock after 192 extra warm-up ticks | 320/320 | 320/320 |
| RTX 3080 | 4 | Fresh stock after 192 extra warm-up ticks | 320/320 | 320/320 |
| Mesa Lavapipe | 4 | Stored stock digests after setup | 320/320 | 320/320 |

All 100 timed trials compared eight-tick binary captures before warm-up and again after measurement with single-worker stock. All **6,400 timed rows** matched the stock byte counts for both packet types. All 15 instrumented runs also passed the binary capture checks. No software Vulkan timing contributes to the performance results. Coverage is limited to these two Linux Vulkan drivers and the tested workloads.

### Existing paths

The [library controls](../StreamResults.md#existing-workload-controls-against-df930da) cover the new Vulkan copy API and existing workloads. The initial WidenWords increases warranted longer runs. In 12 alternating pairs with 501 measurements per variant, all four medians were within 0.25% of the original library. The .NET 10 and 11 test suites passed 671 tests each.

The [native control](diagnostics/simd_control.py) holds JVM classes fixed and alternates the NativeAOT library from [the preceding benchmark](https://github.com/JayArrowz/IspcSharp/commit/f28ee64) and the larger image used in the resident comparison. It reverses order on the second pair. Each process warms for 384 ticks and measures 128. Timings are combined median / p95 in ms. [Per-tick samples](results/resident/control.csv) and [compiler counters](results/resident/control-compilation.csv) include both builds.

| Path | Workload | Workers | Previous | Current | Median change |
|---|---|---:|---:|---:|---:|
| SIMD | Mixed | 1 | 6.990 / 8.307 | 7.060 / 7.716 | +0.99% |
| SIMD | Mixed | 4 | 4.320 / 5.562 | 4.275 / 5.298 | -1.06% |
| SIMD | Full | 4 | 18.410 / 19.451 | 18.759 / 22.449 | +1.90% |
| Pipeline | Full | 1 | 11.192 / 12.537 | 10.716 / 13.363 | -4.26% |
| Pipeline | Full | 4 | 10.958 / 14.333 | 11.718 / 14.703 | +6.94% |

The initial four-worker Full comparison showed a 6.94% increase in the old pipeline median and a 15.42% increase in SIMD p95. We repeated both checks with four alternating pairs, 384 warm-up and 256 measured ticks per process. Each side has 1,024 ticks. [Longer run](results/resident/repeat.csv) · [Compiler counters](results/resident/repeat-compilation.csv)

| Path | Previous | Current | Median change | p95 change |
|---|---:|---:|---:|---:|
| Pipeline | 11.194 / 14.022 | 11.531 / 14.922 | +3.01% | +6.42% |
| SIMD | 20.158 / 22.552 | 19.046 / 22.325 | -5.52% | -1.01% |

The SIMD increase did not persist. Pipeline was slower in all four pairs. The player and NPC SPIR-V for that path was byte-identical across builds. We repeated the same four-pair check with the new Vulkan library and excluded the resident C# entry point and six new shader modules from the original path's NativeAOT image.

| Four-worker Full | Previous | Isolated build | Median change | p95 change |
|---|---:|---:|---:|---:|
| Pipeline | 11.443 / 14.488 | 11.355 / 14.390 | −0.77% | −0.68% |

The [isolated run](results/resident/isolated.csv) and its [compiler counters](results/resident/isolated-compilation.csv) show no increase on this workload. The result supports isolating the images. It does not establish the cause of the difference or guarantee performance on other machines.

The [build script](build.sh) now keeps the original modes on the smaller image in `target/aot`. Only the resident comparison uses the larger image in `target/resident-run/target/aot` for all accelerated modes. The tables above retain the measured Pipeline control in that comparison. Use the isolated result above when evaluating the effect on the existing Pipeline mode.

We also repeated the two-pair CPU comparison with the final isolated image. [SIMD samples](results/resident/isolated-simd.csv) · [Compiler counters](results/resident/isolated-simd-compilation.csv)

| SIMD workload | Workers | Previous | Isolated build | Median change | p95 change |
|---|---:|---:|---:|---:|---:|
| Mixed | 1 | 7.148 / 8.425 | 7.169 / 8.810 | +0.29% | +4.57% |
| Mixed | 4 | 4.460 / 5.529 | 4.316 / 5.435 | -3.23% | -1.69% |
| Full | 4 | 19.007 / 21.216 | 18.490 / 19.822 | -2.72% | -6.57% |

The final build reproduced both measured NativeAOT images and all four sets of JVM classes byte for byte. A further 64-tick Full replay passed for Pipeline, Serial and Joint with the separated images.

## Method and raw data

All five modes use the same CPU affinity and protocol worker count per comparison. One worker uses CPU 4. Four workers use CPUs 4, 1, 2 and 3. The GPU dispatch size stays fixed. Each cell pools 128 ticks across two fresh JVMs, with the full order reversed for the second fork. Each JVM runs five setup ticks, 16 exercise and capture ticks, 192 warm-up ticks, 64 measured ticks and eight final capture ticks. The JVM uses `-Xbatch` and the matching active processor count. This is a single-machine latency comparison.

Some compilation continued during measurement. Across four-worker forks the JVM reported 37–62 ms of compilation in Joint, 34–56 ms in Serial and 52–130 ms in Pipeline per 64 measured ticks. Full with one worker reported 2 ms in each resident fork. Keep the p95 uncertainty in mind, especially when comparing the two new modes. No slow ticks were removed.

| Evidence | Primary workloads | Full |
|---|---|---|
| Timings and byte counts | [CSV](results/resident/results.csv) | [CSV](results/resident/full.csv) |
| Compiler time | [CSV](results/resident/compilation.csv) | [CSV](results/resident/full-compilation.csv) |
| Neighbour counts and radii | [CSV](results/resident/density.csv) | [CSV](results/resident/full-density.csv) |
| Stock reference digests | [CSV](results/gpu/parity.csv) | [CSV](results/gpu/full-parity.csv) |

## Reproduce

Use the [Linux prerequisites](README.md#reproduce) and a physical Vulkan 1.3 GPU with compute timestamps. Run from `benchmarks/Rsprot`. Adjust CPU affinity to your machine. Rebuild checked-in SPIR-V after shader edits using glslc and spirv-val.

```bash
bash native/Shaders/build.sh
./build.sh
for extra in '' '--full'; do
  for workers in 1 4; do
    for warm in 0 192; do
      python3 diagnostics/parity.py --engines Resident ResidentSerial --workers "$workers" --warm "$warm" $extra
    done
  done
  VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json python3 diagnostics/parity.py --portable --engines Resident ResidentSerial $extra
done
python3 benchmark.py --resident --cpus 4,1,2,3 --workers 1 4 --warm 192 --ticks 64 --runs 2
python3 benchmark.py --resident --scenario full --cpus 4,1,2,3 --workers 1 4 --warm 192 --ticks 64 --runs 2
python3 diagnostics/profile_resident.py --cpu 4
python3 diagnostics/summarize_resident.py target/resident-profile/profile.csv
python3 summarize.py target/resident/results.csv 2 64 --workers 1 4
python3 summarize.py target/resident-full/results.csv 2 64 --workers 1 4 --scenario full
python3 ../charts.py
```

For the native controls, point `$BASE` at the previous built benchmark with its original NativeAOT library and the same stock and control JVM classes.

```bash
for case in 'IspcSharp mixed 4' 'IspcSharp mixed 4,1,2,3' 'IspcSharp full 4,1,2,3' 'Pipeline full 4' 'Pipeline full 4,1,2,3'; do
  set -- $case
  python3 diagnostics/simd_control.py "$BASE" --candidate target/resident-run --engine "$1" --scenario "$2" --cpus "$3" --runs 2 --warm 384 --ticks 128
done
for engine in Pipeline IspcSharp; do
  python3 diagnostics/simd_control.py "$BASE" --candidate target/resident-run --engine "$engine" --scenario full --cpus 4,1,2,3 --runs 4 --warm 384 --ticks 256
done
python3 diagnostics/simd_control.py "$BASE" --engine Pipeline --scenario full --cpus 4,1,2,3 --runs 4 --warm 384 --ticks 256
for case in 'mixed 4' 'mixed 4,1,2,3' 'full 4,1,2,3'; do
  set -- $case
  python3 diagnostics/simd_control.py "$BASE" --scenario "$1" --cpus "$2" --runs 2 --warm 384 --ticks 128
done
```
