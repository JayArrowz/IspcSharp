# RSProt packet generation on Vulkan

**[Latest resident GPU comparison](Resident.md)** reruns this pipeline alongside GPU mask encoding, incremental state and joint submission. The measurements below describe the original pipeline.

**2,000 viewers · 10,000 NPCs · RSProt 243 desktop · Ryzen 9 5900X · GeForce RTX 3080**

**The resident pipeline had the lowest combined median in nine of ten comparisons.** It beat CPU SIMD by 1.58–4.63× with one worker. With four workers, the gains ranged from 1.22× to 1.71× except in mixed rooms, where SIMD finished in 4.805 ms and the pipeline in 5.346 ms.

**Keep SIMD available for small rooms and latency-sensitive NPC updates.** With four workers, the GPU pipeline was slower on NPC medians for packed, resize and mixed rooms. NPC p95 was higher in all five parallel scenarios. In churn, combined time fell from 12.818 to 10.509 ms while combined p95 rose from 15.052 to 20.231 ms. Pipeline stays opt-in.

![Player, NPC and combined speedups over CPU SIMD for one and four workers](results/pipeline/speedup.svg)

## Reading the comparison

| Mode | Work performed |
|---|---|
| Stock | Published RSProt JAR without the overlay |
| SIMD | Existing IspcSharp CPU path with AVX2, including the RSProt packet writer and CPU history |
| GPU | Earlier [visibility-only path](GPU.md). The CPU finishes selection, movement and packets |
| Pipeline | GPU viewer state, selection, movement streams, mask selection and assembly into finished desktop payloads. The JVM supplies shared actor data and publishes the results |

Each time is **median / p95 in milliseconds** across all viewers. Combined is timed per tick before calculating statistics. The speedup columns divide the comparison median by the named engine’s median. A Pipeline vs SIMD value below 1× favours SIMD. All ratios use unrounded times.

- **Packed** keeps 255 other players in view for 1,792 viewers and 207 for the remaining 208. Colour, sequence, hit and overhead text updates exercise masks. Each viewer sees 125 NPCs.
- **Resize** puts 400 players in each of five rooms. A rotating sixteenth changes rooms while the radius adjusts and priority exceptions apply. The 255-neighbour target is not a hard cap during changes.
- **Mixed** keeps 15 other players and 80 NPCs nearby. Half the players and NPCs walk and one eighth of each population speaks on each tick.
- **Churn** starts with 24 neighbours and 125 local NPCs. Players change rooms, regions, planes and hidden status. NPC teleports put up to 157 candidates in contention for 149 slots. Existing members have priority.
- **Full** moves all 2,000 players and 10,000 NPCs and gives them overhead text every tick, plus the packed player masks. Seven full rooms and 73 smaller rooms cover every NPC group. Each viewer still receives a local update.

## Single thread

Times are median / p95 in milliseconds. Ratios compare medians.

| Workload | Stage | Stock | SIMD | GPU | Pipeline | Pipeline vs SIMD | SIMD vs stock | GPU vs stock | Pipeline vs stock |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Packed | Players | 73.707 / 76.894 | 21.778 / 22.700 | 22.320 / 26.645 | 4.706 / 5.654 | 4.63× | 3.38× | 3.30× | 15.66× |
| Packed | NPCs | 30.107 / 30.865 | 3.402 / 3.603 | 3.710 / 4.546 | 2.823 / 3.378 | 1.21× | 8.85× | 8.12× | 10.67× |
| Packed | Combined | 103.972 / 107.737 | 25.174 / 26.591 | 26.100 / 30.900 | 7.556 / 8.637 | 3.33× | 4.13× | 3.98× | 13.76× |
| Resize | Players | 100.537 / 106.537 | 33.424 / 35.639 | 33.671 / 36.468 | 5.018 / 7.695 | 6.66× | 3.01× | 2.99× | 20.03× |
| Resize | NPCs | 33.933 / 34.564 | 4.445 / 4.613 | 4.961 / 6.726 | 3.137 / 3.898 | 1.42× | 7.63× | 6.84× | 10.82× |
| Resize | Combined | 134.550 / 140.724 | 37.915 / 40.121 | 38.768 / 42.154 | 8.182 / 12.759 | 4.63× | 3.55× | 3.47× | 16.45× |
| Mixed | Players | 43.517 / 45.156 | 3.850 / 4.260 | 4.030 / 5.544 | 1.905 / 2.464 | 2.02× | 11.30× | 10.80× | 22.84× |
| Mixed | NPCs | 21.757 / 25.192 | 3.052 / 3.548 | 3.371 / 4.512 | 2.461 / 3.285 | 1.24× | 7.13× | 6.45× | 8.84× |
| Mixed | Combined | 65.308 / 72.753 | 6.934 / 7.670 | 7.462 / 9.443 | 4.395 / 5.652 | 1.58× | 9.42× | 8.75× | 14.86× |
| Churn | Players | 70.985 / 76.656 | 13.613 / 14.327 | 13.280 / 15.701 | 4.062 / 6.260 | 3.35× | 5.21× | 5.35× | 17.48× |
| Churn | NPCs | 47.756 / 52.738 | 10.948 / 12.064 | 11.575 / 13.137 | 4.273 / 5.883 | 2.56× | 4.36× | 4.13× | 11.18× |
| Churn | Combined | 118.917 / 129.262 | 24.574 / 26.256 | 25.058 / 27.618 | 8.403 / 11.673 | 2.92× | 4.84× | 4.75× | 14.15× |
| Full | Players | 85.574 / 88.979 | 24.691 / 25.491 | 24.677 / 26.309 | 6.009 / 7.807 | 4.11× | 3.47× | 3.47× | 14.24× |
| Full | NPCs | 39.750 / 43.780 | 9.779 / 11.213 | 10.276 / 12.173 | 5.703 / 9.079 | 1.71× | 4.06× | 3.87× | 6.97× |
| Full | Combined | 125.547 / 136.729 | 34.557 / 36.707 | 34.951 / 40.609 | 11.761 / 17.834 | 2.94× | 3.63× | 3.59× | 10.67× |

## Parallel (4 workers)

Times are median / p95 in milliseconds. Ratios compare medians.

| Workload | Stage | Stock | SIMD | GPU | Pipeline | Pipeline vs SIMD | SIMD vs stock | GPU vs stock | Pipeline vs stock |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Packed | Players | 26.449 / 28.407 | 8.861 / 9.629 | 8.731 / 11.152 | 4.374 / 5.912 | 2.03× | 2.98× | 3.03× | 6.05× |
| Packed | NPCs | 8.588 / 11.466 | 2.528 / 3.067 | 3.226 / 4.185 | 4.068 / 8.432 | 0.62× | 3.40× | 2.66× | 2.11× |
| Packed | Combined | 35.172 / 38.935 | 11.406 / 12.574 | 12.061 / 15.043 | 8.535 / 12.725 | 1.34× | 3.08× | 2.92× | 4.12× |
| Resize | Players | 31.952 / 35.407 | 11.716 / 15.261 | 12.078 / 17.941 | 4.802 / 6.856 | 2.44× | 2.73× | 2.65× | 6.65× |
| Resize | NPCs | 9.650 / 12.049 | 3.063 / 3.535 | 3.901 / 5.268 | 4.222 / 5.470 | 0.73× | 3.15× | 2.47× | 2.29× |
| Resize | Combined | 41.859 / 47.044 | 14.794 / 18.622 | 16.179 / 23.401 | 9.165 / 16.051 | 1.61× | 2.83× | 2.59× | 4.57× |
| Mixed | Players | 18.258 / 20.272 | 2.195 / 3.154 | 2.464 / 3.732 | 2.160 / 3.080 | 1.02× | 8.32× | 7.41× | 8.45× |
| Mixed | NPCs | 7.540 / 9.214 | 2.551 / 4.158 | 3.416 / 4.654 | 3.102 / 6.345 | 0.82× | 2.96× | 2.21× | 2.43× |
| Mixed | Combined | 25.907 / 28.306 | 4.805 / 6.763 | 5.884 / 7.759 | 5.346 / 9.799 | 0.90× | 5.39× | 4.40× | 4.85× |
| Churn | Players | 27.701 / 30.298 | 5.924 / 6.412 | 6.308 / 9.849 | 4.095 / 6.198 | 1.45× | 4.68× | 4.39× | 6.76× |
| Churn | NPCs | 17.709 / 19.590 | 6.898 / 8.691 | 8.211 / 10.331 | 6.348 / 11.426 | 1.09× | 2.57× | 2.16× | 2.79× |
| Churn | Combined | 45.271 / 50.275 | 12.818 / 15.052 | 14.663 / 18.278 | 10.509 / 20.231 | 1.22× | 3.53× | 3.09× | 4.31× |
| Full | Players | 33.598 / 36.255 | 11.556 / 14.236 | 11.482 / 12.833 | 5.413 / 7.547 | 2.13× | 2.91× | 2.93× | 6.21× |
| Full | NPCs | 15.279 / 18.967 | 9.668 / 11.883 | 10.063 / 15.737 | 7.017 / 18.679 | 1.38× | 1.58× | 1.52× | 2.18× |
| Full | Combined | 49.000 / 54.122 | 21.469 / 29.087 | 21.461 / 26.693 | 12.552 / 25.166 | 1.71× | 2.28× | 2.28× | 3.90× |

## The 1 ms target

**The fastest full-update tick took 9.951 ms.** With one worker, the pipeline median was 11.761 ms, compared with 34.557 ms for SIMD and 125.547 ms for stock. With four workers, it took 12.552 ms, compared with 21.469 and 49.000 ms. All 4,000 packets together carried a median 11,235,359 bytes per tick. Writing just the final payloads in 1 ms would require 11.24 GB/s, before counting staging, state access or the copy into Netty.

Adding workers did not reduce combined time for this configuration. The GPU workgroup count stays fixed. The CPU still prepares shared data, walks zones, joins worker phases and publishes packets. During each 64-tick four-worker full trial, the JVM reported 106 or 124 ms of compiler time. This contributes uncertainty to the tail. The results measure the whole update and do not isolate an individual bottleneck.

## What runs where

1. The [RSProt overlay](bridge/stream_overlay.py) preserves the worker pool, tick sequence, login state, stock desktop mask serializers, Netty buffers and packet recycling. It prepares shared player movement codes, adaptive radii and per-actor block variants. It snapshots NPC movement, zone order and build-area bounds. The [bridge](bridge/Stream.kt) uploads the populated portion of a reusable staging area once per phase.
2. [IspcSharp.Vulkan](../StreamResults.md) owns buffers, transfers, dispatch, barriers and completion. The [NativeAOT bridge](native/StreamPipeline.cs) keeps allocations alive across ticks. Each phase launches 2,000 workgroups of 128 invocations. The two protocol phases have separate completion waits. The kernels are custom GLSL compiled to SPIR-V, loaded as IspcSharp GPU kernels. Their shared-memory scans and packing are fused into each viewer update.
3. [Players](native/Shaders/players.comp) retain visibility, stationary status and last appearance version for each viewer and player slot. Lanes classify targets and respect priority overrides, radius, plane and build area. They merge skipped runs across 16-slot tiles, generate four ordered byte-aligned passes and select movement, promotions, removals, self hitmarks and stale appearances. Newly promoted players omit overhead text as required by the desktop codec.
4. [NPCs](native/Shaders/npcs.comp) retain the ordered list and reverse lookup on the device. Lanes test candidates. A single lane per viewer applies the ordered replacement rule, trims tail removals and queues survivors and additions. Lanes then encode movement, removals, 48-bit additions, masks and the conditional terminator.
5. [Shared packet code](native/Shaders/packet.glsl) scans bit counts, mask sizes and member counts. It writes MSB-first fields into shared words, appends masks in protocol order and copies valid words into mapped storage in 8 KiB windows. This covers resize payloads larger than 22 KB without needing 40 KB of shared memory per viewer.
6. Workers copy each length-delimited payload into an RSProt-owned buffer and publish the ordered ID list. They finish before the next phase reuses the mapping. This still involves a host copy. Device history takes about 93 MiB, the snapshot reserves 8 MiB, and the reusable host-coherent output reserves about 78 MiB. The capacity is not transferred wholesale each tick.

### Scope and compatibility

The two accelerated paths implement the same **tested packet and list behaviour**. CPU SIMD already keeps history and builds packets, so it needs no duplicate Vulkan scheduling logic. Existing SIMD, visibility-only GPU and Auto modes remain independently selectable. Pipeline is opt-in and keeps independent state. Switching into it mid-session would require synchronising that state first.

This is a fixed-population benchmark adapter for the root world. It assumes the tested desktop flags, dense actor IDs, one NPC priority class, standard distance rules, small NPC types with zero spawn cycle, and no per-viewer NPC filters. It handles up to 1,024 NPC candidates per viewer, 149 local NPCs, 508 published members per row, 255 bytes per actor template, an 8 KiB movement section and 40,000 total bytes per payload. IDs identifying players as hit sources outside the fixture are rejected. The comparison does not exercise other worlds, arbitrary client codecs, dynamic login and logout, custom extended-info filtering, or unrelated server logic that reads RSProt's CPU observer counters or chat tracking. The stock writer still serializes shared actor templates. This is not a drop-in replacement for a live server.

## Performance checks

A first build added a GPU branch to the JVM classes also used by SIMD. Four paired mixed trials showed a 6.2% increase in the four-worker SIMD median. The [build](build.sh) now generates two independent overlays. All 43 files in the final CPU overlay matched the compiled overlay from [the previous commit](https://github.com/JayArrowz/IspcSharp/commit/7a4148e99eeb49c8276ac74c14d105d00398088b) byte for byte. The 46 GPU overlay files matched the originally timed Pipeline classes. NativeAOT still links the new Vulkan runtime.

The [paired control](diagnostics/simd_control.py) alternated fresh JVMs from the previous and final trees, reversing order on even pairs. These runs used CPU SIMD with the same workers and CPU affinity per pair. Captures and timed lengths matched. Times below are combined median / p95 in milliseconds. See [per-stage samples](results/pipeline/simd-control.csv) and [compiler counters](results/pipeline/simd-control-compilation.csv).

| Workload | Workers | Pairs | Warm / timed ticks per JVM | Previous SIMD | Isolated SIMD | Median change |
|---|---:|---:|---:|---:|---:|---:|
| Mixed | 4 | 4 | 384 / 128 | 4.807 / 7.934 | 4.599 / 6.725 | −4.3% |
| Packed | 4 | 3 | 256 / 96 | 11.264 / 16.972 | 11.084 / 15.141 | −1.6% |
| Full | 1 | 2 | 192 / 64 | 34.225 / 36.352 | 34.929 / 37.906 | +2.1% |
| Full | 1 | 2 | 384 / 128 | 34.810 / 37.266 | 35.415 / 36.296 | +1.7% |

For full updates, NPC time alone rose 6.4% from 9.736 to 10.360 ms. The first pair went from 9.595 to 10.819 ms and the second from 9.844 to 9.798 ms. With twice the warm-up and sample count, the NPC median was still 4.7% higher at 10.095 versus 9.641 ms. The player median stayed within 0.02%. Compiler activity fell from 70–71 ms to 1–2 ms per trial. The remaining increase is unresolved. Two pairs cannot establish a general regression-free result. See [longer samples](results/pipeline/full-control-extended.csv) and [compilation](results/pipeline/full-control-extended-compilation.csv).

The [library checks](../StreamResults.md) separately cover 20 existing Vulkan metrics with five alternating pairs. The largest median increase was 2.8%. None exceeded the 5% screening threshold used for this run. Small changes and regressions on other hardware remain possible.

## Verification and method

All five workloads passed on the same Linux x64 host. Each replay tick hashes the ordered, length-prefixed contents of 2,000 player and 2,000 NPC packets plus the ordered lists and applicable radii. Verification runs outside timed regions.

| Replay | Reference | Matched ticks |
|---|---|---:|
| NVIDIA RTX 3080, one worker | Stored stock digests after setup | 320 / 320 |
| NVIDIA RTX 3080, four workers | Stored stock digests after setup | 320 / 320 |
| NVIDIA RTX 3080, four workers after 192 more warm-up ticks | Fresh stock replay at the same phase | 320 / 320 |
| Mesa Lavapipe, LLVM 23.1.7, four workers, software Vulkan | Stored stock digests after setup | 320 / 320 |

These are two Vulkan drivers on one operating system. No other physical GPU, ARM64, Windows or macOS result is implied. Both worker counts also passed byte-for-byte comparisons of the eight-tick pre-timing and eight-tick post-timing captures against one-worker stock. All 5,120 measured rows matched the reference per-tick payload lengths. Byte replay is independent of the timers.

The [runner](benchmark.py) uses the same [worker implementation](jvm/ViewerWorker.kt), CPU affinity and workload for every engine. One worker runs inline on CPU 4. Four workers use CPUs 4, 1, 2 and 3. These counts describe JVM protocol workers. The GPU and driver have their own execution resources. Each configuration runs in two fresh JVMs, with reversed order on the second pass. Timed JVMs ran sequentially. After isolating the overlays, all 40 affected SIMD and visibility-only GPU trials were repeated. The tables retain the 40 unchanged stock and Pipeline trials from the first run. This separates the two sets in time, so small differences should be interpreted cautiously. Each has 192 warm-up ticks and 64 measured ticks, after login and validation. The tables pool 128 samples per row and use the 122nd sorted sample for p95. Timers include actor changes, protocol preparation, transfers, waits, assembly, publication, packet access and release. Startup, validation dumps, socket transport and unrelated game logic are excluded.

Linux x64, NVIDIA driver 620.85.02, JBR 25.0.3 with `-Xbatch`, .NET SDK 11.0.100, IspcSharp [a1fe820](https://github.com/JayArrowz/IspcSharp/commit/a1fe820c6694d9a15545aef0da41dcf717c6ec0e). The subsequent [performance checker](../check_streams.py) changes no runtime code. NativeAOT emitted trimming and single-file warnings for GPU layout reflection and the Silk.NET loader. The tested configuration loaded successfully.

| Evidence | Primary scenarios | Full |
|---|---|---|
| Per-tick timings and byte counts | [CSV](results/pipeline/results.csv) | [CSV](results/pipeline/full.csv) |
| Warm-up and measured compiler activity | [CSV](results/pipeline/compilation.csv) | [CSV](results/pipeline/full-compilation.csv) |
| Captured neighbour counts and radii | [CSV](results/pipeline/density.csv) | [CSV](results/pipeline/full-density.csv) |
| Stock reference digests | [CSV](results/gpu/parity.csv) | [CSV](results/gpu/full-parity.csv) |

## Reproduce

Use the [Linux prerequisites](README.md#reproduce) and a physical Vulkan 1.3 GPU. Run from `benchmarks/Rsprot`. Recompile the checked-in shader modules after source edits with `bash native/Shaders/build.sh` using glslc and spirv-val. Adjust CPU affinity to four distinct physical cores on your host.

```sh
./build.sh
python3 diagnostics/parity.py --engines Pipeline --workers 1
python3 diagnostics/parity.py --engines Pipeline --workers 1 --full
python3 diagnostics/parity.py --engines Pipeline
python3 diagnostics/parity.py --engines Pipeline --full
python3 diagnostics/parity.py --engines Pipeline --warm 192
python3 diagnostics/parity.py --engines Pipeline --warm 192 --full
python3 benchmark.py --pipeline --cpus 4,1,2,3 --workers 1 4 --warm 192 --ticks 64 --runs 2
python3 benchmark.py --pipeline --scenario full --cpus 4,1,2,3 --workers 1 4 --warm 192 --ticks 64 --runs 2
python3 summarize.py results/pipeline/results.csv 2 64 --workers 1 4
python3 summarize.py results/pipeline/full.csv 2 64 --workers 1 4 --scenario full
python3 ../charts.py
```

For a software-driver check set `VK_DRIVER_FILES` to the Mesa Lavapipe ICD and pass `--portable` to the parity commands. Software runs are excluded from measured results.

For the CPU control, build the previous commit in a separate directory. Supply its built `benchmarks/Rsprot` directory as `$BASE`.

```sh
python3 diagnostics/simd_control.py "$BASE" --scenario mixed --cpus 4,1,2,3 --runs 4 --warm 384 --ticks 128
python3 diagnostics/simd_control.py "$BASE" --scenario packed --cpus 4,1,2,3 --runs 3 --warm 256 --ticks 96
python3 diagnostics/simd_control.py "$BASE" --scenario full --cpus 4 --runs 2 --warm 192 --ticks 64
python3 diagnostics/simd_control.py "$BASE" --scenario full --cpus 4 --runs 2 --warm 384 --ticks 128
```
