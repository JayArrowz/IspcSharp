# GPU visibility in RSProt

**2,000 players · 10,000 NPCs · Ryzen 9 5900X · GeForce RTX 3080**

**Keep CPU SIMD as the default on this machine.** GPU visibility increased the combined median by **4–32% with one worker** and **9–87% with four**. The CPU path won all eight combined comparisons in both runs. Resize came closest for players, within about 1% on pooled medians. Its small first-run GPU advantage reversed on the second run. GPU visibility also raised every pooled NPC median. The hybrid still ran 2.46–6.58× faster than stock overall, which includes the CPU overlay’s improvements.

![GPU visibility speedup over CPU SIMD for players, NPCs and combined updates, with one and four CPU workers](results/gpu/speedup.svg)

**Stock** is the published RSProt revision 243 desktop library. **SIMD** is the [accelerated RSProt overlay](README.md#rsprot-maintainer-guide) on IspcSharp 2.0. **GPU** uses that same overlay and CPU SIMD with two Vulkan visibility kernels. Both accelerated builds use the same NativeAOT binary. Comparing GPU with SIMD isolates the effect of moving visibility to the GPU, including the extra preparation and data transfers.

All times are **milliseconds per world tick**. The stage times are medians unless labelled p95. Combined adds player and NPC times within each tick before computing statistics. Each speedup divides the baseline median by the GPU median for the same workload and worker count. **Above 1× favours GPU.** The chart uses CPU SIMD as the baseline.

- **Packed** keeps 255 neighbours in view for 1,792 players and 207 for the rest.
- **Resize** puts 400 players in each of five rooms. Players move in and out of range and RSProt adjusts each viewer’s radius.
- **Mixed** has 15 neighbours and 80 nearby NPCs, with walking and overhead text.
- **Churn** starts at 24 neighbours and 125 nearby NPCs. Teleports, hidden actors and group changes put up to 157 candidates in contention for 149 NPC slots.

See [workload details](README.md#how-many-players-can-a-viewer-see), [captured densities](results/gpu/density.csv), [raw timings](results/gpu/results.csv) and [JVM compilation counters](results/gpu/compilation.csv).

## Single thread

| Workload | Stage | Stock | Stock p95 | SIMD | SIMD p95 | GPU | GPU p95 | GPU vs SIMD | GPU vs stock |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Packed | Players | 77.145 | 81.090 | 22.078 | 23.827 | 23.432 | 27.703 | 0.94× | 3.29× |
| Packed | NPCs | 30.241 | 31.806 | 3.307 | 3.694 | 4.168 | 8.265 | 0.79× | 7.26× |
| Packed | Combined | 107.632 | 112.452 | 25.339 | 27.419 | 28.043 | 33.070 | 0.90× | 3.84× |
| Resize | Players | 100.496 | 106.326 | 33.609 | 36.133 | 33.878 | 38.275 | 0.99× | 2.97× |
| Resize | NPCs | 33.755 | 34.496 | 4.468 | 4.774 | 5.339 | 8.909 | 0.84× | 6.32× |
| Resize | Combined | 134.324 | 140.720 | 38.155 | 40.953 | 39.720 | 45.113 | 0.96× | 3.38× |
| Mixed | Players | 41.419 | 44.523 | 4.178 | 4.829 | 5.146 | 8.804 | 0.81× | 8.05× |
| Mixed | NPCs | 20.561 | 22.777 | 3.076 | 3.778 | 3.962 | 7.352 | 0.78× | 5.19× |
| Mixed | Combined | 62.749 | 67.280 | 7.254 | 8.589 | 9.543 | 14.027 | 0.76× | 6.58× |
| Churn | Players | 72.353 | 75.503 | 13.798 | 15.191 | 14.144 | 18.170 | 0.98× | 5.12× |
| Churn | NPCs | 47.350 | 50.263 | 10.879 | 12.284 | 12.041 | 16.042 | 0.90× | 3.93× |
| Churn | Combined | 119.939 | 125.562 | 24.824 | 27.324 | 27.235 | 32.091 | 0.91× | 4.40× |

## Parallel (4 workers)

| Workload | Stage | Stock | Stock p95 | SIMD | SIMD p95 | GPU | GPU p95 | GPU vs SIMD | GPU vs stock |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Packed | Players | 25.934 | 32.887 | 8.497 | 10.949 | 9.568 | 13.836 | 0.89× | 2.71× |
| Packed | NPCs | 8.905 | 13.911 | 2.408 | 3.429 | 3.678 | 7.344 | 0.65× | 2.42× |
| Packed | Combined | 34.906 | 45.404 | 10.932 | 13.925 | 13.905 | 19.354 | 0.79× | 2.51× |
| Resize | Players | 31.528 | 37.455 | 11.876 | 13.962 | 11.999 | 16.597 | 0.99× | 2.63× |
| Resize | NPCs | 9.528 | 13.092 | 3.202 | 4.718 | 4.184 | 7.151 | 0.77× | 2.28× |
| Resize | Combined | 41.069 | 49.097 | 15.280 | 18.595 | 16.672 | 22.567 | 0.92× | 2.46× |
| Mixed | Players | 19.534 | 21.465 | 1.951 | 3.708 | 3.462 | 6.848 | 0.56× | 5.64× |
| Mixed | NPCs | 7.487 | 9.396 | 2.338 | 4.186 | 4.118 | 7.229 | 0.57× | 1.82× |
| Mixed | Combined | 27.097 | 30.334 | 4.317 | 7.894 | 8.071 | 12.296 | 0.53× | 3.36× |
| Churn | Players | 26.774 | 30.740 | 6.175 | 7.101 | 7.105 | 10.884 | 0.87× | 3.77× |
| Churn | NPCs | 17.028 | 18.441 | 7.332 | 9.276 | 8.826 | 12.556 | 0.83× | 1.93× |
| Churn | Combined | 43.869 | 48.812 | 13.446 | 16.465 | 16.830 | 21.767 | 0.80× | 2.61× |

## Where the time goes

**Upload bandwidth alone cannot explain the gap.** In a separate one-worker mixed run, the CPU spent 0.899 ms per tick in native player planning including visibility. With GPU visibility, the remaining CPU plan took 0.585 ms. That saves about 0.31 ms, but the GPU call took 0.853 ms. For NPCs, CPU selection fell from 0.167 to 0.141 ms while the GPU call took 0.494 ms. These are separate medians. CPU work also includes preparing the inputs and consuming the masks.

### Upload, dispatch and readback

The [Vulkan timestamp build](diagnostics/GpuTiming.cs) recorded these **median microseconds per mixed tick** on one worker. Host time measures a blocking operation. Fence wait is part of host time, and the device works during that wait. Do not add these columns. Timestamps and recording one kernel in a command list change the overhead, so these figures come from a separate JVM from the round-trip timings above.

| Stage | Operation | Host | Fence wait | Device |
|---|---|---:|---:|---:|
| Players | Upload | 154.5 | 126.3 | 6.7 |
| Players | Dispatch | 369.4 | 348.0 | 307.6 |
| Players | Readback | 112.2 | 69.8 | 26.5 |
| NPCs | Upload | 264.1 | 217.0 | 20.9 |
| NPCs | Dispatch | 80.8 | 59.8 | 19.2 |
| NPCs | Readback | 56.0 | 39.7 | 1.4 |

**Players.** The GPU computes 4,194,304 pair tests every tick. The [CPU classifier](native/Visibility.cs#L23-L113) skips unchanged groups and rejects distant groups using shared bounds. In mixed rooms, only 15 other players are nearby. The GPU dispatch alone took roughly as long as the CPU planning time saved in the other run.

**NPCs.** The GPU kernel itself took only 19 µs. Waiting for three separate submissions, preparing the zone queries on the protocol thread and then visiting those zones again on the workers leaves little room for a gain. The GPU sees neither the JVM’s full NPC state nor each observer’s previous membership. The CPU still has to gather that membership to assign selection weights.

### Do fewer submissions help?

The immediate path keeps one reusable staging buffer and waits separately for each upload, dispatch and download. IspcSharp already supports [one command list](../../src/IspcSharp.Vulkan/GpuCommandList.cs#L64-L125) containing all three operations. In 2.0 each list transfer [creates staging storage](../../src/IspcSharp.Vulkan/GpuTransfers.cs#L9-L18) and releases it after the list finishes. A [diagnostic patch](diagnostics/staging.patch) reuses up to 32 exact-size staging buffers after synchronous completion in an isolated build. It leaves the library checkout unchanged.

Median native GPU call time in **milliseconds per tick**

| Workload | Stage | Immediate | One submission | One submission with reuse |
|---|---|---:|---:|---:|
| Packed | Players | 1.391 | 3.308 | 1.335 |
| Packed | NPCs | 0.611 | 3.357 | 0.522 |
| Resize | Players | 1.557 | 3.808 | 0.980 |
| Resize | NPCs | 0.848 | 3.133 | 0.592 |
| Mixed | Players | 0.853 | 2.816 | 0.795 |
| Mixed | NPCs | 0.494 | 2.357 | 0.468 |
| Churn | Players | 1.153 | 3.370 | 0.969 |
| Churn | NPCs | 0.687 | 2.954 | 0.571 |

Pooling cut the mixed command-list call by 72% for players and 80% for NPCs. Compared with immediate mode, the same changes saved just 0.058 ms and 0.026 ms. In these diagnostic runs, the full mixed tick took 7.064 ms on CPU SIMD, 8.857 ms with immediate GPU calls, 14.542 ms with a standard command list and 8.698 ms with pooled staging. CPU SIMD also won the other three full-tick comparisons against pooled staging.

These are single-worker diagnostic medians over 64 ticks per variant after 192 warm-up ticks. Each configuration used one JVM per workload. [Native timings](results/gpu/profile.csv) include the complete GPU call but exclude the JVM’s input preparation. [Vulkan timestamps](results/gpu/vulkan.csv) cover separate instrumented runs. All diagnostic variants went through the stock capture and timed-size checks.

### What to improve

1. **IspcSharp transfer buffers.** Prioritise a staging pool for command-list transfers. Reuse helped every workload in this probe. Expose reusable upload and readback regions with explicit valid lengths and offsets so a variable-size NPC result can land directly in a preallocated array. Bound retention by bytes and recycle only after the fence signals. Measure persistent mapping separately.
2. **IspcSharp scheduling.** [SubmitAsync](../../src/IspcSharp.Vulkan/GpuCommandList.cs#L96-L112) already lets the host do independent work. The device currently [drains the previous submission](../../src/IspcSharp.Vulkan/GpuCommandList.cs#L160-L180) before the next one. Separate command pools, fences and staging slots could let independent batches overlap. Each viewer still needs this tick’s result before encoding.
3. **RSProt workload.** Test compacting changed or nearby player groups before dispatch and returning only changed words. Reuse the NPC query plan during selection to avoid a second zone search. Compare these experiments with incremental CPU SIMD, including the compaction and merge costs. Keep small jobs on the CPU unless the complete update wins.

## What stays in GPU memory

[GpuBatch.kt](bridge/GpuBatch.kt) assembles input in reusable arrays and a single off-heap transfer block. [GpuVisibility.cs](native/GpuVisibility.cs) keeps the Vulkan device, two input buffers and one shared output buffer alive for the trial. Those three device buffers total **3.42 MiB** before staging and driver allocations. The runtime reuses its staging allocation. Each stage uploads a prefix, runs one generated SPIR-V kernel and reads back a packed visibility mask. Each group of 32 lanes produces one 32-bit word.

- **Players.** The device keeps a 512 KiB matrix of per-viewer priority overrides. The host checks for changes and sends the matrix only when needed. Each trial sent it once. Coordinates, planes, global priority and view parameters cost 104 KiB per tick. The kernel checks all 2,048 × 2,048 slots and returns 512 KiB. The [overlay](bridge/attach.py) resizes each view before dispatch so the masks use this tick’s radius.
- **NPCs.** The protocol thread gathers the root-world zone queries. Each queried zone is packed once per tick, padded to groups of 32 and shared across viewers. A four-byte query identifies a viewer and a block of candidates. Transfers include the view headers, occupied blocks and active query descriptors. The result has one bit per padded candidate.
- **CPU.** Viewer workers consume the masks after readback. [Visibility.cs](native/Visibility.cs) still handles player skip plans, list rebuilding and observer-specific NPC membership. Priority selection, movement encoding, extended masks and packet ownership retain the existing CPU paths. The workers finish before the other stage reuses the output.

The following are average **KiB per batch** from the bridge counters, including setup and verification. Player uploads include the initial matrix amortised over 285 calls. These counts measure data passed to the Vulkan API. They exclude driver overhead and host-side copies.

| Workload | Player upload | Player readback | NPC upload | NPC readback |
|---|---:|---:|---:|---:|
| Packed | 105.80 | 512.00 | 119.25 | 31.25 |
| Resize | 105.80 | 512.00 | 130.61 | 44.68 |
| Mixed | 105.80 | 512.00 | 282.94 | 23.44 |
| Churn | 105.80 | 512.00 | 261.30 | 29.30 |

The experiment covers root-world player batching and root-world NPC zones of up to 2,048 slots. Other world searches and oversized zones retain their prior paths. This benchmark reserves space for 65,536 NPC queries of 32 candidates each and 131,072 distinct padded NPC slots. A capacity overrun stops the trial.

## Validation and timing

- The [runner](benchmark.py) used [IspcSharp 2.0 at d20b546](https://github.com/JayArrowz/IspcSharp/commit/d20b546), Linux x64, NVIDIA driver 620.85.02, JBR 25.0.3 with `-Xbatch`, .NET SDK 11.0.100 and eight AVX2 lanes. CPU affinity was logical CPU 4 for one worker and CPUs 4, 1, 2 and 3 for four workers, on distinct physical cores. Worker counts refer to protocol workers.
- The 48 JVM trials ran sequentially. Each configuration used two fresh JVMs with the execution order reversed in the second pass. Each JVM ran 192 warm-up ticks and 64 timed ticks. The tables pool 128 observations per configuration and report the 122nd sorted value for p95. The timers cover the [whole update](README.md#validation-and-timing), including snapshot preparation, GPU waits and packet release. They exclude device startup, verification, network transport and unrelated game logic.
- All 16 GPU JVMs reported the RTX 3080 and 285 player plus 285 NPC batches each. The [capture checks](README.md#validation-and-timing) matched stock byte for byte before and after timing, including ordered lists and crowd radii. All 3,072 measured samples matched stock’s per-tick player and NPC byte totals. The benchmark does not compare individual bytes inside the timed window. [Native checks](bridge/test_native.py) also exercised priority retention, unbounded view ranges, partial NPC blocks and nonzero query offsets.
- In four-worker mixed trials the JVM reported 74 and 81 ms of compilation over 64 GPU ticks. A [longer warm-up](results/gpu/warmup.csv) used 768 warm-up ticks and 128 measured ticks per JVM in two opposing orders. [GPU compilation](results/gpu/warmup-compilation.csv) fell to 21 and 14 ms per measured window. Combined medians were 23.464 ms for stock, 4.319 ms for CPU SIMD and 7.855 ms for GPU. The GPU still took 82% longer than SIMD.

## Reproduce

Use the [Linux prerequisites](README.md#reproduce) and a physical Vulkan 1.3 device. Run from `benchmarks/Rsprot` and choose four available CPU cores. The GPU engine rejects software devices. The default comparison still runs the three CPU engines without requiring GPU hardware.

```sh
./compare.sh --gpu --cpus 4,1,2,3 --workers 1 4
python3 summarize.py target/gpu/results.csv 2 64 --workers 1 4
```

Use `results/gpu/results.csv` in the second command to regenerate the published tables. After updating this report, run `python3 ../charts.py` to regenerate the SVG. The NativeAOT build raised trimming and single-file warnings for GPU layout reflection and Silk.NET loader paths. The tested Linux configuration loaded the hardware driver successfully.

### Reproducing the transfer diagnostics

A second check repeated only the four-worker mixed case with a longer warm-up. The timestamp and command-list trials require a separate NativeAOT build. The staging experiment additionally uses `patch` and copies the Vulkan sources to `target/gpu-probe.XXXXXX/`. The commands below leave the standard `target/aot/` binary untouched. Run the main GPU comparison first for the reference captures.

```sh
./compare.sh --no-build --gpu --scenario mixed --cpus 4,1,2,3 --workers 4 --warm 768 --ticks 128 --runs 2
dotnet publish native/Visibility.csproj -c Release -r linux-x64 -m:1 \
    -p:UseSharedCompilation=false -p:GpuTiming=true -o target/gpu-timing
bash diagnostics/build_pooled.sh
for scene in mixed resize packed churn; do
    python3 diagnostics/stages.py "$scene" --gpu --cpu 4 --label profile
    python3 diagnostics/stages.py "$scene" --order 33333333 --cpu 4 --label simd-profile
    python3 diagnostics/stages.py "$scene" --gpu-timing --cpu 4 --label profile
    python3 diagnostics/stages.py "$scene" --gpu-batched --cpu 4 --label profile
done
for scene in mixed resize packed churn; do
    python3 diagnostics/stages.py "$scene" --gpu-pooled --cpu 4 --label profile
done
```

[The diagnostic shim](diagnostics/stages.c) writes `target/stages/*-profile-*/ticks.csv`. The GPU call columns are `gpu_players` and `gpu_npcs` in nanoseconds. The timing build also writes `vulkan.csv`. Use zero-based batch indices 213–276 for its measured ticks, after 21 setup and capture ticks and 192 warm-up ticks. The published diagnostic CSVs renumber this window to 0–63.
