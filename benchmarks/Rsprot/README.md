# RSProt player and NPC updates

**2,000 players · 10,000 NPCs · RSProt 243 desktop · Ryzen 9 5900X · RTX 3080 · Linux x64**

With every actor moving and speaking, the fastest median for a complete update was **2.618 ms** with four workers. Stock RSProt took **48.716 ms** and CPU SIMD took **18.547 ms** with the same workers. The lowest p95 was **3.352 ms** with one worker.

![All actors changing. Median and p95 milliseconds per tick for stock RSProt, CPU SIMD, the previous GPU pipeline and both resident modes, with one and four workers.](results/resident/full-ms.svg)

**What reached nearly 1 ms?** The GPU executed the joint update in **1.126 ms** in a separate profile. The complete one-worker joint update took **2.747 ms** in the timing run. The server still has to apply actor changes, submit work, publish membership lists and release packets.

[How the GPU path works](#how-gpu-execution-got-close-to-1-ms) · [What to port to Kotlin first](#what-to-port-to-kotlin-first) · [Upstream code map](#rsprot-maintainer-guide) · [Detailed results and reproduction](Resident.md)

## Player and NPC timings

Each number is **milliseconds per world tick across all viewers**. The clock starts before actor mutations and stops after the server publishes and releases 2,000 player and 2,000 NPC packets. The timed consumer reads lengths. Separate correctness runs read every byte. Encryption, socket writes and the rest of the game loop are outside the measurement.

**Full workload · combined median / p95 in ms**

| Engine | 1 worker | 4 workers | How it builds packets |
|---|---:|---:|---|
| Stock RSProt | 120.132 / 124.076 | 48.716 / 55.499 | Unmodified published JAR |
| CPU SIMD | 34.935 / 37.091 | 18.547 / 23.904 | Kotlin overlay and IspcSharp AVX2 kernels |
| GPU pipeline | 10.823 / 12.745 | 11.504 / 27.906 | JVM snapshots, GPU packet generation and a copy into Netty |
| GPU separate | **2.695 / 3.352** | **2.618 / 4.049** | Persistent GPU world, mapped output and a submission for each packet type |
| GPU joint | 2.747 / 3.723 | 2.688 / 4.806 | Same persistent world and output with one submission for both packet types |

**All workloads · median in ms**. Joint submission has only a combined time because the two packet types share one wait. A dash means the stage cannot be timed independently.

![Median milliseconds per tick for players, NPCs and both combined in Packed, Resize, Mixed, Churn and Full. Each column highlights the lowest median in its workload.](results/resident/stages-ms.svg)

**Combined** is measured per tick before taking the median. Adding the two stage medians can give a different result. Each cell covers 128 measured ticks from two fresh JVMs after 192 warm-up ticks each. The second run reversed the engine and worker order. [One-worker medians and p95](Resident.md#single-thread) · [Four-worker medians and p95](Resident.md#parallel-4-workers) · [Raw data](results/resident/)

| Workload | What changes |
|---|---|
| Packed | Most viewers see 255 other players. Appearance, animation, hit and overhead text masks change. |
| Resize | Five rooms of 400 players. A rotating sixteenth changes rooms, exercising adaptive view distance and priority overrides. |
| Mixed | 15 other players and 80 NPCs nearby. Half of each population walks and one eighth speaks. |
| Churn | Players change rooms, regions, planes and visibility. Teleports bring up to 157 NPCs into contention for 149 local slots. |
| Full | All 12,000 actors move and speak each tick, plus the packed player masks. Each viewer still receives local updates. |

## How GPU execution got close to 1 ms

The previous GPU pipeline already packed packets. The largest measured reduction was **outside the native submission interval**. Instead of rebuilding the world and copying finished packets through the JVM every tick, the new path sends changes to a persistent world and lets Netty borrow the result.

| One-worker Full profile | Previous GPU pipeline | GPU separate | GPU joint |
|---|---:|---:|---:|
| Input copied to device per tick | 2,619.2 kB | 384.0 kB | 384.0 kB |
| GPU packet work and output writes | 2.014 ms | 1.198 ms | 1.086 ms |
| **All GPU commands** | **2.137 ms** | **1.251 ms** | **1.126 ms** |
| Native submission including the GPU wait | 2.884 ms | 1.351 ms | 1.196 ms |
| Time outside native submission | 7.508 ms | 1.463 ms | 1.433 ms |

These are [separately profiled medians](Resident.md#where-the-time-goes). Packet work is part of GPU time, which overlaps the native wait. Adding the rows would double-count that work. The changes were measured together, so the table cannot assign a speedup to any one change.

The joint GPU commands took **0.639 ms in Mixed** and **0.769 ms in Churn**. The corresponding one-worker updates took **1.677 ms** and **1.985 ms** end to end. For Full, the median transfer interval in the separate run was just 0.019 ms. Removing that transfer alone would still leave more than 1 ms of packet work.

### Follow one update through the code

1. **Record each changed actor once.** The [Kotlin setter hooks](bridge/resident_overlay.py) collect coordinate, visibility and extended-info changes. [Changes.put](bridge/Resident.kt#L27-L57) merges fields by actor ID into a mapped record. Even when everyone changes, 12,000 × 32 bytes gives 384,000 bytes of input. The [native bridge](native/ResidentWorld.cs#L56-L73) copies just the populated ranges. The JVM still owns the mutation loop and adaptive player radius.
2. **Keep history between ticks.** Seed positions, NPC zones and per-viewer membership once. [Clear transient flags](native/Shaders/clear.comp) each tick and [update only dirty zones](native/Shaders/zones.comp). Preserve the order of surviving NPCs. This trace admits arrivals in ascending ID order. A live server must preserve its actual arrival order.
3. **Prepare movement and mask variants once per actor.** [The change kernels](native/Shaders/changes.comp) encode movement and the supported desktop blocks. Each viewer selects the correct variant based on prior appearance, promotion and whether the viewer is the target of a hit. A promoted player omits overhead text. Two viewers can legitimately need different bytes for the same actor.
4. **Parallelise each viewer's packet without changing wire order.** One workgroup of 128 lanes handles a viewer. [Player lanes](native/Shaders/players.comp) carry skip runs across 16-slot tiles and align each of the four passes separately. [NPC lanes](native/Shaders/select.glsl) compact candidates in zone order, prefer retained members on overflow and trim trailing removals. [Prefix sums](native/Shaders/packet.glsl) give each field its output position before lanes write bits and masks.
5. **Reuse output safely.** The GPU writes finished payloads into mapped memory. [Rows.packet](bridge/Resident.kt#L59-L90) retains a read-only Netty view, while the JVM still copies ordered member IDs. The fixture releases each view before reuse. In production, keep a buffer until its last send completes, with a bounded pool and a copy fallback for slow clients.
6. **Measure both submission patterns.** [Joint submission](native/ResidentWorld.cs#L74-L97) removes one host wait and lets independent packet dispatches share a queue. The profile does not prove concurrent hardware execution. Separate submissions had the better Full median and p95 at both worker counts.

### What to port to Kotlin first

Start with changes that can run inside RSProt using its existing encoders. Keep stock as the reference and time one change at a time. The GPU measurements do not predict the speed of a Kotlin port.

| First experiment | Implementation and correctness check | Workload |
|---|---|---|
| Reduce repeated NPC searches | In `NpcInfo.compute`, stamp a worker-local array by unsigned ID for previous, selected and retained sets. Advance the stamp between phases. Share immutable [zone columns](bridge/Zones.kt) across viewers, but keep filters and priority decisions local. Compare the ordered IDs after overflow. | Churn |
| Skip empty player ranges | In `PlayerInfo.prepareBitcodes`, intersect prior membership with visible and moved bits in 64-slot groups. Count quiet runs across group boundaries. Keep index zero reserved and [pad each pass separately](#player-correctness-rules). | Mixed, Resize |
| Share encoding work | Compute movement values and bit widths once per actor. Batch writes in [Bits.kt](bridge/Bits.kt) and [NpcBits.kt](bridge/NpcBits.kt). Cache mask bytes only after viewer filtering and tracking. Test self hits, source hits and stale appearances against the [original writer](#mask-and-buffer-ownership). | Packed, Full |

**Where to profile next.** In the separate Full run, GPU player packet work took **1.036 ms** versus **0.161 ms** for NPCs. Measure player classification, bit packing and output writes individually. On the JVM, time setter processing, list copies and Netty publication separately. The final payloads alone totalled a median **11.24 MB per tick**. Include any required readback when comparing device-local output with mapped output.

**Before shipping.** Both resident modes matched stock in [3,200 replay ticks](Resident.md#correctness-and-regression-checks) across NVIDIA and Mesa software Vulkan. The replay checks length-prefixed payloads, ordered membership and applicable radii. Keep the stock path for unsupported cases. The [benchmark adapter](Resident.md#implementation-and-limits) assumes a fixed root world, a restricted desktop mask set and synchronous consumers. Extend the replay to cover real appearances, multiple hit sources, logins and slot reuse, world changes, custom filters and delayed Netty releases before deploying.

## Earlier CPU comparison

The following tables isolate Scalar and SIMD using an earlier build. The [original GPU pipeline comparison](Pipeline.md) includes visibility-only GPU timings, and the [automatic selection report](GPU.md) covers the hybrid path. Compare rows within the same run.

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

## RSProt maintainer guide

The benchmark builds a Kotlin overlay against `osrs-243-model:1.0.0-ALPHA-20261211`. [build.sh](build.sh) downloads the source JAR. [attach.py](bridge/attach.py) checks its SHA-256, writes the modified Kotlin files to `target/overlay/` and copies in the helpers. Stock trials load the published JAR. The other trials put the compiled overlay first on the classpath. The [standalone C# experiment](Standalone.md) exercises a smaller protocol subset and is excluded from these results.

### Where to start

| RSProt code | Change to review | Implementation |
|---|---|---|
| `PlayerInfoProtocol.update`, `WorldEntityInfo` | Publish player columns and change masks after preparation. Expose the root build area to the planner. | [Kotlin changes](bridge/attach.py#L137-L151) · [Batch.snapshot](bridge/Batch.kt) |
| `PlayerInfo.prepareBitcodes`, `pBitcodes`, `postUpdate` | Reuse movement values, plan low-resolution events, batch both high-resolution passes and rebuild ordered lists. | [Kotlin changes](bridge/attach.py#L152-L230) · [List rebuild hook](bridge/attach.py#L45-L53) · [Visibility](native/Visibility.cs) |
| `NpcInfoProtocol.update`, `NpcInfo` world lifecycle | Visit allocated worlds in order and publish zone data once per tick on demand. | [World loops](bridge/attach.py#L54-L63) · [World tracking](bridge/attach.py#L231-L264) · [Zones](bridge/Zones.kt) |
| `NpcInfo.compute`, `searchZones`, `isSelected` | Replace repeated membership scans, batch spatial tests, handle small priority overflows and reuse unchanged movement streams. | [Membership](bridge/attach.py#L268-L310) · [Search](bridge/attach.py#L329-L408) · [RetainedNpcs](bridge/RetainedNpcs.kt) |
| `NpcInfo.processHighResolution` and additions | Combine movement codes and removals, then write revision-specific addition fields. | [Movement chunks](bridge/attach.py#L311-L328) · [NpcBits](bridge/NpcBits.kt) |
| `PlayerAvatarExtendedInfo`, `NpcAvatarExtendedInfo` | Reuse eligible encoded blocks and cache NPC promotion flags. | [Eligibility checks](bridge/attach.py#L85-L136) · [MaskCache](bridge/Batch.kt) |
| `ByteBufRecycler.cycle`, player and NPC allocation | Transfer exclusively owned buffers to bounded queues. | [Recycler hook](bridge/attach.py#L73-L83) · [Batch.recycle and acquire](bridge/Batch.kt) |

**Suggested porting order.** Start in Kotlin with active-world iteration, NPC membership stamps and per-avatar movement values. Then try shared zone snapshots and the buffered writer. Review observer-dependent caches and buffer ownership separately. Run the [differential checks](#validation-and-timing) after each change and measure it in isolation. The benchmark measures these changes together and gives no individual speedup for most of them.

**Native boundary.** Both Scalar and IspcSharp call the same four NativeAOT entry points via the Java Foreign Function & Memory API. [Batch.kt](bridge/Batch.kt) passes primitive arrays for the duration of each call. A JVM-only port can implement these contracts in Kotlin first. The Scalar measurements still include native execution and cannot predict the speed of that port.

| Entry point | Inputs and result | SIMD work |
|---|---|---|
| [`plan_players`](native/Visibility.cs) | Shared player columns and per-viewer state → visibility bits, stationary flags and two ordered event streams | Dense range comparisons and extraction of prior stationary bits. Sparse events use bit operations. |
| [`rebuild`](native/Visibility.cs) | Stationary flags and membership words → packed high and low lists | Widen flags, shift, narrow, then use contiguous stores or prefix sums and masked scatter. |
| [`npcs`](native/Visibility.cs) | Zone columns, viewer bounds and previous membership → candidate scores or preselected slots | Distance and build-area checks, indexed membership reads and stable Top-K for eligible overflow. |
| [`pack`](native/Movement.cs) | Values, widths and optional pass boundary → bytes in wire order | [BitPacking.Pack](../../src/IspcSharp/BitPacking.cs) merges adjacent 32-bit fields in 64-bit lanes with variable shifts. The writer drains lanes in order and handles leftover fields with a scalar loop. |

### Inspect the upstream diff

After running `./build.sh` from this directory, this command prints changes to the upstream Kotlin files. Use `target/overlay` for CPU changes or substitute `target/resident-overlay` to inspect the resident GPU hooks. The new helpers live in [bridge](bridge/) and [jvm/ViewerWorker.kt](jvm/ViewerWorker.kt). Edit the overlay generator or the helpers here because rebuilding replaces generated sources.

```sh
python3 - <<'PYTHON'
from difflib import unified_diff
from pathlib import Path
from zipfile import ZipFile

with ZipFile("target/model-sources.jar") as jar:
    for name in sorted(jar.namelist()):
        path = Path("target/overlay") / Path(name).name
        if name.endswith(".kt") and path.is_file():
            before = jar.read(name).decode().replace("\r\n", "\n")
            print("".join(unified_diff(before.splitlines(True), path.read_text().splitlines(True),
                                       "a/" + name, "b/" + name)), end="")
PYTHON
```

## What changed for players

The scalar and SIMD overlays use the same world snapshots, masks, buffers and wire order of two high-resolution passes followed by two low-resolution passes. Enabling SIMD on top of the scalar overlay gave 1.29–2.60× player speedups on one worker and 1.18–1.82× on four workers.

1. **Skip quiet groups of 64.** Before high-resolution processing changes the membership list, [Visibility.cs](native/Visibility.cs) intersects the low-resolution membership mask with the visible and moved masks. For a word with no events, two population counts extend the skip runs for the two passes. Runs continue across word boundaries, and the reserved player index zero stays excluded.
2. **Prune visibility and plan sparse events.** [Batch.kt](bridge/Batch.kt) builds horizontal and vertical bounds once per group per tick. A group outside both priority ranges can be cleared even when the viewer moved. Unchanged words reuse cached visibility. Sparse changes update individual bits and dense changes use vector comparisons. Set-bit iteration emits promotions and movements in ascending order within each stationary pass.
3. **Compact both resolution lists.** Uniform groups use contiguous vector stores. In mixed groups, an exclusive prefix sum gives the high-resolution output position. Subtracting that offset from the lane index gives the low-resolution position. Masked stores preserve order in both lists. The scalar control appends in index order.
4. **Pack low-resolution updates directly.** For movement-only events the JVM snapshots the prefixed code and width once per tick. Promotions still call RSProt’s `pLowResToHighRes` to handle coordinates and observer-specific flags. [Bits.kt](bridge/Bits.kt) supplies byte widths and 32-bit values to [the native packer](native/Movement.cs). There is no per-viewer tag scan, prefix conversion or scratch copy of the input fields.
5. **Batch high-resolution movement.** [The Kotlin overlay](bridge/attach.py) reads each avatar's movement bits once during preparation. Observer-specific mask prefixes stay local. For batches of at least 32 fields, the two stationary passes share one native call and one packet copy while retaining separate byte padding. Batches below 32 fields use a JVM accumulator. The desktop NPC path also uses the direct-width writer.

### Player correctness rules

- **Root-world guard.** If any player resolves to a non-root world, the tick uses RSProt’s world-aware visibility checks and low-resolution traversal. The batched writer and list rebuild still run. High-resolution retention always checks logout, self, hidden state and same-cycle slot reallocation before using cached visibility.
- **Invalidation.** Reuse requires consecutive ticks and the same viewer ID, position, plane, build-area bounds and both radii. Changes in avatar position, visibility or priority dirty its bit. XOR the old and new per-viewer priority words to include observer overrides. Unbounded ranges use the scalar visibility rules.
- **Ordering.** Plan from membership before removals. Each event carries the skip count in bits 12 and above, a promotion flag in bit 11 and an 11-bit index. Index zero ends a pass and carries its final run. Encode a nonempty run as `count - 1`. Keep previous and next stationary bits distinct until post-update shifts the flags and stores the next pass bit in bit 15 of each packed index. Never combine padding across passes.

### Player results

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
- **Membership stamps.** [Batch.Scratch](bridge/Batch.kt) keeps a 65,536-entry integer array per partition (256 KiB). A new stamp identifies each successive set in `NpcInfo.compute` — previous IDs for search, selected IDs for retention, then retained IDs plus additions for duplicate checks. Membership is one indexed comparison. Clear the table only on counter rollover. Read unsigned IDs and stop zone traversal at `0xffff`.
- **Movement chunks.** `NpcInfo.processHighResolution` appends each existing NPC movement or three-bit removal to a Kotlin integer. Flush before the next code when more than 20 bits are in use. Revision 243 uses at most 11 bits per movement, so a chunk fits in 31 bits. Flush the final chunk without padding before additions.
- **NPC bitstream.** [NpcBits.kt](bridge/NpcBits.kt) packs the count, movement chunks, additions and optional terminator as a single pass through the same writer used by players. The desktop path combines type, jump, mask, direction, coordinate and optional spawn-clock fields. For 12-bit types with small offsets and no spawn clock, the 48-bit addition becomes a 16-bit index followed by a 32-bit word. Two leading zero type bits and a zero clock flag keep the layout identical even when the addition starts mid-byte. Larger types, extended offsets and spawn clocks use the general layout. A different encoder receives the original bit buffer.
- **Retained NPCs.** [RetainedNpcs.kt](bridge/RetainedNpcs.kt) saves the last unchanged root-world movement stream and ordered mask requests per worker for the current tick. Reuse requires an identical ordered prior list, identical current membership, valid viewer movement, no custom NPC filter and the default zero normal-priority soft cap. Additions and removals cannot seed the cache. Search still runs for each viewer. Require a nonempty prior list, `lowPriorityCount == prior`, an equal selected count, no pending masks and a nonnegative search radius. Verify the ordered previous IDs and every selected membership before copying. Only root-world NPCs can seed the cache. Every observer still gets separate mask processing and a separate packet buffer.
- **Shared NPC snapshots.** [Zones.kt](bridge/Zones.kt) builds immutable coordinate, plane, distance, priority and index columns once per queried zone array per tick. Workers share the published snapshot and remember the last zone lookup for the tick. The key is the identity of the zone ID array. A synchronised refresh publishes the tick after writing all columns. At tick start, clear the map if it has grown beyond 256 arrays. With no specific-only NPCs, custom filter or closest-first policy, the priority selector reads the snapshot directly. Each viewer still gets independent filtering, prior membership, priority selection and local ordering. The NPC membership table, packet scratch arrays and movement writer belong to a worker partition. Over 285 ticks including setup and verification, each packed trial with the overlay built 2,280 snapshots for 570,000 zone queries.
- **Spatial filtering.** Batch zones only when distance checks apply and the ID array has at most 2,048 slots. Test plane, build bounds and the larger of viewer and NPC render distances on both axes. Return 0 for excluded, 1 for new and 2 for retained candidates. With observer exceptions, keep RSProt’s specific-NPC, custom filter and closest-first checks after spatial filtering. The ordinary path offers eligible entries in zone order.
- **NPC priority.** The fast path requires an empty normal-priority selector, only normal-priority candidates, a cap of 1–149 and 1–16 excess candidates. All entries up to the cap must be visible. [Visibility.cs](native/Visibility.cs) identifies the earliest replaceable slots. SIMD uses [`Reduce.TopK`](../../src/IspcSharp/Selection.cs) on the replacement scores. Scalar scans for those slots directly. Retained candidates replace newcomers in RSProt order. This ran 262,360 times across 534,405 zone calls per churn trial, including setup and verification. Mixed priorities, observer filters, specific-only NPCs, closest-first ordering and other ineligible cases keep the general selector.

### Mask and buffer ownership

Run filtering and chat or appearance tracking before looking up encoded bytes. [MaskCache](bridge/Batch.kt) holds the last eligible flag combination per avatar and worker partition. On a miss, the original writer produces the bytes. Copy them only for the same final flags in the same tick. Invalidate every partition at post-update after all writers finish.

| Desktop block | Allowed combinations | Guard |
|---|---|---|
| Player | Subsets of `SAY`, `SEQUENCE`, `APPEARANCE`, `MOVE_SPEED`, `FACE` | Any other bit sends the whole block through the original writer. |
| NPC | Subsets of `SAY`, `SEQUENCE`, `HITMARKS` | For hits require the desktop writer and check every hit source. If the viewer dealt any hit, encode separately. Health bars and tinting also bypass reuse. |

NPC promotion flags have a separate per-tick cache. Concurrent first readers may compute the same flags from immutable blocks. The flag cache never replaces per-observer filtering. Other client types bypass the encoded mask cache.

All three engines use Netty’s pooled allocator. The overlay additionally transfers a buffer to a partition queue only when the recycler owns the last reference. Preserve the original expiry handling for outstanding owners. On acquisition, check allocator identity, capacity and maximum capacity, releasing mismatches. Clear indices before reuse and drain queues on shutdown. The queues can retain up to 2,048 buffers of 40,000 bytes, about 78 MiB of logical capacity, plus separate mask storage and worker scratch space.

**Before deploying.** The benchmark uses one simulation per JVM, immutable inputs during each protocol phase and synchronous packet consumption. Scope shared state per simulation in a multi-world host. Verify delayed Netty writes, disconnects, custom writers, different client revisions and world transitions against stock. Repeat the packet and list comparisons under the target server’s scheduler. Recheck movement widths and mask eligibility when changing revision.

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

Use `--no-build` as the first argument to reuse a current build. The [runner](benchmark.py) accepts `--crowds`, `--warm`, `--runs`, `--ticks` and individual worker counts. Generated samples and captures go to `target/benchmark/`. The optional [`--gpu` run](GPU.md#reproduce) writes to `target/gpu/` and requires a hardware Vulkan device. Regenerate the tables from the [committed timings](results/benchmark.csv) with Python alone.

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
