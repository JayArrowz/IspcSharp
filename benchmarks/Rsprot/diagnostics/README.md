# Single-worker update diagnostics

For the [resident GPU comparison](../Resident.md), run `python3 diagnostics/profile_resident.py --cpu 4` from `benchmarks/Rsprot` after both resident benchmarks. It builds a separate instrumented library, verifies captures against stock and writes per-command Vulkan timings and host durations to `target/resident-profile/profile.csv`.

The [main comparison](../README.md) runs stock RSProt, Scalar and IspcSharp in separate JVMs. Use this diagnostic to isolate a change inside one warmed JVM. A [native shim](stages.c) in a separate working directory forwards calls to the benchmark's existing NativeAOT build. It selects a mode once per complete eight-tick cycle and times individual native calls. The regular benchmark never loads the shim.

| Mode | Player planning and lists | Player packing | NPCs |
|---|---|---|---|
| 0 | Scalar | Scalar | Scalar |
| 1 | Scalar | Scalar | SIMD |
| 2 | SIMD | SIMD | Scalar |
| 3 | SIMD | SIMD | SIMD |
| 4 | SIMD | Scalar | SIMD |
| 5 | GPU visibility, SIMD planning and lists | SIMD | GPU visibility and prior membership, CPU selection and packing |

Use `python3 diagnostics/stages.py mixed --gpu` for [GPU profiling](../GPU.md). Mode 5 runs throughout the JVM because both dispatches happen before the corresponding viewer jobs. The shim times each entire native GPU call, including upload, dispatch, synchronization and readback. The player batch includes native tile selection and merging the compact readback. JVM preparation of zone queries and previous membership stays in the remaining time. The runner requires one batch per stage per measured tick and compares the instrumented output with single-worker stock. Run `./compare.sh --gpu` first to reuse the stock captures from that experiment.

Run `CPU=4 bash diagnostics/profile_gpu.sh` for all four scenarios. This builds a separate Vulkan timestamp binary, runs CPU SIMD, forced GPU and timestamped GPU trials, and exports `target/gpu/profile.csv` and `target/gpu/vulkan.csv`. Each GPU phase submits one command list. The host clock covers the whole batch and the fence wait overlaps device execution. The timestamps cover upload, dispatch and readback including intervening barriers. The NPC readback combines both mask buffers. Player ticks with no dispatch are recorded as zero to preserve tick alignment. Use [transfers.py](transfers.py) on the combined stdout and stderr of a default full GPU comparison for upload, readback and skipped-pair counts.

## Replaying the stock bytes

Run `python3 diagnostics/parity.py` after building. It compares SHA-256 digests from a separate JVM per workload and engine with [the stock digests](../results/gpu/parity.csv). Each digest covers all player payloads, all NPC payloads, then list contents and crowd radii for one tick. Lengths and list indices are big-endian unsigned 16-bit values. The Auto replay forces all four CPU/GPU stage combinations in a repeating four-tick cycle. Timed Auto trials calibrate normally.

For the [GPU packet pipeline](../Pipeline.md), run `python3 diagnostics/parity.py --engines Pipeline` and repeat with `--full`. Add `--warm 192` to compute a fresh stock reference after the same number of warm-up ticks used by the timed comparison. The default replay starts after 5 setup and 16 movement ticks. Use `--workers 1` for inline scheduling.

Use `--portable --engines GPU Auto` to force shared-memory collectives. This also permits software Vulkan for correctness testing. To independently verify the reference, run `python3 diagnostics/parity.py --write-reference` with the pinned stock jar and compare `target/parity.csv` to `results/gpu/parity.csv`. This leaves the committed reference intact. Add `--full` to either command to check the separate all-actor workload against [full-parity.csv](../results/gpu/full-parity.csv) or regenerate its reference under `target/`.

## Native player packing

![SIMD player packing speedup over scalar on one worker. Packed 1.68×, churn 1.64× and resize 1.41×.](packing-speedup.svg)

The chart divides the [scalar packing median by the SIMD packing median](../README.md#native-stage-profile) for modes 4 and 3. It covers just the native packing calls. Mixed kept all measured player packets in the JVM.

## Reproduce

Run the full comparison first so the reference captures and timings are available. From `benchmarks/Rsprot`, use Linux with a C compiler and readable procfs thread scheduling statistics. Choose an available logical CPU for `--cpu`, which defaults to 4. Run sequentially.

```sh
python3 diagnostics/stages.py mixed --label updated --order 23323223
for s in churn packed resize; do
    python3 diagnostics/stages.py "$s" --label updated --order 34433443
done
python3 diagnostics/analyze.py target/stages/updated-{mixed,churn,packed,resize}
```

Each process has one protocol worker, uses `-Xbatch`, warms for 192 ticks and measures 64 ticks. The mode sequence balances both paths over complete cycles, with 32 measured ticks per mode. Mixed holds player SIMD on and varies NPC SIMD. The other scenarios hold NPC processing, player planning and list rebuilding constant and vary player packing. [Recorded stage timings](measurements.txt) include medians in milliseconds per world tick.

The runner checks the ordered lists, packets, per-tick payload sizes, available density captures and number of player calls. A different start or run length triggers a matching stock run, since adaptive resizing has state beyond the eight-tick cycle. `--repeat` repeats the mode sequence. The shim overrides the dispatch selected at JVM startup. Read the mode in `ticks.csv` for the actual setting.

## Reading the counters

- `plan` includes player visibility classification, skip planning and marking stationary slots. `rebuild` updates stationary flags and both ordered lists.
- `player_pack` includes native player bit packing. A paired call contains two nonempty high-resolution passes. Short streams stay in the JVM. Descriptor preparation and packet copies remain in `remaining_players`.
- `search` counts ordinary NPC visibility calls. `overflow` counts calls that also handled overflow selection. `native_npcs` sums both, `npc_pack` and `gpu_npcs` within each tick. Remaining time includes JVM work, transitions, preemption and instrumentation.
- Wall time and thread CPU time span consecutive first player planning calls. Player and NPC stage times use the original JVM boundaries. C1 and C2 averages use Linux scheduler counters sampled about every 20 ms. Compiler thread counters can be noisy over short windows.
- Instrumentation adds overhead. Use the full comparison for end-to-end timings. Medians of individual stages need not sum to the combined median.
