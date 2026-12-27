# Segmented Vulkan workloads

Run the Release build of IspcSharp.Benchmarks with `--gpu-segments`. Each trial uses 2,000 rows of 256 seeded integers. Scalar processes rows on one CPU thread. GPU times include enqueue, submit and wait with resident buffers. Upload, readback and verification are outside the measurement. These numbers do **not** predict end-to-end networking latency. Each cell is the median of three fresh process medians, 30 warmups and 101 timed calls per process on Linux x64, RTX 3080, .NET 10 with tiered compilation off.

| Operation | Scalar µs | Resident GPU µs |
|---|---:|---:|
| Inclusive scan | 379.60 | 39.00 |
| Stable compaction, roughly half kept | 2,012.60 | 40.80 |
| Stable top 8 | 2,217.70 | 106.30 |
| MSB-first packing, widths 0 through 32 | 1,807.90 | 50.90 |

## Full subgroups and copy queues

The segmented kernels now combine subgroup prefix sums with one shared total per 32 lanes. The Vulkan runtime selects the alternate module only for 1D groups with a multiple of 32 invocations, fixed width 32, arithmetic, relative shuffle and full compute subgroup support. It requests full subgroups at pipeline creation. Other devices use the shared-memory implementation. Use `GpuDevice.Create(enableSubgroupArithmetic: false)` to exercise that fallback.

For custom kernels, include [Workgroup.glsl](../src/IspcSharp.Vulkan/Shaders/Workgroup.glsl) from the source tree or the package's `build/native/include/Shaders` folder. Set `ISPC_GROUP_SIZE` to the local X size (default 128) and `ISPC_SCAN_TYPE` to uint or uvec4 (default). Use `ISPC_LANE` for logical order. Every invocation must call `ispcExclusiveSum(value, total)` in uniform control flow, using zero for inactive lanes. Define `ISPC_SEGMENTED_CARRY` for `ispcExclusiveCarry(suffix, reset)`, which sums preceding suffixes through the nearest reset and requires a 31-bit segment sum. Compile twice, defining `ISPC_FULL32` only for the `GpuKernel.FullSubgroupVariant` module. Both variants must share layout and dimensions.

[Five alternating process pairs](SubgroupResults.csv) compare the previous library and this implementation on the RTX 3080, with the process pinned to CPU 8 and tiering off. The scalar reference checked every result. Each number is the median of five process medians in microseconds using the same 2,000 × 256 fixture above. Top-K shares the shader but does not perform a prefix scan.

| Operation | Previous GPU µs | Current GPU µs |
|---|---:|---:|
| Scan | 39.2 | 35.2 |
| Compact | 42.7 | 39.1 |
| Pack | 52.6 | 49.4 |
| Top 8 | 107.4 | 101.5 |

Use `--gpu-segments` and set `ISPCSHARP_PORTABLE_SEGMENTS=1` to force portable scans. The `--gpu-transfers` experiment measures a mapped-to-local copy including async submission and completion, with verification outside the timer.

| Bytes | Compute queue µs | Dedicated queue µs |
|---:|---:|---:|
| 64,000 | 40.2 | 48.5 |
| 320,000 | 47.4 | 55.9 |
| 16,000,000 | 666.9 | 698.1 |

The dedicated path costs extra submissions. It is opt-in via `GpuDevice.Create(enableSubgroupArithmetic: true, enableTransferQueue: true)`. Check `TransferQueueEnabled` to see whether a separate transfer family was available. Only unprofiled copy-only `SubmitAsync` batches use that queue. The device shares buffers between both families and uses semaphores to preserve FIFO ordering. This allows host work during the transfer and does not overlap dependent compute. A second transfer batch waits for the single transfer slot. Keep uploads in a mixed command list for latency-sensitive small batches.

## API notes

Pass an offsets buffer with one end sentinel. Empty rows are legal. Scan and compact share input row offsets. Top-K returns absolute indices, greatest signed score first and earliest index on ties, for rows up to 1,024 elements. Packing uses a fixed capacity per row in multiples of four bytes. Check the returned sizes before consuming any row. A value of −1 indicates invalid bounds, width or capacity. Rebuild the embedded module with `bash src/IspcSharp.Vulkan/Shaders/build.sh`.

```csharp
using var bytes = new GpuPackedBytes(gpu, rowCount * stride, mapped: true);
using var sizes = gpu.AllocateMapped<int>(rowCount);
using var batch = gpu.CreateCommandList();
batch.SegmentedPackBits(values, widths, offsets, bytes, stride, sizes);
_ = batch.SubmitAndWait();
var lengths = gpu.MapStorage(sizes);
var words = gpu.MapStorage(bytes.Words);
```

Packed storage puts the first byte in the least significant byte of each uint. Existing byte buffers keep their shader layout. Mapped buffers use host-coherent memory. Borrow spans only while the device is idle, before the next submission or disposal, under exclusive access. Prefer device-local storage for repeated reads. For a separate caller-owned native destination use `DownloadNative` and keep the pointer valid until completion.

`DispatchIndirect` consumes three trusted GPU-written group counts at a word offset. The producer must enforce hardware and logical limits. Independent bindings and barriers cover preceding GPU writes. Command lists retain up to 64 idle algorithm temporaries totalling up to 32 MiB per device, matching element type and exact length after completion.

## Regression check

[Raw process medians](StreamResults.csv) include five alternating pairs using the same harness with the previous Vulkan library and this build. Run `--gpu-submissions` and `--gpu-api` with DOTNET_TieredCompilation=0. Lower is better. Each pair of numbers below is before / after in µs.

| Elements | Immediate | List | Async ×3 | Resident list |
|---:|---:|---:|---:|---:|
| 4,096 | 91.23 / 90.29 | 39.29 / 39.31 | 25.09 / 25.79 | 29.40 / 29.14 |
| 131,072 | 155.07 / 153.61 | 102.96 / 102.05 | 75.55 / 75.30 | 27.26 / 27.06 |

The largest increase across the 20 GPU columns was 2.8% for the small async case. It ran faster in two pairs and slower in three. The largest API increase was 1.3%. These samples cannot rule out small regressions or predict other drivers.

### Recheck an existing build

Use the same Release harness and dependencies in both directories. For these samples only IspcSharp.Vulkan.dll changed. From the repository root, the first command checks the published samples. The second alternates fresh trials and writes a new file.

```sh
python3 benchmarks/check_streams.py benchmarks/StreamResults.csv --max-slowdown 5
python3 benchmarks/check_streams.py trials.csv --measure path/to/before path/to/after --runs 5 --max-slowdown 5
```

The 5% limit is an example screening tolerance. All 20 measured medians met it here. Omit the limit for a comparison without a performance threshold. A missing pair, duplicate or incomplete suite fails the check. Repeat flagged results on a quiet machine before attributing changes to the runtime.

## Copies between GPU buffers

`Copy` accepts distinct buffers of the same element type. Source offset, destination offset and count are elements. It tracks both ends as dependencies, including copy-to-copy chains, and respects the layout rules for partial blocked buffers. Source values are read in queue order. Finish writing a mapped input before submission, keep both buffers alive, and wait for completion before touching mapped memory again.

```csharp
using var source = gpu.AllocateMapped<int>(capacity);
using var local = gpu.Allocate<int>(capacity);
using var commands = gpu.CreateCommandList();
FillChangedRows(gpu.MapStorage(source));
commands.Copy(source, local, sourceOffset: 0, destinationOffset: 0, count);
_ = commands.SubmitAndWait();
```

The `--gpu-copy` benchmark uses prefilled sources and measures enqueue through synchronous completion. The CPU column is an in-memory array copy with no GPU transfer. Values are µs, medians of three fresh process medians after 128 warm-ups and 501 timed calls. Linux x64, RTX 3080, .NET 10 Release, tiered compilation disabled, CPU affinity 4,1,2,3.

| Size | CPU array copy | Staged upload | Mapped to device-local |
|---|---:|---:|---:|
| 16 KiB | 0.10 | 28.80 | 28.80 |
| 256 KiB | 4.50 | 41.80 | 36.70 |
| 1 MiB | 20.00 | 89.10 | 67.00 |

This saves staging when a producer writes directly into mapped memory. The timing excludes producing that data. A separate CPU copy into the mapping can consume the benefit.

### Existing-workload controls against df930da

[Five initial pairs](CopyCheck.csv) crossed the 5% screen for both 1,048,576-element WidenWords variants (+11.62% and +14.49%). In [nine CPU-pinned pairs](CopyCheckPinned.csv) those changes were −3.84% and +4.10%. The 262,144-element host-width variant increased by 5.39%. No other metric exceeded 5% in either set.

To check repeatability with less timing noise, [twelve alternating pairs](CopyControl.csv) ran only `--gpu-copy-control` with the same executable and one replaced Vulkan DLL, 128 warm-ups and 501 synchronous dispatches per variant. Host-width and 32-lane medians were 29.8 µs on both builds at 262,144. At 1,048,576 host-width was 40.3 µs on both builds. The 32-lane case went from 40.3 to 40.4 µs (+0.25%). The large increases did not repeat under sustained load.
