"""Extract 64 steady-state ticks from a joint Full Nsight Systems SQLite export."""
import argparse
import bisect
import csv
from pathlib import Path
import sqlite3
from statistics import mean, median
import sys

# Nsight Systems 2026.5 GA10x graphics throughput set. Match labels, not
# internal IDs, which may change between versions.
METRICS = {
    "SMThroughput": "SM Throughput [Throughput %]",
    "Issue": "SM Issue Active [Throughput %]",
    "ALU": "SM ALU Pipe Throughput [Throughput %]",
    "Warps": "Compute Warps [Throughput %]",
    "SMActive": "Idle SM Unused Warp Slots [Throughput %]",
    "Threads": "Active Threads Per Warp [Threads/Warp]",
    "Coherence": "Active Threads Per Warp [Coherence]",
    "Registers": "CS Register Allocation [Throughput %]",
    "Shared": "CS Shared Memory Allocated (Sync) [Throughput %]",
    "Groups": "Active Thread Groups in SM [Avg CTAs per SM]",
    "LSU": "L1 LSU Data-Stage Throughput [Throughput %]",
    "L1Shared": "L1 Shared+Attribute Data-Stage Throughput [Throughput %]",
    "VRAM": "VRAM Throughput [Throughput %]",
    "PCIe": "PCIe Throughput [Throughput %]",
    "PCIeWrite": "PCIe Write Bandwidth [Throughput %]",
    "GBs": "PCIe Write Bandwidth [GB/s]"
}


def extract(path):
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        windows = list(db.execute("SELECT start, end FROM VULKAN_WORKLOAD ORDER BY start"))
        # Three initial uploads, then five setup, sixteen capture/exercise,
        # 192 warm, 64 measured and eight post-run capture submissions.
        if len(windows) != 288:
            raise ValueError("Expected one joint dispatch per tick in the 192/64 fixture")
        windows = windows[216:280]
        labels = {r[-1]: r[0] for r in db.execute("SELECT metricId, * FROM TARGET_INFO_GPU_METRICS")}
        columns = {labels[label]: key for key, label in METRICS.items()}
        samples = {}
        for stamp, index, value in db.execute(
                "SELECT timestamp, metricId, value FROM GPU_METRICS WHERE timestamp BETWEEN ? AND ?",
                (windows[0][0], windows[-1][1])):
            if index in columns:
                item = samples.setdefault(stamp, {})
                if columns[index] in item:
                    raise ValueError("Expected a single GPU metric stream")
                item[columns[index]] = value
    finally:
        db.close()
    times = sorted(samples)
    period = median(b - a for a, b in zip(times, times[1:]))
    if not 19990 <= period <= 20010:
        raise ValueError("Expected a 50 kHz trace")
    for tick, (start, end) in enumerate(windows):
        stamps = times[bisect.bisect_left(times, start + period):bisect.bisect_right(times, end - period)]
        if not stamps:
            raise ValueError("No interior samples")
        values = {key: mean(samples[t][key] for t in stamps) for key in METRICS}
        values["SMActive"] = 100 - values["SMActive"]
        values["Threads"] = mean(min(32, max(0, samples[t]["Threads"])) for t in stamps)
        values["GBs"] /= 1e9
        yield [tick, (end - start) / 1000, len(stamps), *values.values()]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exports", nargs="+", type=Path)
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["build", "tick", "us", "samples", *METRICS])
    for path in args.exports:
        for row in extract(path):
            writer.writerow([path.stem, *row])
