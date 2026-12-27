"""Report median per-tick command intervals and host overhead from profile_resident.py."""
from collections import defaultdict
import csv
import math
from statistics import median
import sys

from profile_resident import CASES, COLUMNS, WARM, TICKS

samples = defaultdict(dict)
with open(sys.argv[1], newline="") as source:
    for row in csv.DictReader(source):
        key = (row["scenario"], row["engine"], row["stage"])
        tick = int(row["tick"])
        if tick in samples[key]:
            raise ValueError(f"Duplicate sample {key} at {tick}")
        samples[key][tick] = [int(row[k]) for k in ["elapsed_ns", *COLUMNS]]

print("| Workload | Path | Input kB | Upload | Reset | Changes | Zones | Packets | GPU median / p95 | Native | Outside native |")
print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
for _, scene in CASES + [(256, "full")]:
    for engine, label in [("Pipeline", "Pipeline"), ("ResidentSerial", "Serial"), ("Resident", "Joint")]:
        stages = ["Joint"] if label == "Joint" else ["Players", "NPCs"]
        series = [samples.pop((scene, engine, stage)) for stage in stages]
        if any(sorted(s) != list(range(WARM, WARM + TICKS)) for s in series):
            raise ValueError(f"Incomplete series {scene} {engine}")
        groups = [(label, series)]
        if scene == "full" and label != "Joint":
            groups.extend((f"{label} {stage}", [s]) for stage, s in zip(stages, series))
        for name, group in groups:
            stats = []
            for tick in range(WARM, WARM + TICKS):
                elapsed, size, host, wait, *times = map(sum, zip(*(s[tick] for s in group)))
                stats.append([size, *times, sum(times), host, elapsed - host])
            size, *columns = zip(*stats)
            fields = [scene.capitalize(), name, f"{median(size)/1000:.1f}"]
            fields.extend(f"{median(c)/1e6:.3f}" for c in columns)
            fields[-3] += f" / {sorted(columns[-3])[math.ceil(.95*TICKS)-1]/1e6:.3f}"
            print("| " + " | ".join(fields) + " |")
if samples:
    raise ValueError("Unexpected series")
