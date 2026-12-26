"""Validate matched per-tick payload sizes. Report medians and nearest-rank p95 in ms."""
import argparse
import csv
import math
import statistics
from collections import defaultdict

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("csv_path")
parser.add_argument("forks", nargs="?", type=int)
parser.add_argument("ticks", nargs="?", type=int)
parser.add_argument("--mixed-only", action="store_true")
args = parser.parse_args()
if (args.forks is None) != (args.ticks is None):
    parser.error("Specify both forks and ticks or neither")

engines = ("RSProt", "Scalar", "IspcSharp")
samples = defaultdict(list)
payloads = {}
seen = defaultdict(set)
with open(args.csv_path, newline="") as f:
    reader = csv.DictReader(f)
    fair = "fork" in reader.fieldnames
    for r in reader:
        key = (int(r["group"]), r["scenario"])
        tick = key + (int(r.get("fork", 1)), int(r["tick"]))
        sizes = (int(r["player_bytes"]), int(r["npc_bytes"]))
        if payloads.setdefault(tick, sizes) != sizes:
            raise ValueError(f"Payload size mismatch at {tick}")
        engine = r["engine"]
        if fair and engine in seen[tick]:
            raise ValueError(f"Duplicate sample for {engine} at {tick}")
        seen[tick].add(engine)
        p, n = int(r["player_ns"]) / 1e6, int(r["npc_ns"]) / 1e6
        samples[key + (engine,)].append((p, n, p + n))

crowded = any(key[1] in ("packed", "resize") for key in samples)
if crowded and any(key[2] == "Previous" for key in samples):
    engines = ("RSProt", "Previous", "Scalar", "IspcSharp")
for tick, present in seen.items():
    if present != set(engines):
        raise ValueError(f"Missing or unexpected engines at {tick}: {present}")

if args.mixed_only:
    cases = [(16, "mixed")]
elif crowded:
    cases = [(256, "packed"), (400, "resize")]
elif fair:
    cases = [(16, "mixed"), (25, "churn")]
else:
    cases = [(16, "idle"), (16, "mixed"), (25, "mixed")]
if set(key[:2] for key in samples) != set(cases):
    raise ValueError("Unexpected or missing scenarios")
if args.forks is not None:
    forks, ticks = args.forks, args.ticks
    if {k[2] for k in seen} != set(range(1, forks + 1)):
        raise ValueError("Unexpected or missing forks")
    for group, activity in cases:
        for fork in range(1, forks + 1):
            ids = sorted(k[3] for k in seen if k[:3] == (group, activity, fork))
            if len(ids) != ticks or not ids or ids[-1] - ids[0] + 1 != ticks:
                raise ValueError(f"Missing ticks for {group} {activity} fork {fork}")

label = "Players per room / NPCs" if crowded else "Initial neighbours / NPCs"
print(f"| {label} | Activity | Engine | Players | NPCs | Combined | Combined p95 |")
print("|---|---|---|---:|---:|---:|---:|")
for group, activity in cases:
    for engine in engines:
        rows = samples[group, activity, engine]
        players, npcs, total = zip(*rows)
        p95 = sorted(total)[math.ceil(.95 * len(rows)) - 1]
        median = statistics.median
        density = f"{group} / 125" if crowded else f"{group-1} / {group*5}"
        print(f"| {density} | {activity} | {engine} | {median(players):.3f} | "
              f"{median(npcs):.3f} | {median(total):.3f} | {p95:.3f} |")
