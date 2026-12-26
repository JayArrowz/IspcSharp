"""Validate matched per-tick payload sizes. Report medians and nearest-rank p95 in ms."""
import csv
import math
import statistics
import sys
from collections import defaultdict

engines = ("RSProt", "Scalar", "IspcSharp")
samples = defaultdict(list)
payloads = {}
seen = defaultdict(set)
with open(sys.argv[1], newline="") as f:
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

for tick, present in seen.items():
    if present != set(engines):
        raise ValueError(f"Missing or unexpected engines at {tick}: {present}")

cases = [(16, "mixed"), (25, "churn")] if fair else [(16, "idle"), (16, "mixed"), (25, "mixed")]
if len(sys.argv) == 4:
    forks, ticks = map(int, sys.argv[2:])
    for group, activity in cases:
        for fork in range(1, forks + 1):
            if sum(k[:3] == (group, activity, fork) for k in seen) != ticks:
                raise ValueError(f"Missing ticks for {group} {activity} fork {fork}")

print("| Initial neighbours / NPCs | Activity | Engine | Players | NPCs | Combined | Combined p95 |")
print("|---|---|---|---:|---:|---:|---:|")
for group, activity in cases:
    for engine in engines:
        rows = samples[group, activity, engine]
        players, npcs, total = zip(*rows)
        p95 = sorted(total)[math.ceil(.95 * len(rows)) - 1]
        median = statistics.median
        print(f"| {group-1} / {group*5} | {activity} | {engine} | {median(players):.3f} | "
              f"{median(npcs):.3f} | {median(total):.3f} | {p95:.3f} |")
