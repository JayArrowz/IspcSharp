"""Check matched samples and print a Markdown table for each worker count."""
import argparse
import csv
import math
import statistics
from collections import defaultdict

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("csv_path")
parser.add_argument("forks", nargs="?", type=int)
parser.add_argument("ticks", nargs="?", type=int)
parser.add_argument("--workers", nargs="+", type=int, help="Expected worker counts")
args = parser.parse_args()
if (args.forks is None) != (args.ticks is None):
    parser.error("Specify both forks and ticks or neither")

engines = ("RSProt", "Scalar", "IspcSharp")
samples = defaultdict(list)
payloads = {}
seen = defaultdict(set)
with open(args.csv_path, newline="") as source:
    reader = csv.DictReader(source)
    integrated = "fork" in reader.fieldnames
    for row in reader:
        case = (int(row["group"]), row["scenario"])
        tick = case + (int(row.get("fork", 1)), int(row["tick"]))
        sizes = int(row["player_bytes"]), int(row["npc_bytes"])
        if payloads.setdefault(tick, sizes) != sizes:
            raise ValueError(f"Payload size mismatch at {tick}")
        workers = int(row.get("workers", 1))
        key = (workers, row["engine"])
        if integrated and key in seen[tick]:
            raise ValueError(f"Duplicate sample for {key} at {tick}")
        seen[tick].add(key)
        p, n = int(row["player_ns"]) / 1e6, int(row["npc_ns"]) / 1e6
        samples[case, workers, row["engine"]].append((p, n, p + n))

counts = sorted(args.workers or {key[1] for key in samples})
expected = {(n, engine) for n in counts for engine in engines}
for tick, present in seen.items():
    if present != expected:
        raise ValueError(f"Missing or unexpected engines at {tick}: {present ^ expected}")

cases = [(256, "packed"), (400, "resize")]
if not integrated:
    cases = [(16, "idle"), (16, "mixed"), (25, "mixed")]
elif any(case[0] == 16 for case, _, _ in samples):
    cases += [(16, "mixed"), (25, "churn")]
if {key[0] for key in samples} != set(cases):
    raise ValueError("Unexpected or missing scenarios")
if args.forks is not None:
    if {k[2] for k in seen} != set(range(1, args.forks + 1)):
        raise ValueError("Unexpected or missing forks")
    for case in cases:
        for fork in range(1, args.forks + 1):
            ids = sorted(k[3] for k in seen if k[:3] == case + (fork,))
            if len(ids) != args.ticks or not ids or ids[-1] - ids[0] + 1 != args.ticks:
                raise ValueError(f"Missing ticks for {case} fork {fork}")

for count in counts:
    title = "Single thread" if count == 1 else f"Parallel ({count} workers)"
    print(f"## {title}\n")
    print("| Workload | Engine | Players | NPCs | NPC p95 | NPC speedup | Combined | Combined p95 | Combined speedup |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for case in cases:
        stock = statistics.median(row[2] for row in samples[case, count, "RSProt"])
        stock_npc = statistics.median(row[1] for row in samples[case, count, "RSProt"])
        label = case[1].capitalize() if integrated else f"{case[1]} ({case[0] - 1} neighbours)"
        for engine in engines:
            players, npcs, total = zip(*samples[case, count, engine])
            rank = math.ceil(.95 * len(total)) - 1
            p95 = sorted(total)[rank]
            npc95 = sorted(npcs)[rank]
            p, n, t = map(statistics.median, (players, npcs, total))
            speedup = "—" if engine == "RSProt" else f"{stock / t:.2f}×"
            npc_speedup = "—" if engine == "RSProt" else f"{stock_npc / n:.2f}×"
            print(f"| {label} | {engine} | {p:.3f} | {n:.3f} | {npc95:.3f} | {npc_speedup} | "
                  f"{t:.3f} | {p95:.3f} | {speedup} |")
    print()
