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
parser.add_argument("--scenario", choices=["packed", "resize", "mixed", "churn", "full"])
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
        if row["engine"] == "Resident":
            if row["player_ns"] or row["npc_ns"]:
                raise ValueError("Joint dispatch has no separate stage durations")
            sample = (None, None, int(row["combined_ns"]) / 1e6)
        else:
            p, n = int(row["player_ns"]), int(row["npc_ns"])
            if int(row.get("combined_ns", p + n)) != p + n:
                raise ValueError(f"Inconsistent total at {tick}")
            sample = (p / 1e6, n / 1e6, (p + n) / 1e6)
        samples[case, workers, row["engine"]].append(sample)

if "combined_ns" in reader.fieldnames:
    engines = ("RSProt", "IspcSharp", "Pipeline", "ResidentSerial", "Resident")
elif any(key[2] == "Pipeline" for key in samples):
    engines = ("RSProt", "IspcSharp", "GPU", "Pipeline")
elif any(key[2] == "GPU" for key in samples):
    engines = ("RSProt", "IspcSharp", "GPU", "Auto")
counts = sorted(args.workers or {key[1] for key in samples})
expected = {(n, engine) for n in counts for engine in engines}
for tick, present in seen.items():
    if present != expected:
        raise ValueError(f"Missing or unexpected engines at {tick}: {present ^ expected}")

cases = [(256, "packed"), (400, "resize")]
if args.scenario:
    cases = [case for case in cases + [(16, "mixed"), (25, "churn"), (256, "full")] if case[1] == args.scenario]
elif not integrated:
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


def timings(stage):
    rank = math.ceil(.95 * len(stage)) - 1
    return statistics.median(stage), sorted(stage)[rank]


def gpu_table(count):
    print("Times are median / p95 in milliseconds. Ratios compare medians.\n")
    last = engines[-1]
    compared = "Pipeline" if last == "Pipeline" else "GPU"
    print(f"| Workload | Stage | Stock | SIMD | GPU | {last} | {compared} vs SIMD | "
          f"SIMD vs stock | GPU vs stock | {last} vs stock |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for case in cases:
        for i, stage in enumerate(("Players", "NPCs", "Combined")):
            cells = [case[1].capitalize(), stage]
            medians = []
            for engine in engines:
                median, p95 = timings([tick[i] for tick in samples[case, count, engine]])
                cells.append(f"{median:.3f} / {p95:.3f}")
                medians.append(median)
            stock, simd, gpu, candidate = medians
            comparison = candidate if last == "Pipeline" else gpu
            cells.extend((f"{simd / comparison:.2f}×", f"{stock / simd:.2f}×",
                          f"{stock / gpu:.2f}×", f"{stock / candidate:.2f}×"))
            print("| " + " | ".join(cells) + " |")
    print()


def resident_table(count):
    print("| Workload | Stage | Stock | SIMD | Pipeline | Serial | Joint | Resident vs SIMD | "
          "Resident vs stock | Resident vs Pipeline |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for case in cases:
        for i, stage in enumerate(("Players", "NPCs", "Combined")):
            cells = [case[1].capitalize(), stage]
            medians = []
            for engine in engines:
                if engine == "Resident" and i != 2:
                    cells.append("—")
                    continue
                median, p95 = timings([tick[i] for tick in samples[case, count, engine]])
                cells.append(f"{median:.3f} / {p95:.3f}")
                medians.append(median)
            cells.extend(f"{medians[index] / medians[-1]:.2f}×" for index in (1, 0, 2))
            print("| " + " | ".join(cells) + " |")
    print()


for count in counts:
    title = "Single thread" if count == 1 else f"Parallel ({count} workers)"
    print(f"## {title}\n")
    if "Resident" in engines:
        resident_table(count)
        continue
    if "GPU" in engines:
        gpu_table(count)
        continue
    print("| Workload | Engine | Players | Player p95 | Player speedup | NPCs | NPC p95 | NPC speedup | Combined | Combined p95 | Combined speedup |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for case in cases:
        stock = list(map(statistics.median, zip(*samples[case, count, "RSProt"])))
        label = case[1].capitalize() if integrated else f"{case[1]} ({case[0] - 1} neighbours)"
        for engine in engines:
            cells = [label, engine]
            for baseline, stage in zip(stock, zip(*samples[case, count, engine])):
                median, p95 = timings(stage)
                speedup = "—" if engine == "RSProt" else f"{baseline / median:.2f}×"
                cells.extend((f"{median:.3f}", f"{p95:.3f}", speedup))
            print("| " + " | ".join(cells) + " |")
    print()
