"""Extract forced GPU counters from the combined stdout/stderr of compare.sh."""
import csv
import re
import sys
from pathlib import Path

cases = ("packed", "resize", "mixed", "churn")
dest = Path(__file__).resolve().parents[1] / "target/gpu/transfers.csv"
records = {}
key = None
with open(sys.argv[1]) as log:
    for line in log:
        if line.startswith("Fork "):
            _, fork, case, workers, engine = line.split()
            key = (case, int(fork), int(workers.split("=")[1])) if engine == "GPU" else None
            if key is not None:
                if key in records:
                    raise ValueError(f"Duplicate trial {key}")
                records[key] = []
        if key is not None and line.startswith(("Player tiles=", "NPC calls=")):
            records[key].extend(map(int, re.findall(r"\d+", line)))

if set(records) != {(c, f, w) for c in cases for f in (1, 2) for w in (1, 4)}:
    raise ValueError("Expected two forks with one and four workers")
with dest.open("w", newline="") as stream:
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow("scenario fork workers player_tiles ticks priority_uploads cached_ticks npc_ticks npc_up npc_down".split())
    for key, data in records.items():
        if len(data) != 7 or data[1] != 285 or data[4] != 285 or data[2] != 1:
            raise ValueError(f"Unexpected counters for {key}: {data}")
        writer.writerow([*key, *data])

print("| Workload | Player upload | Player readback | NPC upload | NPC readback | Player pairs skipped |")
print("|---|---:|---:|---:|---:|---:|")
for case in cases:
    tiles, ticks, matrices, cached, npc_ticks, up, down = map(sum, zip(*(r for k, r in records.items() if k[0] == case)))
    upload = (ticks - cached) * 104 * 1024 + tiles * 4 + matrices * 512 * 1024
    kib = [f"{value / ticks / 1024:.2f}" for value in (upload, tiles * 4, up, down)]
    print("| " + " | ".join([case.capitalize(), *kib, f"{1 - tiles / (ticks * 131072):.1%}"]) + " |")
