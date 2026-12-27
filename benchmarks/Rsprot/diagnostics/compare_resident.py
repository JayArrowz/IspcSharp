"""Validate matched baseline captures' timed lengths and show latency changes."""
import argparse
import csv
import sys
from math import ceil
from pathlib import Path
from statistics import median


def read(path):
    samples = {}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            if row["engine"] not in ("Resident", "ResidentSerial"):
                continue
            key = (row["scenario"], int(row["workers"]), row["engine"])
            tick = int(row["fork"]), int(row["tick"])
            series = samples.setdefault(key, {})
            if tick in series:
                raise ValueError(f"Duplicate {key}, {tick}")
            series[tick] = row
    return samples


def stats(rows, column):
    times = sorted(int(row[column]) / 1e6 for row in rows.values())
    return median(times), times[ceil(len(times) * .95) - 1]


def compare(baseline, current):
    old, new = read(baseline), read(current)
    if not old or old.keys() != new.keys():
        raise ValueError("Unmatched workloads")
    for key, before in old.items():
        after = new[key]
        if before.keys() != after.keys():
            raise ValueError(f"Unmatched ticks for {key}")
        for tick, row in before.items():
            for k in ("group", "player_bytes", "npc_bytes"):
                if row[k] != after[tick][k]:
                    raise ValueError(f"Mismatch in {k} at {key}, {tick}")
        for field in ("combined_ns", "player_ns", "npc_ns"):
            if field != "combined_ns" and key[2] == "Resident":
                continue
            a, b = stats(before, field), stats(after, field)
            yield [*key, field[:-3], len(before), *[f"{v:.4f}" for v in (*a, *b)],
                   *[f"{100 * (y / x - 1):+.2f}" for x, y in zip(a, b)]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", nargs="+", type=Path)
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow("scenario workers engine stage samples old_ms old_p95_ms new_ms new_p95_ms delta_pct p95_delta_pct".split())
    for folder in args.directories:
        writer.writerows(compare(folder / "baseline.csv", folder / "results.csv"))
