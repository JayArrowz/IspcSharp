"""Compare paired process medians for the Vulkan API and submissions harnesses."""
import argparse
import csv
import math
import os
from pathlib import Path
from statistics import median
import subprocess

HEADER = ("build", "run", "kernel", "elements", "mode", "us")


def collect(folder, build, run, suite):
    env = dict(os.environ, DOTNET_TieredCompilation="0")
    command = ["dotnet", "IspcSharp.Benchmarks.dll", "--gpu-" + suite]
    log = subprocess.check_output(command, cwd=folder, env=env, text=True)
    submission = suite == "submissions"
    prefix = "Elements,Scalar," if submission else "Kernel,Elements,"
    lines = log.splitlines()
    start, = [i for i, line in enumerate(lines) if line.startswith(prefix)]
    header, *rows = csv.reader(lines[start:])
    if len(rows) != (2 if submission else 6):
        raise ValueError(f"Incomplete {suite} output")
    for row in rows:
        if len(row) != len(header):
            raise ValueError(f"Invalid {suite} row {row}")
        kernel, length = ("Submissions", row[0]) if submission else row[:2]
        for i in range(3 if submission else 4, len(header)):
            yield build, run, kernel, length, header[i], row[i]


def check(path, limit):
    samples = {}
    with path.open() as stream:
        for row in csv.DictReader(stream):
            if row["mode"] in {"Scalar", "Resident"}:
                continue  # Only the candidate has --gpu-segments.
            key = row["kernel"], int(row["elements"]), row["mode"]
            pair = samples.setdefault(key, {"before": {}, "after": {}})
            times = pair[row["build"]]
            run, value = int(row["run"]), float(row["us"])
            if run in times or not math.isfinite(value) or value <= 0:
                raise ValueError(f"Invalid sample {row}")
            times[run] = value
    if len(samples) != 20:
        raise ValueError("Expected all 20 submission and API metrics")
    failed = False
    runs = max(k for pair in samples.values() for times in pair.values() for k in times)
    for key, pair in sorted(samples.items()):
        a, b = pair["before"], pair["after"]
        if runs < 1 or a.keys() != b.keys() or set(a) != set(range(1, runs + 1)):
            raise ValueError(f"Missing paired runs for {key}")
        old, new = median(a.values()), median(b.values())
        delta = (new / old - 1) * 100
        print(f"{' '.join(map(str, key)):44} {old:7.2f} -> {new:7.2f} us  {delta:+6.2f}%")
        failed |= limit is not None and delta > limit
    return int(failed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--measure", nargs=2, metavar=("BEFORE_DIR", "AFTER_DIR"), type=Path,
                        help="Benchmark two Release output directories into a new CSV")
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--max-slowdown", type=float, help="Fail above this percentage increase in median time")
    args = parser.parse_args()
    if args.runs < 1 or (args.max_slowdown is not None and
                         (not math.isfinite(args.max_slowdown) or args.max_slowdown < 0)):
        parser.error("Choose a positive run count and a nonnegative slowdown limit")
    if args.measure:
        with args.csv.open("x", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(HEADER)
            builds = list(zip(("before", "after"), args.measure))
            for run in range(1, args.runs + 1):
                for build, folder in builds:
                    for suite in ("submissions", "api"):
                        writer.writerows(collect(folder, build, run, suite))
                        stream.flush()
                builds.reverse()
    return check(args.csv, args.max_slowdown)


if __name__ == "__main__":
    raise SystemExit(main())
