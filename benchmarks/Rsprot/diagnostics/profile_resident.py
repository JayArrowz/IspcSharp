"""Run isolated Vulkan timestamps for the packet benchmarks, after benchmark.py --resident."""
import argparse
import csv
import filecmp
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmark import CASES, trial

WARM, TICKS = 192, 64
FIRST = 5 + 16 + WARM
COLUMNS = "bytes host_ns wait_ns upload_ns reset_ns changes_ns spatial_ns dispatch_ns".split()


def profile(root, cpu, engine, group, scene):
    stages = [2] if engine == "Resident" else [0, 1]
    raw = root / "target/pipeline-profile.csv"
    raw.unlink(missing_ok=True)
    dest = root / "target"
    samples, _ = trial(dest, [cpu], engine, group, scene, WARM, TICKS, root=root)
    baseline = "resident-full" if scene == "full" else "resident"
    stock = ROOT / "target" / baseline / "1/RSProt"
    for suffix in (".bin", "-end.bin"):
        path = f"{group}-{scene}{suffix}"
        if not filecmp.cmp(stock / path, dest / path, shallow=False):
            raise ValueError(f"{engine} mismatch in {path}")

    with raw.open() as stream:
        rows = list(csv.DictReader(stream))
    expected = [(tick, stage) for tick in range(FIRST + TICKS + 8) for stage in stages]
    if [(int(r["tick"]), int(r["stage"])) for r in rows] != expected:
        raise ValueError(f"Missing or unordered timestamps in {engine}, {scene}")
    for r in rows:
        tick = int(r["tick"]) - FIRST
        if tick < 0 or tick >= TICKS:
            continue
        stage = int(r["stage"])
        p, n = map(int, samples[tick][4:6])
        elapsed = (p, n, p + n)[stage]
        fields = [int(r[k]) if k in r else 0 for k in COLUMNS]
        if not 0 < sum(fields[3:]) <= fields[1] <= elapsed:
            raise ValueError(f"Invalid clock intervals in {engine}, {scene}, {tick}")
        yield [engine, scene, WARM + tick, ("Players", "NPCs", "Joint")[stage], elapsed, *fields]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", type=int, default=min(os.sched_getaffinity(0)))
    args = parser.parse_args()
    if os.getenv("RSPROT_PORTABLE_CHECK") == "1":
        parser.error("Select a hardware Vulkan device for profiling")
    root = ROOT / "target/resident-profile"
    out = root / "target"
    out.mkdir(exist_ok=True, parents=True)
    for name in ("classes", "resident-classes", "stream-classes", "cp"):
        path = out / name
        if not path.is_symlink():
            path.symlink_to(ROOT / "target" / name)
    subprocess.run(["dotnet", "publish", "native/Visibility.csproj", "-c", "Release", "-r",
                    "linux-x64", "-m:1", "-p:UseSharedCompilation=false", "-p:GpuTiming=true", "-p:IncludeResident=true",
                    "-o", str(out / "aot")], check=True, cwd=ROOT)
    with (root / "profile.csv").open("w", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["engine", "scenario", "tick", "stage", "elapsed_ns", *COLUMNS])
        for group, scene in CASES + [(256, "full")]:
            for engine in ("Pipeline", "ResidentSerial", "Resident"):
                print(f"Profiling {scene} {engine}", flush=True)
                writer.writerows(profile(root, args.cpu, engine, group, scene))
                stream.flush()


if __name__ == "__main__":
    main()
