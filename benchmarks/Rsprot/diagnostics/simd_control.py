"""Compare the existing SIMD or GPU packet mode in two built RSProt trees."""
import argparse
import csv
import filecmp
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import benchmark


class CounterRow:
    def __init__(self, writer, build, fork):
        self.writer, self.build, self.fork = writer, build, fork

    def writerow(self, row):
        self.writer.writerow([self.build, self.fork, *row])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path, help="Built benchmarks/Rsprot directory from the previous commit")
    parser.add_argument("--candidate", type=Path, default=benchmark.ROOT,
                        help="Built candidate tree, defaults to the current checkout")
    parser.add_argument("--scenario", choices=[s for _, s in benchmark.CASES] + ["full"], default="mixed")
    parser.add_argument("--engine", choices=["IspcSharp", "Pipeline", "Resident", "ResidentSerial"], default="IspcSharp")
    parser.add_argument("--cpus", default="4,1,2,3")
    parser.add_argument("--runs", type=int, default=4)
    parser.add_argument("--warm", type=int, default=384)
    parser.add_argument("--ticks", type=int, default=128)
    args = parser.parse_args()
    cpus = list(map(int, args.cpus.split(",")))
    if min(args.runs, args.ticks) < 1 or args.warm < 0 or len(set(cpus)) != len(cpus):
        parser.error("Choose positive runs and samples, nonnegative warm-up and distinct CPUs")
    current = args.candidate.resolve()
    paths = {"before": args.baseline.resolve(), "after": current}
    if paths["before"] == current or any(not (p / "target/aot/Visibility.so").is_file() for p in paths.values()):
        parser.error("Build two separate benchmark trees first")
    scene = args.scenario
    group, = [n for n, name in benchmark.CASES + [(256, "full")] if name == scene]
    prefix = "simd" if args.engine == "IspcSharp" else args.engine.lower()
    dest = current / "target" / f"{prefix}-control-{scene}-{len(cpus)}"
    dest.mkdir(parents=True, exist_ok=True)
    samples = {key: [] for key in paths}
    with (dest / "results.csv").open("w", newline="") as out, (dest / "compilation.csv").open("w", newline="") as log:
        writer = csv.writer(out, lineterminator="\n")
        headers = "engine group scenario tick player_ns npc_ns player_bytes npc_bytes fork workers build".split()
        if args.engine.startswith("Resident"):
            headers.append("combined_ns")
        writer.writerow(headers)
        telemetry = csv.writer(log, lineterminator="\n")
        telemetry.writerow("build fork scenario workers engine warm_ticks warm_tail_compile_ms measured_compile_ms measured_wall_ms".split())
        for fork in range(1, args.runs + 1):
            trial = {}
            order = list(paths)
            if fork % 2 == 0:
                order.reverse()
            for build in order:
                print(f"Trial {fork} {build}", flush=True)
                counters = CounterRow(telemetry, build, fork)
                rows, density = benchmark.trial(dest / build, cpus, args.engine, group, scene,
                                                args.warm, args.ticks, counters, root=paths[build])
                trial[build] = ([r[6:] for r in rows], density)
                samples[build].extend((int(r[4]) + int(r[5])) / 1e6 for r in rows)
                for r in rows:
                    extra = [int(r[4]) + int(r[5])] if args.engine.startswith("Resident") else []
                    if args.engine == "Resident":
                        r[4:6] = ["", ""]
                    writer.writerow([*r, fork, len(cpus), build, *extra])
            if trial["before"] != trial["after"]:
                raise ValueError("Timed lengths or densities differ")
            for suffix in (".bin", "-end.bin"):
                name = f"{group}-{scene}{suffix}"
                if not filecmp.cmp(dest / "before" / name, dest / "after" / name, shallow=False):
                    raise ValueError(f"Capture mismatch for {name}")
    for build, times in samples.items():
        print(f"{build} {scene} {len(cpus)} workers median {statistics.median(times):.3f} ms")


if __name__ == "__main__":
    main()
