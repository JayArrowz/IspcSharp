"""Run the same protocol worker and CPU assignments for every engine."""
import argparse
import csv
from contextlib import nullcontext
import filecmp
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
ENGINES = ["RSProt", "Scalar", "IspcSharp"]
CASES = [(256, "packed"), (400, "resize"), (16, "mixed"), (25, "churn")]


def trial(folder, cpus, engine, group, scenario, warm, ticks, telemetry=None, choices=None, fork=None, root=ROOT, label=None):
    cp = ["target/classes", (root / "target/cp").read_text().strip()]
    if engine != "RSProt":
        cp.insert(0, "target/resident-classes" if engine in ("ResidentSerial", "Resident") else
                  "target/stream-classes" if engine == "Pipeline" else "target/patched")
    folder.mkdir(parents=True, exist_ok=True)
    # A missing capture must fail the comparison even after a prior run.
    for suffix in (".bin", "-end.bin"):
        (folder / f"{group}-{scenario}{suffix}").unlink(missing_ok=True)
    cmd = ["taskset", "-c", ",".join(map(str, cpus)), "java", "-Xbatch", "--enable-native-access=ALL-UNNAMED",
           "-Xms1g", "-Xmx2g", f"-XX:ActiveProcessorCount={len(cpus)}", f"-Dworkers={len(cpus)}",
           f"-Dengine={engine}", "-cp", os.pathsep.join(cp), "BenchKt", str(group), scenario,
           str(folder), str(warm), str(ticks)]
    lines = subprocess.check_output(cmd, cwd=root, text=True).splitlines()
    if telemetry is not None:
        record, = [r for r in csv.reader(lines) if r and r[0] == "compilation"]
        if int(record[1]) != warm or len(record) != 5:
            raise ValueError("Missing JVM compilation counters")
        telemetry.writerow([scenario, len(cpus), label or engine, *record[1:]])
        print(f"Compiler ms: warm tail={record[2]}, measured={record[3]}, elapsed={record[4]}", flush=True)
    if engine == "Auto":
        selected, = [r for r in csv.reader(lines) if r and r[0] == "selection"]
        if len(selected) != 3 or not set(selected[1:]) <= {"true", "false"}:
            raise ValueError("Invalid automatic selection")
        modes = ["GPU" if flag == "true" else "SIMD" for flag in selected[1:]]
        print(f"Auto players={modes[0]} NPCs={modes[1]}", flush=True)
        if choices is not None:
            choices.writerow([scenario, fork, len(cpus), *modes])
    rows = [r for r in csv.reader(lines) if r and r[0] == engine]
    if [int(r[3]) for r in rows] != list(range(warm, warm + ticks)):
        raise ValueError("Missing or unordered timed samples")
    if any(len(r) != 8 or r[1:3] != [str(group), scenario] for r in rows):
        raise ValueError("Wrong scenario or malformed sample")
    density = [r[1:] for r in csv.reader(lines) if r and r[0] == "density"]
    if len(density) != (16 if scenario in ("packed", "resize", "full") else 0):
        raise ValueError("Missing or unexpected density captures")
    return rows, density


def run(args):
    name = "resident" if args.resident else "pipeline" if args.pipeline else "gpu" if args.gpu else "benchmark"
    dest = ROOT / "target" / (f"{name}-{args.scenario}" if args.scenario else name)
    runtime = ROOT / "target/resident-run" if args.resident else ROOT
    engines = ["RSProt", "IspcSharp", "GPU", "Auto"] if args.gpu else ENGINES
    if args.resident:
        engines = ["RSProt", "IspcSharp", "Pipeline", "ResidentSerial", "Resident"]
    elif args.pipeline:
        engines = ["RSProt", "IspcSharp", "GPU", "Pipeline"]
    if args.previous_resident:
        engines = ["RSProt", "IspcSharp", "Pipeline", "oldResidentSerial", "ResidentSerial", "oldResident", "Resident"]
    dest.mkdir(parents=True, exist_ok=True)
    cases = CASES[:2] if args.crowds else CASES
    if args.scenario:
        cases = [(256, "full")] if args.scenario == "full" else [case for case in CASES if case[1] == args.scenario]
    control_file = open(dest / "baseline.csv", "w") if args.previous_resident else nullcontext()
    with (control_file as previous, open(dest / "results.csv", "w") as times,
          open(dest / "density.csv", "w") as counts,
          open(dest / "selection.csv", "w") as routes,
          open(dest / "compilation.csv", "w") as compilers):
        choices = csv.writer(routes, lineterminator="\n")
        choices.writerow("scenario fork workers players npcs".split())
        telemetry = csv.writer(compilers, lineterminator="\n")
        telemetry.writerow("scenario workers engine warm_ticks warm_tail_compile_ms measured_compile_ms measured_wall_ms".split())
        samples = csv.writer(times, lineterminator="\n")
        density = csv.writer(counts, lineterminator="\n")
        columns = "engine group scenario tick player_ns npc_ns player_bytes npc_bytes fork workers".split()
        if args.resident:
            columns.append("combined_ns")
        samples.writerow(columns)
        if previous:
            baseline = csv.writer(previous, lineterminator="\n")
            baseline.writerow(columns)
        density.writerow("scenario fork capture min_others total_others max_others min_radius max_radius".split())
        for fork in range(1, args.runs + 1):
            for group, scenario in cases:
                warm = args.warm
                # Even forks reverse the full order, including worker counts.
                order = [(n, engine) for n in args.workers for engine in engines]
                if fork % 2 == 0:
                    order.reverse()
                results = {}
                for n, engine in order:
                    print(f"Fork {fork} {scenario} workers={n} {engine}", flush=True)
                    folder = dest / str(n) / engine
                    root = args.previous_resident if engine.startswith("old") else runtime
                    rows, stats = trial(folder, args.cpus[:n], engine.removeprefix("old"), group, scenario, warm,
                                        args.ticks, telemetry, choices, fork, root=root, label=engine)
                    compilers.flush()
                    routes.flush()
                    results[n, engine] = (folder, rows, stats)
                stock, reference, stats = results[min(args.workers), "RSProt"]
                for (n, engine), (folder, rows, observed) in results.items():
                    if observed != stats or [r[6:] for r in rows] != [r[6:] for r in reference]:
                        raise ValueError(f"Size or density mismatch for {n} {engine} in {scenario}")
                    for suffix in (".bin", "-end.bin"):
                        path = f"{group}-{scenario}{suffix}"
                        if not filecmp.cmp(stock / path, folder / path, shallow=False):
                            raise ValueError(f"Capture mismatch for {n} {engine} in {path}")
                    for r in rows:
                        extra = [int(r[4]) + int(r[5])] if args.resident else []
                        # Joint submission moves NPC work inside the player interval.
                        if r[0] == "Resident":
                            r[4:6] = ["", ""]
                        target = baseline if engine.startswith("old") else samples
                        target.writerow([*r, fork, n, *extra])
                for i, row in enumerate(stats):
                    density.writerow([scenario, fork, i, *row])
                times.flush()
                counts.flush()
                print("Packets, lists, radii and timed sizes match", flush=True)
    subprocess.run([sys.executable, str(ROOT / "summarize.py"), str(dest / "results.csv"),
                    str(args.runs), str(args.ticks), "--workers", *map(str, args.workers),
                    *(["--scenario", args.scenario] if args.scenario else [])], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    # Preserve the single-CPU invocation supported by the original scripts.
    parser.add_argument("--cpus", type=lambda s: [int(v) for v in s.split(",")],
                        default=os.environ.get("CPU", sorted(os.sched_getaffinity(0))))
    parser.add_argument("--workers", type=int, nargs="+")
    parser.add_argument("--warm", type=int, default=int(os.getenv("WARM", 192)))
    parser.add_argument("--ticks", type=int, default=int(os.getenv("TICKS", 64)))
    parser.add_argument("--runs", type=int, default=int(os.getenv("RUNS", 2)))
    parser.add_argument("--previous-resident", type=Path,
                        help="Interleave a saved target/resident-run tree in --resident comparisons")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resident", action="store_true",
                      help="Compare stock, CPU SIMD, previous GPU pipeline, serial and joint resident GPU")
    mode.add_argument("--pipeline", action="store_true",
                      help="Compare stock, CPU SIMD, GPU visibility and resident packet generation")
    mode.add_argument("--gpu", action="store_true",
                        help="Compare stock, CPU SIMD, forced hardware Vulkan and automatic selection")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--crowds", action="store_true")
    selection.add_argument("--scenario", choices=[name for _, name in CASES] + ["full"],
                           help="Run one workload in a separate output directory")
    args = parser.parse_args()
    if args.previous_resident:
        old = args.previous_resident.resolve()
        if not args.resident or old == (ROOT / "target/resident-run").resolve() or not all(
                (old / "target" / name).exists() for name in ("cp", "classes", "resident-classes", "aot/Visibility.so")):
            parser.error("Use --resident and a separate built target/resident-run directory")
        args.previous_resident = old
    if (args.gpu or args.pipeline or args.resident) and os.getenv("RSPROT_PORTABLE_CHECK") == "1":
        parser.error("Portable verification is only available in diagnostics/parity.py")
    if args.workers is None:
        args.workers = [1, 4] if len(args.cpus) >= 4 else [1]
    if args.ticks < 1 or args.runs < 1 or (args.warm is not None and args.warm < 0):
        parser.error("Invalid run length")
    if (len(set(args.workers)) != len(args.workers) or min(args.workers) < 1 or
            max(args.workers) > min(64, len(args.cpus)) or len(set(args.cpus)) != len(args.cpus)
            or not set(args.cpus).issubset(os.sched_getaffinity(0))):
        parser.error("Choose distinct worker counts and enough distinct available logical CPUs")
    run(args)


if __name__ == "__main__":
    main()
