"""Compare identical crowded scenes using the current harness for every JVM."""
import csv
import filecmp
import os
from pathlib import Path
import subprocess
import sys

root = Path(__file__).resolve().parent
out = root / "target/crowds"
if "CPU" in os.environ:
    os.sched_setaffinity(0, {int(os.environ["CPU"])})
warm, ticks, runs = (int(os.environ.get(k, default)) for k, default in
                     (("WARM", 32), ("TICKS", 48), ("RUNS", 2)))
if warm < 0 or ticks < 1 or runs < 1:
    raise ValueError("Invalid run length")
engines = ["RSProt", "Scalar", "IspcSharp"]
previous = os.environ.get("PREVIOUS")
if previous:
    engines.insert(1, "Previous")
cases = [(256, "packed"), (400, "resize")]


def trial(engine, group, scenario, fork, samples):
    work = Path(previous).resolve() if engine == "Previous" else root
    name = "IspcSharp" if engine == "Previous" else engine
    cp = [str(root / "target/classes"), (root / "target/cp").read_text().strip()]
    if name != "RSProt":
        cp.insert(0, str(work / "target/patched"))
    folder = out / engine
    folder.mkdir(exist_ok=True)
    print(f"Fork {fork} {scenario} {engine}", flush=True)
    cmd = ["java", "--enable-native-access=ALL-UNNAMED", "-Xms1g", "-Xmx2g", "-Dengine=" + name,
           "-cp", os.pathsep.join(cp), "BenchKt", str(group), scenario, str(folder), str(warm), str(ticks)]
    lines = subprocess.check_output(cmd, cwd=work, text=True).splitlines()
    rows = [r for r in csv.reader(lines) if r and r[0] == name]
    if [int(r[3]) for r in rows] != list(range(warm, warm + ticks)):
        raise ValueError("Missing or unordered timed samples")
    for row in rows:
        if row[1:3] != [str(group), scenario]:
            raise ValueError(row)
        samples.writerow([engine, *row[1:], fork])
    density = [r[1:] for r in csv.reader(lines) if r and r[0] == "density"]
    if len(density) != 16:
        raise ValueError("Missing viewer counts")
    return density, [r[6:] for r in rows]


def run():
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "results.csv", "w") as times, open(out / "density.csv", "w") as counts:
        samples, density = csv.writer(times, lineterminator="\n"), csv.writer(counts, lineterminator="\n")
        samples.writerow("engine group scenario tick player_ns npc_ns player_bytes npc_bytes fork".split())
        density.writerow("scenario fork capture min_others total_others max_others min_radius max_radius".split())
        for fork in range(1, runs + 1):
            for group, scenario in cases:
                order = engines if fork % 2 else engines[::-1]
                results = {e: trial(e, group, scenario, fork, samples) for e in order}
                for engine in engines[1:]:
                    if results[engine] != results["RSProt"]:
                        raise ValueError(f"Size or density mismatch for {engine} in {scenario}")
                    for suffix in (".bin", "-end.bin"):
                        path = f"{group}-{scenario}{suffix}"
                        if not filecmp.cmp(out / "RSProt" / path, out / engine / path, shallow=False):
                            raise ValueError(f"Capture mismatch for {engine} in {path}")
                for i, row in enumerate(results["RSProt"][0]):
                    density.writerow([scenario, fork, i, *row])
                times.flush()
                counts.flush()
                print("Packets, lists, radii and timed sizes match", flush=True)


if __name__ == "__main__":
    run()
    subprocess.run([sys.executable, str(root / "summarize.py"), str(out / "results.csv"),
                    str(runs), str(ticks)], check=True)
