"""Replay every packet and ordered list outside the benchmark timers."""
import argparse
import csv
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmark import CASES


def replay(engine, workers, group, scene, portable, warm=0):
    cp = ["target/classes", Path("target/cp").read_text().strip()]
    if engine != "RSProt":
        cp.insert(0, "target/resident-classes" if engine in ("ResidentSerial", "Resident") else
                  "target/stream-classes" if engine == "Pipeline" else "target/patched")
    cmd = ["java", "--enable-native-access=ALL-UNNAMED", "-Xms512m", "-Xmx2g",
           f"-Dworkers={workers}", f"-Dengine={engine}", f"-DparityWarm={warm}", "-cp", os.pathsep.join(cp),
           "ParityKt", str(group), scene]
    env = dict(os.environ, RSPROT_PORTABLE_CHECK="1" if portable else "0")
    runtime = ROOT / "target/resident-run" if engine in ("Resident", "ResidentSerial") else ROOT
    log = subprocess.check_output(cmd, text=True, env=env, cwd=runtime)
    data = [r[1:] for r in csv.reader(log.splitlines()) if r and r[0] == "parity"]
    if [int(r[0]) for r in data] != list(range(64)) or any(len(r[1]) != 64 for r in data):
        raise ValueError(f"Incomplete replay for {scene}, {engine}")
    return data


def main():
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--warm", type=int, default=0,
                        help="Replay after this many extra ticks using a fresh stock reference")
    parser.add_argument("--full", action="store_true", help="Replay the separate all-actor workload")
    parser.add_argument("--portable", action="store_true", help="Disable subgroups and permit software Vulkan")
    parser.add_argument("--engines", nargs="+", default=["Scalar", "IspcSharp", "GPU", "Auto"],
                        choices=["Scalar", "IspcSharp", "GPU", "Auto", "Pipeline", "ResidentSerial", "Resident"])
    parser.add_argument("--write-reference", action="store_true", help="Create the stock digest file under target")
    args = parser.parse_args()
    if args.warm < 0 or (args.warm and args.write_reference):
        parser.error("Choose a nonnegative warm-up. Stored references use zero additional ticks.")
    cases = [(256, "full")] if args.full else CASES
    name = "full-parity.csv" if args.full else "parity.csv"
    if args.write_reference:
        output = Path("target") / name
        with output.open("w", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(["scenario", "tick", "sha256"])
            for group, scene in cases:
                writer.writerows([scene, *r] for r in replay("RSProt", 1, group, scene, False))
        return

    if args.warm:
        expected = [dict(scenario=scene, tick=tick, sha256=digest)
                    for group, scene in cases
                    for tick, digest in replay("RSProt", args.workers, group, scene, False, args.warm)]
    else:
        with (Path("results/gpu") / name).open() as stream:
            expected = list(csv.DictReader(stream))
    if [(r["scenario"], int(r["tick"])) for r in expected] != [(s, t) for _, s in cases for t in range(64)]:
        raise ValueError("Incomplete reference")
    for engine in args.engines:
        for group, scene in cases:
            reference = [r["sha256"] for r in expected if r["scenario"] == scene]
            for tick, digest in replay(engine, args.workers, group, scene, args.portable, args.warm):
                if digest != reference[int(tick)]:
                    raise ValueError(f"Stock mismatch in {engine}, {scene}, tick {tick}")
            print(f"{engine} {scene} matched all 64 ticks", flush=True)


if __name__ == "__main__":
    main()
