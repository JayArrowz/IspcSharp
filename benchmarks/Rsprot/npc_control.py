"""Hold player SIMD constant while testing NPC SIMD on the churn trace."""
import csv
import filecmp
import os
from pathlib import Path
from statistics import median
import subprocess

os.chdir(Path(__file__).resolve().parent)
dest = Path("target/npc-control")
dest.mkdir(exist_ok=True)
stock = Path("target/benchmark/1/RSProt")
classpath = "target/patched:target/classes:" + Path("target/cp").read_text().strip()
if "CPU" in os.environ:
    os.sched_setaffinity(0, {int(os.environ["CPU"])})
with open(stock.parents[1] / "results.csv") as source:
    reference = {int(r["tick"]): (r["player_bytes"], r["npc_bytes"]) for r in csv.DictReader(source)
                 if r["scenario"] == "churn" and r["engine"] == "RSProt" and r["workers"] == "1"}
if not reference:
    raise ValueError("Run the full single-worker comparison first")
warm, ticks = min(reference), len(reference)
with open(dest / "results.csv", "w") as output:
    output.write("npc_engine,group,scenario,tick,player_ns,npc_ns,player_bytes,npc_bytes,fork\n")
    for fork, order in enumerate([("Scalar", "IspcSharp"), ("IspcSharp", "Scalar")], 1):
        for engine in order:
            cmd = ["java", "-XX:ActiveProcessorCount=1", "--enable-native-access=ALL-UNNAMED", "-Xms1g", "-Xmx2g",
                   "-Dengine=IspcSharp", "-DscalarNpcs=" + str(engine == "Scalar").lower(),
                   "-cp", classpath, "BenchKt", "25", "churn", str(dest), str(warm), str(ticks)]
            lines = subprocess.check_output(cmd, text=True).splitlines()
            for filename in ("25-churn.bin", "25-churn-end.bin"):
                if not filecmp.cmp(stock / filename, dest / filename, shallow=False):
                    raise ValueError(f"Stock packet or index mismatch in {filename}")
            rows = [row for row in csv.reader(lines) if row and row[0] == "IspcSharp"]
            if [int(r[3]) for r in rows] != list(range(warm, warm + ticks)):
                raise ValueError("Unexpected tick sequence")
            for row in rows:
                if tuple(row[6:]) != reference[int(row[3])]:
                    raise ValueError(f"Payload length mismatch at tick {row[3]}")
                output.write(",".join([engine, *row[1:], str(fork)]) + "\n")
            print(f"Fork {fork} NPC {engine} median {median(int(r[5]) for r in rows) / 1e6:.3f} ms", flush=True)
