"""Collect checked one-worker GPU profiles from diagnostics/stages.py."""
import csv
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "target/gpu"
STAGES = ROOT / "target/stages"
CASES = ("packed", "resize", "mixed", "churn")
WARM = 192
TICKS = 64


def collect():
    calls, timestamps = [], []
    for scene in CASES:
        for engine in ("simd", "gpu", "timing"):
            folder = STAGES / f"{engine}-profile-{scene}"
            with (folder / "ticks.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            if [int(r["tick"]) for r in rows] != list(range(TICKS)):
                raise ValueError(f"Expected {TICKS} ticks in {folder}")
            with (folder / "out.log").open() as log:
                trial, = [r for r in csv.reader(log) if r and r[0] == "compilation"]
                if int(trial[1]) != WARM:
                    raise ValueError(f"Unexpected warm-up in {folder}")
            for r in rows:
                for stage in ("gpu_players", "gpu_npcs"):
                    if int(r[stage + "_calls"]) != int(engine != "simd"):
                        raise ValueError(f"Unexpected {stage} call count in {folder}")
                calls.append([scene, engine, r["tick"], r["plan"], r["gpu_players"],
                              int(r["search"]) + int(r["overflow"]), r["gpu_npcs"], r["players"], r["npcs"]])

        # Five setup and sixteen capture/priming ticks precede the warm-up.
        first = WARM + 21
        with (STAGES / f"timing-profile-{scene}/vulkan.csv").open() as stream:
            data = list(csv.DictReader(stream))
        for stage, name in enumerate(("Players", "NPCs")):
            selected = [r for r in data if int(r["stage"]) == stage and first <= int(r["tick"]) < first + TICKS]
            if [int(r["tick"]) for r in selected] != list(range(first, first + TICKS)):
                raise ValueError(f"Incomplete {name} timestamps in {scene}")
            for i, r in enumerate(selected):
                timestamps.append([scene, i, name, r["host_ns"], r["wait_ns"], r["upload_ns"],
                                   r["dispatch_ns"], r["download_ns"]])

    for name, header, data in [
        ("profile", "scenario engine tick plan_ns player_gpu_ns npc_select_ns npc_gpu_ns players_ns npcs_ns", calls),
        ("vulkan", "scenario tick stage host_ns wait_ns upload_ns dispatch_ns download_ns", timestamps),
    ]:
        with (DEST / f"{name}.csv").open("w", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(header.split())
            writer.writerows(data)

    print("| Workload | Stage | Host | Fence wait | Upload | Dispatch | Readback |")
    print("|---|---|---:|---:|---:|---:|---:|")
    for scene in CASES:
        for stage in ("Players", "NPCs"):
            group = [row[3:] for row in timestamps if row[0] == scene and row[2] == stage]
            values = [f"{median(map(int, column)) / 1000:.1f}" for column in zip(*group)]
            print("| " + " | ".join([scene.capitalize(), stage, *values]) + " |")


if __name__ == "__main__":
    collect()
