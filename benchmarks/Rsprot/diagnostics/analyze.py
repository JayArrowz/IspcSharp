"""Summarize the single-worker profiles, in milliseconds per tick."""
import bisect
import csv
from pathlib import Path
import statistics
import sys


def read(path):
    with path.open() as stream:
        return [{k: int(v) for k, v in row.items()} for row in csv.DictReader(stream)]


def median(rows, key):
    return statistics.median(r[key] for r in rows) / 1e6


def window(rows, compilers, stamps):
    # Compiler time comes from a cumulative CPU counter sampled every ~20 ms.
    # Report averages over long windows to limit the effect of boundary skew.
    def at(t):
        i = bisect.bisect_left(stamps, t)
        return compilers[min(i, len(stamps) - 1)]

    first, last = rows[0], rows[-1]
    lo, hi = at(first["start"]), at(last["start"] + last["wall"])
    values = [median(rows, k) for k in ("wall", "cpu")]
    values.extend((hi[k] - lo[k]) / 1e6 / len(rows) for k in ("c1", "c2"))
    values.extend(median(rows, k) for k in ("players", "npcs"))
    print(f"{first['tick']:3}-{last['tick']:3}", *(f"{v:8.3f}" for v in values))


def vulkan(folder, warm, ticks):
    # Skip five setup and sixteen priming/capture ticks before the warm-up.
    first = 21 + warm
    with (folder / "vulkan.csv").open() as stream:
        rows = [row for row in csv.DictReader(stream) if first <= int(row["tick"]) < first + ticks]
    print("stage operation host_us wait_us device_us")
    for stage, name in enumerate(("players", "npcs")):
        for op in ("upload", "dispatch", "download"):
            group = [r for r in rows if int(r["stage"]) == stage and r["operation"] == op]
            if [int(r["tick"]) for r in group] != list(range(first, first + ticks)):
                raise ValueError(f"Missing {name} {op} timestamps")
            print(name, op, *(f"{statistics.median(int(r[k]) for r in group) / 1000:.1f}"
                              for k in ("host_ns", "wait_ns", "device_ns")))


def show(folder):
    rows = read(folder / "ticks.csv")
    compilers = read(folder / "compiler.csv")
    stamps = [r["time"] for r in compilers]
    print(folder.name)
    print("ticks  median wall  thread CPU  C1/tick  C2/tick  player wall  NPC wall")
    for i in range(0, len(rows), 48):
        window(rows[i:i + 48], compilers, stamps)

    keys = ("players plan rebuild player_pack remaining_players npcs search "
            "overflow npc_pack native_npcs remaining_npcs").split()
    if rows[0]["mode"] == 5:
        keys += ["gpu_players", "gpu_npcs"]
    print("mode ticks", *keys)
    for mode in sorted({r["mode"] for r in rows}):
        sub = [r for r in rows if r["mode"] == mode]
        print(mode, len(sub), *(f"{median(sub, key):.3f}" for key in keys))
        print("Paired player passes", sum(r["paired"] for r in sub),
              "of", sum(r["player_pack_calls"] for r in sub), "native player calls")
    print("Median counts", {key: statistics.median(r[key] for r in rows)
                            for key in rows[0] if key.endswith(("_calls", "_items"))})


if __name__ == "__main__":
    for directory in sys.argv[1:]:
        show(Path(directory))
