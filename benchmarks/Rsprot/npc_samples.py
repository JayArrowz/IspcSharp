"""Count inclusive Java Flight Recorder CPU samples on the NPC call path."""
import argparse
import csv
from pathlib import Path
import sys

# The protocol frame is also a root for samples on pool threads, where
# World.npcs is not on the stack. Counts overlap, e.g. a bit write during
# an addition is part of both the addition and the bit-writing count.
METHODS = {
    "selection": ("NpcInfo.search(",),
    "existing": ("NpcInfo.processHighResolution(",),
    "additions": ("NpcInfo.processSelectedLowResolution-",),
    "stock_bit_writes": ("BitBuf.pBits",),
    "mask_phase": ("NpcInfoProtocol.putExtendedInfo(", "NpcInfoProtocol$putExtendedInfo$"),
    "cleanup": ("NpcInfoProtocol.postUpdate(", "NpcInfoProtocol$postUpdate$"),
}


def samples(path):
    counts = dict.fromkeys(METHODS, 0)
    total = 0
    for stack in path.read_text().split("jdk.ExecutionSample {")[1:]:
        if "World.npcs(" not in stack and ".npcinfo.NpcInfoProtocol$" not in stack:
            continue
        total += 1
        for label, needles in METHODS.items():
            if any(needle in stack for needle in needles):
                counts[label] += 1
    if not total:
        raise ValueError(f"No NPC samples in {path}")
    return [path.stem, total, *counts.values()]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stacks", nargs="+", type=Path)
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(["scenario", "npc_samples", *METHODS])
    for path in args.stacks:
        writer.writerow(samples(path))
