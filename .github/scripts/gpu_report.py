"""Summarize paired measurements from the Vulkan benchmark executable."""

import csv
import math
import re
from pathlib import Path


SUITES = {
    "gpu": "Resident buffers, transfers and command batching",
    "gpu-manual": "Manual SIMD kernels",
    "gpu-api": "Public API kernels",
    "gpu-features": "Matrices, reductions, compaction and FFT",
    "gpu-parity": "Uniforms, reductions, math and scatter",
    "gpu-reductions": "Reduction throughput",
}

MODES = {
    "Resident": "Resident",
    "WithTransfers": "With transfers",
    "Immediate": "Immediate",
    "OneBatch": "One batch",
    "Batched16": "Batch of 16, per reduction",
    "ResidentHostWidth": "Resident, host lanes",
    "Resident32": "Resident, 32 lanes",
    "Resident8x8": "Resident, 8×8 tile",
    "Resident16x16": "Resident, 16×16 tile",
}


def table(lines: list[str]) -> list[str]:
    rows = []
    columns = None
    populated = False
    seen = set()
    for fields in csv.reader(lines):
        if not fields or fields[0].startswith("Profile-"):
            continue
        if fields[0] in ("Kernel", "Chain"):
            if columns is not None and not populated:
                raise ValueError("Empty GPU table")
            columns = fields[2:]
            populated = False
            if columns[:1] != ["SIMD"] or not any(c in MODES for c in columns):
                raise ValueError(f"Missing SIMD or GPU column in {fields}")
            if len(set(columns)) != len(columns) or set(columns) - MODES.keys() - {"SIMD", "ParallelSIMD"}:
                raise ValueError(f"Unexpected GPU columns in {fields}")
            continue
        if columns is None or len(fields) == 1:
            continue
        if len(fields) != len(columns) + 2:
            raise ValueError(f"Incomplete GPU row {fields}")
        kernel, n = fields[0], int(fields[1])
        if n <= 0 or (kernel, n) in seen or not re.fullmatch(r"[\w×-]+", kernel):
            raise ValueError(f"Invalid or duplicate GPU measurement {fields}")
        seen.add((kernel, n))
        times = dict(zip(columns, map(float, fields[2:])))
        if not all(0 < t < math.inf for t in times.values()):
            raise ValueError(f"Invalid GPU timing {fields}")
        populated = True
        serial, parallel = times["SIMD"], times.get("ParallelSIMD")
        for column, elapsed in times.items():
            if column not in MODES:
                continue
            ptime = f"{parallel:.3f}" if parallel else "—"
            speedup = f"{parallel / elapsed:.2f}×" if parallel else "—"
            rows.append(f"| {kernel} | {n:,} | {MODES[column]} | {serial:.3f} | {ptime} | "
                        f"{elapsed:.3f} | {serial / elapsed:.2f}× | {speedup} |")
    if not rows or not populated:
        raise ValueError("Empty GPU table")
    return rows


def build(directory: Path, revision: str = "") -> str:
    sha = (directory / "revision.txt").read_text().strip()
    if not re.fullmatch("[0-9a-f]{40}", sha) or (revision and sha != revision):
        raise ValueError("GPU results do not match the measured revision")
    suites = {name: (directory / f"{name}.txt").read_text(encoding="utf-8").splitlines() for name in SUITES}
    device = next((line for line in suites["gpu"] if line.startswith("Vulkan device = ")), "")
    if ", software = False," not in device:
        raise ValueError("Missing hardware Vulkan device")
    out = ["## Vulkan compute", "", f"{device.replace('|', '/')} · `{sha[:12]}`", "",
           "Median wall time in µs on the Linux GPU runner, including submission and completion. "
           "Both speedups divide the corresponding CPU time on this runner by the GPU time. "
           "Above 1× favors Vulkan. A dash means the kernel has no parallel comparison.", "",
           "Resident runs keep buffers on the device. Transfer runs include uploads and readback. "
           "Tonemap×8 times the full chain. Matrix size is the side length. "
           "Rotations and scans use the indicated logical group width.", ""]
    for name, title in SUITES.items():
        lines = suites[name]
        out += [f"### {title}", ""]
        for line in lines:
            if line.startswith("Reduction path = ") or ", native shuffle = " in line:
                out += [line.replace("|", "/"), ""]
        out += ["| Kernel | Size | GPU mode | SIMD | Parallel SIMD | GPU | vs SIMD | vs parallel |",
                "|---|---:|---|---:|---:|---:|---:|---:|", *table(lines), ""]
    return "\n".join(out)
