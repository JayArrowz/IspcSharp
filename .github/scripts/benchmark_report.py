#!/usr/bin/env python3
"""Turn BenchmarkDotNet results from several runners into one readable Markdown report.

Usage:  benchmark_report.py <results-root> <output.md>

<results-root> holds one directory per runner (benchmark-results-<label>/), each containing the
BenchmarkDotNet "*-report-github.md" files that runner produced. Optionally include
previous/ with another checkout measured in the same job, and revisions.txt with the
previous and current commit IDs. The optional benchmark-results-gpu/ directory
contains same-run Vulkan comparisons from run_gpu_benchmarks.sh.

The report leads with *speedup over the suite baseline measured on the same runner in the same
job*. That ratio is the number that survives a change of runner: hosted runners differ by 2x or
more from one run to the next, so raw times from two runs (or two platforms) are not comparable.
Raw times are still listed, in a collapsed section at the end.

Standard library only, so it runs on a bare GitHub runner.
"""

from __future__ import annotations

import csv
import math
import re
import statistics
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import gpu_report

# Match [Benchmark(Baseline = true)] in the feature benchmarks.
BASELINES = {
    "CoherentLookup": "Gather",
    "CoherentBranch": "AnyGuards",
    "PairedTrig": "Separate",
    "SpatialWork": "Rows",
    "BurstPackedFilter": "DenseLast",
    "CoherentLoop": "OrdinaryLoop",
    "ExecutionMask": "Predicated",
    "StreamingRead": "Cached",
    "Prefetch": "Plain",
    "TaskGrid": "Serial",
}


def baseline(key) -> str:
    bench, params = key
    if bench == "LaneFeature":
        # LaneFeatureBench groups each <operation>Scalar / Simd (or Auto)
        # pair by BenchmarkCategory. Keep the original method names for history.
        category = dict(params).get("Categories")
        if not category:
            raise ValueError(f"Missing LaneFeature category for {key}")
        return f"{category}Scalar"
    return BASELINES.get(bench, "Scalar")


# Method name -> (section title, one-line description). Anything else lands in "Hand-written".
GENERATED = {
    "GeneratedSimd": ("Generated SIMD, single thread", "`_Simd`: the generated kernel on one core."),
    "GeneratedParallelSimd": ("Generated SIMD, all cores", "`_ParallelSimd`: SIMD on every core. Depends heavily on the runner's core count."),
    "Coherent": ("Coherent vs Gather", "Lookups with the shared-index hint compared with ordinary gathers."),
    "FullBranches": ("FullBranches vs AnyGuards", "Coherent branches compared with explicit mask guards."),
    "Compact": ("Compact vs Rows", "Adaptive compact tiles compared with row traversal."),
    "Paired": ("Paired vs Separate", "Paired sine and cosine compared with separate calls."),
    "DenseFirst": ("DenseFirst vs DenseLast", "The same packed filter with the dense region first or last."),
    "Packed": ("Packed vs Scalar", "Generated packed stores compared with the scalar filter."),
    "LoopHint": ("LoopHint vs OrdinaryLoop", "Coherent and ordinary SIMD loops on the same iteration counts."),
    "AllLanes": ("AllLanes vs Predicated", "Explicit unmasked arithmetic with masked writes versus fully predicated SIMD."),
    "Streaming": ("Streaming vs Cached", "Aligned streaming loads versus regular vector loads on cached RAM."),
    "Hint": ("Hint vs Plain", "Random reads with and without software prefetch. The hint is a no-op outside x86."),
    "Launch": ("Launch vs Serial", "An explicit task grid versus the same vector work on one thread."),
    "HalfArithmetic": ("HalfArithmetic vs Scalar", "Per-operation half precision. See the runner table for native support."),
    "Tile": ("Tile vs Scalar", "Signed INT8 tile product with AMX or a packed dot-product fallback."),
    "Dot": ("Dot vs Scalar", "Signed byte dot product with a 32-bit accumulator."),
    "VectorBits": ("VectorBits vs Scalar", "Lane population counts versus scalar BitOperations."),
    "UnsignedSimd": ("UnsignedSimd vs Scalar", "Generated unsigned operations compared with scalar code."),
}
# A second pass of the same runner with AVX-512 switched off is uploaded under this suffix.
NO_AVX512 = "-no-avx512"
NOISY = 0.10          # relative standard deviation above which a measurement is flagged
MATERIAL = 0.03       # ignore changes below 3% even if intervals separate
BAR_WIDTH = 10        # characters in a full-length table bar
# Columns BenchmarkDotNet adds between Method and Mean when one class runs under more than one
# job (e.g. a [SimpleJob] attribute plus `--job short` on the command line). They describe how
# the measurement was taken, not what was measured, so they are not kernel parameters.
JOB_COLUMNS = {
    "Job", "IterationCount", "LaunchCount", "WarmupCount", "InvocationCount", "UnrollFactor",
    "RunStrategy", "Runtime", "Toolchain", "Jit", "Platform", "Server", "Concurrent", "Force",
    "MinIterationCount", "MaxIterationCount", "MinWarmupIterationCount", "MaxWarmupIterationCount",
    "IterationTime", "MinIterationTime", "Affinity", "PowerPlanMode", "EnvironmentVariables", "Arguments",
    "BuildConfiguration", "NuGetReferences", "AnalyzeLaunchVariance", "EvaluateOverhead", "OutlierMode",
}
UNITS_NS = {"ns": 1.0, "us": 1e3, "μs": 1e3, "µs": 1e3, "ms": 1e6, "s": 1e9}


@dataclass
class Measurement:
    mean: float                 # nanoseconds
    stddev: float | None        # nanoseconds

    error: float | None = None  # half-width of BenchmarkDotNet's confidence interval

    @property
    def noise(self) -> float:
        return (self.stddev / self.mean) if self.stddev and self.mean else 0.0


@dataclass
class Runner:
    label: str
    os: str = "?"
    cpu: str = "?"
    runtime: str = "?"
    jit: str = "?"
    cores: int | None = None
    previous: Runner | None = None
    revision: str = ""
    recheck: Runner | None = None
    accelerators: str = "unreported"
    # results[(bench, params)][method] = Measurement
    results: dict = field(default_factory=lambda: defaultdict(dict))
    lookup_pairs: dict[int, list[float]] = field(default_factory=lambda: defaultdict(list))
    # Each pinned layout gets its own samples. Ordinary fixtures have no offsets.
    kernel_pairs: dict = field(default_factory=dict)


def parse_time(cell: str) -> float | None:
    """'9,129.446 μs' -> nanoseconds. Returns None for NA / '-' / anything unparseable."""
    m = re.fullmatch(r"([\d,]*\.?\d+)\s*([^\d\s]+)", cell.strip())
    if not m or m.group(2) not in UNITS_NS:
        return None
    return float(m.group(1).replace(",", "")) * UNITS_NS[m.group(2)]


def split_row(line: str) -> list[str]:
    # BenchmarkDotNet bolds the first row of each parameter group; the markers are not data.
    return [c.strip().replace("**", "") for c in line.strip().strip("|").split("|")]


def parse_report(path: Path, runner: Runner) -> None:
    lines = path.read_text(encoding="utf-8").splitlines()
    bench = path.name.split("-report")[0].split(".")[-1]
    bench = re.sub(r"Bench$", "", bench)

    # Environment block: "BenchmarkDotNet vX, <OS>" / "<CPU>, 1 CPU, ..." / "[Host] : .NET x (...), <JIT>"
    for i, line in enumerate(lines):
        if line.startswith("BenchmarkDotNet v") and "," in line:
            runner.os = line.split(",", 1)[1].strip()
            if i + 1 < len(lines):
                runner.cpu = re.sub(r",\s*\d+ CPU.*", "", lines[i + 1]).strip()
                cores = re.search(r"(\d+) logical", lines[i + 1])
                if cores:
                    runner.cores = int(cores.group(1))
                    runner.cpu += f" ({cores.group(1)} logical cores)"
        host = re.match(r"\s*\[Host\]\s*:\s*(\.NET [\d.]+)\s*(?:\([^)]*\))?,\s*(.+)", line)
        if host:
            runner.runtime, runner.jit = host.group(1), host.group(2).strip()

    try:
        start = next(i for i, l in enumerate(lines) if l.lstrip().startswith("| Method"))
    except StopIteration:
        raise ValueError(f"Missing benchmark table in {path}")
    header = split_row(lines[start])
    if "Mean" not in header:
        raise ValueError(f"Missing Mean column in {path}")
    mean_i = header.index("Mean")
    error_i = header.index("Error") if "Error" in header else None
    sd_i = header.index("StdDev") if "StdDev" in header else None
    # Columns between Method and Mean are the [Params] — except the job-description ones.
    param_cols = [(i, n) for i, n in enumerate(header[1:mean_i], start=1) if n not in JOB_COLUMNS]
    # In single-category LaneFeature rechecks, BenchmarkDotNet moves the
    # category from the table to the common job settings above it.
    common = ()
    if bench == "LaneFeature" and "Categories" not in header:
        category = re.search(r"\bCategories=(\w+)\b", "\n".join(lines[:start]))
        if category:
            common = (("Categories", category.group(1)),)
    iter_i = header.index("IterationCount") if "IterationCount" in header[:mean_i] else None

    job_cols = [i for i, name in enumerate(header[:mean_i]) if name in JOB_COLUMNS]
    jobs = defaultdict(lambda: defaultdict(dict))
    for line in lines[start + 2:]:
        if not line.lstrip().startswith("|"):
            break
        cells = split_row(line)
        if not cells[0]:
            continue                        # blank separator row between parameter groups
        mean = parse_time(cells[mean_i]) if len(cells) > mean_i else None
        if mean is None or mean <= 0:
            raise ValueError(f"Missing time for {cells[0]} in {path}")
        sd = parse_time(cells[sd_i]) if sd_i is not None and sd_i < len(cells) else None
        error = parse_time(cells[error_i]) if error_i is not None and error_i < len(cells) else None
        params = common + tuple((n, cells[i]) for i, n in param_cols)
        # The same benchmark measured by two jobs: keep the one with more iterations
        # ("Default" is BenchmarkDotNet's adaptive count, more than any short job).
        rank = 0.0
        if iter_i is not None:
            rank = float(cells[iter_i]) if cells[iter_i].isdigit() else float("inf")
        job = (rank, tuple(cells[i] for i in job_cols))
        jobs[(bench, params)][job][cells[0]] = Measurement(mean, sd, error)

    # Choose a complete job per parameter set, never a mix of timings
    # from different jobs when reading older reports with multiple jobs.
    if not jobs:
        raise ValueError(f"No measurements in {path}")
    for key, runs in jobs.items():
        methods = set().union(*runs.values())
        complete = [job for job, row in runs.items() if row.keys() == methods]
        if not complete:
            raise ValueError(f"No complete benchmark job for {key} in {path}")
        runner.results[key] = runs[max(complete)]


def load(root: Path) -> list[Runner]:
    runners = []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        if d.name == "benchmark-results-gpu":
            continue
        runner = Runner(d.name.replace("benchmark-results-", ""))
        capabilities = d / "accelerators.txt"
        if capabilities.exists():
            flags = capabilities.read_text(encoding="utf-8-sig").strip().split()
            if len(flags) != 2 or flags[0] not in {"FP16", "managed"} or flags[1] not in {"AMX", "packed"}:
                raise ValueError(f"Invalid accelerator metadata in {d}")
            runner.accelerators = " / ".join(flags)
        prior = d / "previous"
        for md in sorted(d.rglob("*-report-github.md")):
            if prior not in md.parents and d / "recheck" not in md.parents:
                parse_report(md, runner)
        if prior.exists() or (d / "revisions.txt").exists():
            previous = Runner(runner.label)
            previous.revision, runner.revision = (d / "revisions.txt").read_text().split()
            for md in sorted(prior.rglob("*-report-github.md")):
                parse_report(md, previous)
            if not previous.results or not (previous.results.keys() & runner.results.keys()):
                raise ValueError(f"No matching previous benchmarks in {d}")
            if (previous.runtime, previous.jit, previous.cores) != (runner.runtime, runner.jit, runner.cores):
                raise ValueError(f"Previous benchmarks used a different runtime, JIT or CPU count in {d}")
            runner.previous = previous
            repeat = d / "recheck"
            if repeat.exists():
                runner.recheck = Runner(runner.label, previous=Runner(runner.label))
                for folder, target in ((repeat, runner.recheck), (repeat / "previous", runner.recheck.previous)):
                    for md in sorted(folder.glob("*-report-github.md")):
                        parse_report(md, target)
                    if (target.runtime, target.jit, target.cores) != (runner.runtime, runner.jit, runner.cores):
                        raise ValueError(f"Recheck used a different runtime, JIT or CPU count in {folder}")
        pairs = d / "kernel-pairs.csv"
        if pairs.exists():
            with pairs.open(encoding="utf-8-sig", newline="") as f:
                for sample in csv.DictReader(f):
                    old, new = float(sample["baseline_ns"]), float(sample["candidate_ns"])
                    if not (0 < old < math.inf and 0 < new < math.inf):
                        raise ValueError(f"Invalid kernel pair in {pairs}")
                    offsets = tuple(sample[name + "_mod4096"] for name in ("data", "counts", "output"))
                    layouts = runner.kernel_pairs.setdefault(sample["case"], {})
                    layouts.setdefault(offsets, []).append((old, new))
        pairs = d / "lookup-pairs.csv"
        if pairs.exists():
            with pairs.open(encoding="utf-8-sig", newline="") as f:
                for sample in csv.DictReader(f):
                    percent = int(sample["SharedPercent"])
                    plain, hinted = float(sample["GatherUs"]), float(sample["CoherentUs"])
                    if not (0 < plain < math.inf and 0 < hinted < math.inf):
                        raise ValueError(f"Invalid lookup pair in {pairs}")
                    runner.lookup_pairs[percent].append(plain / hinted)
            expected = {int(dict(params)["SharedPercent"]) for bench, params in runner.results
                        if bench == "CoherentLookup"}
            if not expected or runner.lookup_pairs.keys() != expected:
                raise ValueError(f"Incomplete lookup pairs in {pairs}")
        if not runner.results:
            raise ValueError(f"No results found in {d}")
        for key, row in runner.results.items():
            # InstructionSetBench measures independent operations. Keep raw
            # times, revision history and ISA comparisons without assigning a
            # scalar speedup to unrelated methods.
            if key[0] == "InstructionSet":
                required = {"SignedShortDot", "MixedShortDot", "RoundedMix", "MinMax",
                            "LogDouble", "PackAndExpand", "ByteShuffle", "ByteAverage"}
                if missing := required - row.keys():
                    raise ValueError(f"Missing instruction benchmarks in {d}: {sorted(missing)}")
                continue
            if baseline(key) not in row or len(row) < 2:
                raise ValueError(f"Incomplete comparison for {key} in {d}, expected {baseline(key)} and a candidate")
        runners.append(runner)
    # A missing report file should not silently change the comparison set.
    expected = {(k, m) for r in runners for k, row in r.results.items() for m in row}
    for r in runners:
        missing = expected - {(k, m) for k, row in r.results.items() for m in row}
        if missing:
            raise ValueError(f"Missing benchmark results on {r.label}: {sorted(missing)}")
    if len({(r.previous.revision if r.previous else "", r.revision) for r in runners}) > 1:
        raise ValueError("Inconsistent benchmark revisions across runners")
    return runners


# ---------------------------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------------------------

def fmt_time(ns: float) -> str:
    for unit, scale in (("s", 1e9), ("ms", 1e6), ("µs", 1e3), ("ns", 1.0)):
        if ns >= scale or unit == "ns":
            v = ns / scale
            return f"{v:.0f} {unit}" if v >= 100 else f"{v:.1f} {unit}" if v >= 10 else f"{v:.2f} {unit}"
    return "?"


def fmt_speedup(x: float) -> str:
    return f"{x:.0f}×" if x >= 100 else f"{x:.1f}×" if x >= 10 else f"{x:.2f}×"


def fmt_param_value(v: str) -> str:
    return f"{int(v):,}" if v.isdigit() else v


def fmt_param_compact(v: str) -> str:
    """4194304 -> '4M', 65536 -> '64K': short enough for a chart axis label."""
    if not v.isdigit():
        return v
    n = int(v)
    for shift, suffix in ((30, "G"), (20, "M"), (10, "K")):
        if n >= 1 << shift and n % (1 << shift) == 0:
            return f"{n >> shift}{suffix}"
    return f"{n:,}"


def chart_label(key, multi_param_benches) -> str:
    bench, params = key
    name = re.sub(r"^Generated", "", bench)
    if bench in multi_param_benches and params:
        name += " " + "/".join(fmt_param_compact(v) for _, v in params)
    return name


def bar(value: float, vmax: float, width: int = BAR_WIDTH) -> str:
    """A horizontal bar in eighth-block resolution; never empty, so tiny values stay visible."""
    eighths = max(1, round(value / vmax * width * 8)) if vmax > 0 else 1
    eighths = min(eighths, width * 8)
    return "█" * (eighths // 8) + ("", "▏", "▎", "▍", "▌", "▋", "▊", "▉")[eighths % 8]


def geomean(xs: list[float]) -> float | None:
    xs = [x for x in xs if x and x > 0]
    return math.exp(sum(map(math.log, xs)) / len(xs)) if xs else None


def kernel_label(key, multi_param_benches) -> str:
    bench, params = key
    if bench in multi_param_benches and params:
        return f"{bench} <sub>{', '.join(f'{n}={fmt_param_value(v)}' for n, v in params)}</sub>"
    return bench


def mermaid_bar_chart(title: str, labels: list[str], values: list[float], y_title: str) -> list[str]:
    """Horizontal Mermaid xychart; GitHub renders these in job summaries, issues and READMEs."""
    top = max(values) * 1.08
    height = 90 + 26 * len(labels)
    quoted = ", ".join('"' + l.replace('"', "'") + '"' for l in labels)
    return [
        "```mermaid",
        f'%%{{init: {{"xyChart": {{"width": 900, "height": {height}, "xAxis": {{"labelFontSize": 11}}}}, "themeVariables": {{"xyChart": {{"plotColorPalette": "#2f81f7"}}}}}}}}%%',
        "xychart-beta horizontal",
        f'    title "{title}"',
        f"    x-axis [{quoted}]",
        f'    y-axis "{y_title}" 0 --> {top:.1f}',
        f"    bar [{', '.join(f'{v:.2f}' for v in values)}]",
        "```",
    ]


# ---------------------------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------------------------

def slower(candidate: Measurement, reference: Measurement) -> bool:
    """Conservative screening rule. Missing uncertainty never implies certainty."""
    return (candidate.mean > reference.mean * (1 + MATERIAL)
            and candidate.noise <= NOISY and reference.noise <= NOISY
            and candidate.error is not None and reference.error is not None
            and candidate.mean - candidate.error > reference.mean + reference.error)


def scaling(runners, keys, multi):
    rows = []
    for k in keys:
        cells = []
        for r in runners:
            row = r.results.get(k, {})
            if not {"GeneratedSimd", "GeneratedParallelSimd"} <= row.keys():
                cells.append("–")
                continue
            single, parallel = row["GeneratedSimd"], row["GeneratedParallelSimd"]
            ratio = single.mean / parallel.mean
            efficiency = f" ({ratio / r.cores:.0%})" if r.cores else ""
            noisy = "≈" if max(single.noise, parallel.noise) > NOISY else ""
            cells.append(f"{noisy}{fmt_speedup(ratio)}{efficiency}" + (" ⚠️" if slower(parallel, single) else ""))
        if any(c != "–" for c in cells):
            rows.append(f"| {kernel_label(k, multi)} | " + " | ".join(cells) + " |")
    if not rows:
        return []
    return ["## Parallel scaling", "",
            "Single-thread SIMD time divided by parallel SIMD time. Efficiency in parentheses divides "
            "that speedup by the reported logical CPU count. Small inputs may cost more to schedule than they save.",
            "", "| Kernel | " + " | ".join(r.label for r in runners) + " |",
            "|---|" + "---:|" * len(runners), *rows, ""]


def paired_change(runner, key, method):
    bench, params = key
    case = method if bench == "LaneFeature" else f"{bench}Bench.{method}" + "".join(
        f" {name}={value}" for name, value in params)
    layouts = runner.kernel_pairs.get(case)
    if not layouts:
        return "–"
    ratio = statistics.median(new / old for samples in layouts.values() for old, new in samples)
    return f"{ratio - 1:+.1%}"


def lane_layouts(runners):
    rows = []
    for r in runners:
        for method, layouts in sorted(r.kernel_pairs.items()):
            if len(layouts) < 2:
                continue
            def spread(index):
                times = [statistics.median(pair[index] for pair in samples) for samples in layouts.values()]
                return f"{max(times) / min(times):.2f}×"
            change = paired_change(r, ("LaneFeature", ()), method)
            rows.append(f"| {r.label} | `{method}` | {len(layouts)} | {spread(0)} | {spread(1)} | {change} |")
    if not rows:
        return []
    return ["### Lane buffer placement", "",
            "Each revision uses the same pinned buffers for each pair. Spread divides the slowest layout's "
            "median time by the fastest. The CSV records offsets within a 4 KiB page. "
            "These offsets describe the paired checks only. BenchmarkDotNet allocates its own buffers.",
            "", "| Runner | Method | Layouts | Previous spread | Current spread | Paired time change |",
            "|---|---|---:|---:|---:|---:|", *rows, ""]


def history(runners, keys, multi):
    if not runners or not runners[0].previous:
        return []
    old, new = runners[0].previous.revision, runners[0].revision
    lines = ["## Change from the previous revision", "",
             f"Each job ran `{old[:12]}` and `{new[:12]}` on the same machine. "
             "Positive percentages mean the current revision took longer. The geometric mean covers "
             "matching methods and parameters. Timing drift between runs can still affect results.",
             "", "| Runner | Matched | Mean time change | Faster | Slower | Inconclusive or small |",
             "|---|---:|---:|---:|---:|---:|"]
    details = []
    rechecks = []
    for r in runners:
        ratios = []
        faster = slower_count = 0
        for k in keys:
            for method, now in sorted(r.results.get(k, {}).items()):
                before = r.previous.results.get(k, {}).get(method)
                if not before:
                    continue
                ratio = now.mean / before.mean
                ratios.append(ratio)
                loss, gain = slower(now, before), slower(before, now)
                faster += gain
                slower_count += loss
                if loss and r.recheck:
                    first = r.recheck.previous.results.get(k, {}).get(method)
                    second = r.recheck.results.get(k, {}).get(method)
                    if first and second:
                        change = f"{second.mean / first.mean - 1:+.1%}"
                        status = ("Repeated" if slower(second, first) else
                                  "Reversed" if slower(first, second) else "Inconclusive")
                    else:
                        change, status = "–", "Missing"
                    rechecks.append(f"| {r.label} | {kernel_label(k, multi)} | `{method}` | "
                                    f"{ratio - 1:+.1%} | {change} | {status} | {paired_change(r, k, method)} |")
                if loss or gain:
                    details.append((ratio, f"| {r.label} | {kernel_label(k, multi)} | `{method}` | "
                                    f"{fmt_time(before.mean)} | {fmt_time(now.mean)} | "
                                    f"{ratio - 1:+.1%}{' ⚠️' if loss else ''} |"))
        if not ratios:
            raise ValueError(f"No matching methods on {r.label}")
        lines.append(f"| {r.label} | {len(ratios)} | {geomean(ratios) - 1:+.1%} | "
                     f"{faster} | {slower_count} | {len(ratios) - faster - slower_count} |")
    if rechecks:
        lines += ["", "### Reverse-order checks", "",
                  "The same runner repeated flagged methods with the current revision first. "
                  "Repeated means the slowdown cleared the same thresholds both times. "
                  "The last column shows the median paired time change on identical buffers "
                  "with alternating execution order. It does not affect the result.",
                  "", "| Runner | Kernel | Method | Original | Recheck | Result | Same buffers |",
                  "|---|---|---|---:|---:|---|---:|", *rechecks]
    lines += [""] + lane_layouts(runners)
    if details:
        lines += ["", "<details><summary>Changes exceeding the timing and uncertainty thresholds</summary>", "",
                  "| Runner | Kernel | Method | Previous | Current | Time change |",
                  "|---|---|---|---:|---:|---:|", *(line for _, line in sorted(details, reverse=True)),
                  "", "</details>"]
    return lines + [""]


def build(runners: list[Runner]) -> str:
    out: list[str] = []
    labels = [r.label for r in runners]
    def natural(key):
        # Sort parameter values numerically where they are numbers (N=65,536 before N=4,194,304).
        bench, params = key
        return bench, tuple((n, (0, int(v), "") if v.isdigit() else (1, 0, v)) for n, v in params)

    keys = sorted({k for r in runners for k in r.results}, key=natural)
    param_sets = defaultdict(set)
    for bench, params in keys:
        param_sets[bench].add(params)
    multi = {b for b, s in param_sets.items() if len(s) > 1}

    def speedup(runner: Runner, key, method, reference=None) -> tuple[float, bool] | None:
        """(reference time / method time, noisy?) on one runner, or None when either is missing."""
        row = runner.results.get(key, {})
        base, m = row.get(reference or baseline(key)), row.get(method)
        if not base or not m or m.mean <= 0:
            return None
        return base.mean / m.mean, (base.noise > NOISY or m.noise > NOISY)

    methods = sorted({m for r in runners for k, row in r.results.items() for m in row if m != baseline(k)})
    hand_written = [m for m in methods if m not in GENERATED]

    out += ["# IspcSharp benchmark report", ""]
    out += [
        "**Speedup = baseline time ÷ candidate time in the same job on the same runner.** "
        "Higher is better. 1× means no gain. Each comparison uses Scalar unless the title names another "
        "baseline. Raw times can vary considerably across hosted runners.",
        "",
        f"≈ marks a speedup where either measurement varied by more than {NOISY:.0%} between "
        f"iterations. ⚠️ requires over {MATERIAL:.0%} more time, non-overlapping BenchmarkDotNet "
        "confidence intervals (Mean ± Error) and no high variation. Missing intervals are inconclusive. "
        "These are screening criteria for individual measurements. Summary averages are descriptive.",
        "",
    ]

    # --- Runners -----------------------------------------------------------------------------
    out += ["## Runners", "", "| Runner | CPU | OS | Runtime | JIT target | Half / INT8 tile |", "|---|---|---|---|---|---|"]
    for r in runners:
        out.append(f"| **{r.label}** | {r.cpu} | {r.os} | {r.runtime} | {r.jit} | {r.accelerators} |")
    out.append("")

    # --- Summary -----------------------------------------------------------------------------
    comparisons = [(m, None) for m in GENERATED if m in methods]
    comparisons.extend((m, None) for m in hand_written)
    if "Packed" in methods and "MaskWalk" in methods:
        comparisons.append(("Packed", "MaskWalk"))
    summary = {}
    for method, reference in comparisons:
        values = [geomean([s[0] for k in keys if (s := speedup(r, k, method, reference))]) for r in runners]
        if any(values):
            summary[method, reference] = values
    smax = max((v for row in summary.values() for v in row if v), default=1.0)
    out += ["## Summary", "", "Geometric mean speedup across matching kernel configurations.", ""]
    out += ["| | " + " | ".join(labels) + " |", "|---|" + "---|" * len(labels)]
    for (method, reference), row in summary.items():
        name = GENERATED[method][0] if method in GENERATED else f"Hand-written `{method}`"
        if reference:
            name = f"{method} vs {reference}"
        cells = [f"{bar(v, smax)} **{fmt_speedup(v)}**" if v else "–" for v in row]
        out.append(f"| {name} | " + " | ".join(cells) + " |")
    out.append("")

    out += history(runners, keys, multi)
    out += scaling(runners, keys, multi)

    if any(r.lookup_pairs for r in runners):
        out += [
            "## Paired coherent lookups", "",
            "Each pair times ordinary gather and the coherent hint on the same arrays in alternating order. "
            "The table shows the median of gather time divided by hinted time across seeds and pairs "
            "with tiered compilation disabled. Values above 1× favor the hint. "
            "The separate BenchmarkDotNet launches are shown below under Coherent vs Gather.", "",
            "| Shared groups | " + " | ".join(labels) + " |", "|---|" + "---|" * len(labels),
        ]
        for percent in sorted({p for r in runners for p in r.lookup_pairs}):
            cells = []
            for r in runners:
                ratios = r.lookup_pairs.get(percent)
                cells.append(f"{statistics.median(ratios):.3f}×" if ratios else "–")
            out.append(f"| {percent}% | " + " | ".join(cells) + " |")
        out.append("")

    # --- AVX-512 on vs off -------------------------------------------------------------------
    # Both passes ran on the same machine in the same job, so here raw times ARE comparable.
    by_label = {r.label: r for r in runners}
    for on in runners:
        off = by_label.get(on.label + NO_AVX512)
        if off is None:
            continue
        rows = []
        for k in keys:
            a, b = on.results.get(k, {}), off.results.get(k, {})
            for m in sorted(set(a) & set(b)):
                if m == baseline(k) or m in {"GeneratedParallelSimd", "Launch"} or b[m].mean <= 0:
                    continue        # single-thread only: the all-cores numbers are too noisy to split hairs
                rows.append((a[m].mean / b[m].mean, k, m, a[m], b[m]))
        if not rows:
            continue
        rows.sort(key=lambda t: -t[0])
        drift = geomean([on.results[k][base].mean / off.results[k][base].mean
                         for k in keys if (base := baseline(k)).endswith("Scalar")
                         and base in on.results.get(k, {}) and base in off.results.get(k, {})])
        overall = geomean([t[0] for t in rows])
        out += [f"## AVX-512 on vs off ({on.label})", ""]
        out += [
            f"The same runner ran the suite twice in one job: once as is ({on.jit}), once with AVX-512 "
            f"disabled ({off.jit}). Same machine, so these are raw single-thread times side by side. "
            "A ratio above 1 means the kernel is **faster with AVX-512 off**.",
            "",
            f"- SIMD methods, geometric mean: **{fmt_speedup(overall)}** (time with AVX-512 on ÷ time with it off).",
        ]
        if drift:
            out.append(f"- The scalar baseline ratio is **{fmt_speedup(drift)}**. Differences can reflect "
                       "runner drift or changes in JIT code generation.")
        out += ["", "| Kernel | Method | AVX-512 on | AVX-512 off | on ÷ off |", "|---|---|---:|---:|---|"]
        rmax = max(max(t[0], 1 / t[0]) for t in rows)
        for ratio, k, m, x, y in rows:
            noisy = "≈" if (x.noise > NOISY or y.noise > NOISY) else ""
            if slower(x, y):
                verdict = f"{bar(ratio, rmax)} {noisy}{fmt_speedup(ratio)} faster with it off"
            elif slower(y, x):
                verdict = f"{noisy}{fmt_speedup(1 / ratio)} slower with it off"
            else:
                verdict = f"{noisy}{fmt_speedup(ratio)} (small or inconclusive)"
            out.append(f"| {kernel_label(k, multi)} | `{m}` | {fmt_time(x.mean)} | {fmt_time(y.mean)} | {verdict} |")
        out.append("")

    # --- One table per method ----------------------------------------------------------------
    def table(method: str, title: str, blurb: str, reference=None) -> None:
        rows = []
        for k in keys:
            vals = [speedup(r, k, method, reference) for r in runners]
            if any(vals):
                rows.append((k, vals, geomean([v[0] for v in vals if v]) or 0.0))
        if not rows:
            return
        rows.sort(key=lambda t: -t[2])
        vmax = max(v[0] for _, vals, _ in rows for v in vals if v)
        out.extend([f"## {title}", "", blurb + " Sorted by average speedup.", ""])
        out.extend(["| Kernel | " + " | ".join(labels) + " |", "|---|" + "---|" * len(labels)])
        for k, vals, _ in rows:
            cells = []
            for runner, v in zip(runners, vals):
                if not v:
                    cells.append("–")
                    continue
                x, noisy = v
                text = f"{bar(x, vmax)} {'≈' if noisy else ''}{fmt_speedup(x)}"
                row = runner.results[k]
                flag = slower(row[method], row[reference or baseline(k)])
                cells.append(text + (" ⚠️" if flag else ""))
            out.append(f"| {kernel_label(k, multi)} | " + " | ".join(cells) + " |")
        out.append("")

    for method, (title, blurb) in GENERATED.items():
        if method in methods:
            table(method, title, blurb)
    table("Packed", "Packed vs MaskWalk", "Generated packed stores compared with a mask walk that can copy full gangs on dense input.", "MaskWalk")
    for method in hand_written:
        table(method, f"Hand-written `{method}`", f"A loop written directly against the lane type (`{method}`).")

    # --- Charts ------------------------------------------------------------------------------
    chart_method = "GeneratedSimd" if "GeneratedSimd" in methods else None
    if chart_method:
        out += ["## Charts", "", f"{GENERATED[chart_method][0]}: speedup over scalar for every kernel, one chart per runner.", ""]
        for r in runners:
            pts = sorted(((s[0], k) for k in keys if (s := speedup(r, k, chart_method))), key=lambda t: -t[0])
            if not pts:
                continue
            names = [chart_label(k, multi) for _, k in pts]
            out += [f"<details{' open' if r is runners[0] else ''}><summary><b>{r.label}</b></summary>", ""]
            out += mermaid_bar_chart(f"{r.label}: {GENERATED[chart_method][0]}", names, [x for x, _ in pts], "times faster than scalar")
            out += ["", "</details>", ""]

    # --- Raw times ---------------------------------------------------------------------------
    out += ["## Raw times", "", "<details><summary>Mean time per call on each runner (not comparable between runs)</summary>", ""]
    for bench in sorted(param_sets):
        bench_keys = [k for k in keys if k[0] == bench]
        params_present = any(k[1] for k in bench_keys)
        out += [f"#### {bench}", ""]
        out += ["| Method | " + ("Params | " if params_present else "") + " | ".join(labels) + " |"]
        out += ["|---|" + ("---|" if params_present else "") + "---:|" * len(labels)]
        for k in bench_keys:
            row_methods = sorted({m for r in runners for m in r.results.get(k, {})}, key=lambda m: (m != baseline(k), m))
            for m in row_methods:
                cells = []
                for r in runners:
                    x = r.results.get(k, {}).get(m)
                    cells.append("–" if not x else fmt_time(x.mean) + (f" (±{x.noise:.0%})" if x.noise > NOISY else ""))
                p = ", ".join(f"{n}={fmt_param_value(v)}" for n, v in k[1])
                name = f"**{m}**" if m == baseline(k) else m
                out.append(f"| {name} | " + (f"{p} | " if params_present else "") + " | ".join(cells) + " |")
        out.append("")
    out += ["</details>", ""]
    return "\n".join(out)


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print(__doc__, file=sys.stderr)
        return 2
    runners = load(Path(argv[1]))
    if not runners:
        print(f"No BenchmarkDotNet reports found under {argv[1]}", file=sys.stderr)
        Path(argv[2]).write_text("# IspcSharp benchmark report\n\nNo benchmark results were produced.\n", encoding="utf-8")
        return 1
    summary = build(runners)
    gpu = Path(argv[1]) / "benchmark-results-gpu"
    if gpu.is_dir():
        summary += "\n" + gpu_report.build(gpu, runners[0].revision)
    Path(argv[2]).write_text(summary, encoding="utf-8")
    print(f"Wrote {argv[2]}: {len(runners)} runner(s), {len({k for r in runners for k in r.results})} kernel configuration(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
