"""Render the published timing and speedup tables as standalone SVGs using Python 3."""
import csv
from html import escape
from math import ceil
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent
REPORT = ROOT / "Rsprot" / "README.md"
INK, MUTED, SCALAR, SIMD, SLOW = "#142b45", "#475f76", "#647da3", "#007e73", "#ad510a"


def table(path, heading):
    """Read the first Markdown table in a section, retaining published precision."""
    section = path.read_text(encoding="utf-8").split(heading + "\n", 1)[1].split("\n##", 1)[0]
    block = next(p for p in section.strip().split("\n\n") if p.startswith("|"))
    header, _, *rows = [line.strip("|").split("|") for line in block.splitlines()]
    return [dict(zip(map(str.strip, header), map(str.strip, row), strict=True)) for row in rows]


def ratio(value):
    return float(value.rstrip("×"))


class Chart:
    def __init__(self, title, description, height):
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="{height}" '
            f'viewBox="0 0 1000 {height}" role="img" aria-labelledby="title description">',
            f'<title id="title">{escape(title)}</title>',
            f'<desc id="description">{escape(description)}</desc>',
            '<rect width="100%" height="100%" rx="12" fill="#f6f9fc"/>',
            '<g font-family="Arial, Liberation Sans, sans-serif">',
        ]
        self.text(24, 37, title, 23, bold=True)

    def text(self, x, y, value, size=16, color=INK, bold=False, anchor="start"):
        self.parts.append(f'<text x="{x:.1f}" y="{y}" fill="{color}" font-size="{size}" '
                          f'font-weight="{700 if bold else 400}" text-anchor="{anchor}">{escape(value)}</text>')

    def bar(self, x, y, width, color, height=14):
        self.parts.append(f'<rect x="{x}" y="{y - height/2:g}" width="{width:.2f}" '
                          f'height="{height}" rx="3" fill="{color}"/>')

    def guide(self, x, start, end, baseline=False):
        style = 'stroke="#495d72" stroke-dasharray="4 4"' if baseline else 'stroke="#d3dee8"'
        self.parts.append(f'<path d="M{x:.2f} {start}V{end}" {style} fill="none"/>')

    def save(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join([*self.parts, "</g>", "</svg>", ""]), encoding="utf-8")


def protocol():
    stages = ("Player", "NPC", "Combined")
    reports = {1: table(REPORT, "## Single thread"), 4: table(REPORT, "## Parallel (4 workers)")}
    # A common zero-based axis makes corresponding bars comparable across worker counts.
    peak = max(ratio(row[stage + " speedup"]) for rows in reports.values() for row in rows
               if row["Engine"] != "RSProt" for stage in stages)
    limit = max(2, 2 * ceil(peak / 2))
    unit = 208 / limit
    for workers, rows in reports.items():
        data = {(r["Workload"], r["Engine"]): r for r in rows}
        cases = list(dict.fromkeys(r["Workload"] for r in rows))
        end = 118 + 68 * len(cases)
        title = "Median speedup over RSProt  ·  " + ("1 worker" if workers == 1 else f"{workers} workers")
        chart = Chart(title, "Scalar above IspcSharp for each workload. Higher is faster.", end + 16)
        for x, name, color in [(550, "Scalar", SCALAR), (655, "IspcSharp", SIMD)]:
            chart.bar(x, 30, 21, color)
            chart.text(x + 29, 36, name, bold=True)
        chart.guide(800, 19, 40, True)
        chart.text(812, 36, "RSProt = 1×", color=MUTED)
        for i, stage in enumerate(stages):
            x = 126 + 289 * i
            chart.text(x, 76, stage + ("s" if i < 2 else ""), 18, bold=True)
            for tick in sorted({0, 1, limit // 2, limit}):
                pos = x + unit * tick
                chart.guide(pos, 111, end, tick == 1)
                if tick != 1:
                    chart.text(pos, 101, f"{tick}×", 14, MUTED, anchor="middle")
            for j, case in enumerate(cases):
                y = 145 + j * 68
                if i == 0:
                    chart.text(24, y + 6, case, 18, bold=True)
                for engine, color, cy in (("Scalar", SCALAR, y - 11), ("IspcSharp", SIMD, y + 11)):
                    value = data[case, engine][stage + " speedup"]
                    width = unit * ratio(value)
                    chart.bar(x, cy, width, color)
                    chart.text(x + width + 7, cy + 5, value, 16, INK, engine == "IspcSharp")
        chart.save(ROOT / "Rsprot" / "results" / f"speedup-{workers}.svg")


def update_timings():
    """Use the same matched comparison for both README diagrams."""
    engines = [("Stock", "Stock RSProt", SCALAR), ("SIMD", "CPU SIMD", "#3465a4"),
               ("Pipeline", "GPU pipeline", "#7957a2"), ("Serial", "GPU separate", SIMD),
               ("Joint", "GPU joint", "#0a6676")]
    reports = [(1, "## Single thread"), (4, "## Parallel (4 workers)")]
    times = {}
    for workers, heading in reports:
        for row in table(REPORT.with_name("Resident.md"), heading):
            for engine, _, _ in engines:
                if engine == "Joint" and row["Stage"] != "Combined":
                    continue
                median, p95 = map(float, row[engine].split(" / "))
                times[workers, row["Workload"], row["Stage"], engine] = median, p95

    dest = REPORT.parent / "results/resident"
    chart = Chart("All 12,000 actors changing  ·  ms per tick",
                  "Bars show combined player and NPC medians on a shared linear scale. "
                  "The adjacent columns give the median and 95th percentile in milliseconds.", 343)
    chart.text(974, 36, "Lower is faster", 17, MUTED, anchor="end")
    chart.text(24, 66, "2,000 players   /   10,000 NPCs   /   4,000 packets per tick", 17, MUTED)
    peak = max(v[0] for k, v in times.items() if k[1:3] == ("Full", "Combined"))
    step = 5 * ceil(peak / 20)
    unit = 222 / (4 * step)
    for i, (workers, _) in enumerate(reports):
        x = 181 + i * 408
        chart.text(x, 105, "1 worker" if workers == 1 else "4 workers", 19, bold=True)
        for tick in range(0, 4 * step + 1, step):
            chart.text(x + tick * unit, 130, str(tick), 14, MUTED, anchor="middle")
            chart.guide(x + tick * unit, 140, 322)
        chart.text(x + 308, 130, "Median", 15, MUTED, True, "end")
        chart.text(x + 384, 130, "p95", 15, MUTED, True, "end")
        for j, (engine, name, color) in enumerate(engines):
            median, p95 = times[workers, "Full", "Combined", engine]
            y = 157 + j * 37
            if i == 0:
                chart.text(24, y + 6, name, 18, bold=True)
            chart.bar(x, y, median * unit, color, 17)
            chart.text(x + 308, y + 6, f"{median:.3f}", 17, INK, True, "end")
            chart.text(x + 384, y + 6, f"{p95:.3f}", 17, MUTED, anchor="end")
    chart.save(dest / "full-ms.svg")

    cases = list(dict.fromkeys(k[1] for k in times))
    chart = Chart("Update medians  ·  ms per tick",
                  "Players, NPCs and combined times. Highlighted cells are the lowest in each "
                  "workload and column. Joint submissions have only a combined time.", 144 + 190 * len(cases))
    chart.text(974, 36, "Lowest time in each group highlighted", 16, SIMD, True, "end")
    for i, title in enumerate(("1 worker", "4 workers")):
        chart.text(456 + i * 354, 77, title, 20, bold=True, anchor="middle")
    for i, label in enumerate(("Workload", "Engine")):
        chart.text(24 + i * 110, 109, label, 16, MUTED, True)
    for group, case in enumerate(cases):
        y = 146 + 190 * group
        chart.text(24, y + 6, case, 18, bold=True)
        for j, (_, name, color) in enumerate(engines):
            chart.text(134, y + 34 * j + 6, name, 17, color, True)
        for i, (workers, _) in enumerate(reports):
            for col, stage in enumerate(("Players", "NPCs", "Combined")):
                x = 348 + 354 * i + 110 * col
                if group == 0:
                    chart.text(x, 109, stage, 16, MUTED, True, "middle")
                values = [times.get((workers, case, stage, key), (None,))[0] for key, _, _ in engines]
                best = min(v for v in values if v is not None)
                for j, value in enumerate(values):
                    cy = y + j * 34
                    if value == best:
                        chart.bar(x - 48, cy, 96, "#ccefe5", 29)
                    label = "—" if value is None else f"{value:.3f}"
                    chart.text(x, cy + 6, label, 18, INK, value == best, "middle")
        chart.parts.append(f'<path d="M24 {y - 24}H976" stroke="#d3dee8"/>')
    chart.save(dest / "stages-ms.svg")


def resident_counters():
    dest = REPORT.parent / "results/resident"
    with (dest / "counters.csv").open() as f:
        rows = list(csv.DictReader(f))
    metrics = [("SMActive", "SM activity"), ("Warps", "Compute warp slots"), ("Issue", "Instruction issue"),
               ("ALU", "ALU pipe throughput"), ("PCIeWrite", "PCIe writes"), ("VRAM", "VRAM throughput")]
    chart = Chart("Joint GPU execution  ·  all 12,000 actors changing",
                  "Medians from 64 Vulkan intervals on an RTX 3080. Top bars show the previous build, "
                  "bottom bars the current build. Percentages describe distinct hardware counters.", 445)
    chart.text(24, 66, "RTX 3080   /   1 CPU worker   /   64 measured ticks   /   device-wide sampling at 50 kHz", 16, MUTED)
    for tick in range(0, 101, 20):
        x = 232 + 6.4 * tick
        chart.guide(x, 135, 422)
        chart.text(x, 126, f"{tick}%", 14, MUTED, anchor="middle")
    for i, (key, name) in enumerate(metrics):
        chart.text(24, 163 + i * 49, name, 17, bold=True)
    for run, color, dy, label, left in [("previous", SCALAR, -9, "Previous", 24),
                                       ("current", SIMD, 9, "Current", 298)]:
        ticks = [r for r in rows if r["build"] == run]
        if [int(r["tick"]) for r in ticks] != list(range(64)):
            raise ValueError(f"Incomplete {run} trace")
        ms = median(float(r["us"]) for r in ticks) / 1000
        chart.bar(left, 94, 21, color)
        chart.text(left + 30, 100, f"{label} GPU time   {ms:.3f} ms", 17, color, True)
        for i, (key, _) in enumerate(metrics):
            value = median(float(r[key]) for r in ticks)
            y = 157 + i * 49 + dy
            chart.bar(232, y, value * 6.4, color, 13)
            chart.text(232 + value * 6.4 + 8, y + 5, f"{value:.1f}%", 15, INK, run == "current")
    chart.save(dest / "counters.svg")


def gpu_chart(label="GPU"):
    report = REPORT.with_name(f"{label}.md")
    values = {}
    for workers, heading in [(1, "## Single thread"), (4, "## Parallel (4 workers)")]:
        for row in table(report, heading):
            values[row["Workload"], row["Stage"], workers] = ratio(row[f"{label} vs SIMD"])
    cases = list(dict.fromkeys(case for case, _, _ in values))
    end = 118 + 68 * len(cases)
    chart = Chart(f"{label} speedup over CPU SIMD", "One worker above four workers. Higher is faster.", end + 16)
    for x, legend, color in [(465, "1 worker", SCALAR), (610, "4 workers", SIMD)]:
        chart.bar(x, 30, 21, color)
        chart.text(x + 29, 36, legend, bold=True)
    chart.guide(790, 19, 40, True)
    chart.text(802, 36, "CPU SIMD = 1×", color=MUTED)
    limit = max(1.2, max(values.values()))
    unit = 208 / limit
    if limit > 8:
        step = ceil(limit / 5)
        ticks = [1, *range(step, ceil(limit), step)]
    else:
        ticks = range(ceil(limit)) if label != "GPU" else (0, 0.5, 1)
    for i, stage in enumerate(("Players", "NPCs", "Combined")):
        x = 126 + 289 * i
        suffix = ""
        if label == "Resident":
            suffix = " (joint)" if stage == "Combined" else " (serial)"
        chart.text(x, 76, stage + suffix, 18, bold=True)
        for tick in ticks:
            chart.guide(x + unit * tick, 111, end, tick == 1)
            chart.text(x + unit * tick, 101, f"{tick}×", 14, MUTED, anchor="middle")
        for j, case in enumerate(cases):
            y = 145 + j * 68
            if i == 0:
                chart.text(24, y + 6, case, 18, bold=True)
            for workers, color, cy in ((1, SCALAR, y - 11), (4, SIMD, y + 11)):
                value = values[case, stage, workers]
                chart.bar(x, cy, unit * value, color)
                chart.text(x + 269, cy + 5, f"{value:.2f}×", bold=True, anchor="end")
    chart.save(report.parent / "results" / label.lower() / "speedup.svg")


def scalar_chart(title, values, left, path):
    end = 76 + 35 * len(values)
    chart = Chart(title, "Scalar equals 1×. Values below 1× are slower.", end + 16)
    chart.text(970, 36, "Scalar = 1×", color=MUTED, anchor="end")
    limit = max(2, ceil(max(values.values())))
    unit = (895 - left) / limit
    for tick in range(limit + 1):
        x = left + tick * unit
        chart.guide(x, 75, end, tick == 1)
        chart.text(x, 66, f"{tick}×", 14, MUTED, anchor="middle")
    for i, (name, value) in enumerate(sorted(values.items(), key=lambda pair: -pair[1])):
        y = 94 + 35 * i
        color = SIMD if value >= 1 else SLOW
        chart.text(24, y + 6, name, 17)
        chart.bar(left, y, value * unit, color, 17)
        chart.text(left + value * unit + 10, y + 6, f"{value:.2f}×", 17, color, True)
    chart.save(path)


if __name__ == "__main__":
    protocol()
    update_timings()
    resident_counters()
    gpu_chart()
    gpu_chart("Pipeline")
    gpu_chart("Resident")
    features = table(ROOT / "FeatureResults.md", "## Bit packing and lane operations")
    scalar_chart("IspcSharp vs scalar  ·  4,096 inputs",
                 {r["Operation"]: ratio(r["Speedup"]) for r in features},
                 450, ROOT / "lane-speedup.svg")
    packing = table(REPORT, "### Native stage profile")
    scalar_chart("Native player packing  ·  1 worker",
                 {r["Workload"]: float(r["Scalar player packing ms"]) / float(r["SIMD player packing ms"])
                  for r in packing if r["SIMD player packing ms"] != "—"},
                 150, ROOT / "Rsprot" / "diagnostics" / "packing-speedup.svg")
