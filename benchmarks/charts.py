"""Render the published speedup tables as standalone SVGs using Python 3."""
from html import escape
from math import ceil
from pathlib import Path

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
