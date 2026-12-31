"""Select reverse-order BenchmarkDotNet runs using the original comparison rule."""

from pathlib import Path
import sys

from benchmark_report import Runner, baseline, parse_report, slower


def measurements(directory):
    runner = Runner(directory.name)
    for report in sorted(directory.glob("*-report-github.md")):
        parse_report(report, runner)
    return runner.results


def filters(directory):
    previous = measurements(directory / "previous")
    current = measurements(directory)
    selected = set()
    for key, methods in current.items():
        for method, now in methods.items():
            before = previous.get(key, {}).get(method)
            if before and slower(now, before):
                # Include controls so a repeat can expose a host-wide slowdown.
                for name in (method, baseline(key)):
                    if name in methods and name in previous[key]:
                        selected.add(f"*{key[0]}Bench.{name}*")
    return sorted(selected)


if __name__ == "__main__":
    for pattern in filters(Path(sys.argv[1])):
        print(pattern)
