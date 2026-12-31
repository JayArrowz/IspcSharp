"""Repeat flagged BenchmarkDotNet measurements in reverse order on the same host."""

from pathlib import Path
import shutil
import subprocess
import sys

from benchmark_report import Runner, baseline, parse_report, slower


REPORT = "-report-github.md"


def measurements(directory):
    runner = Runner(directory.name)
    for report in sorted(directory.glob("*" + REPORT)):
        parse_report(report, runner)
    return runner.results


def filters(directory):
    previous = measurements(directory / "previous")
    selected = set()
    for report in directory.glob("*" + REPORT):
        # BenchmarkDotNet names the file after the fully qualified benchmark type.
        suite = report.name[:-len(REPORT)]
        current = Runner(suite)
        parse_report(report, current)
        for key, methods in current.results.items():
            prior = previous.get(key, {})
            for method, now in methods.items():
                if method in prior and slower(now, prior[method]):
                    # Include controls so a repeat can expose a host-wide slowdown.
                    for name in (method, baseline(key)):
                        if name in methods and name in prior:
                            selected.add(f"{suite}.{name}")
    return sorted(selected)


def verify_selection(root, command, selected):
    # Use the identical argument list for discovery, before timing either revision.
    listing = subprocess.run([*command, "--list", "flat"], cwd=root, check=True,
                             stdout=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
    missing = sorted(set(selected) - set(listing.stdout.splitlines()))
    if missing:
        raise RuntimeError(f"BenchmarkDotNet could not discover {missing!r} in {root}\n{listing.stdout}")


def recheck(results, previous, project, options):
    selected = filters(results)
    if not selected:
        return
    print(f"Rechecking {len(selected)} methods, current revision first: {selected!r}", flush=True)
    # Keep the method names in native argv. In particular, do not round-trip
    # Windows Python output through a text file, Git Bash and dotnet run.
    dll = project / "bin/Release/net10.0/IspcSharp.Benchmarks.dll"
    command = ["dotnet", str(dll), "--filter", *selected, *options]
    runs = [(Path.cwd(), results / "recheck"), (previous, results / "recheck/previous")]
    for root, _ in runs:
        verify_selection(root, command, selected)
    for root, destination in runs:
        artifacts = root / results.parent.name / "recheck"
        subprocess.run([*command, "--artifacts", str(artifacts)], cwd=root, check=True)
        reports = list((artifacts / "results").glob("*" + REPORT))
        if not reports:
            raise RuntimeError(f"BenchmarkDotNet wrote no recheck reports in {artifacts} for {selected!r}")
        destination.mkdir(parents=True, exist_ok=True)
        for report in reports:
            shutil.copyfile(report, destination / report.name)


if __name__ == "__main__":
    recheck(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4:])
