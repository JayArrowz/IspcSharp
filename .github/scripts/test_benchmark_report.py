"""Exercise the report with BenchmarkDotNet's Markdown table format."""

import tempfile
import unittest
from pathlib import Path

import benchmark_report as report


class BenchmarkReportTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.runner = self.root / "benchmark-results-test"
        self.runner.mkdir()

    def write(self, suite, rows):
        path = self.runner / f"IspcSharp.Benchmarks.{suite}Bench-report-github.md"
        path.write_text(
            "| Method | Job | IterationCount | N | Mean | StdDev |\n"
            "|---|---|---|---|---|---|\n" + rows, encoding="utf-8"
        )

    def test_named_baselines_are_compared_and_never_listed_as_candidates(self):
        for suite, base, candidate in (
            ("CoherentLookup", "Gather", "Coherent"),
            ("SpatialWork", "Rows", "Compact"),
            ("PairedTrig", "Separate", "Paired"),
            ("CoherentBranch", "AnyGuards", "FullBranches"),
            ("BurstPackedFilter", "DenseLast", "DenseFirst"),
        ):
            self.write(suite, f"| **{base}** | Short | 3 | 12 | 1 µs | 0 ns |\n"
                              f"| {candidate} | Short | 3 | 12 | 2,000 ns | 300 ns |\n")
            text = report.build(report.load(self.root))
            self.assertIn(f"## {candidate} vs {base}", text)
            self.assertIn("≈0.50× ⚠️", text)
            self.assertIn(f"| **{base}** | N=12", text)
            self.assertNotIn("Hand-written", text)
            self.assertNotIn("| – |", text)

    def test_packed_has_two_references_and_duplicate_jobs_count_once(self):
        self.write("PackedFilter",
                   "| Scalar | Short | 3 | 2 | 4 ms | 0 ns |\n"
                   "| MaskWalk | Short | 3 | 2 | 1 ms | 0 ns |\n"
                   "| Packed | Short | 3 | 2 | 9 ms | 0 ns |\n"
                   "| Scalar | Default | Default | 2 | 4 ms | 0 ns |\n"
                   "| MaskWalk | Default | Default | 2 | 1 ms | 0 ns |\n"
                   "| Packed | Default | Default | 2 | 2 ms | 0 ns |\n")
        text = report.build(report.load(self.root))
        self.assertRegex(text, r"Packed vs Scalar .*\*\*2.00×\*\*")
        self.assertRegex(text, r"Packed vs MaskWalk .*\*\*0.50×\*\* ⚠️")
        self.assertEqual(text.count("| Packed | N=2"), 1)

    def test_different_jobs_cannot_form_a_comparison(self):
        self.write("ArrayMax",
                   "| Scalar | Short | 3 | 2 | 4 ms | 0 ns |\n"
                   "| GeneratedSimd | Default | Default | 2 | 2 ms | 0 ns |\n")
        with self.assertRaisesRegex(ValueError, "No complete benchmark job"):
            report.load(self.root)

    def test_paired_lookup_median_is_separate_from_benchmark_means(self):
        self.write("CoherentLookup", "| Gather | Short | 3 | 0 | 1 ms | 0 ns |\n"
                                     "| Coherent | Short | 3 | 0 | 2 ms | 0 ns |\n")
        path = self.runner / "IspcSharp.Benchmarks.CoherentLookupBench-report-github.md"
        path.write_text(path.read_text().replace("| N |", "| SharedPercent |"))
        pairs = self.runner / "lookup-pairs.csv"
        header = "SharedPercent,Seed,Pair,GatherUs,CoherentUs\n"
        pairs.write_text(header + "0,42,0,100,50\n0,42,1,110,100\n0,42,2,1,100\n")
        text = report.build(report.load(self.root))
        self.assertIn("| 0% | 1.100× |", text)
        self.assertIn("0.50× ⚠️", text)
        pairs.write_text(header + "0,42,0,1,0\n")
        with self.assertRaisesRegex(ValueError, "Invalid lookup pair"):
            report.load(self.root)

    def test_invalid_results_cannot_publish_a_partial_report(self):
        for bad in ("", "| GeneratedSimd | Short | 3 | 42 | NA | NA |\n",
                    "| GeneratedSimd | Short | 3 | 42 | 1 ms | 0 ns |\n"):
            self.write("ArrayMax", bad)
            with self.assertRaises(ValueError):
                report.load(self.root)
