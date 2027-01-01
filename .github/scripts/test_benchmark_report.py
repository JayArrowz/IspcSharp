"""Exercise the report with BenchmarkDotNet's Markdown table format."""

import tempfile
import unittest
from pathlib import Path

import benchmark_report as report
from recheck import filters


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

    def test_reverse_order_comparisons_leave_initial_measurements_intact(self):
        (self.runner / "revisions.txt").write_text("abcd ef01")
        name = "IspcSharp.Benchmarks.ExampleBench-report-github.md"

        def save(folder, means):
            folder.mkdir(parents=True, exist_ok=True)
            header = "| Method | N | Mean | Error | StdDev |\n|---|---|---|---|---|\n"
            rows = [f"| {method} | {i} | {mean} ns | 1 ns | 1 ns |\n"
                    for i, value in enumerate(means)
                    for method, mean in (("Scalar", 200), ("GeneratedSimd", value))]
            (folder / name).write_text(header + "".join(rows), encoding="utf-8")

        save(self.runner / "previous", [100, 100, 100, 100])
        save(self.runner, [100, 100, 100, 100])
        self.assertEqual(filters(self.runner), [])
        save(self.runner, [120, 110, 125, 101])
        self.assertEqual(filters(self.runner), ["IspcSharp.Benchmarks.ExampleBench.GeneratedSimd",
                                                "IspcSharp.Benchmarks.ExampleBench.Scalar"])
        save(self.runner / "recheck" / "previous", [100, 100, 100, 100])
        save(self.runner / "recheck", [116, 80, 101, 190])
        (self.runner / "kernel-pairs.csv").write_text(
            "case,data_mod4096,counts_mod4096,output_mod4096,baseline_ns,candidate_ns\n"
            "ExampleBench.GeneratedSimd N=0,,,,100,100\n"
            "ExampleBench.GeneratedSimd N=1,,,,100,110\n"
            "ExampleBench.GeneratedSimd N=0,,,,200,196\n", encoding="utf-8")
        runners = report.load(self.root)
        self.assertEqual(runners[0].results[("Example", (("N", "0"),))]["GeneratedSimd"].mean, 120)
        text = report.build(runners)
        self.assertIn("+20.0% | +16.0% | Repeated | -1.0%", text)
        self.assertIn("+10.0% | -20.0% | Reversed | +10.0%", text)
        self.assertIn("+25.0% | +1.0% | Inconclusive | –", text)
        self.assertNotIn("+90.0%", text)

    def test_lane_layout_spread_uses_medians_for_each_offset_triple(self):
        self.write("Example", "| Scalar | A | 3 | 1 | 2 ns | 0 ns |\n"
                              "| GeneratedSimd | A | 3 | 1 | 1 ns | 0 ns |\n")
        pairs = self.runner / "kernel-pairs.csv"
        pairs.write_text("case,data_mod4096,counts_mod4096,output_mod4096,baseline_ns,candidate_ns\n"
                         "ShiftSimd,0,8,16,100,100\n"
                         "ShiftSimd,0,8,16,300,300\n"
                         "ShiftSimd,0,24,16,500,600\n", encoding="utf-8")
        text = "\n".join(report.lane_layouts(report.load(self.root)))
        self.assertIn("| test | `ShiftSimd` | 2 | 2.50× | 3.00× | +0.0% |", text)
        with pairs.open("a", encoding="utf-8") as f:
            f.write("ShiftSimd,0,8,16,0,100\n")
        with self.assertRaisesRegex(ValueError, "Invalid kernel pair"):
            report.load(self.root)

    def test_instruction_kernels_are_independent_timings(self):
        methods = ("SignedShortDot", "MixedShortDot", "RoundedMix", "MinMax",
                   "LogDouble", "PackAndExpand", "ByteShuffle", "ByteAverage")
        name = "IspcSharp.Benchmarks.InstructionSetBench-report-github.md"
        header = "| Method | Mean | Error | StdDev |\n|---|---|---|---|\n"
        rows = [f"| {method} | 10 ns | 0.1 ns | 0.1 ns |\n" for method in methods]
        table = header + "".join(rows)
        (self.runner / name).write_text(table)
        text = report.build(report.load(self.root))
        self.assertNotIn("Hand-written", text)
        for method in methods:
            self.assertIn(f"| {method} | 10.0 ns |", text)

        # Same-method comparisons across revisions still have a valid reference.
        previous = self.runner / "previous"
        previous.mkdir()
        (self.runner / "revisions.txt").write_text("abcd ef01")
        (previous / name).write_text(table.replace("RoundedMix | 10 ns", "RoundedMix | 20 ns"))
        text = report.build(report.load(self.root))
        self.assertIn("| `RoundedMix` | 20.0 ns | 10.0 ns | -50.0%", text)

        (self.runner / name).write_text(header + "".join(rows[:-1]))
        with self.assertRaisesRegex(ValueError, "ByteAverage"):
            report.load(self.root)

    def test_named_baselines_are_compared_and_never_listed_as_candidates(self):
        for suite, base, candidate in (
            ("CoherentLookup", "Gather", "Coherent"),
            ("SpatialWork", "Rows", "Compact"),
            ("PairedTrig", "Separate", "Paired"),
            ("CoherentBranch", "AnyGuards", "FullBranches"),
            ("BurstPackedFilter", "DenseLast", "DenseFirst"),
            ("CoherentLoop", "OrdinaryLoop", "LoopHint"),
            ("ExecutionMask", "Predicated", "AllLanes"),
            ("StreamingRead", "Cached", "Streaming"),
            ("Prefetch", "Plain", "Hint"),
            ("TaskGrid", "Serial", "Launch"),
        ):
            self.write(suite, f"| **{base}** | Short | 3 | 12 | 1 µs | 0 ns |\n"
                              f"| {candidate} | Short | 3 | 12 | 2,000 ns | 300 ns |\n")
            text = report.build(report.load(self.root))
            self.assertIn(f"## {candidate} vs {base}", text)
            self.assertIn("≈0.50×", text)
            self.assertNotIn("0.50× ⚠️", text)
            self.assertIn(f"| **{base}** | N=12", text)
            self.assertNotIn("Hand-written", text)
            self.assertNotIn("| – |", text)

    def test_lane_features_use_the_scalar_method_in_each_category(self):
        name = "IspcSharp.Benchmarks.LaneFeatureBench-report-github.md"
        table = ("| Method | Categories | Mean | Error | StdDev |\n"
                 "|---|---|---:|---:|---:|\n"
                 "| **ArgMinMaxScalar** | ArgMinMax | 4 us | 1 ns | 1 ns |\n"
                 "| ArgMinMaxSimd | ArgMinMax | 1 us | 1 ns | 1 ns |\n"
                 "| | | | | |\n"
                 "| Pack64Scalar | Pack64 | 6 us | 1 ns | 1 ns |\n"
                 "| Pack64Auto | Pack64 | 8 us | 1 ns | 1 ns |\n")
        (self.runner / name).write_text(table)
        off = self.root / "benchmark-results-test-no-avx512"
        off.mkdir()
        (off / name).write_text(table.replace("4 us", "2 us").replace("6 us", "3 us"))
        text = report.build(report.load(self.root))
        self.assertRegex(text, r"ArgMinMaxSimd.*\*\*4.00×\*\*.*\*\*2.00×\*\*")
        self.assertRegex(text, r"Pack64Auto.*\*\*0.75×\*\*.*\*\*0.38×\*\*")
        self.assertIn("scalar baseline ratio is **2.00×**", text)
        for operation in ("ArgMinMax", "Pack64"):
            self.assertIn(f"| **{operation}Scalar** | Categories={operation}", text)
            self.assertNotIn(f"`{operation}Scalar`", text)

    def test_single_category_recheck_uses_header_category(self):
        path = self.runner / "IspcSharp.Benchmarks.LaneFeatureBench-report-github.md"
        path.write_text("LaunchCount=1  WarmupCount=3  Categories=Shuffle  \n\n"
                        "| Method | Mean | Error | StdDev |\n|---|---|---|---|\n"
                        "| ShuffleScalar | 3.1 us | 0.1 us | 0.1 us |\n"
                        "| ShuffleSimd | 5.2 us | 0.1 us | 0.1 us |\n")
        runner = report.Runner("recheck")
        report.parse_report(path, runner)
        key = ("LaneFeature", (("Categories", "Shuffle"),))
        self.assertEqual(set(runner.results[key]), {"ShuffleScalar", "ShuffleSimd"})
        self.assertEqual(report.baseline(key), "ShuffleScalar")

    def test_lane_features_reject_incomplete_and_mislabelled_baselines(self):
        path = self.runner / "LaneFeatureBench-report-github.md"
        for rows in ("| ArgMinMaxScalar | ArgMinMax | 4 us |\n",
                     "| Pack64Scalar | ArgMinMax | 4 us |\n| ArgMinMaxSimd | ArgMinMax | 1 us |\n"):
            path.write_text("| Method | Categories | Mean |\n|---|---|---:|\n" + rows)
            with self.assertRaisesRegex(ValueError, "expected ArgMinMaxScalar and a candidate"):
                report.load(self.root)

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
        self.assertRegex(text, r"Packed vs MaskWalk .*\*\*0.50×\*\*")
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
        self.assertNotIn("0.50× ⚠️", text)
        pairs.write_text(header + "0,42,0,1,0\n")
        with self.assertRaisesRegex(ValueError, "Invalid lookup pair"):
            report.load(self.root)

    def test_slowdown_requires_effect_size_and_separated_intervals(self):
        base = report.Measurement(100, 1, 1)
        for candidate in [report.Measurement(100.1, 0, 0), report.Measurement(103, 0, 0),
                          report.Measurement(110, 1, 9), report.Measurement(130, 20, 1),
                          report.Measurement(130, 1)]:
            self.assertFalse(report.slower(candidate, base))
        self.assertTrue(report.slower(report.Measurement(110, 1, 2), base))

    def test_scaling_and_same_runner_revision_comparison(self):
        previous = self.runner / "previous"
        previous.mkdir()
        (self.runner / "revisions.txt").write_text("abcd ef01")
        name = "Benchmarks.TestBench-report-github.md"
        table = ("BenchmarkDotNet v1, Linux\nExample, 1 CPU, 4 logical cores\n"
                 "| Method | Mean | Error | StdDev |\n|---|---|---|---|\n"
                 "| Scalar | 100 ns | 1 ns | 1 ns |\n"
                 "| GeneratedSimd | 120 ns | 2 ns | 1 ns |\n"
                 "| GeneratedParallelSimd | 60 ns | 1 ns | 1 ns |\n")
        (self.runner / name).write_text(table)
        (previous / name).write_text(table.replace("120 ns", "110 ns").replace("60 ns", "90 ns"))
        text = report.build(report.load(self.root))
        self.assertIn("0.83× ⚠️", text)
        self.assertIn("2.00× (50%)", text)
        self.assertIn("| 110 ns | 120 ns | +9.1% ⚠️", text)
        self.assertIn("| 90.0 ns | 60.0 ns | -33.3%", text)
        (previous / name).write_text(table.replace("4 logical", "2 logical"))
        with self.assertRaisesRegex(ValueError, "different runtime"):
            report.load(self.root)

    def test_invalid_results_cannot_publish_a_partial_report(self):
        for bad in ("", "| GeneratedSimd | Short | 3 | 42 | NA | NA |\n",
                    "| GeneratedSimd | Short | 3 | 42 | 1 ms | 0 ns |\n"):
            self.write("ArrayMax", bad)
            with self.assertRaises(ValueError):
                report.load(self.root)

    def test_accelerator_metadata(self):
        self.write("TileProduct", "| Scalar | Short | 3 | 2 | 5 ms | 0 ns |\n"
                                  "| Tile | Short | 3 | 2 | 1 ms | 0 ns |\n")
        file = self.runner / "accelerators.txt"
        file.write_text("FP16 packed\n")
        self.assertIn("FP16 / packed", report.build(report.load(self.root)))
        file.write_text("unknown")
        with self.assertRaisesRegex(ValueError, "accelerator"):
            report.load(self.root)
