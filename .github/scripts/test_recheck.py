"""Exercise the reverse-order runner without executing benchmarks."""

from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from recheck import recheck


class RecheckTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "current checkout"
        self.previous = Path(tmp.name) / "previous checkout"
        self.results = self.root / "artifacts/results"
        (self.results / "previous").mkdir(parents=True)
        self.previous.mkdir()
        cwd = patch.object(Path, "cwd", return_value=self.root)
        cwd.start()
        self.addCleanup(cwd.stop)
        self.names = []
        for suite, method, control, column, value in [
            ("LaneFeature", "ShiftSimd", "ShiftScalar", "Categories", "Shift"),
            ("FloatStreams", "GeneratedSimd", "Scalar", "N", "1024"),
        ]:
            name = f"IspcSharp.Benchmarks.{suite}Bench"
            self.names.extend([f"{name}.{method}", f"{name}.{control}"])
            for folder, mean in [(self.results, 150), (self.results / "previous", 100)]:
                text = (f"| Method | {column} | Mean | Error | StdDev |\n"
                        "|---|---|---|---|---|\n"
                        f"| **{control}** | {value} | 200 ns | 1 ns | 1 ns |\n"
                        f"| {method} | {value} | {mean} ns | 1 ns | 1 ns |\n")
                (folder / f"{name}-report-github.md").write_bytes(text.replace("\n", "\r\n").encode())

    def repeat(self):
        recheck(self.results, self.previous, Path("benchmarks/IspcSharp.Benchmarks"), ["--iterationCount", "7"])

    @patch("recheck.subprocess.run")
    def test_windows_names_and_argument_boundaries(self, run):
        def invoke(args, *, cwd, check, **kwargs):
            self.assertTrue(check)
            self.assertEqual(args[2:8], ["--filter", *sorted(self.names), "--iterationCount"])
            if "--list" in args:
                return subprocess.CompletedProcess(args, 0, "\r\n".join(self.names) + "\r\n")
            target = Path(args[-1]) / "results"
            target.mkdir(parents=True)
            for report in self.results.glob("*-report-github.md"):
                (target / report.name).write_text(cwd.name)
            return subprocess.CompletedProcess(args, 0)

        run.side_effect = invoke
        self.repeat()
        self.assertEqual([c.kwargs["cwd"] for c in run.call_args_list],
                         [self.root, self.previous, self.root, self.previous])
        for folder, root in [(self.results / "recheck", self.root), (self.results / "recheck/previous", self.previous)]:
            self.assertEqual([f.read_text() for f in folder.glob("*.md")], [root.name] * 2)

    @patch("recheck.subprocess.run")
    def test_incomplete_baseline_stops_before_timing(self, run):
        run.side_effect = [subprocess.CompletedProcess([], 0, "\n".join(names))
                           for names in (self.names, self.names[1:])]
        with self.assertRaisesRegex(RuntimeError, "LaneFeatureBench.ShiftSimd"):
            self.repeat()
        self.assertEqual(run.call_count, 2)
        self.assertTrue(all("--list" in c.args[0] for c in run.call_args_list))

    @patch("recheck.subprocess.run")
    def test_zero_exit_without_results_reports_the_cause(self, run):
        run.return_value = subprocess.CompletedProcess([], 0, "\n".join(self.names))
        with self.assertRaisesRegex(RuntimeError, "no recheck reports"):
            self.repeat()
        self.assertEqual(run.call_count, 3)
        self.assertFalse((self.results / "recheck").exists())
