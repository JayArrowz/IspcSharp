import tempfile
import unittest
from pathlib import Path

import benchmark_report
import gpu_report


class GpuReportTests(unittest.TestCase):
    def test_same_runner_comparisons_and_multiple_tables(self):
        rows = gpu_report.table([
            "Kernel,Elements,SIMD,ParallelSIMD,ResidentHostWidth,Resident32",
            "LaneScan,128,12,4,2,1",
            "Profile-LaneScan,128,HostUs=2,DeviceUs=1",
            "Kernel,Elements,SIMD,Resident",
            "Permute,64,2,4",
        ])
        self.assertEqual(len(rows), 3)
        self.assertIn("6.00× | 2.00×", rows[0])
        self.assertIn("32 lanes", rows[1])
        self.assertIn("12.00× | 4.00×", rows[1])
        self.assertIn("0.50× | —", rows[2])

    def test_reject_invalid_results(self):
        for row in ["", "X,1,1", "X,2,1,0", "X,3,NaN,3", "X,4,1,Inf", "X,0,1,3"]:
            with self.subTest(row=row), self.assertRaises(ValueError):
                gpu_report.table(["Kernel,Elements,SIMD,Resident", row])

    def test_combined_artifact(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cpu = root / "benchmark-results-linux"
            cpu.mkdir()
            (cpu / "IspcSharp.Benchmarks.AddBench-report-github.md").write_text(
                "| Method | N | Mean | StdDev |\n|---|---|---|---|\n"
                "| Scalar | 64 | 12 ns | 1 ns |\n| Simd | 64 | 4 ns | 1 ns |\n")
            output = root / "summary.md"
            args = ["benchmark_report.py", str(root), str(output)]
            self.assertEqual(benchmark_report.main(args), 0)
            self.assertNotIn("## Vulkan compute", output.read_text())
            gpu = root / "benchmark-results-gpu"
            gpu.mkdir()
            (gpu / "revision.txt").write_text("a" * 40)
            for suite in gpu_report.SUITES:
                (gpu / f"{suite}.txt").write_text(
                    "Vulkan device = Test GPU, software = False, CPU threads = 4\n"
                    "Kernel,Elements,SIMD,ParallelSIMD,Resident,WithTransfers\n"
                    "VectorAdd,128,32,16,8,64\n")
            self.assertEqual(benchmark_report.main(args), 0)
            self.assertIn("## Vulkan compute", output.read_text())
            self.assertIn("With transfers", output.read_text())
            self.assertIn("4.00× | 2.00×", output.read_text())
            with self.assertRaisesRegex(ValueError, "revision"):
                gpu_report.build(gpu, "b" * 40)
            (gpu / "gpu.txt").write_text("Vulkan device = CPU, software = True, CPU threads = 4")
            with self.assertRaisesRegex(ValueError, "hardware"):
                gpu_report.build(gpu)
