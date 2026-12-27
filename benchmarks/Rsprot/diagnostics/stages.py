"""Measure native stages of the single-worker benchmark within one JVM."""
import argparse
import csv
import filecmp
import os
from pathlib import Path
import subprocess
import sys
import time

from analyze import show

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmark import CASES, trial


def sample_compilers(cmd, folder, env):
    # Read Linux thread CPU counters from outside the pinned JVM.
    with (folder / "out.log").open("w") as output, (folder / "compiler.csv").open("w") as samples:
        samples.write("time,c1,c2\n")
        with subprocess.Popen(cmd, cwd=folder, env=env, stdout=output) as child:
            tasks = Path(f"/proc/{child.pid}/task")
            while child.poll() is None:
                usage = [0, 0]
                for path in tasks.glob("*/comm"):
                    try:
                        name = path.read_text()
                        if name.startswith(("C1 Compiler", "C2 Compiler")):
                            runtime = (path.parent / "schedstat").read_text().split()[0]
                            usage[int(name[1]) - 1] += int(runtime)
                    except (FileNotFoundError, ProcessLookupError):
                        pass  # A thread exited during sampling.
                samples.write(f"{time.monotonic_ns()},{usage[0]},{usage[1]}\n")
                time.sleep(0.02)
            if child.returncode:
                raise RuntimeError(f"Benchmark exited with {child.returncode}")


def verify(folder, stock, captures, sizes, warm, order, engine, density=None):
    for name in captures:
        if not filecmp.cmp(stock / name, folder / name, shallow=False):
            raise ValueError(f"Capture differs for {name}")
    with (folder / "out.log").open() as log:
        output = list(csv.reader(log))
    if density is not None and density != [r[1:] for r in output if r and r[0] == "density"]:
        raise ValueError("Different density captures")
    timings = [x for x in output if x and x[0] == engine]
    with (folder / "stages.csv").open() as f:
        rows = [{k: int(v) for k, v in r.items()} for r in csv.DictReader(f)
                if int(r["tick"]) < len(sizes)]
    if len(timings) != len(sizes) or len(rows) != len(sizes):
        raise ValueError("Missing samples")
    for i, (row, x) in enumerate(zip(rows, timings)):
        if (int(x[3]) != warm + i or row["tick"] != i
                or row["mode"] != int(order[(i // 8) % len(order)])
                or row["plan_calls"] != 2000 or row["rebuild_calls"] != 2000
                or row["gpu_players_calls"] != int(engine == "GPU")
                or row["gpu_npcs_calls"] != int(engine == "GPU")
                or tuple(x[6:]) != sizes[i]):
            raise ValueError((row, x))
        row["players"], row["npcs"] = int(x[4]), int(x[5])
        row["native_npcs"] = row["search"] + row["overflow"] + row["npc_pack"] + row["gpu_npcs"]
        row["remaining_npcs"] = row["npcs"] - row["native_npcs"]
        row["remaining_players"] = (row["players"] - row["plan"] - row["rebuild"]
                                    - row["player_pack"] - row["gpu_players"])
    with (folder / "ticks.csv").open("w") as f:
        writer = csv.DictWriter(f, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    groups = {scene: group for group, scene in CASES}
    parser.add_argument("scene", choices=groups)
    parser.add_argument("--cpu", type=int, default=4)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--order", default="23323223",
                       help="Modes per eight ticks. 0 scalar, 1 NPC SIMD, 2 player SIMD, "
                            "3 both, 4 scalar player packing only")
    modes.add_argument("--gpu", action="store_true", help="Measure Vulkan round trips with CPU SIMD")
    modes.add_argument("--gpu-timing", action="store_true",
                       help="Use the separate GPU timing build for Vulkan device timestamps")
    modes.add_argument("--gpu-batched", action="store_true",
                       help="Use the timing build to combine upload, compute and download in one submission")
    modes.add_argument("--gpu-pooled", action="store_true",
                       help="Repeat the batched trial with the temporary staging reuse build")
    parser.add_argument("--warm", type=int, default=192)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--label", default="base")
    args = parser.parse_args()
    if (not args.order or set(args.order) - set("01234") or args.warm < 0
            or args.warm % 8 or args.repeat < 1):
        parser.error("Use modes 0–4, complete warm-up cycles and a positive repeat count")
    if not args.label.replace("-", "").isalnum() or args.cpu not in os.sched_getaffinity(0):
        parser.error("Use an alphanumeric label and an available logical CPU")
    variant = ("pooled" if args.gpu_pooled else "batched" if args.gpu_batched else
               "timing" if args.gpu_timing else "gpu" if args.gpu else None)
    engine = "GPU" if variant else "IspcSharp"
    if engine == "GPU":
        args.order = "5" * 8  # GPU prepasses apply to the entire JVM.
        args.label = f"{variant}-{args.label}"
    scene = args.scene
    group = groups[scene]
    folder = ROOT / "target" / "stages" / f"{args.label}-{scene}"
    shim = folder / "target/aot/Visibility.so"
    shim.parent.mkdir(exist_ok=True, parents=True)
    subprocess.run(["cc", "-O3", "-march=native", "-Wall", "-shared", "-fPIC",
                    "diagnostics/stages.c", "-ldl", "-o", shim], check=True)
    cp = f"{ROOT}/target/patched:{ROOT}/target/classes:" + Path("target/cp").read_text().strip()
    ticks = 8 * len(args.order) * args.repeat
    build = {"timing": "gpu-timing", "batched": "gpu-timing", "pooled": "gpu-pooled"}
    kernels = ROOT / "target" / build.get(variant, "aot") / "Visibility.so"
    env = dict(os.environ, KERNELS=str(kernels), WARM=str(args.warm),
               GPU_BATCHED=str(int(args.gpu_batched or args.gpu_pooled)),
               ORDER=args.order, PROFILE=str(folder / "stages.csv"))
    cmd = ["taskset", "-c", str(args.cpu), "java", "-Xbatch", "--enable-native-access=ALL-UNNAMED",
           "-XX:ActiveProcessorCount=1", "-Dworkers=1", "-Xms1g", "-Xmx2g", f"-Dengine={engine}",
           "-Xlog:gc:file=gc.log", "-cp", cp, "BenchKt", str(group), scene, ".", str(args.warm), str(ticks)]
    captures = [f"{group}-{scene}{suffix}.bin" for suffix in ("", "-end")]
    for name in captures + ["ticks.csv", "stages.csv", "vulkan.csv"]:
        (folder / name).unlink(missing_ok=True)
    sample_compilers(cmd, folder, env)

    # Only reuse captures made with the same start and length. In particular,
    # the resize trace is stateful even though movement repeats every 8 ticks.
    dest = ROOT / "target" / ("gpu" if engine == "GPU" else "benchmark")
    stock = dest / "1/RSProt"
    sizes = []
    if (dest / "results.csv").exists() and all((stock / p).exists() for p in captures):
        with (dest / "results.csv").open() as f:
            reference = [r for r in csv.DictReader(f) if r["engine"] == "RSProt"
                         and r["workers"] == "1" and r["scenario"] == scene]
        if reference:
            fork = reference[-1]["fork"]
            rows = [r for r in reference if r["fork"] == fork]
            if [int(r["tick"]) for r in rows] == list(range(args.warm, args.warm + ticks)):
                sizes = [(r["player_bytes"], r["npc_bytes"]) for r in rows]
                with (dest / "density.csv").open() as f:
                    density = [row[3:] for row in csv.reader(f) if row[:2] == [scene, fork]]
    if not sizes:
        stock = folder / "stock"
        reference, density = trial(stock, [args.cpu], "RSProt", group, scene, args.warm, ticks)
        sizes = [tuple(r[6:]) for r in reference]
    verify(folder, stock, captures, sizes, args.warm, args.order, engine, density)
    print("Captures and sizes matched. Milliseconds per tick")
    show(folder)
    if args.gpu_timing:
        from analyze import vulkan
        vulkan(folder, args.warm, ticks)


if __name__ == "__main__":
    main()
